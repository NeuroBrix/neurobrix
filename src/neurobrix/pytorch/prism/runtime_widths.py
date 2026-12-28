"""The width each activation is EXECUTED at - the dtype pass Prism prices a plan with.

Why this exists. `ActivationProfiler` sized every floating activation at the component's
compute dtype C (`force_compute_dtype_for_fp=True`). The engines do not execute every
tensor at C. Measured on Sana_1600M_4Kpx_BF16 at 3072x4096 with no calibration record
(Apple silicon, and the same log line on this rack's CUDA): the VAE decoder's full-resolution
tail ran in fp32 - every `custom::rms_norm` (AMP_FP32 class) kept an fp32 output, the
binary ops took the wider operand so the residual stream stayed fp32, and the fused
upsample+conv allocated its output at its pre-input's width. The allocator trace at the
crash held 15 360 MB of activations in three buffers against the plan's 6 144 MB for the
whole VAE: the plan was accepted and ran out of memory.

What it does. Given a component DAG, the compute dtype C, the engine, the hardware's
`has_native_bf16`, the component's precision contract and (when known) the operation split
plan, `runtime_dtypes` walks the execution order with THE ENGINE'S rules and returns the
dtype every tensor holds at runtime; `runtime_widths` returns the same as bytes per element.
Non-floating tensors keep their built dtype.

Where the rules come from. Everything that can be CALLED is called: this branch's dtype rules
(`pytorch/torch_dtypes`, loaded at the first rule read through `neurobrix.pytorch.dtype_rules`:
widths, the storage rule, promotion, the attention operand dtypes, the fp32 cast-back, the built
output's reading), the compiled engine's own weight and constant rules
(`core/dtype/config.compiled_weight_dtype` / `compiled_constant_dtype`), the entry-width rule
(`core/dtype/entry_width`), the built fp32 island predicate (`core/dtype/built_island`), the seam
predicate (`pytorch/prism/layer_partition.is_seam_tensor`), and the precision contract's own
functions (`core/runtime/precision_contract`, `core/dtype/calibration`). What the ATen
`DtypeEngine.compile_op` decides op by op while it wraps a graph (its classes' order, the operand
copies) is MIRRORED here, each rule beside its source `file:line`. This module is the
ONE place Prism holds them; `tests/unit/prism/test_the_estimator_prices_the_width_the_runtime_executes.py`
compares the mirrored ATen sets with the engine's own (drift door).

What it does NOT know, and the choice made each time (never a narrower width):
  * which upsample->conv pairs the runtime fuses and which ops it tiles standalone: the
    operation split plan is computed AFTER placement (`PrismSolver._detect_operation_split_pairs`,
    on its own built-dtype estimate). Without a plan, every structurally eligible pair / op is
    priced at the WIDER of its tiled and untiled width.
  * S5 residual chains write their result in place into the chain's base tensor
    (tiling_engine.py:2221, residual_chain.py): the chain's ops are priced by the op rules,
    whose binary rule is never narrower than the base - an upper bound of the in-place write.
  * the `sequential` (ATen op-by-op) engine is priced with the compiled engine's table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from neurobrix.pytorch import dtype_rules as _dtypes
from neurobrix.core.dtype.config import (
    compiled_constant_dtype,
    compiled_weight_dtype,
    graph_dtype_name,
)
from neurobrix.core.dtype.entry_width import enters_at_built_width
from neurobrix.core.dtype.op_classes import fp16_gemm_ops, fp16_need_fp32_ops
from neurobrix.pytorch.prism.layer_partition import is_seam_tensor
from neurobrix.core.dtype.built_island import is_built_fp32_island, is_built_fp64   # the engines' one predicate


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

#: The execution-mode strings the solver receives (cli/commands/run.py:247-284,
#: cli/commands/upscale.py:23-32). Anything else is refused by name.
TRITON_ENGINES = frozenset({"triton", "triton_sequential"})
ATEN_ENGINES = frozenset({"compiled", "sequential"})

_FLOAT = frozenset({"float16", "bfloat16", "float32", "float64"})
_HALF = frozenset({"float16", "bfloat16"})
_COMPLEX = frozenset({"complex32", "complex64", "complex128"})
_KNOWN = _FLOAT | _COMPLEX | frozenset({"int8", "int16", "int32", "int64", "uint8", "bool"})



# ---------------------------------------------------------------------------
# The ATen engine's AMP classes - MIRRORED from pytorch/core/dtype/engine.py (it imports torch).
# A test reads the engine's own sets and fails on any drift.
# ---------------------------------------------------------------------------

# pytorch/core/dtype/engine.py:420-484 AMP_FP32_OPS. Unlike the Triton set it keeps the nearest
# upsamples and holds no `rms_norm` (the compiled rms_norm is `rms_norm_fp32`, below).
ATEN_AMP_FP32_OPS: FrozenSet[str] = frozenset({
    "acos", "asin", "cosh", "erfinv", "exp", "expm1",
    "log", "log10", "log2", "log1p", "reciprocal", "rsqrt",
    "sinh", "tan", "pow", "softplus",
    "layer_norm", "native_layer_norm", "group_norm", "native_group_norm",
    "batch_norm", "native_batch_norm", "cudnn_batch_norm", "instance_norm",
    "frobenius_norm", "nuclear_norm", "cosine_similarity",
    "poisson_nll_loss", "cosine_embedding_loss", "nll_loss", "nll_loss2d",
    "hinge_embedding_loss", "kl_div", "l1_loss", "smooth_l1_loss",
    "huber_loss", "mse_loss", "margin_ranking_loss",
    "multilabel_margin_loss", "soft_margin_loss", "triplet_margin_loss",
    "multi_margin_loss", "binary_cross_entropy_with_logits",
    "dist", "pdist", "cdist",
    "polar", "view_as_complex",
    "renorm", "logsumexp",
    "upsample_nearest1d", "_upsample_nearest_exact1d",
    "upsample_nearest2d", "_upsample_nearest_exact2d",
    "upsample_nearest3d", "_upsample_nearest_exact3d",
    "upsample_linear1d", "upsample_bilinear2d", "_upsample_bilinear2d_aa",
    "upsample_trilinear3d", "upsample_bicubic2d", "_upsample_bicubic2d_aa",
    "prod", "softmax", "_softmax", "log_softmax",
    "cumprod", "cumsum", "sum",
    "linalg_norm", "linalg_vector_norm", "linalg_matrix_norm",
})
# pytorch/core/dtype/engine.py:488-514 AMP_FP16_OPS.
ATEN_AMP_FP16_OPS: FrozenSet[str] = frozenset({
    "_convolution", "conv1d", "conv2d", "conv3d", "conv_tbc", "convolution",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "addmm", "addmv", "addr", "matmul", "einsum",
    "mm", "mv", "bmm", "addbmm", "baddbmm",
    "linalg_vecdot", "linear", "chain_matmul", "linalg_multi_dot",
    "_thnn_fused_lstm_cell", "_thnn_fused_gru_cell",
    "lstm_cell", "gru_cell", "rnn_tanh_cell", "rnn_relu_cell",
    "lstm", "gru", "rnn_tanh", "rnn_relu",
    "prelu",
    "div",
})
# Read from core/dtype/op_classes (single brick shared with DtypeEngine).
ATEN_FP16_NEED_FP32: FrozenSet[str] = fp16_need_fp32_ops()
ATEN_FP16_GEMM_OPS: FrozenSet[str] = fp16_gemm_ops()
# The GEMMs of that set with an ATen `.dtype` overload (out_dtype): the ones the conservative wrapper runs on half
# operands read as they are, on a CUDA device (engine.py `_fp32_out_overload`, read there from the installed torch).
ATEN_FP32_OUT_OVERLOAD_GEMMS: FrozenSet[str] = frozenset({"addmm", "bmm", "mm"})
ATEN_FP32_OPS_HALF_IO: FrozenSet[str] = frozenset({
    "native_layer_norm", "layer_norm", "native_group_norm", "group_norm",
    "_softmax", "softmax", "_log_softmax", "log_softmax",
})
# pytorch/core/dtype/engine.py:538-552 AMP_PROMOTE_OPS.
ATEN_AMP_PROMOTE_OPS: FrozenSet[str] = frozenset({
    "addcdiv", "addcmul", "atan2", "bilinear", "cross",
    "dot", "vdot", "grid_sampler", "grid_sampler_2d", "grid_sampler_3d", "index_put",
    "tensordot", "scatter_add", "index_add",
})
# pytorch/core/dtype/engine.py:577-579 AMP_CREATION_FILL_OPS (the clamp; output = the resolved dtype).
ATEN_AMP_CREATION_FILL_OPS: FrozenSet[str] = frozenset({"full", "new_full", "full_like"})


# ---------------------------------------------------------------------------
# Op families read by the wrapper rules (names, not models)
# ---------------------------------------------------------------------------

# The convolutions: one fed by a fused upsample reads its operands as they are and stores at the compute dtype C
# (`_fused_upsample_conv2d_torch` allocates at the weights' dtype, `_class_rule`).
_CONV = frozenset({"_convolution", "convolution", "conv1d", "conv2d", "conv3d",
                   "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
                   "conv_depthwise2d"})
_UPSAMPLE_NEAREST = frozenset({"upsample_nearest1d", "upsample_nearest2d",
                               "upsample_nearest3d", "_upsample_nearest_exact2d"})
_SDPA = frozenset({"scaled_dot_product_attention", "_scaled_dot_product_efficient_attention",
                   "_scaled_dot_product_flash_attention", "_scaled_dot_product_cudnn_attention",
                   "_scaled_dot_product_attention_math"})
_CAT = frozenset({"cat", "concat", "stack"})
_CASTS = frozenset({"_to_copy", "to"})
# Matmul-class ops whose Triton wrapper is not `mm`/`addmm`/`bmm` and whose store dtype
# was not built op by op here: priced fp32, the widest a matmul stores (conservative; one
# `baddbmm` in the whole catalogue, the rest absent, 2026-09-28).
_MATMUL_OTHER = frozenset({"mv", "addmv", "addr", "einsum", "baddbmm", "addbmm",
                           "dot", "vdot", "linalg_vecdot", "chain_matmul", "linalg_multi_dot"})


@dataclass(frozen=True)
class PrecisionContract:
    """(activations_fp16_safe, fp32_op_uids, narrow_op_uids) - the triple
    `core/runtime/precision_contract.resolve` hands the engines - plus WHY, for a reader."""
    safe: bool
    fp32_op_uids: FrozenSet[str]
    narrow_op_uids: FrozenSet[str]
    why: str = ""
    #: False: the flow runs this component with AMP off (`DtypeEngine.amp_enabled`): `compile_op` wraps nothing, so no
    #: operand is copied to another dtype while an op runs (the compiled engine's text generation head)
    amp: bool = True
    #: True: fp16 compute whose operations keep fp32 results only because no usable record of their magnitudes exists yet
    unmeasured: bool = False


def profile_runs_cuda(profile) -> bool:
    """Whether every device of the hardware profile is one torch runs as a `cuda` device (an NVIDIA card; an AMD one
    under ROCm): there the conservative fp16 GEMM reads its half operands as they are (`runtime_dtypes`
    `cuda_devices`). No profile, or one with no device (the host), prices the upcast copies."""
    devices = getattr(profile, "devices", None) if profile is not None else None
    return bool(devices) and all(getattr(d.brand, "value", d.brand) in ("nvidia", "amd") for d in devices)


def conservative_contract(why: str, pins: frozenset = frozenset()) -> PrecisionContract:
    return PrecisionContract(False, pins, frozenset(), why)


def _calibration_file_stat(cache_path, component_name: str, cal_mod, pc_mod):
    model_name = pc_mod.registry_model_name(cache_path)
    if not model_name:
        return None
    try:
        st = cal_mod.store_path(model_name, component_name).stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _memo_fp32_contract_pins(dag: Optional[Dict[str, Any]], cal_mod):
    if dag is None:
        return cal_mod.fp32_contract_op_uids(dag)
    from neurobrix.pytorch.prism.plan_cache import plan_memo_bucket
    bucket = plan_memo_bucket("fp32_contract_op_uids")
    ops = dag.get("ops", {})
    if bucket is not None:
        hit = bucket.get(id(dag))
        if hit is not None and hit[0] is dag and hit[1] is ops and hit[2] == len(ops):
            return hit[3]
        pins = cal_mod.fp32_contract_op_uids(dag)
        bucket[id(dag)] = (dag, ops, len(ops), pins)
        return pins
    return cal_mod.fp32_contract_op_uids(dag)


def _compute_plan_time_contract(cache_path, component_name: str, dag: Optional[Dict[str, Any]],
                                c: str, forced, headroom, census_active: bool,
                                cal_mod, pc_mod) -> PrecisionContract:
    pins = _memo_fp32_contract_pins(dag, cal_mod)
    if c != "float16":                                   # precision_contract.resolve
        return conservative_contract(
            f"compute dtype {c}: the contract exists for float16 only",
            pins if c == "bfloat16" else frozenset())
    if forced is False:
        return conservative_contract(f"{pc_mod.FLAG_ENV}=0", pins)
    if census_active and forced is not True:
        return PrecisionContract(False, pins, frozenset(), "active calibration census", unmeasured=True)
    record = pc_mod.load_calibration(cache_path, component_name, None)
    why_none = "no calibration record"
    if record is not None and (record.passes < 1 or not record.max_abs):
        record, why_none = None, "a calibration record that observed no op"
    if record is not None and dag is not None and not record.matches(dag):
        record, why_none = None, (f"calibration {record.graph_signature} measured on another "
                                  f"graph than this one")
    if record is None:
        if forced is True:                               # precision_contract.resolve
            return PrecisionContract(True, pins, pc_mod.narrowable_op_uids(dag) - pins,
                                     f"{pc_mod.FLAG_ENV}=1 with {why_none}")
        return PrecisionContract(False, pins, frozenset(), why_none, unmeasured=True)
    if forced is not True and any(v == "conservative" for v in (record.prefer or {}).values()):
        return conservative_contract(
            f"calibration {record.graph_signature} prefers the conservative path on "
            f"{sorted(k for k, v in record.prefer.items() if v == 'conservative')}", pins)
    from neurobrix.core.config.loader import get_precision_calibration_policy
    bound = cal_mod.island_bound(c, int(headroom) if headroom
                                 else get_precision_calibration_policy()["headroom_bits"])
    pinned = cal_mod.islands_from_calibration(dag or {}, record.max_abs, bound)
    pinned_set = frozenset(pinned)
    return PrecisionContract(True, pinned_set, pc_mod.narrowable_op_uids(dag) - pinned_set,
                             f"calibration {record.graph_signature}")


def plan_time_contract(cache_path, component_name: str, dag: Optional[Dict[str, Any]],
                       compute_dtype: str, flow=None) -> PrecisionContract:
    """The contract `precision_contract.resolve` would hand
    this component, computed WITHOUT its side effects (it prints, binds a calibration census
    and reads the arch through the launcher) - by calling the same functions it calls.

    Choices the plan makes where the runtime reads something the plan cannot see, each in
    the direction that prices WIDER (the conservative path is the wider one):
      * the record is looked up with `dag=None` (`precision_contract.load_calibration` returns it
        unchecked and silent) and its two validity tests are asked here (`precision_contract.load_calibration`): a record
        that observed nothing, or whose signature does not match THIS graph, is not applied.
        The runtime matches against the graph after its rewrite passes: a record signed on the
        rewritten graph fails here and the plan prices the conservative (wider) path.
      * `record.prefer` (`precision_contract.resolve`) is keyed by the launcher's arch fingerprint, read from the
        driver: ANY 'conservative' preference makes the plan price the conservative path.

    Memoized per `PrismSolver` session (`plan_memo_bucket("plan_time_contract")`) when
    `dag is not None`; zero persistent global cache outside `use_plan_session_memo`.
    """
    if flow is not None and flow.head_runs_without_amp(component_name):
        # `flow`: the request's FlowBindings. The flow turns this head's AMP off (core/flow/autoregressive.py): the
        # fp32 wrapper that would copy its vocabulary x hidden weight to fp32 is never built (Qwen3-Coder-30B: 1 187 MB
        # priced for a copy no run makes - the reference GPU host's reading, 2026-11-10 18:16)
        return PrecisionContract(False, frozenset(), frozenset(), "the flow runs this head with AMP off", amp=False)
    import os
    c = str(compute_dtype).replace("torch.", "")
    from neurobrix.core.dtype import calibration as _cal
    from neurobrix.core.runtime import precision_contract as _pc
    forced = _pc._env_force() if c == "float16" else None
    headroom = os.environ.get(_pc.HEADROOM_ENV) if c == "float16" else None
    census_active = bool(_cal.census_exists(component_name, cache_path)) if c == "float16" else False
    bucket = None
    if dag is not None:
        from neurobrix.pytorch.prism.plan_cache import plan_memo_bucket
        bucket = plan_memo_bucket("plan_time_contract")
    if bucket is None:
        return _compute_plan_time_contract(cache_path, component_name, dag, c, forced, headroom,
                                           census_active, _cal, _pc)
    dag_ops = dag.get("ops")
    dag_ops_len = len(dag_ops) if dag_ops is not None else -1
    cal_stat = None
    if c == "float16" and cache_path is not None and forced is not False and not (census_active and forced is not True):
        cal_stat = _calibration_file_stat(cache_path, component_name, _cal, _pc)
    memo_key = (id(dag), str(cache_path) if cache_path is not None else None, str(component_name),
                c, forced, headroom, census_active, cal_stat)
    hit = bucket.get(memo_key)
    if hit is not None and hit[0] is dag and hit[1] is dag_ops and hit[2] == dag_ops_len:
        return hit[3]
    result = _compute_plan_time_contract(cache_path, component_name, dag, c, forced, headroom,
                                         census_active, _cal, _pc)
    bucket[memo_key] = (dag, dag_ops, dag_ops_len, result)
    return result

def binding_signature(shape) -> Tuple:
    """What the width rules read of a tensor's shape at a binding, and nothing more. These PyTorch rules read one
    thing: whether an extent is 0 (`_Rules.first_nonempty`, the second field). The two row fields are the Triton
    branch's matmul store rule ("M <= 4", `triton/prism/runtime_widths.py`), kept here so both branches give one
    signature for one shape; this branch's widths do not depend on them.
    Two bindings whose every queried tensor has the same signature give the same widths - the census memoises the
    pass on it across the hundreds of extent probes of one derivation (tools/derived_census.py `_widths_at`;
    the pass was 76 % of a Qwen3-Coder job, py-spy 2026-10-23). A rule that reads more of a shape extends this."""
    sh = [int(d) for d in shape]
    if not sh:
        return ()
    m = 1
    for d in sh[:-1]:
        m *= d
    return (m <= 4, any(d == 0 for d in sh), len(sh) >= 2 and sh[-2] <= 4)


@dataclass(frozen=True)
class TilingView:
    """The operation split plan as far as the widths care. `fusion_convs` maps each fused
    conv uid to its upsample uid; `tiled_ops` are the standalone tiled op uids. Built from
    an `OperationSplitPlan` by `from_plan`. Absent (None) = the plan is not known yet."""
    fusion_convs: Mapping[str, str]
    tiled_ops: FrozenSet[str]

    @classmethod
    def from_plan(cls, plan) -> "TilingView":
        return cls(fusion_convs={c: u for u, c, _tf in plan.fusion_pairs},
                   tiled_ops=frozenset(uid for uid, _t, _tf in plan.tiled_ops)
                   | frozenset(getattr(plan, "conv3d_chunks", ()) or ()))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _name(dtype) -> str:
    """A dtype NAME from a graph/meta string ("torch.float32" -> "float32"). Refuses what
    it does not know: a width guessed for an unknown name is the defect this module ends."""
    if dtype is None:
        raise ValueError("runtime_widths: a tensor with no dtype recorded in the graph - its width is unknown")
    s = str(dtype).rsplit(".", 1)[-1]
    if s == "bool_":
        s = "bool"
    if s not in _KNOWN:
        raise ValueError(f"runtime_widths: unknown dtype name {dtype!r}")
    return s


def _aten_kwarg_remap(name: str, c: str) -> str:
    """An explicit dtype kwarg on the ATen branch - `pytorch/core/dtype/config.parse_dtype(s,
    compute_dtype=C)` (config.py:103-133, read by sequential_dispatcher.py:81-85): only the
    two half dtypes swap to the compute half."""
    if name == "bfloat16" and c == "float16":
        return "float16"
    if name == "float16" and c == "bfloat16":
        return "bfloat16"
    return name


def _aten_to_copy(name: str, c: str) -> str:
    """`DtypeEngine._make_to_copy` (pytorch/core/dtype/engine.py:1055-1071): a half target becomes
    the compute dtype (whatever it is); fp32 and every other target are preserved."""
    return c if name in _HALF else name


def _explicit_dtype(op: Dict[str, Any]) -> Optional[str]:
    attrs = op.get("attributes") or {}
    for src in (*(attrs.get("args") or ()), *(attrs.get("kwargs") or {}).values()):
        if isinstance(src, dict) and src.get("type") == "dtype" and src.get("value"):
            return _name(src["value"])
    return None


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

class ExecutedWidths(dict):
    """{tensor_id: bytes per element at runtime}, and `casts`: {op uid: [(tensor id, bytes per element)]} - the
    copies an op's precision wrapper makes of its operands (`_Rules.operand_casts`), each of that tensor's numel at
    that width, alive while the op runs and freed when it returns. The profiler adds them to the op's in-op figure."""
    casts: Dict[str, List[Tuple[str, int]]]
    layout: Dict[str, List[str]]    # {op uid: its fp32 operands made contiguous when strided} (`_Rules.wrapper_copies`)
    casts_keep_layout: FrozenSet[str]   # the op uids whose casts keep their operand's strides (a GEMM's upcast)
    dtypes: Dict[str, str]          # the same tensors' dtype names (`runtime_dtypes`)


def runtime_widths(dag: Dict[str, Any], compute_dtype: str, engine: str, *,
                   has_native_bf16: bool, attention_operands: str, contract: PrecisionContract,
                   stores_fp64: bool,
                   tiling: Optional[TilingView] = None,
                   shape_of: Optional[Callable[[str], List[int]]] = None,
                   seams: Optional[Mapping[str, str]] = None,
                   cuda_devices: bool = False) -> ExecutedWidths:
    """{tensor_id: bytes per element at runtime} for every tensor of `dag` - see
    `runtime_dtypes` - with the operand casts each op makes while it runs (`ExecutedWidths.casts`)."""
    casts: Dict[str, List[Tuple[str, str]]] = {}
    layout: Dict[str, List[str]] = {}
    keep_layout: set = set()
    names = runtime_dtypes(
        dag, compute_dtype, engine, has_native_bf16=has_native_bf16,
        attention_operands=attention_operands, contract=contract,
        stores_fp64=stores_fp64, tiling=tiling, shape_of=shape_of, casts=casts, layout=layout, seams=seams,
        cuda_devices=cuda_devices, casts_keep_layout=keep_layout)
    w = ExecutedWidths((tid, _dtypes().itemsize(n)) for tid, n in names.items())
    w.dtypes = names
    w.casts = {uid: [(t, _dtypes().itemsize(d)) for t, d in cs] for uid, cs in casts.items()}
    w.layout = layout
    w.casts_keep_layout = frozenset(keep_layout)
    return w


def runtime_dtypes(dag: Dict[str, Any], compute_dtype: str, engine: str, *,
                   has_native_bf16: bool, attention_operands: str, contract: PrecisionContract, stores_fp64: bool,
                   tiling: Optional[TilingView] = None, shape_of: Optional[Callable[[str], List[int]]] = None,
                   casts: Optional[Dict[str, List[Tuple[str, str]]]] = None, layout: Optional[Dict[str, List[str]]] = None,
                   seams: Optional[Mapping[str, str]] = None, cuda_devices: bool = False,
                   casts_keep_layout: Optional[set] = None) -> Dict[str, str]:
    """{tensor_id: dtype name at runtime}. `casts`, when given, is filled with each op's operand casts
    ({uid: [(tensor id, dtype name)]}, `_Rules.operand_casts`), `layout` with the fp32 operands each op's wrapper
    makes contiguous when strided ({uid: [tensor id]}, `_Rules.wrapper_copies`) and `casts_keep_layout` with the ops
    whose casts keep their operand's strides (no contiguous copy after them: the conservative GEMM's upcast).
    `cuda_devices`: whether every device the plan prices is a CUDA device of torch's (torch's `is_cuda`), where the
    conservative GEMM wrapper reads half operands through the op's `.dtype` overload and copies none; False (a host,
    MPS, XPU, or a caller that does not say) prices the upcast copies, the larger answer. `seams`: {seam input tid: the
    dtype its producer runs at}, from the caller that priced the producing graph - a seam enters in that dtype; absent,
    its built one. `shape_of(tid)` answers a tensor's shape at the request (the matmul store rule reads M); absent,
    the built shape answers. `stores_fp64`: whether the engine priced holds float64 / complex128 on the profile,
    read by its OWN branch
    (`triton.dtype.triton_stores_fp64` for the Triton engines, `core.dtype.config.
    device_supports_fp64` for ATen). Where it is False the compiled branch holds no float64 /
    complex128 tensor at all - it narrows every op built wide (`DtypeEngine._make_fp64_ceiling`),
    every `_to_copy` target and every constant (`storage_dtype`), and MPS refuses a float64 tensor
    outright - so the ATen rules price that ceiling over every tensor.
    `attention_operands` is the planned hardware's `precision.attention_operands` (an SDPA whose
    q, k, v disagree stores in the aligned q's dtype) - an argument, never the process's profile.
    Asked only when they disagree; None there is refused by name (`_Rules.attention_alignment`)."""
    c = str(compute_dtype).replace("torch.", "")
    if c not in _FLOAT:
        raise ValueError(f"runtime_widths: compute dtype {compute_dtype!r} is not a float dtype")
    if engine in TRITON_ENGINES:
        raise ValueError(f"runtime_widths: PyTorch Prism does not price Triton engine {engine!r} (use triton.prism.runtime_widths)")
    if engine not in ATEN_ENGINES:
        raise ValueError(f"runtime_widths: engine {engine!r} is none of {sorted(ATEN_ENGINES)}")
    rule = _AtenRules(dag, c, engine, has_native_bf16, contract, tiling, stores_fp64)
    rule.cuda_devices, rule.casts_keep_layout = bool(cuda_devices), set() if casts_keep_layout is None else casts_keep_layout
    tensors = dag.get("tensors") or {}
    ops = dag.get("ops") or {}

    def built_dtype(tid: str) -> str:
        meta = tensors.get(tid)
        if meta is None:
            raise ValueError(f"runtime_widths: tensor {tid!r} is not in the graph's tensor table")
        return _name(meta.get("dtype"))

    def built_shape(tid: str) -> List[int]:
        return list((tensors.get(tid) or {}).get("shape") or [])

    rule.shape_of = shape_of or built_shape
    rule.built_shape = built_shape
    rule.attention_operands = attention_operands

    out: Dict[str, str] = {}
    # SEEDS - tensors no op produces.
    produced = {t for op in ops.values() for t in (op.get("output_tensor_ids") or [])}
    graph_inputs = set(dag.get("input_tensor_ids") or [])
    for tid, meta in tensors.items():
        if tid in produced:
            continue
        name = built_dtype(tid)
        if name not in _FLOAT:
            out[tid] = name
        elif tid in graph_inputs or meta.get("is_input"):
            # A component input built at or below C's width is cast to C; one built wider enters
            # at its built width as the branch stores it (TritonDtypeEngine._target_dtype_for_input;
            # tensor_resolver.get_input_dtype + DtypeEngine.storage_dtype on the ATen branch); a SEAM
            # enters in the dtype its producer gave it.
            if is_seam_tensor(meta):
                out[tid] = (seams or {}).get(tid, name)
            else:
                out[tid] = (_dtypes().storage_dtype(name, stores_fp64)
                            if enters_at_built_width(meta, _dtypes().itemsize(c), tensors, _dtypes().itemsize) else c)
        else:
            out[tid] = rule.weight_dtype(tid, name)

    for uid in dag.get("execution_order") or []:
        op = ops.get(uid)
        if op is None:
            raise ValueError(f"runtime_widths: execution_order names {uid!r}, absent from ops")
        outs = op.get("output_tensor_ids") or []
        ins = [t for t in (op.get("input_tensor_ids") or [])]
        if (t := next((t for t in ins if t not in out), None)) is not None:
            raise ValueError(f"runtime_widths: op {uid} reads {t!r} before any op produced it")
        result = None
        for tid in outs:
            name = built_dtype(tid)
            if name not in _FLOAT and name not in _COMPLEX:
                out[tid] = name
                continue
            if name in _COMPLEX:
                out[tid] = rule.complex_dtype(name)
                continue
            if result is None:
                result = rule.op_dtype(uid, op, ins, out)
            out[tid] = result
        if casts is not None:
            made, kept = rule.wrapper_copies(uid, op, ins, out)
            casts.update({uid: made} if made else {})
            if kept and layout is not None:
                layout[uid] = kept
    if engine in ATEN_ENGINES and not stores_fp64:
        out = {tid: rule.storage_dtype_name(name) for tid, name in out.items()}
    return out


class _Rules:
    """What both engines share: the operand views every rule reads."""

    #: The priced profile's `precision.attention_operands` (set by `runtime_dtypes`).
    attention_operands: Optional[str] = None

    def attention_alignment(self, uid, fl) -> str:
        """The alignment an attention whose operands disagree computes with: the PRICED
        profile's, never the planning process's card. None (a profile with no device, or a
        caller that gave none) is refused by name, naming the op and its operand dtypes."""
        if self.attention_operands is None:
            raise ValueError(
                f"runtime_widths: attention {uid} has operands that disagree "
                f"({', '.join(d for _t, d, _z in fl[:3])}) and the width pass was given no "
                f"precision.attention_operands of the profile it prices")
        return self.attention_operands

    def __init__(self, dag, c, engine, has_native_bf16, contract, tiling, stores_fp64):
        self.dag, self.c, self.engine = dag, c, engine
        self.stores_fp64 = bool(stores_fp64)
        self.half = c in _HALF
        # The component's GRAPH dtype - the container's built `torch_dtype`, the source
        # both engines read (TritonSequence / TritonSequentialDispatcher / DtypeEngine
        # `graph_dtype`): the AMP_FP32 cast-back rule reads it under bf16 compute.
        self.graph_dtype = graph_dtype_name(dag.get("torch_dtype"))
        self.native_bf16 = bool(has_native_bf16)
        self.contract = contract
        self.tiling = tiling
        self.tensors = dag.get("tensors") or {}
        self.ops = dag.get("ops") or {}
        # Structural fusion candidates: an upsample whose ONLY consumer is a conv - the
        # eligibility test of `_detect_operation_split_pairs` minus its size gate
        # (solver.py:1644-1660), used only when no plan is known.
        consumers: Dict[str, List[str]] = {}
        for u, op in self.ops.items():
            for t in op.get("input_tensor_ids") or []:
                consumers.setdefault(t, []).append(u)
        self.fusable: Dict[str, str] = {}
        for u, op in self.ops.items():
            if "upsample" not in op.get("op_type", ""):
                continue
            o = op.get("output_tensor_ids") or []
            if len(o) != 1:
                continue
            cons = consumers.get(o[0], [])
            if len(cons) == 1 and "convolution" in self.ops[cons[0]].get("op_type", ""):
                self.fusable.setdefault(cons[0], u)

    def operand_casts(self, uid, op, ins, w) -> List[Tuple[str, str]]:
        """The copies the engine makes of this op's operands while it runs: [(tensor id, dtype)], each a buffer of
        that tensor's numel at that dtype. Each engine answers with its own rules."""
        raise NotImplementedError

    def wrapper_copies(self, uid, op, ins, w) -> Tuple[List[Tuple[str, str]], List[str]]:
        """(`operand_casts`, the operands this op's wrapper makes contiguous at their own width when they reach it
        strided)."""
        return self.operand_casts(uid, op, ins, w), []

    def _copies(self, fl, target) -> List[Tuple[str, str]]:
        return [(t, target) for t, d in fl if d != target]

    # -- operand views ---------------------------------------------------
    def floats(self, ins: Iterable[str], w: Dict[str, str]) -> List[Tuple[str, str, bool]]:
        """[(tid, runtime dtype, is 0-dim)] of the float tensor operands, in order."""
        r = []
        for t in ins:
            d = w[t]
            if d in _FLOAT:
                r.append((t, d, len(self.built_shape(t)) == 0))
        return r

    def guarded_mul(self, op, name, fl) -> bool:
        """Whether the engine's fp16 overflow guard computes this product in fp32 and stores it there: the square of
        one fp16 tensor, or an fp16 tensor times a scalar above 1 in magnitude (`DtypeEngine._make_mul_safe`)."""
        if name != "mul" or self.c != "float16" or not fl or fl[0][1] != "float16":
            return False
        from neurobrix.core.runtime.op_arguments import mul_has_large_scalar
        ins = (op.get("input_tensor_ids") or [])[:2]
        if len(ins) == 2:
            return ins[0] == ins[1]
        return mul_has_large_scalar(op.get("attributes") or {})

    def experts_dtype(self, op, w) -> Optional[str]:
        """A fused MoE op's output dtype, its experts' (its first gate weight's runtime dtype); None for any other op.
        Every executor casts the hidden states to the experts' dtype and writes the output at it (the compiled closure
        and the sequential `_moe_fused` read `w_dtype` off that weight; the library's `fused_moe` casts in
        `_shape_and_route`), whatever the routing scores' width."""
        from neurobrix.core.runtime.expert_residency import FUSED_OP
        if op.get("op_type") != FUSED_OP:
            return None
        tid = ((op.get("attributes") or {}).get("expert_gate_weight_ids") or [None])[0]
        if tid not in w:
            raise ValueError(f"runtime_widths: the fused MoE op's first gate weight {tid!r} is not in the graph's "
                             f"tensor table; its output's dtype is that weight's")
        return w[tid]

    def experts_cast(self, op, w) -> Optional[List[Tuple[str, str]]]:
        """A fused MoE op's operand copy: its hidden state cast to the experts' dtype when it reaches the op at another
        dtype, held while the op runs (the library's `_shape_and_route` keeps it as the call's hidden; the compiled
        closure and the sequential `_moe_fused` cast it with `.to(w_dtype)` before the expert loop); [] when it is at
        the experts' dtype; None for any other op."""
        experts = self.experts_dtype(op, w)
        if experts is None:
            return None
        tid = (op.get("attributes") or {}).get("hidden_states_tid")
        if tid not in w:
            raise ValueError(f"runtime_widths: the fused MoE op's hidden state {tid!r} is not in the graph's tensor "
                             f"table; the copy its executor casts it to is not priced without it")
        return [] if w[tid] == experts else [(tid, experts)]

    def widest(self, fl) -> Optional[str]:
        """The widest float operand, 0-dim operands excluded while a dimensioned one exists
        (wrappers.py:524-530 `_is_scalar`: a 0-d tensor is the scalar of a binary op and the
        output is `empty_like` of the tensor, :596-615; torch's promotion does the same)."""
        dims = [d for _t, d, z in fl if not z] or [d for _t, d, _z in fl]
        if not dims:
            return None
        acc = dims[0]
        for d in dims[1:]:
            acc = _dtypes().binary_result(acc, d)
        return acc

    def default(self, op, fl) -> str:
        """An op no rule below names: the widest float operand (the elementwise/unary/layout
        wrappers allocate like their input, the binary ones like the wider operand). An op
        with no float operand writes its built dtype through the engine's remap. This is
        the CONSERVATIVE choice for an unclassified op: never narrower than an operand."""
        w = self.widest(fl)
        if w is not None:
            return w
        return self.remap_explicit(_name(self.tensors[op["output_tensor_ids"][0]]["dtype"]))

    def first(self, fl) -> Optional[str]:
        return fl[0][1] if fl else None

    def first_dimensioned(self, fl) -> Optional[str]:
        for _t, d, z in fl:
            if not z:
                return d
        return self.first(fl)

    def first_nonempty(self, fl) -> Optional[str]:
        """The first operand `_cat_inputs_or_refuse` keeps: 0-dim AND empty operands dropped, the
        extent read at the binding (`shape_of`). An empty fp16 KV-cache constant concatenated with
        a bf16 projection made K and V fp16 here while the run kept them bf16 (Gemma's encoder in
        SANA-Video under bf16 compute; the SDPA's operands then widened to fp32 in the census)."""
        for t, d, z in fl:
            if not z and all(int(e) != 0 for e in self.shape_of(t)):
                return d
        return self.first_dimensioned(fl)

    def weight_dtype(self, tid: str, built: str) -> str:
        """A param/buffer/constant: the dtype the ENGINE'S OWN loader holds it in - each engine
        names its rule below; this base names none."""
        raise NotImplementedError(f"{type(self).__name__} names no weight rule")

    def embedded_constant(self, tid: str) -> bool:
        """A constant embedded in graph.json (`GraphExecutor._load_constants_from_graph`), bound by
        the engine's constant rule rather than its weight loader; a computable one is computed."""
        from neurobrix.core.runtime.stored_constants import embedded_constant
        return embedded_constant(self.tensors.get(tid))

    def fused_input(self, uid: str) -> Optional[str]:
        """The upsample of a fused conv: the plan's pair when a plan is known, else the
        structural candidate (priced at the wider of fused and unfused by the caller)."""
        if self.tiling is not None:
            return self.tiling.fusion_convs.get(uid)
        return self.fusable.get(uid)

    def is_tiled(self, uid: str, op: Dict[str, Any]) -> bool:
        """A standalone tiled op: the plan's when known; else every op the detector could
        tile - a rank-4 non-depthwise conv (solver.py:1729-1768) or a custom::rms_norm
        (:1777-1807) - without its size gate, which reads the placement."""
        if self.tiling is not None:
            return uid in self.tiling.tiled_ops
        t = op.get("op_type", "")
        if t == "custom::rms_norm":
            return True
        if "convolution" in t:
            shp = op.get("input_shapes") or []
            if not shp or shp[0] is None or len(shp[0]) != 4:
                return False
            return not (len(shp) >= 2 and len(shp[1]) == 4 and int(shp[1][1]) == 1)
        return False


class _AtenRules(_Rules):
    """`DtypeEngine.compile_op` (pytorch/core/dtype/engine.py:665-817) in its order, then torch's own
    promotion for what it leaves unwrapped."""

    def storage_dtype_name(self, name: str) -> str:
        # The compiled branch's ceiling on a device without fp64: this branch's storage rule at that fact
        # (`torch_dtypes.storage_dtype`).
        return _dtypes().storage_dtype(name, False)

    def complex_dtype(self, name: str) -> str:
        # `_make_floor_wrapper` is a floor, never a leveller (engine.py:859-887):
        # the built complex type is kept, complex128 included.
        return name

    def remap_explicit(self, name: str) -> str:
        return _aten_kwarg_remap(name, self.c)

    def weight_dtype(self, tid: str, built: str) -> str:
        # The compiled engine's OWN loaders, never the Triton engine's rule: an embedded constant
        # through `DtypeEngine.convert_constant` (its graph-dtype constants at C, a vendor's
        # other-precision constant kept), every other weight through `WeightLoader.held_dtype`
        # (every floating weight at C - an fp16 weight under an fp32 plan is held fp32). Both
        # rules are CALLED from core/dtype/config, where the engine's code calls them too.
        # (A float64 constant on a device without fp64 is then narrowed by the engine's
        # `storage_dtype`: `runtime_dtypes` applies that ceiling over every tensor when
        # `stores_fp64` is False - `storage_dtype_name`.)
        if self.embedded_constant(tid):
            return compiled_constant_dtype(built, self.c, self.graph_dtype)
        return compiled_weight_dtype(built, self.c)

    #: Whether every device priced is a CUDA device of torch's, and the ops whose casts keep their operand's strides
    #: (`runtime_dtypes` sets both; the second is its caller's `casts_keep_layout` when given).
    cuda_devices: bool = False
    casts_keep_layout: set

    def operand_casts(self, uid, op, ins, w) -> List[Tuple[str, str]]:
        """The operand copies this op's dtype wrapper makes (`wrapper_copies`)."""
        return self.wrapper_copies(uid, op, ins, w)[0]

    def wrapper_copies(self, uid, op, ins, w) -> Tuple[List[Tuple[str, str]], List[str]]:
        """`DtypeEngine.compile_op`'s wrapper for this op, in its order: (the operand copies it makes, the fp32
        operands its fp32 wrapper `_make_fp32_wrapper` makes contiguous: copied at their own width while the op runs
        when they reach it strided, untouched when contiguous). An fp32 wrapper `.float()`s every half operand; on the
        conservative GEMM path (an fp16 GEMM no contract, pin or island lifts) it copies none where every device is a
        CUDA one and the op has a `.dtype` overload taking its operands (`ATEN_FP32_OUT_OVERLOAD_GEMMS`: half operands
        read as they are, an fp32 output), else upcasts the half ones in their own layout, made contiguous neither
        (`casts_keep_layout`); the lower-precision one `.to(C)`s every operand not at C, the promote one widens every
        narrower operand, the fp16 squaring guard upcasts both of `x * x`; the `custom::rms_norm` kernel
        (`rms_norm_fp32`) holds x in fp32, its normed fp32 and that at the weight's dtype while it writes its output.
        Measured: mochi's VAE chunk, an fp32 conv input cast to fp16 (1.4 GB) and an fp16 matmul operand upcast
        (1.2 GB, the op its run died at) - unpriced, 2026-10-17."""
        moe = self.experts_cast(op, w)
        if moe is not None:
            return moe, []
        kept: List[str] = []

        def casts() -> List[Tuple[str, str]]:
            c = self.c
            name = op.get("op_type", "").split("::")[-1].split(".")[0]
            fl = [(t, d) for t, d, zero in self.floats(ins, w) if not zero]
            if not fl or not self.contract.amp or name in _CASTS or name in ATEN_AMP_CREATION_FILL_OPS:
                return []

            def to(target):
                return [(t, target) for t, d in fl if d != target]

            def fp32():         # `_make_fp32_wrapper` off its GEMM path: every operand to fp32, `.contiguous()` on each
                kept[:] = [t for t, d in fl if d == "float32"]
                return to("float32")

            def fp32_gemm():    # `_make_fp32_wrapper`'s GEMM path: the `.dtype` overload, else an upcast in layout
                every = [d for _t, d, _z in self.floats(ins, w)]
                if (self.cuda_devices and name in ATEN_FP32_OUT_OVERLOAD_GEMMS and len(every) == len(ins) >= 2
                        and every[-1] in _HALF and every[-2] == every[-1]
                        and all(d in (every[-1], "float32") for d in every[:-2])):
                    return []           # half operands read as they are, fp32 accumulate and store
                made = to("float32")
                if made:
                    self.casts_keep_layout.add(uid)
                return made
            if is_built_fp64(op):       # `_make_floor_wrapper`: a half operand raised, a wider one read as it is
                return [(t, "float32") for t, d in fl if d in _HALF]
            if uid in self.contract.fp32_op_uids:                               # :851-854
                return fp32()
            if name == "rms_norm":
                x, d = fl[0]
                weight = fl[1][1] if len(fl) > 1 else d
                held = ([(x, "float32")] if d != "float32" else []) + [(x, "float32")]
                return held + ([(x, weight)] if weight != "float32" else [])
            if not self.half:                                                   # :870-871
                return []
            if name in _CONV and self.fused_input(uid) is not None:
                return []                       # the fused kernel reads its operands as they are
            contract = self.contract.safe and c == "float16"
            if name in ATEN_AMP_FP32_OPS:
                return to(c) if (contract and name in ATEN_FP32_OPS_HALF_IO) else fp32()
            if name in ATEN_AMP_FP16_OPS:
                if is_built_fp32_island(op, self.graph_dtype):                 # compile_op's rule: `_make_fp32_wrapper`
                    return fp32()
                if c == "float16" and name in ATEN_FP16_NEED_FP32:
                    if contract and (name in ATEN_FP16_GEMM_OPS or uid in self.contract.narrow_op_uids):
                        return to(c)
                    return fp32_gemm() if name in ATEN_FP16_GEMM_OPS else fp32()
                if c == "float16" and not contract and self.graph_dtype and self.graph_dtype != "float16" and name in _CONV:
                    return fp32()
                return to(c)
            if name in ATEN_AMP_PROMOTE_OPS:
                widest = self.widest([(t, d, False) for t, d in fl])
                return to(widest) if widest is not None and _dtypes().itemsize(widest) > 2 else []
            if self.guarded_mul(op, name, fl):
                return [(t, "float32") for t in ins[:2]]
            return []
        return casts(), kept

    def op_dtype(self, uid, op, ins, w) -> str:
        moe = self.experts_dtype(op, w)
        if moe is not None:
            return moe
        c = self.c
        op_type = op.get("op_type", "")
        name = op_type.split("::")[-1].split(".")[0]      # config.strip_aten_prefix (:136-150)
        fl = self.floats(ins, w)
        explicit = _explicit_dtype(op)
        if name == "_to_copy":                                              # :680-681
            built = _name((op.get("output_dtypes") or [None])[0]
                           or self.tensors[op["output_tensor_ids"][0]]["dtype"])
            return _aten_to_copy(built, c)
        if explicit is not None and (name in _CASTS or not fl or name.endswith("_like")
                                     or name.startswith("new_")
                                     or name in ATEN_AMP_CREATION_FILL_OPS):
            return self.remap_explicit(explicit)                            # :700-701
        if is_built_fp64(op):
            return "float64"                # `_make_floor_wrapper`: the operands' width kept, whatever the class
        if uid in self.contract.fp32_op_uids:                               # :708-711
            return "float32"
        r = self._class_rule(uid, op, name, fl, ins)
        if explicit is not None:
            r = _dtypes().binary_result(r, self.remap_explicit(explicit))
        return r

    def _class_rule(self, uid, op, name, fl, ins) -> str:
        c = self.c
        if name in _CONV and self.fused_input(uid) is not None:
            # `_fused_upsample_conv2d_torch` allocates at weight.dtype
            # (pytorch/kernels/ops/fused_upsample_conv_torch.py): the weights are at C.
            return c
        if name == "gated_delta_rule":
            # execute_gated_delta_rule_torch self-manages dtype: fp32 inside, output at v's dtype (3rd input).
            return fl[2][1] if len(fl) >= 3 else (self.first(fl) or c)
        if name == "rms_norm":
            # compiled_ops.py:294-295, 551-568 -> engine.py:26-50 `rms_norm_fp32`: fp32
            # inside, the output at the WEIGHT's dtype. It is in no AMP class
            # (strip_aten_prefix gives "rms_norm"). A tiled one allocates at x's dtype
            # (fused_upsample_conv.py:638).
            weight = [d for t, d, _z in fl[1:2]]
            r = weight[0] if weight else (self.first(fl) or c)
            if self.is_tiled(uid, op):
                r = _dtypes().binary_result(r, self.first(fl) or r)
            return r
        if self.half:
            contract = self.contract.safe and c == "float16"               # :725-727
            if name in ATEN_AMP_FP32_OPS:                                   # :728-753
                if contract and name in ATEN_FP32_OPS_HALF_IO:
                    return c
                # The store is the engine's `amp_fp32_output_dtype(c, graph, False, narrowed, built)`
                # (this branch's rule, pytorch/torch_dtypes, which its DtypeEngine reads too):
                # bf16 -> bf16 on a bf16 graph (unless built float32 and not narrowed), fp32 on another;
                # fp16 -> C only when narrowed (and built float32 keeps fp32 unless narrowed).
                return _dtypes().amp_fp32_output_dtype(
                    c, self.graph_dtype, False, contract and uid in self.contract.narrow_op_uids,
                    _dtypes().built_output_dtype_name(op))
            if name in ATEN_AMP_FP16_OPS:                                   # :754-791
                if is_built_fp32_island(op, self.graph_dtype):
                    return "float32"        # the build's own fp32 island: `_make_fp32_wrapper`, fp32 kept
                if c == "float16" and name in ATEN_FP16_NEED_FP32:
                    if contract and name in ATEN_FP16_GEMM_OPS:
                        return c
                    if contract and uid in self.contract.narrow_op_uids:
                        return c                                            # div, narrowed
                    return "float32"
                if c == "float16" and not contract and self.graph_dtype and self.graph_dtype != "float16" and name in _CONV:
                    return "float32"
                return c
            if name in ATEN_AMP_PROMOTE_OPS:                                # :792-793
                return self.widest(fl) or self.default(op, fl)
            if self.guarded_mul(op, name, fl):                              # :799-810, 919-972
                return "float32"
        if name in _SDPA:
            # compiled_ops `_make_attention` aligns q, k, v first (`DtypeEngine.
            # align_attention_operands`, which reads the same `attention_operand_dtypes`) and hands them
            # to F.sdpa: the output is the ALIGNED q's.
            if len(fl) >= 3 and len({d for _t, d, _z in fl[:3]}) > 1:
                return _dtypes().attention_operand_dtypes(*(d for _t, d, _z in fl[:3]),
                                                self.attention_alignment(uid, fl))[0]
            return self.first(fl) or self.default(op, fl)
        # Everything else is unwrapped: torch's promotion (the widest operand; cat promotes).
        return self.default(op, fl)
