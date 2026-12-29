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

Where the rules come from. Everything that can be CALLED is called: the Triton engine's AMP
classes and its fp32-constant rule (`triton/dtype.py`), the stored-weight rule
(`triton/weight_loader.stored_dtype_in_compute`) and the compiled engine's own weight and constant
rules (`core/dtype/config.compiled_weight_dtype` / `compiled_constant_dtype`), the seam predicate
(`triton/prism/layer_partition.is_seam_tensor`), the op-name aliases
(`kernels/classification.canonical_aten`), and the precision contract's own functions
(`core/runtime/precision_contract`, `core/dtype/calibration`). What cannot be called without
a device - the per-op wrap decisions of `TritonDtypeEngine.wrap_op`, the wrappers' output
allocations, the ATen `DtypeEngine.compile_op` (whose module imports torch; Prism is
torch-free) - is MIRRORED here, each rule beside its source `file:line`. This module is the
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
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from neurobrix.core.dtype.config import compiled_constant_dtype, compiled_weight_dtype
from neurobrix.core.dtype.entry_width import enters_at_built_width
from neurobrix.triton.prism.layer_partition import is_seam_tensor
from neurobrix.kernels.classification import canonical_aten
from neurobrix.triton import dtype as _tdt
from neurobrix.core.dtype.built_island import is_built_fp32_island, is_built_fp64   # the engines' one predicate
from neurobrix.core.dtype.op_classes import fp16_gemm_ops, fp16_need_fp32_ops
from neurobrix.triton.weight_loader import stored_dtype_in_compute
import nbxtensor.dtype.itemsize as _itemsize

_DTYPE_ITEMSIZE_CACHE: Dict[Any, int] = dict(_itemsize.itemsize_table())
_STORAGE_DTYPE_CACHE: Dict[Tuple[Any, bool], str] = {}


def _cached_itemsize(dtype: Any) -> int:
    try:
        res = _DTYPE_ITEMSIZE_CACHE.get(dtype)
    except TypeError:
        return _itemsize.itemsize(dtype)
    if res is None:
        res = _itemsize.itemsize(dtype)
        _DTYPE_ITEMSIZE_CACHE[dtype] = res
    return res


def _cached_storage_dtype(name: Any, stores_fp64: bool) -> str:
    key = (name, bool(stores_fp64))
    try:
        res = _STORAGE_DTYPE_CACHE.get(key)
    except TypeError:
        return _itemsize.storage_dtype(name, stores_fp64)
    if res is None:
        res = _itemsize.storage_dtype(name, stores_fp64)
        _STORAGE_DTYPE_CACHE[key] = res
    return res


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
    "addmm", "addmm_epilogue", "addmv", "addr", "matmul", "einsum",
    "mm", "mm_epilogue", "mv", "bmm", "addbmm", "baddbmm",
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

# Every conv the Triton branch lands in `conv2d_wrapper` / `conv_transpose_wrapper` /
# `_conv3d_via_conv2d`, whose output is the library's compute dtype (`nbxtensor.dtype.policy.Compute.dtype`).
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
    from neurobrix.triton.prism.plan_cache import plan_memo_bucket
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
        from neurobrix.triton.prism.plan_cache import plan_memo_bucket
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
    """What the width rules read of a tensor's shape at a binding, and nothing more: `_Rules.rows` feeds only
    `mm_store`'s "M <= 4" (no M for a tensor without dims), `_Rules.batch_rows` the same for a batched product's M (its
    second-to-last extent), `_Rules.first_nonempty` only whether an extent is 0.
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


def _nbx(name: str):
    from nbxtensor.dtype import parse_dtype
    return parse_dtype(name)


def _nbx_name(nbx) -> str:
    """An NBXDtype's NAME. NBXDtype is an IntEnum: `str()` of a member is "NBXDtype.bfloat16" on
    Python 3.10 but the bare number ("1") on 3.11+, where IntEnum.__str__ became int.__str__ - the
    Mac's interpreter; the name is read from the member, never from its string."""
    name = getattr(nbx, "name", None)
    return _name(name if isinstance(name, str) else str(nbx))


def _wider(a: str, b: str) -> str:
    """The wider of two dtypes as the Triton engine's binary ops take it: nbxtensor's one rule
    (`dtype.promotion.binary_result`, which the wrappers' `_wider_dtype` reads)."""
    from nbxtensor.dtype import binary_result
    return binary_result(a, b)


def _triton_remap(name: str, c: str, stores_fp64: bool) -> str:
    """An explicit dtype argument as the Triton branch resolves it -
    `TritonSequence._parse_dtype` (`_compile_arg`): the half dtypes follow the compute half,
    fp64 / complex128 are held as the branch holds them (`storage_dtype`)."""
    if name == "bfloat16" and c == "float16":
        return "float16"
    if name == "float16" and c == "bfloat16":
        return "bfloat16"
    return _cached_storage_dtype(name, stores_fp64)


def _aten_kwarg_remap(name: str, c: str) -> str:
    """An explicit dtype kwarg on the ATen branch - `core/dtype/config.parse_dtype(s,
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
    that width, alive while the op runs and freed when it returns. `raised`, in the same form: the results an op's
    kernel stores wide before its wrapper brings them back to the output's dtype (`_TritonRules.raised_results`).
    `held_beside` answers both."""
    casts: Dict[str, List[Tuple[str, int]]]
    raised: Mapping[str, List[Tuple[str, int]]] = MappingProxyType({})
    dtypes: Dict[str, str]          # the same tensors' dtype names (`runtime_dtypes`)

    def held_beside(self, uid: str, count: Callable[[str], int]) -> int:
        """The bytes op `uid`'s precision wrapper holds beside the op's inputs and outputs at its worst moment;
        `count(tid)`: a tensor's elements at the request. The operand copies live while the kernel writes, are freed,
        then the output is cast from the wide result: the worst of the two moments, the output not yet made in the
        first."""
        copies = sum(count(t) * w for t, w in self.casts.get(uid, ()))
        raised = self.raised.get(uid, ())
        if not raised:
            return copies
        wide = sum(count(t) * w for t, w in raised)
        return max(copies + wide - sum(count(t) * self[t] for t, _w in raised), wide)


def runtime_widths(dag: Dict[str, Any], compute_dtype: str, engine: str, *,
                   has_native_bf16: bool, attention_operands: str, contract: PrecisionContract,
                   stores_fp64: bool,
                   tiling: Optional[TilingView] = None,
                   shape_of: Optional[Callable[[str], List[int]]] = None,
                   seams: Optional[Mapping[str, str]] = None) -> ExecutedWidths:
    """{tensor_id: bytes per element at runtime} for every tensor of `dag` - see
    `runtime_dtypes` - with the operand casts each op makes while it runs (`ExecutedWidths.casts`)."""
    casts: Dict[str, List[Tuple[str, str]]] = {}
    raised: Dict[str, List[Tuple[str, str]]] = {}
    names = runtime_dtypes(
        dag, compute_dtype, engine, has_native_bf16=has_native_bf16,
        attention_operands=attention_operands, contract=contract,
        stores_fp64=stores_fp64, tiling=tiling, shape_of=shape_of, casts=casts, raised=raised,
        seams=seams)
    w = ExecutedWidths((tid, _cached_itemsize(n)) for tid, n in names.items())
    w.dtypes = names
    w.casts = {uid: [(t, _cached_itemsize(d)) for t, d in cs] for uid, cs in casts.items()}
    w.raised = {uid: [(t, _cached_itemsize(d)) for t, d in rs] for uid, rs in raised.items()}
    return w


def runtime_dtypes(dag: Dict[str, Any], compute_dtype: str, engine: str, *,
                   has_native_bf16: bool, attention_operands: str, contract: PrecisionContract, stores_fp64: bool,
                   tiling: Optional[TilingView] = None, shape_of: Optional[Callable[[str], List[int]]] = None,
                   casts: Optional[Dict[str, List[Tuple[str, str]]]] = None,
                   seams: Optional[Mapping[str, str]] = None, raised: Optional[Dict[str, List[Tuple[str, str]]]] = None,
                   operand_reads: Optional[Mapping[str, Mapping[str, str]]] = None,
                   handed: Optional[Dict[str, List[Tuple[str, str]]]] = None) -> Dict[str, str]:
    """{tensor_id: dtype name at runtime}; `operand_reads`: {op uid: {input tid: the dtype the op READS it at}} where
    the runtime hands an op another buffer than the graph's producer wrote - a decode step's self-attention reads its
    keys and values from the KV cache, in the cache's dtype (`core/flow/decoder_kv`), not from this step's projections.
    `casts`, when given, is filled with each op's operand casts
    ({uid: [(tensor id, dtype name)]}, `_Rules.operand_casts`); `handed`, when given, with those the engine makes
    BEFORE it calls the op's wrapper (`own` False): the operands as the wrapper receives them. `raised`, when given,
    with the results an op stores wide before they are brought back (`_Rules.raised_results`).
    `seams`: {seam input tid: the dtype its producer runs at}, from the caller that priced the producing graph - a
    seam enters in that dtype; absent, its built one. `shape_of(tid)` answers a tensor's shape at the
    request (the matmul store rule reads M); absent, the built shape answers. `stores_fp64`:
    whether the engine priced holds float64 / complex128 on the profile, read by its OWN branch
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
        rule = _TritonRules(dag, c, engine, has_native_bf16, contract, tiling, stores_fp64)
    elif engine in ATEN_ENGINES:
        rule = _AtenRules(dag, c, engine, has_native_bf16, contract, tiling, stores_fp64)
    else:
        raise ValueError(f"runtime_widths: engine {engine!r} is none of "
                         f"{sorted(TRITON_ENGINES | ATEN_ENGINES)}")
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
                out[tid] = (_cached_storage_dtype(name, stores_fp64)
                            if enters_at_built_width(meta, _cached_itemsize(c), tensors, _cached_itemsize) else c)
        else:
            out[tid] = rule.weight_dtype(tid, name)

    for uid in dag.get("execution_order") or []:
        op = ops.get(uid)
        if op is None:
            raise ValueError(f"runtime_widths: execution_order names {uid!r}, absent from ops")
        outs = op.get("output_tensor_ids") or []
        ins = [t for t in (op.get("input_tensor_ids") or [])]
        for t in ins:
            if t not in out:
                raise ValueError(f"runtime_widths: op {uid} reads {t!r} before any op produced it")
        seen = {**out, **operand_reads[uid]} if operand_reads and uid in operand_reads else out
        each = rule.fused_output_dtypes(uid, op, ins, seen)      # else the op's one rule, read at its first output
        for i, tid in enumerate(outs):
            name = built_dtype(tid)
            if name not in _FLOAT and name not in _COMPLEX:
                out[tid] = name
                continue
            if name in _COMPLEX:
                out[tid] = rule.complex_dtype(name)
                continue
            if each is None:
                each = [rule.op_dtype(uid, op, ins, seen)] * len(outs)
            out[tid] = each[i]
        rule.record_casts(uid, op, ins, seen, casts, handed, raised, out)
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
        self.graph_dtype = _tdt.graph_dtype_name(dag.get("torch_dtype"))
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

    def operand_casts(self, uid, op, ins, w, own=True) -> List[Tuple[str, str]]:
        """The copies the engine makes of this op's operands while it runs: [(tensor id, dtype)], each a buffer of
        that tensor's numel at that dtype. Each engine answers with its own rules. `own` False leaves out the copies a
        self-managed wrapper makes of its own operands: what stays is the dtypes the wrapper is CALLED with, from which
        it decides its launch and its store (`launch_keys.bmm_out`)."""
        raise NotImplementedError

    def record_casts(self, uid, op, ins, w, casts, handed, raised, out) -> None:
        """Writes this op's `operand_casts` in the tables the caller gave: every copy in `casts`, the ones made before
        the wrapper is called in `handed`, the wide results it brings back to `out`'s dtypes in `raised`. An op that makes
        none has no entry."""
        wide = self.raised_results(uid, op, out) if raised is not None else None
        if wide:
            raised[uid] = wide
        for table, own in ((casts, True), (handed, False)):
            made = self.operand_casts(uid, op, ins, w, own=own) if table is not None else None
            if made:
                table[uid] = made

    def raised_results(self, uid, op, out) -> List[Tuple[str, str]]:
        """The outputs this op's kernel stores in a wider dtype than `out` (the dtypes just answered) gives them, cast
        back once it returns: [(tensor id, dtype stored first)]. None by default."""
        return []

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
        one fp16 tensor, or an fp16 tensor times a scalar above 1 in magnitude (`TritonDtypeEngine._wrap_mul_safe`, `DtypeEngine._make_mul_safe`)."""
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
            acc = _wider(acc, d)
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

    #: The fusion store's ops (`triton/fusion_store`) whose outputs each keep ONE operand's dtype, by operand index:
    #: `nbxtensor.fused_residual_rms_norm` stores the norm at x's dtype (the store passes no out_dtype) and the sum
    #: at the residual's; `fused_swiglu` / `fused_geglu` store at the gate's (`empty_like(gate)`).
    _FUSED_OUTPUT_OPERANDS = {"residual_rms_norm_fused": (0, 1), "swiglu_fused": (0,), "geglu_fused": (0,)}

    def fused_output_dtypes(self, uid, op, ins, w) -> Optional[List[str]]:
        """Each output's dtype of a fused op whose outputs keep their operands' dtypes, else None."""
        pick = self._FUSED_OUTPUT_OPERANDS.get(op.get("op_type", "").split("::")[-1])
        if pick is None or (self.half and uid in self.contract.fp32_op_uids):
            return None
        return [w[ins[i]] for i in pick]

    def weight_dtype(self, tid: str, built: str) -> str:
        """A param/buffer/constant: the dtype the ENGINE'S OWN loader holds it in - each engine
        names its rule below; this base names none."""
        raise NotImplementedError(f"{type(self).__name__} names no weight rule")

    def embedded_constant(self, tid: str) -> bool:
        """A constant embedded in graph.json (`GraphExecutor._load_constants_from_graph`), bound by
        the engine's constant rule rather than its weight loader; a computable one is computed."""
        from neurobrix.core.runtime.stored_constants import embedded_constant
        return embedded_constant(self.tensors.get(tid))

    def mm_store(self, a: str, b: str, m: Optional[int], force: bool = False) -> str:
        """The Triton mm/addmm store dtype - `mm` operand alignment (wrappers.py:2178-2224)
        then `_matmul_out_dtype` (:1798-1861): fp32 if either operand is fp32; fp16 on
        hardware without native bf16 -> fp32; a half with M <= 4 -> fp32; else the half."""
        if "float32" in (a, b) or "float64" in (a, b):
            return "float32"
        a_eff = "bfloat16" if "bfloat16" in (a, b) else a      # :2217-2224 widest of the halves
        # the store is the launcher's own rule (`launch_keys.matmul_out_dtype`), called - never a second copy
        from nbxtensor import DType as _D, tuning as _tuning
        _lk = _tuning.launch_keys()
        return _lk.matmul_out_dtype(_D[a_eff], int(m) if m is not None else 1, bool(force), bool(self.native_bf16),
                                    contract_half=bool(self.contract.safe)).name

    def rows(self, tid: str) -> Optional[int]:
        sh = self.shape_of(tid)
        if not sh:
            return None
        m = 1
        for d in sh[:-1]:
            m *= int(d)
        return m

    def batch_rows(self, tid: str) -> Optional[int]:
        """A batched product's M: the rows of one batch, the second-to-last extent (`linalg_wrappers.bmm`)."""
        sh = self.shape_of(tid)
        return int(sh[-2]) if len(sh) >= 2 else None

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


class _TritonRules(_Rules):
    """`TritonDtypeEngine.wrap_op` (triton/dtype.py:505-586) in its order, then the wrapper
    the op lands in. Both Triton engines; their differences are named where they occur."""

    def __init__(self, *a):
        super().__init__(*a)
        self.tseq = self.engine == "triton_sequential"
        islands = self.contract.fp32_op_uids if self.half else ()
        narrow = self.contract.narrow_op_uids if self.half else ()
        self._producers = _tdt.dag_producers(self.dag)
        self.fp32_constants = {
            n for n in _tdt.fp32_constant_names(self.dag, narrow, islands)}

    def complex_dtype(self, name: str) -> str:
        # A complex output keeps the built complex type, as this branch stores it (`_wrap_complex_output`).
        return _triton_remap(name, self.c, self.stores_fp64)

    def remap_explicit(self, name: str) -> str:
        return _triton_remap(name, self.c, self.stores_fp64)

    def weight_dtype(self, tid: str, built: str) -> str:
        # GraphExecutor._bind_fp32_constants (graph_executor.py:2063-2107) binds the
        # constants of fp32-computing consumers in fp32, once, Triton engines only.
        name = tid.split("::", 1)[1] if "::" in tid else tid
        if name in self.fp32_constants:
            return "float32"
        if self.embedded_constant(tid):
            # An embedded constant is bound by the loader's own rule (`constant_load_dtype`,
            # graph_executor_triton._load_constant_triton): its built dtype, a bf16 one decoded to the
            # half compute dtype - swin2SR's fp32 coordinates table stayed fp32, canary's bf16
            # positional table became fp16 (the census walk).
            from nbxtensor.dtype import constant_load_dtype
            return constant_load_dtype(built, self.c, self.stores_fp64)
        # The Triton loader's rule for every weight of a shard (`stored_dtype_in_compute`): a half
        # weight follows the compute half, fp32 is narrowed under a half compute, anything else
        # (an fp16 weight under an fp32 plan) keeps its stored dtype.
        return _nbx_name(stored_dtype_in_compute(_nbx(built), _nbx(self.c)))

    def amp_fp32_out(self, op=None, narrowed: bool = False) -> str:
        # `_wrap_fp32_internal_compute_dtype_output`: fp32 compute; the output is the engine's
        # own rule, CALLED - `amp_fp32_output_dtype`: C = bf16 -> bf16 on a bf16 graph, fp32
        # on another; C = fp16 -> C only under the component's store contract (the DtypeEngine's,
        # `TritonDtypeEngine.set_precision_contract`, bound into the wrap at compile) or the
        # op is in the record's narrow set, else fp32. Under fp16 the cast back is the
        # single-tensor one: a TUPLE result (`native_layer_norm`, `native_group_norm` - the
        # op's built outputs are several) keeps the fp32 its kernel wrote from the fp32
        # inputs (triton/dtype.py `cast_back`, the fp16 contract held byte-identical by
        # decision 2026-09-28). Measured by the census walk: Kokoro's albert projections and
        # PixArt's VAE attention read the norm's output in fp32.
        # The op's built output dtype is the floor of the cast back: the vendor's own fp32
        # island in a half graph is narrowed by the narrow set only, never by the flag.
        # a tuple result (a `native_*_norm`) is cast back like a tensor since 2026-10-25 (`_cast_floats_to` in the
        # fp32-internal wrap under fp16 too): no tuple rule
        built = _tdt.built_output_dtype_name(op)
        return _tdt.amp_fp32_output_dtype(self.c, self.graph_dtype, self.contract.safe, narrowed, built)

    def op_dtype(self, uid, op, ins, w) -> str:
        moe = self.experts_dtype(op, w)
        if moe is not None:
            return moe
        c = self.c
        op_type = op.get("op_type", "")
        name = canonical_aten(op_type.split("::")[-1].split(".")[0])
        fl = self.floats(ins, w)
        explicit = _explicit_dtype(op)

        # A fused conv writes its output at its PRE-INPUT's dtype:
        # `tiled_upsample_conv2d` (nbxtensor/ops/fused_upsample_conv.py:804-807). Its
        # interceptor (tiling_engine.py:1494-1504) is not self_manages_dtype, so wrap_op
        # applies - but the proxy is no float tensor and passes every cast untouched.
        up = self.fused_input(uid) if name in _CONV else None
        fused = None
        if up is not None:
            pre = (self.ops[up].get("input_tensor_ids") or [None])[0]
            fused = w[pre] if pre in w and w[pre] in _FLOAT else c
            if self.tiling is not None:
                return fused

        r = self._rule(uid, op, name, fl, explicit, ins)
        if fused is not None:                     # plan unknown: the wider of the two
            r = _wider(r, fused)
        return r

    def _rule(self, uid, op, name, fl, explicit, ins) -> str:
        # Casts and creations carry the dtype they are told (sequence.py:2580-2582).
        if explicit is not None and (name in _CASTS or not fl or name.endswith("_like")
                                     or name.startswith("new_")):
            return self.remap_explicit(explicit)
        # dtype.py:533-535 - a contract island computes AND stores fp32 whatever its class
        # (`_wrap_fp32` overrides the library's `Compute.dtype` for a self-managed conv).
        # triton_sequential wraps `custom::rms_norm` with no op_uid (sequential.py:176-179):
        # islands and the narrow set never reach it there.
        seq_rms = self.tseq and op.get("op_type") == "custom::rms_norm"
        if self.half and is_built_fp64(op):
            return _cached_storage_dtype("float64", self.stores_fp64)
        if self.half and not seq_rms and uid in self.contract.fp32_op_uids:
            return "float32"
        if (self.half and not seq_rms and uid in self.contract.narrow_op_uids
                and name in _tdt.AMP_FP32_OPS):                            # :536-537
            return self.amp_fp32_out(op, narrowed=True)
        r = self._class_rule(uid, op, name, fl, ins)
        if explicit is not None:
            r = _wider(r, self.remap_explicit(explicit))
        return r

    def _runs_fp32_inside(self, op) -> bool:
        """Whether `wrap_op` gives this op `_wrap_fp32_internal_compute_dtype_output`: its operands raised to fp32, its
        fp32 result cast back when the op's output is a half. An op pinned fp32 stores fp32: nothing to bring back."""
        if not self.half or is_built_fp64(op):
            return False
        name = op.get("op_type", "").split("::")[-1].split(".")[0]
        return name in _tdt.AMP_FP32_OPS or (
            name in _tdt.AMP_FP16_OPS and name in _tdt._FP16_NEED_FP32 and self.c == "float16"
            and not is_built_fp32_island(op, self.graph_dtype))

    def raised_results(self, uid, op, out) -> List[Tuple[str, str]]:
        """The fp32 results the fp32-internal wrap casts back (`_wrap_fp32_internal_compute_dtype_output`). An op told a
        half dtype stores it at once."""
        explicit = _explicit_dtype(op)
        if not self._runs_fp32_inside(op) or (explicit is not None and self.remap_explicit(explicit) in _HALF):
            return []
        return [(t, "float32") for t in op.get("output_tensor_ids") or [] if out[t] in _HALF]

    def operand_casts(self, uid, op, ins, w, own=True) -> List[Tuple[str, str]]:
        """`TritonDtypeEngine.wrap_op`'s wrapper (triton/dtype.py), in its order, and the copies it makes - `_wrap_fp32`
        and the fp32-internal wrap `.to(float32)` every half operand, `_wrap_lower_precision` `.to(C)`s every operand
        not at C, `_wrap_promote` widens the narrower ones (no wrapper reads its loads wide today:
        `_nbx_widens_on_load` is set on none) - then a self-managed wrapper's own operand alignment, the very
        functions it calls (`launch_keys.conv_dtypes`, `mm_dtypes`, `addmm_dtypes`, `bmm_dtypes`). Measured: mochi's
        VAE chunk on the Triton engine, its fp32 conv input cast to fp16 by the lower-precision wrap, 1.2 GB over its
        price (2026-10-17). A non-contiguous operand's `.contiguous()` copy is not priced: the graph holds no strides."""
        moe = self.experts_cast(op, w)
        if moe is not None:
            return moe
        c = self.c
        name = op.get("op_type", "").split("::")[-1].split(".")[0]
        fl = [(t, d) for t, d, zero in self.floats(ins, w) if not zero]
        if not fl or name in _CASTS or name == "gated_delta_rule":
            return []
        seq_rms = self.tseq and op.get("op_type") == "custom::rms_norm"
        if self.half and is_built_fp64(op):
            return [(t, "float32") for t, d in fl if d in _HALF]
        if self.half and not seq_rms and uid in self.contract.fp32_op_uids:
            return self._fp32_island_casts(op, name, fl, ins, own)
        if self._runs_fp32_inside(op):
            return self._copies(fl, "float32")
        if name in _tdt.AMP_SCALAR_FILL_OPS or name in _tdt.AMP_CREATION_FILL_OPS or name == "where":
            return []
        if (name in _tdt._SELF_MANAGED_OPS and name in _tdt.AMP_FP16_OPS
                and ((c == "bfloat16" and self.native_bf16)
                     or (c == "float16" and self.contract.safe))):
            if is_built_fp32_island(op, self.graph_dtype):
                return self._fp32_island_casts(op, name, fl, ins, own)
            outer = self._copies(fl, c)                              # the one precision contract: operands at C
            if own and c == "float16" and not self.native_bf16 and name == "bmm":
                return outer + self._aligned(name, [(t, c) for t, _d in fl], ins)
            return outer
        if name in _tdt._SELF_MANAGED_OPS:
            return self._aligned(name, fl, ins) if own else []
        if not self.half:
            return []
        if name in _tdt.AMP_FP16_OPS:
            if is_built_fp32_island(op, self.graph_dtype):
                return self._fp32_island_casts(op, name, fl, ins, own)  # `_wrap_fp32`'s casts
            return self._copies(fl, c)
        if name in _tdt.AMP_PROMOTE_OPS:
            widest = self.widest([(t, d, False) for t, d in fl])
            return self._copies(fl, widest) if widest and _cached_itemsize(widest) > 2 else []
        if self.guarded_mul(op, name, fl):
            return [(t, "float32") for t in ins[:2]]                    # `_wrap_mul_safe`: each argument its own copy
        return []

    def _fp32_island_casts(self, op, name, fl, ins, own: bool) -> List[Tuple[str, str]]:
        """Copies made for an fp32-island op: `_wrap_fp32` (skipping a narrow constant weight
        by `fp32_island_narrow_weight_index`), plus the wrapper's own alignment when `own=True`."""
        right_ndim = len(self.built_shape(ins[1])) if name == "matmul" and len(ins) >= 2 else None
        keep_idx = _tdt.fp32_island_narrow_weight_index(
            name, op, self.dag, producers=self._producers, right_ndim=right_ndim
        )
        if keep_idx is None:
            return self._copies(fl, "float32")
        weight_tid = ins[keep_idx]
        outer = [
            (t, "float32") for t, d in fl
            if d != "float32" and not (t == weight_tid and d in _HALF)
        ]
        if not own:
            return outer
        outer_map = dict(outer)
        handed_fl = [(t, outer_map.get(t, d)) for t, d in fl]
        return outer + self._aligned(name, handed_fl, ins)

    def _aligned(self, name, fl, ins) -> List[Tuple[str, str]]:
        """A self-managed wrapper's operands at launch, by the function it calls; a copy for each one moved."""
        from nbxtensor import DType, tuning as _tuning
        _lk = _tuning.launch_keys()
        d = dict(fl)
        at = lambda t: DType[d[t]] if t in d else None
        if name in ("conv2d", "_convolution") and len(ins) >= 2 and at(ins[0]) is not None and at(ins[1]) is not None:
            launched = _lk.conv_dtypes(at(ins[0]), at(ins[1]))
            pairs = zip(ins[:2], launched)
        elif name in ("mm", "mm_epilogue") and len(ins) >= 2 and at(ins[0]) is not None and at(ins[1]) is not None:
            pairs = zip(ins[:2], _lk.mm_dtypes(at(ins[0]), at(ins[1]), self.native_bf16)[:2])
        elif name in ("bmm", "bmm_epilogue") and len(ins) >= 2 and at(ins[0]) is not None and at(ins[1]) is not None:
            pairs = zip(ins[:2], _lk.bmm_dtypes(at(ins[0]), at(ins[1]), self.native_bf16)[:2])
        elif name in ("addmm", "addmm_epilogue") and len(ins) >= 3 and all(at(t) is not None for t in ins[:3]):
            a, b, bias = _lk.addmm_dtypes(at(ins[1]), at(ins[2]), at(ins[0]), self.native_bf16)[:3]
            pairs = zip((ins[1], ins[2], ins[0]), (a, b, bias))
        elif name in ("matmul", "linear") and len(ins) >= 2 and at(ins[0]) is not None and at(ins[1]) is not None:
            a_ndim = len(self.built_shape(ins[0]))
            b_ndim = 2 if name == "linear" else len(self.built_shape(ins[1]))
            route = _lk.matmul_route(a_ndim, b_ndim)
            if route == "mm":
                pairs = zip(ins[:2], _lk.mm_dtypes(at(ins[0]), at(ins[1]), self.native_bf16)[:2])
            elif route in ("bmm", "batched", "general"):
                pairs = zip(ins[:2], _lk.bmm_dtypes(at(ins[0]), at(ins[1]), self.native_bf16)[:2])
            else:
                return []
        else:
            return []
        return [(t, to.name) for t, to in pairs if to.name != d[t]]

    def _class_rule(self, uid, op, name, fl, ins) -> str:
        c = self.c
        if name == "gated_delta_rule":
            # Self-managed: q, k, v, beta at model dtype, g in fp32, output at v's dtype (3rd input).
            return fl[2][1] if len(fl) >= 3 else (self.first(fl) or c)
        if name in _tdt.AMP_SCALAR_FILL_OPS:                               # :545-546
            return self.first(fl) or self.default(op, fl)
        if name == "where":
            # `where_wrapper` allocates `empty_like(x)` (wrappers.py:1491-1504).
            return self.first(fl) or self.default(op, fl)
        if (name in _tdt._SELF_MANAGED_OPS and name in _tdt.AMP_FP16_OPS
                and ((c == "bfloat16" and self.native_bf16)
                     or (c == "float16" and self.contract.safe))):
            # the one precision contract: a self-managed GEMM / conv under native bf16 or calibrated
            # fp16 takes its operands at C (`_wrap_lower_precision`) and stores by the launcher's rule -
            # an island keeps fp32 (handled above)
            if is_built_fp32_island(op, self.graph_dtype):
                return "float32"
            return self._lower_precision(uid, op, name, [(t, c, z) for t, _d, z in fl], ins)
        if name in _tdt._SELF_MANAGED_OPS:                                  # :551-552
            return self._self_managed(uid, op, name, fl, ins)
        if not self.half:                                                   # :555-556
            return self._unwrapped(uid, op, name, fl, ins)
        if name in _tdt.AMP_FP32_OPS:                                       # :558-564
            r = self.amp_fp32_out(op)
            if self.tseq and name == "rms_norm" and self.is_tiled(uid, op):
                # A tiled rms_norm in triton_sequential runs unwrapped: the NBX wrapper at
                # x's dtype (fused_upsample_conv.py:574-615, graph_executor.py:3217-3230).
                if self.tiling is not None:
                    return self.first(fl) or r
                r = _wider(r, self.first(fl) or r)
            return r
        if name in _tdt.AMP_FP16_OPS:                                       # :566-573
            if is_built_fp32_island(op, self.graph_dtype):
                return "float32"            # the build's own fp32 island: `_wrap_fp32`, fp32 compute and store
            if c == "float16" and name in _tdt._FP16_NEED_FP32:
                return self.amp_fp32_out(op)
            return self._lower_precision(uid, op, name, fl, ins)
        if name in _tdt.AMP_PROMOTE_OPS:                                    # :575-576, 761-781
            return self.widest(fl) or self.default(op, fl)
        if self.guarded_mul(op, name, fl):
            return "float32"                                                # `_wrap_mul_safe`: fp32 compute and store
        return self._unwrapped(uid, op, name, fl, ins)

    def _conv_out(self, uid, op, fl) -> str:
        # conv2d_wrapper writes the library's `Compute.dtype`. A tiled conv
        # in triton_sequential runs unwrapped at its INPUT's dtype
        # (fused_upsample_conv.py:691-694, graph_executor.py:3217-3230); in triton the
        # wrap narrows the input to C first, so the tiled conv writes C as well.
        if self.tseq and self.is_tiled(uid, op):
            return _wider(self.c, self.first(fl) or self.c)
        if self.c == "float16" and not self.contract.safe and self.graph_dtype and self.graph_dtype != "float16":
            return "float32"
        return self.c

    def _self_managed(self, uid, op, name, fl, ins) -> str:
        if name in ("conv2d", "_convolution"):
            return self._conv_out(uid, op, fl)
        if name in ("upsample_nearest1d", "upsample_nearest2d", "upsample_nearest3d"):
            return self.first(fl) or self.default(op, fl)      # wrappers.py:3375-3425
        if name == "bmm":
            a, b = (fl + [(None, self.c, False)] * 2)[:2]
            return self.mm_store(a[1], b[1], None, force=True)   # wrappers.py:2389 force_fp32, through the one rule
        if name in ("mm", "mm_epilogue"):
            a, b = (fl + [(None, self.c, False)] * 2)[:2]
            return self.mm_store(a[1], b[1], self.rows(ins[0]))
        if name in ("addmm", "addmm_epilogue"):
            # addmm(bias, a, b): the store follows a (wrappers.py:2563-2680)
            fa = [d for t, d, _z in fl if t in ins[1:3]]
            a = fa[0] if fa else self.c
            b = fa[1] if len(fa) > 1 else a
            return self.mm_store(a, b, self.rows(ins[1]) if len(ins) > 1 else None)
        return self.default(op, fl)

    def _lower_precision(self, uid, op, name, fl, ins) -> str:
        """`_wrap_lower_precision` (dtype.py:747-759): float operands cast to C, then the
        wrapper decides the store."""
        c = self.c
        if name in _CONV:
            return self._conv_out(uid, op, fl)
        if name in ("matmul", "linear"):
            # matmul_wrapper (wrappers.py:2432-2475): 2-D x 2-D -> mm; 2-D x 1-D -> mv
            # (M = 1, fp32 for a half); every batched form -> bmm (force_fp32).
            # linear_wrapper (:2540-2560) goes through matmul_wrapper with a 2-D weight.
            ranks = [len(self.built_shape(t)) for t in ins[:2]]
            if name == "linear" and ranks and ranks[0] == 2:
                return self.mm_store(c, c, self.rows(ins[0]))
            if name == "matmul" and ranks == [2, 2]:
                return self.mm_store(c, c, self.rows(ins[0]))
            # every batched form -> bmm (force_fp32): the one store rule, which stores fp16 under the fp16 contract
            # (2026-10-26: a hard "float32" here priced chatterbox's cond_enc attention operands wider than the run)
            return self.mm_store(c, c, None, force=True)
        # stored by the launcher's rule on its operands at C (a decode row fp32): orpheus's q_proj on the M4 Pro was
        # keyed bf16 where the run stored fp32, its paged decode a key the census never derived (2026-11-06)
        if name in ("mm", "mm_epilogue"):
            return self.mm_store(c, c, self.rows(ins[0]))
        if name in ("addmm", "addmm_epilogue"):
            return self.mm_store(c, c, self.rows(ins[1]) if len(ins) > 1 else None)
        if name == "bmm":
            return self.mm_store(c, c, self.batch_rows(ins[0]) if ins else None, force=True)
        if name in _MATMUL_OTHER:
            return "float32"
        return c

    def _unwrapped(self, uid, op, name, fl, ins) -> str:
        if name in ("mm", "mm_epilogue", "addmm", "addmm_epilogue", "bmm", "matmul", "linear") or name in _MATMUL_OTHER:
            # C fp32: no AMP; the wrappers store as their operands (fp32 in -> fp32).
            return self._self_managed(uid, op, name, fl, ins) if name in (
                "mm", "mm_epilogue", "addmm", "addmm_epilogue", "bmm") else (self.widest(fl) or self.c)
        if name in _CONV:
            return self._conv_out(uid, op, fl)
        if name in _CAT:
            # NBXTensor.cat aligns every operand to the FIRST one's dtype
            # (kernels/nbx_tensor.py:4251-4253), after the empty and 0-dim operands are
            # dropped (triton/sequential.py `_cat_inputs_or_refuse`).
            return self.first_nonempty(fl) or self.default(op, fl)
        if name in _SDPA:
            # The flash path allocates `empty_like(q)`, the math path casts its result to q's
            # dtype - q AFTER the wrapper's operand alignment, read from the one function the
            # wrapper calls (`launch_keys.sdpa_operand_dtypes`: q, k, v that disagree all take the
            # narrowest), so Wan's cross-attention (fp16 q/k, fp32 v) writes fp16.
            if len(fl) >= 3 and len({d for _t, d, _z in fl[:3]}) > 1:
                from nbxtensor import DType, tuning as _tuning
                _lk = _tuning.launch_keys()
                return _lk.sdpa_operand_dtypes(*(DType[d] for _t, d, _z in fl[:3]),
                                               alignment=self.attention_alignment(uid, fl))[0].name
            return self.first(fl) or self.default(op, fl)
        if name == "rms_norm":                                  # C fp32: unwrapped wrapper
            return self.first(fl) or self.default(op, fl)
        return self.default(op, fl)


class _AtenRules(_Rules):
    """`DtypeEngine.compile_op` (pytorch/core/dtype/engine.py:665-817) in its order, then torch's own
    promotion for what it leaves unwrapped."""

    def storage_dtype_name(self, name: str) -> str:
        # The compiled branch's ceiling on a device without fp64: the one table's storage rule at that fact
        # (`nbxtensor.dtype.itemsize`); R33 binds the Triton one.
        return _cached_storage_dtype(name, False)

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

    def operand_casts(self, uid, op, ins, w, own=True) -> List[Tuple[str, str]]:
        """`DtypeEngine.compile_op`'s wrapper for this op, in its order, and the operand copies it makes: an fp32
        wrapper `.float()`s every half operand, the lower-precision one `.to(C)`s every operand not at C, the
        promote one widens every narrower operand, the fp16 squaring guard upcasts both of `x * x`; the
        `custom::rms_norm` kernel (`rms_norm_fp32`) holds x in fp32, its normed fp32 and that at the weight's
        dtype while it writes its output. Measured: mochi's VAE chunk, an fp32 conv input cast to fp16 (1.4 GB)
        and an fp16 matmul operand upcast (1.2 GB, the op its run died at) - unpriced, 2026-10-17."""
        moe = self.experts_cast(op, w)
        if moe is not None:
            return moe
        c = self.c
        name = op.get("op_type", "").split("::")[-1].split(".")[0]
        fl = [(t, d) for t, d, zero in self.floats(ins, w) if not zero]
        if not fl or not self.contract.amp or name in _CASTS or name in ATEN_AMP_CREATION_FILL_OPS:
            return []

        def to(target):
            return [(t, target) for t, d in fl if d != target]
        if is_built_fp64(op):           # `_make_floor_wrapper`: a half operand raised, a wider one read as it is
            return [(t, "float32") for t, d in fl if d in _HALF]
        if uid in self.contract.fp32_op_uids:                               # :851-854
            return to("float32")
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
            return to(c) if (contract and name in ATEN_FP32_OPS_HALF_IO) else to("float32")
        if name in ATEN_AMP_FP16_OPS:
            if is_built_fp32_island(op, self.graph_dtype):                 # compile_op's rule: `_make_fp32_wrapper`
                return to("float32")
            if c == "float16" and name in ATEN_FP16_NEED_FP32:
                if contract and (name in ATEN_FP16_GEMM_OPS or uid in self.contract.narrow_op_uids):
                    return to(c)
                return to("float32")
            return to(c)
        if name in ATEN_AMP_PROMOTE_OPS:
            widest = self.widest([(t, d, False) for t, d in fl])
            return to(widest) if widest is not None and _cached_itemsize(widest) > 2 else []
        if self.guarded_mul(op, name, fl):
            return [(t, "float32") for t in ins[:2]]
        return []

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
            r = _wider(r, self.remap_explicit(explicit))
        return r

    def _class_rule(self, uid, op, name, fl, ins) -> str:
        c = self.c
        if name in _CONV and self.fused_input(uid) is not None:
            # `_fused_upsample_conv2d_torch` allocates at weight.dtype
            # (kernels/ops/fused_upsample_conv.py:299-303): the weights are at C.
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
                r = _wider(r, self.first(fl) or r)
            return r
        if self.half:
            contract = self.contract.safe and c == "float16"               # :725-727
            if name in ATEN_AMP_FP32_OPS:                                   # :728-753
                if contract and name in ATEN_FP32_OPS_HALF_IO:
                    return c
                # The store is the engine's `amp_fp32_output_dtype(c, graph, False, narrowed, built)`
                # (the library's rule, nbxtensor/dtype/outputs.py, which both engines import):
                # bf16 -> bf16 on a bf16 graph (unless built float32 and not narrowed), fp32 on another;
                # fp16 -> C only when narrowed (and built float32 keeps fp32 unless narrowed).
                return _tdt.amp_fp32_output_dtype(
                    c, self.graph_dtype, False, contract and uid in self.contract.narrow_op_uids,
                    _tdt.built_output_dtype_name(op))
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
            # align_attention_operands`, the same decision as the Triton wrapper's) and hands them
            # to F.sdpa: the output is the ALIGNED q's.
            if len(fl) >= 3 and len({d for _t, d, _z in fl[:3]}) > 1:
                from nbxtensor import DType, tuning as _tuning
                _lk = _tuning.launch_keys()
                return _lk.sdpa_operand_dtypes(*(DType[d] for _t, d, _z in fl[:3]),
                                               alignment=self.attention_alignment(uid, fl))[0].name
            return self.first(fl) or self.default(op, fl)
        # Everything else is unwrapped: torch's promotion (the widest operand; cat promotes).
        return self.default(op, fl)
