"""Triton DtypeEngine - AMP rules for triton mode. Zero torch dependency.

Same AMP logic as pytorch/core/dtype/engine.py but uses DType instead of torch.dtype.
Wraps op functions with input casting for numerical stability.

Rules (from PyTorch AT_FORALL_FP32 / AT_FORALL_LOWER_PRECISION_FP):
  - FP32 ops: upcast inputs to fp32 (pow, rsqrt, softmax, layernorm, ...)
  - FP16 ops: cast inputs to compute_dtype (mm, conv, bmm, ...)
  - FP16_NEED_FP32: on fp16 hardware, ops from core/dtype/op_classes need fp32
  - Promote ops: promote to widest input dtype
"""

from typing import Callable, Dict, FrozenSet, Optional

from neurobrix.core.aten_names import STORAGE_SHARERS
from nbxtensor import DType, Tensor
import nbxtensor.dtype.itemsize as _itemsize
from nbxtensor.dtype import (  # noqa: F401 - re-exported for runtime_widths and dtype callers
    amp_fp32_output_dtype,
    attention_operand_alignment,
    built_output_dtype_name,
    built_output_is_complex,
    contraction_accumulator_dtype,
    get_compute_dtype,
    parse_dtype,
    promoted as _promoted,
    saturate_scalar,
    set_compute_dtype,
)


# ============================================================================
# AMP OP SETS - identical to pytorch/core/dtype/engine.py
# ============================================================================

AMP_FP32_OPS: FrozenSet[str] = frozenset({
    "acos", "asin", "cosh", "erfinv", "exp", "expm1",
    "log", "log10", "log2", "log1p", "reciprocal", "rsqrt",
    "sinh", "tan", "pow", "softplus",
    "layer_norm", "native_layer_norm", "group_norm", "native_group_norm",
    "batch_norm", "native_batch_norm", "cudnn_batch_norm", "instance_norm",
    # Phase 2 - rms_norm is a NeuroBrix custom reduction op (not in
    # PyTorch's AT_FORALL_FP32 because PyTorch has no rms_norm). Its
    # internal pow→mean→rsqrt chain is overflow-prone in fp16 (squared
    # values overflow fp16 max above ~256), so it MUST run fp32-internal.
    # Treated as AMP_FP32 here so the unified cast-back path (the
    # component's store contract, bound at wrap time) governs whether the output is
    # cast back to compute_dtype or stays fp32.
    "rms_norm",
    "frobenius_norm", "nuclear_norm", "cosine_similarity",
    "poisson_nll_loss", "cosine_embedding_loss", "nll_loss",
    "mse_loss", "smooth_l1_loss", "huber_loss",
    # FALLBACK only - the primary protection is `built_output_is_complex`
    # (container output_dtypes). See the note in pytorch/core/dtype/engine.py: do not
    # try to complete this pair, and note this set LEVELS to fp32 while the
    # complex rule is a FLOOR that preserves float64.
    "polar", "view_as_complex",
    "renorm", "logsumexp",
    # Phase 1 - Removed nearest variants from AMP_FP32_OPS (mirror PyTorch
    # convention was gratuitous: pure index lookup, dtype passthrough, no
    # compute = no precision risk). Kept linear/bilinear/bicubic which do
    # interpolate in float and may benefit from fp32 precision.
    "upsample_linear1d", "upsample_bilinear2d", "upsample_bicubic2d",
    "prod", "softmax", "_softmax", "log_softmax",
    "cumprod", "cumsum", "sum",
    "linalg_vector_norm", "linalg_matrix_norm",
})

# UNIFORM cast-back doctrine: every AMP_FP32_OPS goes through the
# fp32-internal-compute-then-cast-back wrap, and ONE rule decides its output
# dtype - `amp_fp32_output_dtype` (the library's, nbxtensor/dtype/outputs.py; the
# compiled DtypeEngine imports the same one):
#   * compute dtype bf16 on a bf16 GRAPH (the container's `torch_dtype`): the
#     output is cast back to bf16, always. The op still computes in fp32; its
#     fp32 result always fits bf16's range (bf16 has fp32's exponent), so the
#     fp16 overflow reason for keeping it fp32 does not apply - and the
#     vendor's graph returns x.dtype, bf16 there (Sana's DC-AE RMSNorm computes
#     fp32 inside and returns x.dtype). Keeping it fp32 spread fp32 through the
#     residual stream: twice the activation memory and not the vendor's
#     numerics.
#   * compute dtype bf16 on a graph of ANOTHER dtype (an fp32 graph the
#     profile's preferred dtype coerced to bf16 compute): x.dtype was fp32 in
#     the vendor's forward, so the output stays fp32 (Kokoro moved farther from
#     its fp32 reference with the cast-back, Apple gate 2026-09-28).
#   * compute dtype fp16: the output is cast back only under the precision
#     contract - the per-component flag (the component's calibration record,
#     resolved by core/runtime/precision_contract.resolve, held by the engine as
#     its store contract and bound into the wrap at compile) or the op's membership of the record's
#     narrow set. Otherwise (default, conservative - no record, or a record
#     whose islands this engine cannot pin per op) the output stays fp32.
# A contract island (`_wrap_fp32`) is decided BEFORE this rule and keeps its
# fp32 output; under bf16 there is no contract, hence no island.
# The previous `_AMP_FP32_OPS_OPT_IN_CAST_BACK` set was an additional
# membership gate that fragmented the doctrine: rms_norm and div had
# the cast-back hook but rsqrt/exp/layer_norm/batch_norm/etc did not.
# Removed in favor of a single uniform gate.

AMP_FP16_OPS: FrozenSet[str] = frozenset({
    "_convolution", "conv1d", "conv2d", "conv3d", "convolution",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "addmm", "addmm_epilogue", "addmv", "addr", "matmul", "einsum",
    "mm", "mm_epilogue", "mv", "bmm", "addbmm", "baddbmm",
    "linear", "prelu", "div",
})

from neurobrix.core.runtime.op_arguments import stated_argument
from neurobrix.core.dtype.op_classes import fp16_need_fp32_always_ops as _fp16_need_fp32_always_ops

# Must stay aligned with pytorch/core/dtype/engine.py via core/dtype/op_classes.
# mm / bmm / addmm / linear / matmul handle their own fp32 output internally
# (see nbxtensor/ops/linalg_wrappers.py): the kernel accumulates in fp32 and
# stores into an fp32 output buffer when inputs are half-precision and
# _NBX_ACTIVATIONS_FP16_SAFE is False. Keeping div for epsilon underflow.
_FP16_NEED_FP32: FrozenSet[str] = _fp16_need_fp32_always_ops()

AMP_PROMOTE_OPS: FrozenSet[str] = frozenset({
    "addcdiv", "addcmul", "atan2", "bilinear", "cross",
    "dot", "vdot", "grid_sampler", "grid_sampler_2d", "grid_sampler_3d", "index_put",
    # grid_sampler_2d/3d: the ATen names the build carries (the autocast
    # table lists the composite `grid_sampler`); input and grid must agree
    # on the widest float type - under the contract the sampled features
    # arrive fp16 and the grid fp32 (GLM-4.1V visual, 2026-09-05).
    "scatter_add", "tensordot", "linalg_cross",
})

_FLOATING = frozenset({DType.float16, DType.bfloat16, DType.float32, DType.float64})

# ---------------------------------------------------------------------------
# Saturating narrowing of scalars and one-element constants - the R30 mirror of
# pytorch/core/dtype/engine.py's AMP_SCALAR_FILL_OPS / AMP_CREATION_FILL_OPS clamp
# (duplicated, not imported: that module imports torch, R33), extended to the
# one-element operand of `where`.
#
# A finite value beyond a half dtype's range (a finfo(fp32).min mask sentinel a
# graph built in fp32 carries as a literal) becomes +-inf when it is written
# into that dtype. The vendor, running in the half dtype, uses finfo(half).min,
# which is finite. Measured 2026-09-26 on PixArt-XL-2-1024-MS's T5: the mask's
# `aten.where::0` filled 13 200 positions with -inf in bf16 where the ATen branch
# kept -3.4028e38 in fp32; ten components of the catalogue carry such literals
# (six text encoders at finfo(fp32).min, four at finfo(bf16).min, infinite in fp16).
# A fully masked row then softmaxes to NaN. Saturation writes the half dtype's own
# extreme instead, which is what the vendor's value is.
# ---------------------------------------------------------------------------
AMP_SCALAR_FILL_OPS: FrozenSet[str] = frozenset({
    "masked_fill", "masked_fill_", "fill", "fill_", "index_fill", "index_fill_",
})
AMP_CREATION_FILL_OPS: FrozenSet[str] = frozenset({"full", "new_full", "full_like"})
def _is_half(dtype) -> bool:
    """A half floating dtype (the dtype table: floating, two bytes) - what `saturate_scalar` clamps to."""
    if dtype is None:
        return False
    name = _itemsize.canonical_name(dtype)
    return _itemsize.kind(name) == "float" and _itemsize.itemsize(name) == 2


# `built_output_dtype_name`, `built_output_is_complex` and `amp_fp32_output_dtype` are
# imported at the top from `nbxtensor.dtype` (one definition for both engines).


def _is_float_tensor(a) -> bool:
    """Check if a is a floating-point tensor (Tensor or duck-typed)."""
    if not hasattr(a, 'is_floating_point'):
        return False
    return a.is_floating_point()


def _get_nbx_dtype(a) -> DType:
    """Get DType from tensor."""
    if hasattr(a, 'nbx_dtype'):
        return a.nbx_dtype
    if hasattr(a, 'dtype') and isinstance(a.dtype, DType):
        return a.dtype
    return DType.float32


def _triton_fp64_keys(vendor: str, architecture: str, keys) -> bool:
    from neurobrix.core.config import loader
    precision = loader.get_vendor_config(vendor, architecture).get("precision") or {}
    values = [precision.get("supports_fp64")] + [(precision.get(k) or {}).get("triton") for k in keys]
    if not all(isinstance(v, bool) for v in values):
        names = ", ".join(["precision.supports_fp64"] + [f"precision.{k}.triton" for k in keys])
        raise ValueError(f"ZERO FALLBACK: the {vendor}/{architecture} profile does not declare "
                         f"{names} (found {precision!r}); a device's fp64 is never assumed")
    return all(values)


def triton_has_fp64(vendor: str, architecture: str) -> bool:
    """Whether the NeuroBrix Triton kernels COMPUTE float64 / complex128 elements on this hardware -
    a capability: the device's (`precision.supports_fp64`) AND the kernels' there
    (`precision.kernels_carry_fp64.triton`), both from the vendor profile, a missing key refused.
    Bound into nbx_tensor's backend by `kernels.wrappers.set_hardware_profile`
    (`nbx_tensor.set_backend_has_fp64`): the integer-division widening and the cast door ask it."""
    return _triton_fp64_keys(vendor, architecture, ("kernels_carry_fp64",))


def triton_stores_fp64(vendor: str, architecture: str) -> bool:
    """Whether the Triton branch HOLDS float64 / complex128 tensors at that width: its kernels'
    capability (`triton_has_fp64`) AND the branch's storage policy (`precision.stores_fp64.triton`),
    a missing key refused. The mirror of `core.dtype.config.device_supports_fp64`, which reads the
    `.compiled` keys. Every Triton storage site narrows through `storage_dtype` with this answer."""
    return _triton_fp64_keys(vendor, architecture, ("kernels_carry_fp64", "stores_fp64"))


def _profile_fp64(profile, reader) -> bool:
    if profile is None or not getattr(profile, "devices", None):
        raise ValueError("ZERO FALLBACK: no hardware profile with a device; the Triton branch's "
                         "fp64 is read from its vendor profile, never assumed")
    answers = {}
    for dev in profile.devices:
        key = (getattr(dev.brand, "value", dev.brand), dev.architecture)
        answers[key] = reader(*key)
    if len(set(answers.values())) > 1:
        raise ValueError(f"ZERO FALLBACK: the profile's devices disagree on the Triton branch's "
                         f"fp64 ({answers!r}); one process binds one answer, so a mixed profile "
                         f"is refused rather than decided by its first device")
    return next(iter(answers.values()))


def profile_triton_has_fp64(profile) -> bool:
    """`triton_has_fp64` of a hardware profile (a PrismProfile): every device's, refused if they
    disagree."""
    return _profile_fp64(profile, triton_has_fp64)


def declare_hardware_profile(profile) -> None:
    """Hand the hardware profile a run plans for to nbxtensor's wrappers (`set_hardware_profile`), then declare the
    float64 capability of its kernels as the profile's vendor files state it (`precision.kernels_carry_fp64.triton`,
    `profile_triton_has_fp64`) and each device's memory (`device_facts.declare_device_memory`) through the library's
    setters - the library's own default is its backend's fact, and a
    NeuroBrix profile is the engine's to read (rule 1: the profile is the machine's identity card)."""
    if profile is None:
        return
    from nbxtensor.device import device_facts, set_fp64_support
    from nbxtensor.dtype import set_compute
    set_compute(hardware_profile=profile, native_bf16=bool(getattr(profile, "has_native_bf16", True)))
    set_fp64_support(profile_triton_has_fp64(profile))
    # the library's CPU pool (host work: conversions, pre-processing, the parallel loop) is sized by the profile's
    # compute threads - the performance cores of a hybrid CPU, else the physical ones (Hocine Benkelaya 2026-10-29 18:11, rule 1)
    cpu = getattr(profile, "cpu", None)
    if cpu is None:
        raise ValueError("declare_hardware_profile: the hardware profile declares no cpu: section - the library's CPU "
                         "pool is sized by the profile's compute threads (rule 1), never by a count read off the machine")
    from nbxtensor.device import set_cpu_threads
    set_cpu_threads(int(cpu.compute_threads))
    # each device's memory as the profile states it: the size the library's certified store serves entries for -
    # a census shadow sees no card, and a plan made for a profile is keyed by ITS cards
    declare_device_memory = device_facts().declare_device_memory
    for device in getattr(profile, "devices", None) or []:
        if getattr(device, "memory_mb", None):
            declare_device_memory(int(getattr(device, "index", 0)), int(device.memory_mb) << 20)


def profile_triton_stores_fp64(profile) -> bool:
    """`triton_stores_fp64` of a hardware profile (a PrismProfile): every device's, refused if they
    disagree."""
    return _profile_fp64(profile, triton_stores_fp64)


from neurobrix.core.dtype.config import (  # noqa: E402,F401 - engine-neutral helpers, one definition
    compiled_constant_dtype,
    graph_dtype_name,
    profile_attention_operand_alignment as _profile_attention_operand_alignment,
)


def profile_attention_operand_alignment(profile) -> Optional[str]:
    """The Triton branch's `precision.attention_operands` for `profile`, read via nbxtensor."""
    return _profile_attention_operand_alignment(profile, attention_operand_alignment)


def declared_input_dtype(op_record: Optional[dict], index: int) -> Optional[DType]:
    """The dtype the container declares for the op's input `index` (`input_dtypes`, top level of the op's graph
    entry); None when the record carries no such entry."""
    names = (op_record or {}).get("input_dtypes") or ()
    if index >= len(names) or not names[index]:
        return None
    return DType[graph_dtype_name(names[index])]


def with_declared_weight_dtype(func: Callable, op_record: Optional[dict], *, weight_index: int = 1) -> Callable:
    """`func` (the library's rms_norm / fused_residual_rms_norm, or an interceptor that forwards to it) told the
    weight's DECLARED dtype, read from the op's record (`input_dtypes[weight_index]`): a weight bound in fp32 once at
    load (`fp32_constant_names`) still rounds as the graph's weight does. Nothing declared: `func` as it is."""
    declared = declared_input_dtype(op_record, weight_index)
    if declared is None:
        return func
    import functools

    @functools.wraps(func)          # keeps the wrapper's own markers (`_nbx_widens_on_load`) for the AMP wrap
    def _with_weight_dtype(*args, **kwargs):
        kwargs.setdefault("weight_dtype", declared)
        return func(*args, **kwargs)
    return _with_weight_dtype


_RMS_NORM_WEIGHT_INDEX = {
    "rms_norm": ("custom::rms_norm", 1),
    "residual_rms_norm_fused": ("custom::residual_rms_norm_fused", 2),
}


def _bind_rms_norm_weight_dtype(op_name: str, func: Callable, op_record: Optional[dict]) -> Callable:
    """For rms_norm and its fused form, check `epsilon` and bind the container's declared weight dtype."""
    spec = _RMS_NORM_WEIGHT_INDEX.get(op_name)
    if spec is None:
        return func
    if op_record is not None:
        stated_argument(op_record.get("attributes") or {}, "epsilon", spec[0])
    return with_declared_weight_dtype(func, op_record, weight_index=spec[1])


def _cast_floats_to(result, dtype: DType):
    """Every floating tensor of an op's result - one tensor, or the tuple/list a
    `native_*_norm` returns (out, mean, rstd) - in `dtype`; everything else as is. The
    Triton twin of the compiled engine's `DtypeEngine._to_compute_dtype`."""
    if _is_float_tensor(result):
        return result.to(dtype) if _get_nbx_dtype(result) != dtype else result
    if isinstance(result, (tuple, list)):
        return type(result)(_cast_floats_to(r, dtype) for r in result)
    return result


# ============================================================================
# TRITON DTYPE ENGINE
# ============================================================================

# Ops whose wrappers in kernels/wrappers.py self-manage dtype. Each
# wrapper implements a doctrine-specific cast policy:
#
# - mm/bmm/addmm: accumulation-overflow doctrine. Pre-Ampere fp16 input
#   upcast to fp32, output force_fp32 via _matmul_out_dtype. DtypeEngine
#   lower_precision wrap would silently downcast back to fp16 on V100
#   and undo the bind-time fp32 weight cache.
#
# - conv2d/_convolution: VRAM-preserving doctrine (Phase 1). Skip Step 1
#   upcast (kernel already accumulates fp32 internally), narrow input/
#   weight to common dtype on mismatch, set output = compute_dtype from
#   the library's compute record (nbxtensor.dtype.policy.Compute.dtype). Wrap by DtypeEngine would shadow that policy.
#
# - upsample_nearest{1,2,3}d: pure index lookup. Wrapper is dtype-
#   passthrough trivially. Listed here so DtypeEngine doesn't apply
#   AMP_PROMOTE_OPS or any other transform that would inflate dtype.
#
# Universal hardware: each wrapper internally gates on
# the library's Compute.native_bf16 so the policy is no-op on Ampere+ for the
# matmul family, and the conv/upsample doctrines operate on dtype tags
# only (no hardware gate). The Phase 1 cleanup removed the
# `not self.has_native_bf16` gate that previously restricted self-
# management to pre-Ampere only - the policy is hardware-universal by
# construction.
_SELF_MANAGED_OPS: FrozenSet[str] = frozenset({
    "mm", "bmm", "addmm",
    "geglu_fused", "residual_rms_norm_fused",
    # fusion_vertical fused anchors: route through mm()/addmm() and
    # inherit their self-managed accumulation-overflow doctrine. A
    # wrap_op passthrough here would silently strip the mm-class dtype
    # protection from the fused op (the scouting-named trap).
    "mm_epilogue", "addmm_epilogue",
    "conv2d", "_convolution",
    "upsample_nearest1d", "upsample_nearest2d", "upsample_nearest3d",
})


# The products whose STORE width the precision contract decides: the ops whose library callable (`nbxtensor.tuning.
# resolve_op`, or the engine's own fused anchor `indexed_bmm`, fusion_store.py) takes the DtypeEngine's per-op answer as
# its `contract_half` keyword (`store_half`, bound at compile by `with_store_width`). The list is the library's public
# contract (nbxtensor CHANGELOG, 0.2): an op outside it takes no such keyword. baddbmm, dot, addr and the depthwise
# convolutions are not width-ruled products there.
STORE_WIDTH_OPS: FrozenSet[str] = frozenset({
    "mm", "bmm", "addmm", "mm_epilogue", "addmm_epilogue", "bmm_epilogue", "matmul", "linear", "mv", "addmv",
    "conv1d", "conv2d", "convolution", "conv_transpose1d", "conv_transpose2d",
    "scaled_dot_product_attention", "_scaled_dot_product_attention", "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "indexed_bmm",
})


# Product ops whose narrow constant weight stays narrow and in its stored layout under an
# fp32 island so the kernel widens it on load (`nbxtensor` `launch_keys.mm_dtypes`,
# `addmm_dtypes`, `bmm_dtypes`, and `matmul_wrapper` / `linear_wrapper`), mapped to the
# weight's positional argument index. `baddbmm` is deliberately excluded (`linalg_wrappers.py`:
# `PROMOTE_B=False`, no `baddbmm_dtypes` in `launch_keys`) and keeps full-fp32 casts.
FP32_PRODUCT_WEIGHT_INDEX: Dict[str, int] = {
    "mm": 1,
    "mm_epilogue": 1,
    "matmul": 1,
    "bmm": 1,
    "bmm_epilogue": 1,
    "linear": 1,
    "addmm": 2,
    "addmm_epilogue": 2,
}

_PURE_VIEW_OPS: FrozenSet[str] = STORAGE_SHARERS | frozenset({"aten::detach", "aten::lift_fresh"})


def dag_producers(dag: Optional[dict]) -> Dict[str, dict]:
    """Map each output tensor_id of `dag` to its producer op record."""
    if not dag:
        return {}
    ops = dag.get("ops") or {}
    it = ops if isinstance(ops, list) else ops.values()
    prods: Dict[str, dict] = {}
    for op in it:
        for out_tid in op.get("output_tensor_ids") or ():
            prods[out_tid] = op
    return prods


def _root_constant_tid(tid: str, producers: Dict[str, dict]) -> Optional[str]:
    """Return the underlying `param::` or `buffer::` tensor_id when `tid` is one directly
    or a chain of pure views (`_PURE_VIEW_OPS`) of one, else None."""
    seen = set()
    cur = tid
    while cur and cur not in seen:
        if cur.startswith("param::") or cur.startswith("buffer::"):
            return cur
        seen.add(cur)
        prod = producers.get(cur)
        if prod is None or prod.get("op_type") not in _PURE_VIEW_OPS:
            return None
        ins = prod.get("input_tensor_ids") or ()
        if not ins:
            return None
        cur = ins[0]
    return None


def fp32_island_narrow_weight_index(
    op_name: str,
    op_record: Optional[dict],
    dag: Optional[dict] = None,
    *,
    producers: Optional[Dict[str, dict]] = None,
    right_ndim: Optional[int] = None,
) -> Optional[int]:
    """Return the positional operand index of a narrow constant weight that an fp32-island
    product op keeps narrow and in its stored layout so the kernel widens it on load, or None
    when every float operand is cast to fp32.

    ONE decision shared by `TritonDtypeEngine.wrap_op` (`_wrap_fp32`), `fp32_constant_names`,
    and `triton/prism/runtime_widths.py` (`operand_casts`). Recognizes both direct
    `param::`/`buffer::` operands (post-rewire compiled DAG) and pure view chains (e.g.
    `aten::t` on the raw DAG read by Prism and `triton_sequential`). `baddbmm` is excluded
    (`PROMOTE_B=False`, no `baddbmm_dtypes` in `nbxtensor.tuning.launch_keys`)."""
    bare = op_name.split("::")[-1].split(".")[0]
    idx = FP32_PRODUCT_WEIGHT_INDEX.get(bare)
    if idx is None or op_record is None:
        return None
    ins = op_record.get("input_tensor_ids") or ()
    if idx >= len(ins):
        return None
    tid = ins[idx]
    if not isinstance(tid, str):
        return None
    if bare == "matmul":
        ndim = right_ndim
        if ndim is None and dag is not None:
            tmeta = (dag.get("tensors") or {}).get(tid)
            shape = tmeta.get("shape") if isinstance(tmeta, dict) else None
            if shape is not None:
                ndim = len(shape)
        if ndim is not None and ndim < 2:
            return None
    if producers is None:
        producers = dag_producers(dag)
    if _root_constant_tid(tid, producers) is None:
        return None
    return idx


def fp32_constant_names(dag: dict, narrow_op_uids=(), fp32_op_uids=()) -> set:
    """The graph's params and buffers whose every consumer computes in fp32 -
    an AMP_FP32 op the engine wraps fp32-internal, or an op the precision
    contract islands: the wrap cast each of them to fp32 at EVERY call
    (whisper-large-v3-turbo: the fp32 wrap's per-call cast of layer_norm's
    (1280,) weight and bias, 900 a transcription; the copy census of
    2026-09-08). A consumer the contract NARROWS still pre-casts its inputs
    (the narrowing is its output's dtype), so its constants qualify alike.
    A narrow constant weight of an fp32-island product op (`fp32_island_narrow_weight_index`)
    is excluded so `_bind_fp32_constants` keeps it narrow and in its stored layout.
    Bound in fp32 once at load, the cast the wrap finds nothing to do, the
    kernel sees the fp32 pointers every certified row ran it with, and the
    bytes are those of the per-call cast (the same conversion, once). Returns
    the names without their `param::` / `buffer::` prefix, as the executor
    keys its weights. `narrow_op_uids` is accepted for the call sites' symmetry
    with the contract and does not exclude."""
    islands = set(fp32_op_uids or ())
    ops = (dag or {}).get("ops") or {}
    if isinstance(ops, list):
        ops = {op.get("op_uid", str(i)): op for i, op in enumerate(ops)}
    producers = dag_producers(dag)
    consumers: dict = {}
    for uid, op in ops.items():
        for arg_idx, tid in enumerate(op.get("input_tensor_ids") or []):
            if tid.startswith("param::") or tid.startswith("buffer::"):
                name = tid.split("::", 1)[1]
                consumers.setdefault(name, []).append((uid, op, arg_idx))
    out = set()
    for name, uses in consumers.items():
        ok = True
        for uid, op, arg_idx in uses:
            op_type = op.get("op_type", "")
            short = op_type.split("::")[-1]
            if short in AMP_FP32_OPS:
                continue
            if uid in islands:
                if fp32_island_narrow_weight_index(op_type, op, dag, producers=producers) == arg_idx:
                    ok = False
                    break
                continue
            ok = False
            break
        if ok:
            out.add(name)
    return out


class TritonDtypeEngine:
    """AMP-driven dtype engine for triton mode. Zero torch dependency.

    Same logic as pytorch/core/dtype/engine.py DtypeEngine but operates on
    DType instead of torch.dtype.
    """

    def __init__(self, compute_dtype: DType, has_native_bf16: bool = True,
                 graph_dtype=None, *, stores_fp64: bool, dag: Optional[dict] = None):
        self.compute_dtype = compute_dtype
        # Whether this branch computes and stores float64 / complex128 on its device
        # (`triton_has_fp64`, from the vendor profile); False holds them in float32 / complex64.
        self.stores_fp64 = bool(stores_fp64)
        # The component's GRAPH dtype - the container's built `torch_dtype` - read by
        # the AMP_FP32 cast-back rule under bf16 (`amp_fp32_output_dtype`).
        self.graph_dtype: Optional[str] = graph_dtype_name(graph_dtype)
        # On pre-Ampere (no native bf16) the weight loader upcasts fp16
        # weights to fp32 at bind time. mm/bmm/addmm wrappers consume those
        # fp32 weights directly and only upcast the activation per-call.
        # Wrapping them in lower_precision here would silently re-downcast
        # the weights to fp16, defeating the bind-time cache.
        self.has_native_bf16 = has_native_bf16
        self._dag: Optional[dict] = None
        self._dag_producers: Dict[str, dict] = {}
        if dag is not None:
            self.set_dag(dag)

    def set_dag(self, dag: Optional[dict]) -> None:
        """Bind the graph so `wrap_op` can resolve pure-view chains onto `param::`/`buffer::`."""
        self._dag = dag
        self._dag_producers = dag_producers(dag)

    def cast_runtime_inputs(self, input_map, graph_tensors):
        """Cast component-entry runtime inputs to expected dtype.

        Mirrors PyTorch DtypeEngine path at GraphExecutor._prepare_execution
        (core/runtime/graph_executor.py:1965-1970): for each input::* tensor,
        consult graph metadata for its declared dtype. If the graph dtype is
        floating-point, cast to compute_dtype (Prism's per-component dtype).
        If the graph dtype is non-floating (int64, bool), preserve the
        graph dtype (cast if needed).

        Data-driven: no per-model hardcode. The cast decision derives from
        graph_tensors metadata + compute_dtype, both of which are already
        engine inputs.

        Args:
            input_map: {tensor_id → Tensor} of fresh component inputs.
            graph_tensors: dag["tensors"] dict (tid → metadata with
                "dtype" string and "is_input" flag).

        Returns:
            Cast input_map (new dict, original Tensors unchanged where
            no cast was needed).
        """
        cast = {}
        for tid, tensor in input_map.items():
            if not isinstance(tensor, Tensor):
                cast[tid] = tensor
                continue
            target = self._target_dtype_for_input(tid, graph_tensors)
            if target is not None and tensor.nbx_dtype != target:
                tensor = tensor.to(target)
            cast[tid] = tensor
        return cast

    def _target_dtype_for_input(self, tid, graph_tensors):
        """Resolve the expected DType for an input tensor id.

        A floating graph input built at or below the compute dtype's width → compute_dtype (Prism);
        one built WIDER enters at its built width, as this branch stores it (`storage_dtype`:
        float64 → float32 where the branch holds no fp64) - its first consumer casts it as that op's
        class dictates, exactly as for any wide tensor inside the graph. Narrowing every float
        input to the compute dtype rounded a value the graph needs whole: a timestep built float64
        fed to a bf16 component on Metal entered as bf16, which holds integers exactly only to 256
        (777 → 776; Allegro's halo, 2026-10-18). Non-floating graph dtype → preserved.
        Unknown / missing → None (no cast). The compiled branch's rule is the same sentence
        (`pytorch/core/runtime/graph/tensor_resolver.get_input_dtype`), and Prism prices the seed alike
        (`pytorch/prism/runtime_widths`).
        """
        meta = graph_tensors.get(tid) or {}
        # A SEAM tensor (a streamed piece's input, `layer_partition.build_segment_graph`) is not a
        # component input: it is an intermediate the previous piece produced, in the dtype its
        # producing op gave it - an fp32 island stays fp32. Cast to the compute dtype, it lost the
        # precision the whole graph keeps: PixArt-XL-1024's T5 in 8 pieces, each fed the whole
        # run's own seam values, diverged 0.15-0.25 % from the same ops run whole, and the first
        # op to differ read an fp32 seam tensor the piece had narrowed to bf16. It enters as it
        # arrived, exactly as it would have flowed inside the whole graph.
        from neurobrix.triton.prism.layer_partition import is_seam_tensor
        if is_seam_tensor(meta):
            return None
        dtype_str = meta.get("dtype")
        if not dtype_str:
            return None
        try:
            graph_dt = parse_dtype(dtype_str.replace("torch.", ""))
        except Exception:
            return None
        if graph_dt is None:
            return None
        if graph_dt in _FLOATING:
            # Wider than the graph's OWN parameters (core/dtype/entry_width): a model built float32
            # throughout is at its width, not wider (orpheus-3b, 2026-10-18).
            from neurobrix.core.dtype.entry_width import enters_at_built_width
            if not enters_at_built_width(meta, _itemsize.itemsize(self.compute_dtype), graph_tensors, _itemsize.itemsize):
                return self.compute_dtype
            return self.storage_dtype(graph_dt)
        return graph_dt

    def storage_dtype(self, dtype: DType) -> DType:
        """`dtype` as this branch holds it: float64 -> float32 and complex128 -> complex64 where it
        carries no fp64, unchanged otherwise - `DtypeEngine.storage_dtype`'s mirror, through the
        library's `itemsize.storage_dtype` (the one narrowing, at this branch's fp64 fact)."""
        # The MEMBER goes to the table, never its `.name`: `DType.bool_` is Python's keyword escape,
        # which only `canonical_name` maps to the table's `bool` (mq24 Allegro triton, 2026-10-11).
        return parse_dtype(_itemsize.storage_dtype(dtype, self.stores_fp64))

    def convert_constant(self, tensor):
        """Mirror of `DtypeEngine.convert_constant` via `core/dtype/config.compiled_constant_dtype`:
        narrow fp64/complex128 if the branch holds no fp64, then convert a graph-dtype floating
        constant to `compute_dtype` while preserving constants in any other dtype."""
        cur = _get_nbx_dtype(tensor)
        stored = self.storage_dtype(cur)
        if stored != cur:
            tensor = tensor.to(stored)
            cur = stored
        if self.compute_dtype is None:
            return tensor
        want = compiled_constant_dtype(
            _itemsize.canonical_name(cur),
            _itemsize.canonical_name(self.compute_dtype),
            self.graph_dtype,
        )
        target = parse_dtype(want)
        return tensor if target == cur else tensor.to(target)

    def accumulation_dtype(self, dtype: DType) -> DType:
        """The dtype the partials of a contraction split over its reduced axis are summed in
        (`contraction_accumulator_dtype`), for a partial of `dtype` - the stitch of a stretch run
        in slices (`triton/strategies/chunked_piece`) asks the engine, never the pass dtype. The
        twin of `DtypeEngine.accumulation_dtype` (R30). `dtype` is what the partial hands: an
        Tensor's `.dtype` is its triton.language dtype, parsed as the module parses any dtype."""
        return parse_dtype(contraction_accumulator_dtype(parse_dtype(dtype).name))

    def stored_dtypes(self, dag, engine: str, shape_of, seams, attention_operands: str) -> Dict[str, DType]:
        """{tensor id: the dtype this engine stores it in} for the graph `dag` run by `engine`, before anything runs: the
        width pass Prism prices the plan with (`runtime_widths.runtime_dtypes`), asked under this engine's own contract.
        `shape_of` / `seams`: the shapes of the run, and the dtypes its seam inputs arrive in. The twin of
        `DtypeEngine.stored_dtypes` (R30)."""
        from neurobrix.triton.prism.runtime_widths import PrecisionContract, runtime_dtypes
        names = runtime_dtypes(
            dag, self.compute_dtype.name, engine, has_native_bf16=self.has_native_bf16,
            attention_operands=attention_operands,
            contract=PrecisionContract(self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids),
            stores_fp64=self.stores_fp64, shape_of=shape_of, seams=seams)
        return {tid: parse_dtype(name) for tid, name in names.items()}

    def set_precision_contract(self, safe: bool, fp32_op_uids=(), narrow_op_uids=()) -> None:
        """The component's precision contract (core/runtime/precision_contract):
        `fp32_op_uids` are the calibration record's islands - ops whose finite
        magnitude exceeds the half-precision bound - computed in fp32 with
        an fp32 output whatever their class; `narrow_op_uids` are the fp32-
        class ops the record lets narrow back to the compute dtype. The
        same sets the compiled DtypeEngine honours."""
        self._activations_fp16_safe = bool(safe)
        self._fp32_op_uids = frozenset(fp32_op_uids or ())
        self._narrow_op_uids = frozenset(narrow_op_uids or ())
        self.set_store_contract(safe)

    def set_store_contract(self, safe: bool) -> None:
        """Whether this component's half results may be STORED half: the contract's flag as the stores read it - a
        product's (`store_half`, bound into its call) and an fp32-class op's cast back (`_wrap_fp32_internal_compute_
        dtype_output`). `set_precision_contract` sets it with the islands (the folded ops' sequence carries both,
        like the sequence they came from). Decided
        here and handed to the library by argument: nbxtensor reads no contract of its own."""
        self._store_half_contract = bool(safe)

    def store_half(self, op_uid: Optional[str] = None, op_record: Optional[dict] = None) -> bool:
        """Whether the product op `op_uid` (mm, bmm, addmm, a convolution, an attention, ... - `STORE_WIDTH_OPS`)
        may store its result in half precision: fp16 compute under the component's precision contract, the op neither
        an island of its calibration record nor the build's own fp32 island. The library takes the answer as the
        call's `contract_half` and applies only its own facts on top (its decode-row floor, native bf16): the rule of
        the compiled DtypeEngine (pytorch/core/dtype/engine.py, the contract's GEMMs), decided per op, here."""
        if self.compute_dtype != DType.float16 or not getattr(self, "_store_half_contract", False):
            return False
        if op_uid is not None and op_uid in getattr(self, "_fp32_op_uids", ()):
            return False
        from neurobrix.core.dtype.built_island import is_built_fp32_island, is_built_fp64
        return not (is_built_fp32_island(op_record, self.graph_dtype) or is_built_fp64(op_record))

    @property
    def fp32_op_uids(self):
        """Return op UIDs pinned to fp32 computation."""
        return getattr(self, "_fp32_op_uids", set())

    @property
    def narrow_op_uids(self):
        """The fp32-class ops the contract narrows back to the compute dtype."""
        return getattr(self, "_narrow_op_uids", set())

    def wrap_op(self, op_name: str, func: Callable, op_uid: Optional[str] = None,
                op_record: Optional[dict] = None) -> Callable:
        """Wrap an op function with AMP casting rules.

        Args:
            op_name: bare op name (e.g., "mm", "pow", "add")
            func: the raw kernel wrapper function
            op_uid: the op's uid in the graph - the precision contract's
                per-op islands are keyed on it
            op_record: the op's graph entry (`op_data`). Only one key is read,
                `output_dtypes`, and it sits at the record's TOP level - NOT
                inside `op_data["attributes"]`. Handing the attributes dict
                instead reads as "not complex" and loses the floor silently,
                which is why the parameter is not called `attrs`.

        Returns:
            Wrapped function with dtype casting applied
        """
        # rms_norm and its fused form are told their weight's declared dtype (`input_dtypes[1]` / `input_dtypes[2]`)
        func = _bind_rms_norm_weight_dtype(op_name, func, op_record)
        # A complex-producing op never receives a half input - mirror of the
        # ATen branch's first rule, ahead of the islands for the same reason:
        # an island is a precision choice among REAL dtypes and cannot retype
        # a built complex128 to complex64 by levelling its float64 input.
        if built_output_is_complex(op_record):
            return self._wrap_complex_output(func)
        # The op's built output dtype - the vendor's dtype for this op (the cast-back floor).
        built = built_output_dtype_name(op_record)

        # The calibration record's islands come FIRST: a pinned op computes
        # in fp32 and keeps its fp32 output whatever its AMP class - a
        # self-managed conv included (its wrapper follows the fp32 inputs).
        # An op the build ran in float64 computes and stores at the widest float this branch holds, ahead of the
        # record's narrow set and of the classes.
        from neurobrix.core.dtype.built_island import is_built_fp64
        if is_built_fp64(op_record) and self.compute_dtype in (DType.float16, DType.bfloat16):
            return self._wrap_complex_output(func) if self.stores_fp64 else self._wrap_fp32(func)
        def _island_wrap(f: Callable) -> Callable:
            keep_idx = fp32_island_narrow_weight_index(
                op_name, op_record, self._dag, producers=self._dag_producers
            )
            if keep_idx is None:
                return self._wrap_fp32(f)
            bare = op_name.split("::")[-1].split(".")[0]
            return self._wrap_fp32(
                f, keep_narrow_weight_index=keep_idx, require_weight_2d=(bare == "matmul")
            )

        if op_uid is not None and self.compute_dtype in (DType.float16, DType.bfloat16):
            if op_uid in getattr(self, "_fp32_op_uids", ()):
                return _island_wrap(func)
            if op_uid in getattr(self, "_narrow_op_uids", ()) and op_name in AMP_FP32_OPS:
                return self._wrap_fp32_internal_compute_dtype_output(func, force_cast_back=True,
                                                                     built=built)
        # Self-managed wrappers are NEVER wrapped - universal hardware
        # (mm/bmm/addmm self-gate on the library's Compute.native_bf16;
        # conv2d/upsample_nearest are dtype-tag-driven). See _SELF_MANAGED_OPS
        # docstring for the per-op doctrine.
        # Scalars and one-element constants narrowed into a half dtype saturate
        # (see saturate_scalar). Ahead of the self-managed return: none of these
        # ops is self-managed, and the rule holds whatever the compute dtype.
        if op_name in AMP_SCALAR_FILL_OPS:
            return self._wrap_scalar_fill(func)
        if op_name in AMP_CREATION_FILL_OPS:
            return self._wrap_creation_fill(func)
        if op_name == "where":
            return self._wrap_where_saturate(func)
        if (op_name in _SELF_MANAGED_OPS and op_name in AMP_FP16_OPS
                and ((self.compute_dtype == DType.bfloat16 and self.has_native_bf16)
                     or (self.compute_dtype == DType.float16
                         and getattr(self, "_activations_fp16_safe", False)))):
            # ONE precision contract (the owner, 2026-10-25 15:26): self-management covers the LAUNCH (the in-kernel
            # promotion `launch_keys.mm_dtypes` and its kin decide), not the operands' dtype nor the store. On hardware
            # that computes bf16 natively, or under calibrated fp16 (`activations_fp16_safe=True`, #3315), the compiled
            # branch casts a GEMM's or a conv's float operands to compute_dtype (`_wrap_lower_precision`); otherwise an
            # upstream fp32 island or decode-row output (e.g. M=1 time_embed) stays fp32 through every downstream
            # self-managed GEMM and forces SDPA into fp32_split. An island - the build's or the calibration's - keeps
            # fp32; uncalibrated or unsafe fp16 components (`_activations_fp16_safe=False`) stay untouched.
            from neurobrix.core.dtype.built_island import is_built_fp32_island
            if is_built_fp32_island(op_record, self.graph_dtype):
                return _island_wrap(func)
            return self._wrap_lower_precision(func)
        if op_name in _SELF_MANAGED_OPS:
            return func

        # AMP only applies for half-precision compute
        if self.compute_dtype not in (DType.float16, DType.bfloat16):
            return func

        if op_name in AMP_FP32_OPS:
            # Uniform cast-back: all AMP_FP32_OPS go through the fp32-internal
            # wrap; its output dtype is `amp_fp32_output_dtype` - bf16: back to
            # bf16 on a bf16 graph, fp32 on another; fp16: back to fp16 only
            # under the component's store contract (bound at wrap time), else fp32.
            return self._wrap_fp32_internal_compute_dtype_output(func, built=built)

        if op_name in AMP_FP16_OPS:
            # The build's own fp32 island - the compiled engine's rule, one predicate (R30).
            from neurobrix.core.dtype.built_island import is_built_fp32_island
            if is_built_fp32_island(op_record, self.graph_dtype):
                return _island_wrap(func)
            if self.compute_dtype == DType.float16 and op_name in _FP16_NEED_FP32:
                # div is in _FP16_NEED_FP32 (FP16 op needing fp32 protection
                # on V100, epsilon underflow). Same uniform cast-back wrap -
                # under fp16 only: under bf16 div is a plain AMP_FP16 op
                # (inputs cast to bf16, output bf16) and never reaches it.
                return self._wrap_fp32_internal_compute_dtype_output(func, built=built)
            return self._wrap_lower_precision(func)

        if op_name in AMP_PROMOTE_OPS:
            return self._wrap_promote(func)

        if op_name == "mul" and self.compute_dtype == DType.float16:
            return self._wrap_mul_safe(func)

        return func

    @staticmethod
    def _wrap_mul_safe(func: Callable) -> Callable:
        """fp16-only overflow guard for squaring (x * x) and large scalar amplification
        (x * s with |s| > 1.0), matching pytorch/core/dtype/engine.py _make_mul_safe."""
        def mul_safe(a, b, *args, **kwargs):
            if a is b and _is_float_tensor(a) and _get_nbx_dtype(a) == DType.float16:
                return func(a.to(DType.float32), b.to(DType.float32), *args, **kwargs)
            if (_is_float_tensor(a) and _get_nbx_dtype(a) == DType.float16
                    and isinstance(b, (int, float)) and not isinstance(b, bool) and abs(b) > 1.0):
                return func(a.to(DType.float32), b, *args, **kwargs)
            if (_is_float_tensor(b) and _get_nbx_dtype(b) == DType.float16
                    and isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a) > 1.0):
                return func(a, b.to(DType.float32), *args, **kwargs)
            return func(a, b, *args, **kwargs)
        return mul_safe

    @staticmethod
    def _wrap_scalar_fill(func: Callable) -> Callable:
        """masked_fill / fill / index_fill: the Python scalar is clamped to the finite range of the
        tensor it fills, as the ATen branch does (AMP_SCALAR_FILL_OPS)."""
        def fill_func(*args, **kwargs):
            target = next((_get_nbx_dtype(a) for a in args if _is_float_tensor(a)), None)
            if not _is_half(target):
                return func(*args, **kwargs)
            args = tuple(saturate_scalar(a, target) if not hasattr(a, "data_ptr") else a for a in args)
            kwargs = {k: (saturate_scalar(v, target) if not hasattr(v, "data_ptr") else v) for k, v in kwargs.items()}
            return func(*args, **kwargs)
        return fill_func

    @staticmethod
    def _wrap_creation_fill(func: Callable) -> Callable:
        """full / new_full / full_like: the fill value is clamped to the finite range of the dtype
        created - the dtype kwarg, else an DType argument, else the template tensor's dtype
        (the ATen branch's clamp_creation_fill_args)."""
        def creation_func(*args, **kwargs):
            target = kwargs.get("dtype")
            if not isinstance(target, DType):
                target = next((a for a in args if isinstance(a, DType)), None)
            if target is None:
                target = next((_get_nbx_dtype(a) for a in args if _is_float_tensor(a)), None)
            if not _is_half(target):
                return func(*args, **kwargs)
            args = tuple(saturate_scalar(a, target) if isinstance(a, float) else a for a in args)
            if isinstance(kwargs.get("fill_value"), float):
                kwargs = {**kwargs, "fill_value": saturate_scalar(kwargs["fill_value"], target)}
            return func(*args, **kwargs)
        return creation_func

    @staticmethod
    def _wrap_where_saturate(func: Callable) -> Callable:
        """where(cond, x, y) writes into x's dtype. A one-element operand of a wider float dtype
        whose finite value lies beyond that half dtype's range is replaced by the saturated value
        before the kernel writes it (a mask sentinel, read on the host: one element, once)."""
        def where_func(cond, x, y, *rest, **kwargs):
            out_dt = _get_nbx_dtype(x) if _is_float_tensor(x) else None
            if _is_half(out_dt):
                x, y = (t.saturated(out_dt) if isinstance(t, Tensor) else t for t in (x, y))
            return func(cond, x, y, *rest, **kwargs)
        return where_func

    def _wrap_complex_output(self, func: Callable) -> Callable:
        """Raise fp16/bf16 operands to fp32 and leave every other dtype alone.

        A FLOOR, not a leveller: `_wrap_fp32` casts every non-fp32 float to
        fp32, which would downcast the float64 that Wan2.1's RoPE feeds to
        `view_as_complex` and retype its complex128 output to complex64. Its
        contiguity normalisation IS kept (contiguous-guard pattern).

        This rule concerns TENSOR OPERANDS. It does not contradict the
        narrowing of complex128/float64 CONSTANTS at attribute resolution
        (`sequence.py`, `sequential.py`) on a device that holds no float64: a
        constant is materialised by this branch, while an operand's width is
        whatever the producing op handed over.

        Defensive rather than load-bearing today: Tensor has no complex32
        representation at all (complex64 = fp32 pairs), and `complex_wrapper`
        / `fft_r2c_wrapper` / `Tensor.view_as_complex` already force fp32.
        It is here so the rule is the same rule in all four modes (R30).
        """
        def complex_out_func(*args, **kwargs):
            new_args = tuple(
                a.to(DType.float32).contiguous()
                if _is_float_tensor(a) and _get_nbx_dtype(a) in (
                    DType.float16, DType.bfloat16)
                else (a.contiguous()
                      if hasattr(a, "contiguous") and hasattr(a, "is_contiguous")
                      and not a.is_contiguous() else a)
                for a in args
            )
            return func(*new_args, **kwargs)
        return complex_out_func

    def _wrap_fp32(
        self,
        func: Callable,
        *,
        keep_narrow_weight_index: Optional[int] = None,
        require_weight_2d: bool = False,
    ) -> Callable:
        """Upcast float inputs to fp32, and run the op with fp32 as the
        active compute dtype.

        When `keep_narrow_weight_index` is set (from `fp32_island_narrow_weight_index`),
        that positional operand is a narrow constant weight (fp16/bf16) that keeps its
        width and stored layout untouched so the product kernel widens it on load without
        allocating an fp32 copy or breaking its pre-transposed strides.

        The second half is what makes an island hold on a self-managed
        wrapper. `conv2d_wrapper` (and the other self-managed ops) do not
        follow their inputs: they narrow the inputs to the narrowest common
        dtype and write their output in the per-component compute dtype
        they read from `kernels.wrappers` - so an island that only upcast
        the inputs was undone inside the wrapper and the fp16 output
        overflowed exactly where the calibration record said it would
        (swin2SR-x2 `aten.convolution::13`, fp32 norm 2.6e7: inf, NaN, a
        black render). Overriding the compute dtype for the duration of the
        pinned op makes the wrapper's own policy produce fp32, the same
        thing ATen does for fp32 inputs on the compiled engine. Restored
        after the call, nested-safe."""
        widens = bool(getattr(func, "_nbx_widens_on_load", False))
        def fp32_func(*args, **kwargs):
            if widens:
                # the island holds through the store dtype asked of a wrapper whose kernel
                # widens its loads: no materialised fp32 input (the copy lever, 2026-09-07)
                new_args = args
                kwargs = {**kwargs, "out_dtype": DType.float32}
            else:
                new_args = tuple(
                    a
                    if (
                        keep_narrow_weight_index is not None
                        and i == keep_narrow_weight_index
                        and _is_float_tensor(a)
                        and _is_half(_get_nbx_dtype(a))
                        and (not require_weight_2d or getattr(a, "ndim", 0) >= 2)
                    )
                    else (
                        a.to(DType.float32).contiguous()
                        if _is_float_tensor(a) and _get_nbx_dtype(a) != DType.float32
                        else (a.contiguous() if hasattr(a, 'contiguous') and hasattr(a, 'is_contiguous') and not a.is_contiguous() else a)
                    )
                    for i, a in enumerate(args)
                )
            prev = get_compute_dtype()
            set_compute_dtype(DType.float32)
            try:
                return func(*new_args, **kwargs)
            finally:
                set_compute_dtype(prev)
        return fp32_func

    def _wrap_fp32_internal_compute_dtype_output(self, func: Callable, force_cast_back: bool = False,
                                                 built: Optional[str] = None) -> Callable:
        """fp32 compute inside; the OUTPUT dtype is `amp_fp32_output_dtype`'s answer.

        The op's internal precision rationale (RMSNorm pow->mean->rsqrt overflow risk, div
        epsilon underflow) is kept by upcasting the inputs to fp32; whether the result is
        brought back to compute_dtype is the one rule:
          * compute dtype bf16 on a bf16 GRAPH (`self.graph_dtype`, the container's
            `torch_dtype`): always - every floating tensor of the result, a
            `native_*_norm` tuple included (the compiled engine's `_to_compute_dtype`);
            on a graph of another dtype coerced to bf16 compute: never (fp32 kept);
          * compute dtype fp16: only under the precision contract - the component's store contract
            (`set_store_contract`, set before the sequence compiles, bound here at wrap time) or `force_cast_back`
            (the op is in the record's narrow set). Every floating tensor of the result is cast, a tuple included (the single-tensor cast of
            2026-09-28 kept a half graph's norm tuples fp32 on this branch; aligned 2026-10-25).
        """
        compute = self.compute_dtype
        cname = compute.name
        gname = self.graph_dtype
        if compute == DType.bfloat16:
            # decided now, not at the first call: an unstated graph dtype refuses at compile
            amp_fp32_output_dtype(cname, gname, False, False)
        widens = bool(getattr(func, "_nbx_widens_on_load", False))
        safe = bool(getattr(self, "_store_half_contract", False))    # the component's contract, set before compile

        def cast_back(result):
            if amp_fp32_output_dtype(cname, gname, safe, force_cast_back, built) != cname:
                return result          # fp16 without the contract, non-bf16 graph, or built-fp32 output: fp32
            # every floating tensor of the result, a `native_*_norm` tuple included - the compiled engine's
            # `_to_compute_dtype` / half-IO norms under the contract. The fp16 cast was the single-tensor one
            # (a tuple kept its kernel's dtypes, 2026-09-28): a half graph's layer norms then stored fp32 on this
            # branch and spread it through the whole encoder (whisper: 1 283 of 1 545 outputs; the owner, 2026-10-25
            # 20:36: a half-stored graph is served half everywhere except islands, on both engines).
            return _cast_floats_to(result, compute)

        def cast_back_func(*args, **kwargs):
            if widens:
                # The wrapper's kernel widens its loads to fp32: no materialised fp32 input.
                # It STORES fp32, as every certified row ran it - asked to store fp16, the
                # kernel compiled for an fp16 output pointer schedules its reduction
                # differently and rounds a rare element one ulp apart (VibeVoice, the final
                # gate of 2026-09-08: 2 of 75,776 at feat 2048) - so the cast back to the
                # compute dtype stays the copy it was, exact by construction.
                return cast_back(func(*args, out_dtype=DType.float32, **kwargs))
            new_args = tuple(
                a.to(DType.float32).contiguous()
                    if _is_float_tensor(a) and _get_nbx_dtype(a) != DType.float32
                else (a.contiguous() if hasattr(a, 'contiguous') and hasattr(a, 'is_contiguous') and not a.is_contiguous() else a)
                for a in args
            )
            result = func(*new_args, **kwargs)
            del new_args               # the op has read its fp32 copies: only its fp32 result waits for the cast back
            return cast_back(result)
        return cast_back_func

    def _wrap_lower_precision(self, func: Callable) -> Callable:
        """Cast float inputs to compute_dtype."""
        compute = self.compute_dtype
        def lower_func(*args, **kwargs):
            new_args = tuple(
                a.to(compute) if _is_float_tensor(a) and _get_nbx_dtype(a) != compute
                else a
                for a in args
            )
            return func(*new_args, **kwargs)
        return lower_func

    def _wrap_promote(self, func: Callable) -> Callable:
        """Promote to widest input dtype."""
        def promoted_op(*args, **kwargs):
            # the rule is nbxtensor's (`dtype.promotion.promoted`), read on the float inputs' dtype names
            target = _promoted([_get_nbx_dtype(a).name for a in args if _is_float_tensor(a)])
            if target is not None:
                max_dtype = DType[target]
                new_args = tuple(
                    a.to(max_dtype) if _is_float_tensor(a) and _get_nbx_dtype(a) != max_dtype
                    else a
                    for a in args
                )
                return func(*new_args, **kwargs)
            return func(*args, **kwargs)
        return promoted_op




def push_compute_context(compute_dtype, graph_dtype_name_str=None):
    """Bind compute_dtype and graph_dtype on nbxtensor and return the previous pair. No precision contract travels
    here: a store's width is decided per op by the DtypeEngine and handed to each product by argument."""
    from nbxtensor.dtype import compute, set_compute
    prev = compute()
    gd = parse_dtype(graph_dtype_name_str) if graph_dtype_name_str else None
    set_compute(dtype=compute_dtype, graph_dtype=gd)
    return (prev.dtype, prev.graph_dtype)


def pop_compute_context(prev) -> None:
    """Restore the (dtype, graph_dtype) pair saved by push_compute_context."""
    from nbxtensor.dtype import set_compute
    set_compute(dtype=prev[0], graph_dtype=prev[1])


def with_store_width(func: Callable, half: bool) -> Callable:
    """`func` with the store width the DtypeEngine decided for its op (`TritonDtypeEngine.store_half`) bound as the
    library's `contract_half` keyword, once, at compile: no call reads a contract. Keeps what the callable declares
    of itself (`self_manages_dtype`, `_nbx_widens_on_load`), as the K-layout binding does."""
    def product_with_store_width(*args, **kwargs):
        kwargs.setdefault("contract_half", half)
        return func(*args, **kwargs)
    for attr in ("self_manages_dtype", "_nbx_widens_on_load"):
        if hasattr(func, attr):
            setattr(product_with_store_width, attr, getattr(func, attr))
    product_with_store_width.store_half = bool(half)
    return product_with_store_width


def out_of_graph_store_half() -> bool:
    """The store width of a product a flow calls OUTSIDE the graph (a VLM's or an audio LLM's head over the weight's
    transpose, an encoder-decoder's head, a disk-streamed head): no calibration record observes such a product, so
    the DtypeEngine answers conservative (fp32 store), the answer the library gave them before the decision moved
    here (no sequence run held a contract around them)."""
    return False
