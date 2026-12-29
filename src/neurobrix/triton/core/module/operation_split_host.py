"""Host-staged operation splitter (rung 3) for the Triton branch (NBXTensor-native, zero torch).

Streams activations slice-by-slice between host RAM and device memory while holding
chain weights once on device. Uses exclusively `Tensor.empty_host(..., pinned=...)`,
`to_host(pinned=...)`, `to_device(device)` and `Tensor.copy_` (never `.to("cpu")`,
never `torch`, never `nbxtensor._impl`). Exposes the pure planner/pricer contract for
Prism and the runtime executors (`HostStagedSplitter`, `HostStagedPiece`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from nbxtensor import Device, Tensor
from nbxtensor.dtype import parse_dtype
import nbxtensor.functional as NF
import nbxtensor.nn.functional as NNF

from neurobrix.core.runtime.graph_executor import GraphExecutor, output_key
from neurobrix.triton.strategies.tiled_norm import group_norm_apply, norm_statistics_of_slices
from neurobrix.triton.strategies.value_parking import to_device

__all__ = [
    "HostStagedSpec",
    "HostStagedRefusal",
    "can_split_host_staged",
    "plan_host_staged_stretch",
    "price_host_staged_split",
    "HostStagedSplitter",
    "HostStagedPiece",
]

_PURE_VIEWS: frozenset = frozenset({
    "view", "reshape", "_unsafe_view", "unsqueeze", "squeeze", "slice", "select",
    "permute", "transpose", "expand", "alias", "detach", "t", "flatten", "unflatten", "narrow",
})
_REFUSED_OPS: frozenset = frozenset({"sort", "argsort", "topk", "cumsum", "cumprod"})
_REFUSED_PREFIXES: Tuple[str, ...] = ("fft_", "rfft", "irfft", "hfft", "ihfft", "ifft")
_CLASS1_LINEAR: frozenset = frozenset({"mm", "addmm", "linear", "bmm", "baddbmm", "matmul"})
_CLASS1_ELEM: frozenset = frozenset({
    "silu", "gelu", "relu", "sigmoid", "tanh", "neg", "abs", "exp", "log", "sqrt",
    "rsqrt", "sin", "cos", "erf", "clamp", "add", "sub", "mul", "div", "pow", "where",
    "to", "_to_copy", "copy", "type_as", "cast",
})
_CLASS1_NORM: frozenset = frozenset({"rms_norm", "native_layer_norm", "layer_norm", "batch_norm", "native_batch_norm"})
_CLASS1_MEM: frozenset = frozenset({"cat", "split", "split_with_sizes", "chunk", "clone", "contiguous"})
_CLASS1_ATTN: frozenset = frozenset({"scaled_dot_product_attention"})
_CLASS1_OPS: frozenset = _CLASS1_LINEAR | _CLASS1_ELEM | _CLASS1_NORM | _CLASS1_MEM | _CLASS1_ATTN
_CLASS2_CONV: frozenset = frozenset({"convolution", "_convolution", "conv1d", "conv2d", "conv3d"})
_CLASS2_UPSAMPLE: frozenset = frozenset({
    "upsample_nearest1d", "upsample_nearest2d", "upsample_nearest3d",
    "upsample_linear1d", "upsample_bilinear2d", "upsample_trilinear3d", "interpolate",
})
_CLASS2_PAD: frozenset = frozenset({"replication_pad1d", "replication_pad2d", "replication_pad3d", "constant_pad_nd", "pad"})
_CLASS2_OPS: frozenset = _CLASS2_CONV | _CLASS2_UPSAMPLE | _CLASS2_PAD
_CLASS3_GN: frozenset = frozenset({"native_group_norm", "group_norm"})
_CLASS3_RED: frozenset = frozenset({"sum", "mean", "amax", "amin"})
_CLASS3_SOFTMAX: frozenset = frozenset({"softmax", "_softmax"})
_CLASS3_OPS: frozenset = _CLASS3_GN | _CLASS3_RED | _CLASS3_SOFTMAX
_FP32 = parse_dtype("float32")


def _canonical_op(op_type: str) -> str:
    """Normalize an ATen op string to its base op name."""
    s = str(op_type or "").strip()
    if s.startswith("aten::"):
        s = s[6:]
    elif s.startswith("aten."):
        s = s[5:]
    if "." in s:
        s = s.split(".", 1)[0]
    return s


def _is_refused(op_type: str) -> bool:
    """Return True if `op_type` is explicitly refused for host-staged splitting."""
    name = _canonical_op(op_type)
    return name in _REFUSED_OPS or any(name.startswith(p) for p in _REFUSED_PREFIXES)


def _op_class_of(op_type: str) -> int:
    """Return 0 (pure view), 1, 2, 3, or -1 (unsupported/refused)."""
    name = _canonical_op(op_type)
    if _is_refused(name):
        return -1
    if name in _PURE_VIEWS:
        return 0
    if name in _CLASS1_OPS:
        return 1
    if name in _CLASS2_OPS:
        return 2
    if name in _CLASS3_OPS:
        return 3
    return -1


@dataclass(frozen=True)
class HostStagedRefusal:
    """Explicit refusal returned when an op cannot be host-staged within budget."""

    op_uid: str
    op_type: str
    required_bytes: int
    budget_bytes: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_uid": self.op_uid,
            "op_type": self.op_type,
            "required_bytes": int(self.required_bytes),
            "budget_bytes": int(self.budget_bytes),
            "reason": self.reason,
        }

    def message(self) -> str:
        return (
            f"ZERO FALLBACK: host-staged split refused for {self.op_uid} ({self.op_type}): "
            f"{self.reason} (required={self.required_bytes} bytes, budget={self.budget_bytes} bytes)"
        )


@dataclass
class HostStagedSpec:
    """JSON-serializable plan for a host-staged stretch (rung 3)."""

    first_op: str
    last_op: str
    op_uids: List[str]
    op_class: int
    split_axis: int
    num_slices: int
    slice_len: int
    total_extent: int
    halo: int = 0
    two_pass: bool = False
    pinned: bool = True
    col_slices: int = 1
    weight_bytes: int = 0
    peak_device_bytes: int = 0
    in_host_bytes: int = 0
    out_host_bytes: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    widen: float = 1.0
    noncontig_bytes: int = 0
    sliced_input_tids: List[str] = field(default_factory=list)
    host_output_tids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "first_op": self.first_op,
            "last_op": self.last_op,
            "op_uids": list(self.op_uids),
            "op_class": int(self.op_class),
            "split_axis": int(self.split_axis),
            "num_slices": int(self.num_slices),
            "slice_len": int(self.slice_len),
            "total_extent": int(self.total_extent),
            "halo": int(self.halo),
            "two_pass": bool(self.two_pass),
            "pinned": bool(self.pinned),
            "col_slices": int(self.col_slices),
            "weight_bytes": int(self.weight_bytes),
            "peak_device_bytes": int(self.peak_device_bytes),
            "in_host_bytes": int(self.in_host_bytes),
            "out_host_bytes": int(self.out_host_bytes),
            "h2d_bytes": int(self.h2d_bytes),
            "d2h_bytes": int(self.d2h_bytes),
            "widen": float(self.widen),
            "noncontig_bytes": int(self.noncontig_bytes),
            "sliced_input_tids": list(self.sliced_input_tids),
            "host_output_tids": list(self.host_output_tids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HostStagedSpec":
        return cls(
            first_op=str(data["first_op"]),
            last_op=str(data["last_op"]),
            op_uids=list(data.get("op_uids") or []),
            op_class=int(data["op_class"]),
            split_axis=int(data["split_axis"]),
            num_slices=int(data["num_slices"]),
            slice_len=int(data["slice_len"]),
            total_extent=int(data["total_extent"]),
            halo=int(data.get("halo", 0)),
            two_pass=bool(data.get("two_pass", False)),
            pinned=bool(data.get("pinned", True)),
            col_slices=int(data.get("col_slices", 1)),
            weight_bytes=int(data.get("weight_bytes", 0)),
            peak_device_bytes=int(data.get("peak_device_bytes", 0)),
            in_host_bytes=int(data.get("in_host_bytes", 0)),
            out_host_bytes=int(data.get("out_host_bytes", 0)),
            h2d_bytes=int(data.get("h2d_bytes", 0)),
            d2h_bytes=int(data.get("d2h_bytes", 0)),
            widen=float(data.get("widen", 1.0)),
            noncontig_bytes=int(data.get("noncontig_bytes", 0)),
            sliced_input_tids=list(data.get("sliced_input_tids") or []),
            host_output_tids=list(data.get("host_output_tids") or []),
        )


def can_split_host_staged(
    op_type: str,
    op_spec: Optional[Mapping[str, Any]] = None,
    shapes: Optional[Mapping[str, Sequence[int]]] = None,
) -> bool:
    """Return True if `op_type` can be executed under host-staged slicing."""
    if _op_class_of(op_type) < 0:
        return False
    if shapes and op_spec:
        tids = _op_input_tids(op_spec)
        if tids:
            first_sh = shapes.get(tids[0])
            if first_sh is not None and len(first_sh) == 0:
                return False
    return True


def price_host_staged_split(spec: Union[HostStagedSpec, Mapping[str, Any]]) -> Dict[str, Any]:
    """Return the pricing dictionary Prism consumes for a `HostStagedSpec`."""
    sp = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
    return {
        "peak_device_bytes": int(sp.peak_device_bytes),
        "in_host_bytes": int(sp.in_host_bytes),
        "out_host_bytes": int(sp.out_host_bytes),
        "h2d_bytes": int(sp.h2d_bytes),
        "d2h_bytes": int(sp.d2h_bytes),
        "widen": float(sp.widen),
        "noncontig_bytes": int(sp.noncontig_bytes),
        "num_slices": int(sp.num_slices),
        "slice_len": int(sp.slice_len),
        "halo": int(sp.halo),
        "two_pass": bool(sp.two_pass),
        "sliced_input_tids": list(sp.sliced_input_tids),
        "host_output_tids": list(sp.host_output_tids),
    }


def _op_input_tids(op: Mapping[str, Any]) -> List[str]:
    """Extract ordered tensor IDs referenced by `op` inputs."""
    raw = op.get("input_tensor_ids")
    if isinstance(raw, (list, tuple)):
        return [str(t) for t in raw if isinstance(t, str)]
    out: List[str] = []
    for item in (op.get("inputs") or ()):
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and isinstance(item.get("tensor_id"), str):
            out.append(item["tensor_id"])
    return out


def _op_output_tids(op: Mapping[str, Any]) -> List[str]:
    """Extract ordered output tensor IDs of `op`."""
    return [str(t) for t in (op.get("output_tensor_ids") or ()) if isinstance(t, str)]


def _span_bytes(tid: str, shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int]) -> int:
    """Return byte size of `tid` from `shapes` and `widths` (default 4 if absent)."""
    sh = shapes.get(tid)
    if not sh:
        return 0
    elems = 1
    for d in sh:
        elems *= max(1, int(d))
    return elems * int(widths.get(tid, 4))


def _axis_param(val: Any, idx: int, default: int) -> int:
    """Read an int or sequence parameter at spatial index `idx`."""
    if isinstance(val, (list, tuple)):
        if not val:
            return default
        return int(val[idx] if idx < len(val) else val[-1])
    if val is None:
        return default
    return int(val)


def _choose_axis_and_extent(
    op: Mapping[str, Any],
    op_cls: int,
    shapes: Mapping[str, Sequence[int]],
) -> Tuple[int, int]:
    """Choose the split axis and total extent for the starting op of a stretch."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = op.get("attrs") or op.get("attributes") or {}
    out_tids = _op_output_tids(op)
    in_tids = _op_input_tids(op)
    ref_tid = (in_tids[0] if name in _CLASS3_RED else (out_tids[0] if out_tids else (in_tids[0] if in_tids else "")))
    sh = tuple(int(d) for d in (shapes.get(ref_tid) or ()))
    if not sh:
        return 0, 1
    if "split_axis" in attrs:
        ax = int(attrs["split_axis"])
        ax = ax + len(sh) if ax < 0 else ax
        return ax, sh[ax]
    if name in _CLASS1_ATTN:
        ax = max(0, len(sh) - 2)
        return ax, sh[ax]
    if op_cls == 2 or name in _CLASS3_GN:
        if len(sh) >= 3:
            ax = max(range(2, len(sh)), key=lambda i: sh[i])
            return ax, sh[ax]
        return 0, sh[0]
    if name in _CLASS3_RED or name in _CLASS3_SOFTMAX:
        dim = attrs.get("dim", attrs.get("dims", -1))
        if isinstance(dim, (list, tuple)):
            dim = dim[0] if dim else -1
        ax = int(dim) + len(sh) if int(dim) < 0 else int(dim)
        ax = max(0, min(ax, len(sh) - 1))
        return ax, sh[ax]
    if len(sh) >= 3 and sh[0] == 1:
        return 1, sh[1]
    return 0, sh[0]


def _compute_halo(op: Mapping[str, Any], split_axis: int) -> int:
    """Compute local halo along `split_axis` for a Class 2 op."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = op.get("attrs") or op.get("attributes") or {}
    if name in _CLASS2_CONV:
        sp_idx = max(0, split_axis - 2)
        k = _axis_param(attrs.get("kernel_size", 1), sp_idx, 1)
        d = _axis_param(attrs.get("dilation", 1), sp_idx, 1)
        return max(0, (k - 1) * d)
    if name in _CLASS2_UPSAMPLE:
        return 1
    return 0


def _stretch_io_tids(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
) -> Tuple[List[str], List[str]]:
    """Return `(external_inputs, external_outputs)` tensor IDs of `chain_uids`."""
    produced: Set[str] = set()
    ext_in: List[str] = []
    seen_in: Set[str] = set()
    weights = set(dag.get("weight_tensor_ids") or ())
    for uid in chain_uids:
        op = ops[uid]
        for tid in _op_input_tids(op):
            if tid not in produced and tid not in weights and not tid.startswith("weight::") and tid not in seen_in:
                seen_in.add(tid)
                ext_in.append(tid)
        for tid in _op_output_tids(op):
            produced.add(tid)
    return ext_in, _op_output_tids(ops[chain_uids[-1]])


def _can_extend_chain(
    base_cls: int,
    next_op: Mapping[str, Any],
    split_axis: int,
    total_extent: int,
    shapes: Mapping[str, Sequence[int]],
) -> bool:
    """Return True if `next_op` can fuse into the current AutoChunk/TSPLIT chain."""
    next_type = str(next_op.get("op_type") or "")
    next_cls = _op_class_of(next_type)
    if next_cls < 0:
        return False
    if next_cls == 0:
        return True
    next_name = _canonical_op(next_type)
    if base_cls == 1:
        if next_cls != 1 or next_name in _CLASS1_ATTN:
            return False
        outs = _op_output_tids(next_op)
        sh = shapes.get(outs[0]) if outs else None
        if sh is not None and split_axis < len(sh) and int(sh[split_axis]) != total_extent:
            return False
        return True
    return base_cls == 2 and next_name in _CLASS2_CONV


def _slice_device_peak(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    total_extent: int,
    slice_len: int,
    halo: int,
) -> int:
    """Estimate peak device activation bytes for one slice of length `slice_len`."""
    ratio = min(1.0, float(slice_len + halo) / max(1, total_extent))
    peak = 0
    for uid in chain_uids:
        op = ops[uid]
        in_b = sum(_span_bytes(t, shapes, widths) for t in _op_input_tids(op))
        out_b = sum(_span_bytes(t, shapes, widths) for t in _op_output_tids(op))
        peak = max(peak, int(math.ceil((in_b + out_b) * ratio)))
    return max(peak, 1)


def _find_min_slices(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    total_extent: int,
    halo: int,
    avail_bytes: int,
) -> Optional[Tuple[int, int, int]]:
    """Find smallest K (largest slice_len) fitting in `avail_bytes`. Returns `(K, slice_len, peak)`."""
    if avail_bytes <= 0:
        return None
    for k in range(1, max(1, total_extent) + 1):
        sl = (total_extent + k - 1) // k
        peak = _slice_device_peak(chain_uids, ops, shapes, widths, total_extent, sl, halo)
        if peak <= avail_bytes:
            return k, sl, peak
    return None


def _extend_chain(
    order: Sequence[str],
    ops: Mapping[str, Any],
    first_idx: int,
    max_end_idx: int,
    eff_cls: int,
    split_axis: int,
    total_extent: int,
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    weight_bytes_of: Callable[[str], int],
    budget_bytes: int,
) -> Tuple[List[str], int, int]:
    """Greedily group compatible ops into one AutoChunk chain within `budget_bytes`."""
    uid0 = order[first_idx]
    chain = [uid0]
    w_total = int(weight_bytes_of(uid0))
    halo = _compute_halo(ops[uid0], split_axis)
    for idx in range(first_idx + 1, min(len(order), max_end_idx + 1)):
        uid = order[idx]
        op = ops[uid]
        if not _can_extend_chain(eff_cls, op, split_axis, total_extent, shapes):
            break
        w_next = int(weight_bytes_of(uid))
        h_next = halo + _compute_halo(op, split_axis)
        if _find_min_slices(chain + [uid], ops, shapes, widths, total_extent, h_next, budget_bytes - (w_total + w_next)) is None:
            break
        chain.append(uid)
        w_total += w_next
        halo = h_next
    return chain, w_total, halo


def plan_host_staged_stretch(
    dag: Dict[str, Any],
    first_idx: int,
    max_end_idx: int,
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    weight_bytes_of: Callable[[str], int],
    budget_bytes: int,
    *,
    pinned: bool = True,
) -> Union[HostStagedSpec, HostStagedRefusal]:
    """Plan a host-staged slice stretch starting at `first_idx`, up to `max_end_idx`."""
    order = dag.get("execution_order") or []
    ops = dag.get("ops") or {}
    uid0 = order[first_idx]
    op0 = ops[uid0]
    type0 = str(op0.get("op_type") or "")
    cls0 = _op_class_of(type0)
    if cls0 < 0 or not can_split_host_staged(type0, op0, shapes):
        req = int(weight_bytes_of(uid0)) + sum(_span_bytes(t, shapes, widths) for t in _op_input_tids(op0) + _op_output_tids(op0))
        return HostStagedRefusal(uid0, type0, req, int(budget_bytes), f"unsupported or refused op '{_canonical_op(type0)}'")
    eff_cls = cls0 if cls0 > 0 else 1
    split_axis, total_extent = _choose_axis_and_extent(op0, eff_cls, shapes)
    chain, w_total, halo = _extend_chain(
        order, ops, first_idx, max_end_idx, eff_cls, split_axis, total_extent, shapes, widths, weight_bytes_of, budget_bytes
    )
    col_slices = 1
    fit = _find_min_slices(chain, ops, shapes, widths, total_extent, halo, budget_bytes - w_total)
    if fit is None and len(chain) == 1 and _canonical_op(type0) in _CLASS1_LINEAR and w_total > 0:
        for cs in (2, 4, 8, 16):
            fit = _find_min_slices(chain, ops, shapes, widths, total_extent, halo, budget_bytes - (w_total // cs))
            if fit is not None:
                col_slices = cs
                w_total = (w_total + cs - 1) // cs
                break
    if fit is None:
        min_peak = _slice_device_peak(chain, ops, shapes, widths, total_extent, 1, halo)
        return HostStagedRefusal(uid0, type0, w_total + min_peak, int(budget_bytes), "exceeds budget even at slice_len=1")
    num_slices, slice_len, slice_peak = fit
    ext_in, ext_out = _stretch_io_tids(chain, ops, dag)
    in_b = sum(_span_bytes(t, shapes, widths) for t in ext_in)
    out_b = sum(_span_bytes(t, shapes, widths) for t in ext_out)
    two_pass = eff_cls == 3 and _canonical_op(type0) in (_CLASS3_GN | _CLASS3_SOFTMAX)
    return HostStagedSpec(
        first_op=chain[0], last_op=chain[-1], op_uids=chain, op_class=eff_cls,
        split_axis=split_axis, num_slices=num_slices, slice_len=slice_len, total_extent=total_extent,
        halo=halo, two_pass=two_pass, pinned=bool(pinned), col_slices=col_slices,
        weight_bytes=w_total, peak_device_bytes=w_total + slice_peak,
        in_host_bytes=in_b, out_host_bytes=out_b,
        h2d_bytes=int(math.ceil(in_b * (1.0 + halo / max(1, total_extent)))) * (2 if two_pass else 1),
        d2h_bytes=out_b, widen=1.0 + (halo / max(1, slice_len)) if halo > 0 else 1.0,
        noncontig_bytes=0 if split_axis == 0 else slice_peak,
        sliced_input_tids=ext_in, host_output_tids=ext_out,
    )


class _HostTransitStage:
    """Single reusable pinned host transit buffer for pageable (`pinned=False`) slabs."""

    def __init__(self, *, use_pinned: bool = True) -> None:
        self._buf: Optional[Tensor] = None
        self._dtype: Any = None
        self._use_pinned = bool(use_pinned)
        self.allocations: int = 0
        self.buffer_bytes: int = 0

    def _ensure(self, numel: int, dtype: Any, elem_bytes: int) -> Tensor:
        dt = parse_dtype(dtype)
        need_bytes = numel * elem_bytes
        if self._buf is None or self._dtype != dt or self._buf.shape[0] < numel:
            self._buf = Tensor.empty_host((numel,), dt, pinned=self._use_pinned)
            self._dtype = dt
            self.allocations += 1
            self.buffer_bytes = need_bytes
        return self._buf.narrow(0, 0, numel)

    def stage_to_device(self, host_slice: Tensor, device: Any) -> Tensor:
        contig = host_slice.contiguous()
        numel = 1
        for d in contig.shape:
            numel *= int(d)
        buf = self._ensure(numel, contig.dtype, contig.element_size()).reshape(contig.shape)
        buf.copy_(contig)
        return to_device(buf, str(device))

    def copy_from_device(self, dev_slice: Tensor, host_dst: Tensor) -> None:
        contig = dev_slice.contiguous()
        numel = 1
        for d in contig.shape:
            numel *= int(d)
        buf = self._ensure(numel, contig.dtype, contig.element_size()).reshape(contig.shape)
        buf.copy_(contig)
        host_dst.copy_(buf)


def _alloc_host(shape: Sequence[int], dtype: Any, pinned: bool) -> Tensor:
    """Allocate a host Tensor via `Tensor.empty_host(..., pinned=...)`."""
    return Tensor.empty_host(tuple(int(d) for d in shape), parse_dtype(dtype), pinned=bool(pinned))


def _slice_along(t: Tensor, axis: int, start: int, length: int) -> Tensor:
    """Slice `t` along `axis` if present and non-broadcast; return as-is if broadcast."""
    if axis < 0:
        axis += len(t.shape)
    if axis < 0 or axis >= len(t.shape) or int(t.shape[axis]) == 1:
        return t
    return t.narrow(axis, start, length).contiguous()


def _write_slice_host(
    dst: Tensor,
    src_dev: Tensor,
    axis: int,
    start: int,
    length: int,
    transit: Optional[_HostTransitStage],
) -> None:
    """Copy a device slice `src_dev` into host `dst[start:start+length]` along `axis`."""
    ax = axis + len(dst.shape) if axis < 0 else axis
    target = dst.narrow(ax, start, length)
    if transit is not None:
        transit.copy_from_device(src_dev, target)
    else:
        target.copy_(src_dev)


def _stage_input(t: Tensor, device: Any, transit: Optional[_HostTransitStage]) -> Tensor:
    """Move a host slice `t` to `device`, using `transit` if pageable."""
    if t.device.kind != "cpu" or Device.parse(str(device)).kind == "cpu":
        return to_device(t, str(device))
    return transit.stage_to_device(t, device) if transit is not None else to_device(t, str(device))


def _resolve_arg(ref: Any, env: Mapping[str, Any], weights: Mapping[str, Any]) -> Any:
    """Resolve a DAG operand reference against live slice `env` or `weights`."""
    if isinstance(ref, str):
        if ref in env:
            return env[ref]
        if ref in weights:
            return weights[ref]
        short = ref[7:] if ref.startswith("input::") else (ref[8:] if ref.startswith("weight::") else ref)
        if short in env:
            return env[short]
        if short in weights:
            return weights[short]
    return ref


def _cast_dtype(x: Tensor, dtype: Any) -> Tensor:
    """Cast `x` to `dtype` without calling `.to(device)`."""
    dt = parse_dtype(dtype)
    if parse_dtype(x.dtype) == dt:
        return x
    return x.to(dt)


def _eval_view_op(name: str, args: List[Any], attrs: Mapping[str, Any], cur_len: int, total: int) -> Tensor:
    """Evaluate a pure view op on a slice, scaling any explicit total-extent dim."""
    x = args[0]
    if name in ("view", "reshape", "_unsafe_view"):
        raw = list(attrs.get("shape") or (args[1] if len(args) > 1 else ()))
        scaled = [cur_len if int(d) == total and total != cur_len else int(d) for d in raw]
        return x.reshape(tuple(scaled))
    if name == "unsqueeze":
        dim = int(attrs.get("dim", args[1] if len(args) > 1 else 0))
        sh = list(x.shape)
        dim = dim + len(sh) + 1 if dim < 0 else dim
        sh.insert(dim, 1)
        return x.reshape(tuple(sh))
    if name == "squeeze":
        dim = attrs.get("dim", args[1] if len(args) > 1 else None)
        sh = list(x.shape)
        if dim is None:
            sh = [d for d in sh if d != 1]
        else:
            ax = int(dim) + len(sh) if int(dim) < 0 else int(dim)
            if sh[ax] == 1:
                sh.pop(ax)
        return x.reshape(tuple(sh))
    if name == "permute":
        return NF.permute(x, tuple(int(d) for d in attrs.get("dims", ())))
    return x


def _eval_class1_op(
    op: Mapping[str, Any],
    env: Mapping[str, Any],
    weights: Mapping[str, Any],
    cur_len: int,
    total: int,
) -> Any:
    """Evaluate one Class 1 or pure-view op on a device slice (100% nbxtensor)."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = op.get("attrs") or op.get("attributes") or {}
    args = [_resolve_arg(t, env, weights) for t in _op_input_tids(op)]
    if name in _PURE_VIEWS:
        return _eval_view_op(name, args, attrs, cur_len, total)
    if name == "linear":
        return NNF.linear(args[0], args[1], args[2] if len(args) > 2 else None)
    if name in ("mm", "bmm", "matmul"):
        return getattr(NF, name)(args[0], args[1])
    if name in ("addmm", "baddbmm"):
        return getattr(NF, name)(args[0], args[1], args[2])
    if name in ("silu", "gelu", "relu", "sigmoid", "tanh"):
        return getattr(NNF, name)(args[0])
    if name in ("neg", "abs", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "erf"):
        return getattr(NF, name)(args[0])
    if name in ("add", "sub", "mul", "div", "pow"):
        rhs = args[1] if len(args) > 1 else attrs.get("other", attrs.get("scalar", 0))
        return getattr(NF, name)(args[0], rhs)
    if name == "where":
        return NF.where(args[0], args[1], args[2])
    if name == "rms_norm":
        w = args[1] if len(args) > 1 else None
        eps = float(attrs.get("eps", attrs.get("epsilon", 1e-6)))
        return NNF.rms_norm(args[0], tuple(attrs.get("normalized_shape") or (args[0].shape[-1],)), w, eps=eps)
    if name in ("layer_norm", "native_layer_norm"):
        w, b = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else None)
        return NNF.layer_norm(args[0], tuple(attrs.get("normalized_shape") or (args[0].shape[-1],)), w, b, float(attrs.get("eps", 1e-5)))
    if name in ("batch_norm", "native_batch_norm"):
        return NNF.batch_norm(args[0], args[3], args[4], args[1], args[2], training=False, eps=float(attrs.get("eps", 1e-5)))
    if name == "cat":
        return NF.cat(args, dim=int(attrs.get("dim", 0)))
    if name in ("clone", "contiguous"):
        return args[0].contiguous().clone()
    if name in ("to", "_to_copy", "copy", "type_as", "cast"):
        dt = attrs.get("dtype")
        return _cast_dtype(args[0], dt) if isinstance(dt, str) else args[0].clone()
    if name == "scaled_dot_product_attention":
        return NNF.scaled_dot_product_attention(args[0], args[1], args[2], attn_mask=args[3] if len(args) > 3 else None, is_causal=bool(attrs.get("is_causal", False)))
    raise RuntimeError(f"ZERO FALLBACK: unsupported Class 1 op in HostStagedSplitter: {name}")


def _conv_input_window(
    o0: int, o1: int, in_len: int, kernel: int, stride: int, padding: int, dilation: int
) -> Tuple[int, int, int, int]:
    """Compute exact `(i0, i1, pad_left, pad_right)` for output slice `[o0:o1]`."""
    raw_i0 = o0 * stride - padding
    raw_i1 = (o1 - 1) * stride + (kernel - 1) * dilation + 1 - padding
    return max(0, raw_i0), min(in_len, raw_i1), max(0, -raw_i0), max(0, raw_i1 - in_len)


def _run_conv_nd(
    x: Tensor,
    w: Tensor,
    b: Optional[Tensor],
    ndim_spatial: int,
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
    groups: int,
    split_sp: int,
    pad_l: int,
    pad_r: int,
) -> Tensor:
    """Run conv1d/2d/3d with asymmetric local padding on `split_sp`."""
    local_pad = list(padding)
    local_pad[split_sp] = 0
    if pad_l > 0 or pad_r > 0:
        f_pad = [0] * (2 * ndim_spatial)
        rev = (ndim_spatial - 1 - split_sp) * 2
        f_pad[rev] = pad_l
        f_pad[rev + 1] = pad_r
        x = NNF.pad(x, tuple(f_pad))
    fn = (NNF.conv1d, NNF.conv2d, NNF.conv3d)[ndim_spatial - 1]
    return fn(x, w, b, stride=stride, padding=tuple(local_pad), dilation=dilation, groups=groups)


class HostStagedSplitter:
    """Executes a `HostStagedSpec` slice-by-slice between host RAM and device (zero torch)."""

    def __init__(
        self,
        spec: Union[HostStagedSpec, Mapping[str, Any]],
        dag: Dict[str, Any],
        *,
        device: Any = "cpu",
        weights: Optional[Mapping[str, Any]] = None,
        run_slice_fn: Optional[Callable[[Dict[str, Any], int, int], Dict[str, Any]]] = None,
    ) -> None:
        self.spec = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
        self.dag = dag
        self.device = device
        self._weights = dict(weights or {})
        self._run_slice_fn = run_slice_fn
        self.transit = _HostTransitStage(use_pinned=Device.parse(str(device)).kind != "cpu") if not self.spec.pinned else None
        self._validate_ops()

    def _validate_ops(self) -> None:
        ops = self.dag.get("ops") or {}
        for uid in self.spec.op_uids:
            op = ops.get(uid)
            if op is None:
                raise RuntimeError(f"ZERO FALLBACK: HostStagedSplitter missing op {uid!r} in DAG")
            op_type = str(op.get("op_type") or "")
            if _op_class_of(op_type) < 0:
                ref = HostStagedRefusal(uid, op_type, self.spec.peak_device_bytes, 0, f"refused op '{_canonical_op(op_type)}'")
                raise RuntimeError(ref.message())

    def _device_weights(self, weights: Mapping[str, Any]) -> Dict[str, Any]:
        return {k: to_device(v, str(self.device)) if isinstance(v, Tensor) else v for k, v in weights.items()}

    def run(self, inputs: Mapping[str, Any], *, weights: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Run the host-staged stretch, returning outputs in host RAM."""
        w_map = dict(self._weights)
        if weights:
            w_map.update(weights)
        if self.spec.op_class == 1:
            return self._run_class1(inputs, w_map)
        if self.spec.op_class == 2:
            return self._run_class2(inputs, w_map)
        if self.spec.op_class == 3:
            return self._run_class3(inputs, w_map)
        raise RuntimeError(f"ZERO FALLBACK: unknown HostStagedSpec.op_class={self.spec.op_class}")

    def _run_class1(self, inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        ops = self.dag["ops"]
        dev_w = self._device_weights(weights)
        first_name = _canonical_op(str(ops[self.spec.op_uids[0]].get("op_type") or ""))
        if len(self.spec.op_uids) == 1 and first_name in _CLASS1_ATTN:
            return self._run_sdpa(ops[self.spec.op_uids[0]], inputs, dev_w)
        if len(self.spec.op_uids) == 1 and self.spec.col_slices > 1 and first_name in _CLASS1_LINEAR:
            return self._run_col_split_linear(ops[self.spec.op_uids[0]], inputs, weights)
        host_outs: Dict[str, Tensor] = {}
        total = self._infer_total(inputs)
        step = max(1, self.spec.slice_len)
        for start in range(0, total, step):
            cur = min(step, total - start)
            env = self._build_slice_env(inputs, start, cur)
            slice_out = self._run_slice_fn(env, start, cur) if self._run_slice_fn else self._eval_chain_on_device(env, dev_w, cur, total)
            for tid in self.spec.host_output_tids:
                part = slice_out[tid]
                if tid not in host_outs:
                    out_sh = list(part.shape)
                    ax = self.spec.split_axis + len(out_sh) if self.spec.split_axis < 0 else self.spec.split_axis
                    out_sh[ax] = total
                    host_outs[tid] = _alloc_host(out_sh, part.dtype, self.spec.pinned)
                _write_slice_host(host_outs[tid], part, self.spec.split_axis, start, cur, self.transit)
            env = slice_out = None
        return host_outs

    def _run_sdpa(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        q_full = _resolve_arg(tids[0], inputs, dev_w)
        k_dev = to_device(_resolve_arg(tids[1], inputs, dev_w), str(self.device))
        v_dev = to_device(_resolve_arg(tids[2], inputs, dev_w), str(self.device))
        mask_full = _resolve_arg(tids[3], inputs, dev_w) if len(tids) > 3 else None
        attrs = op.get("attrs") or op.get("attributes") or {}
        axis = self.spec.split_axis if self.spec.split_axis >= 0 else len(q_full.shape) + self.spec.split_axis
        total = int(q_full.shape[axis])
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for start in range(0, total, step):
            cur = min(step, total - start)
            q_k = _stage_input(_slice_along(q_full, axis, start, cur), self.device, self.transit)
            m_k = None
            if isinstance(mask_full, Tensor):
                m_slice = _slice_along(mask_full, axis, start, cur) if len(mask_full.shape) == len(q_full.shape) else mask_full
                m_k = _stage_input(m_slice, self.device, self.transit)
            part = NNF.scaled_dot_product_attention(q_k, k_dev, v_dev, attn_mask=m_k, is_causal=bool(attrs.get("is_causal", False)))
            if host_out is None:
                out_sh = list(part.shape)
                out_sh[axis] = total
                host_out = _alloc_host(out_sh, part.dtype, self.spec.pinned)
            _write_slice_host(host_out, part, axis, start, cur, self.transit)
            del q_k, m_k, part
        return {self.spec.host_output_tids[0]: host_out}

    def _run_col_split_linear(self, op: Mapping[str, Any], inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        x_full = _resolve_arg(tids[0], inputs, weights)
        w_full = _resolve_arg(tids[1], inputs, weights)
        b_full = _resolve_arg(tids[2], inputs, weights) if len(tids) > 2 else None
        total_m = int(x_full.shape[self.spec.split_axis])
        out_n = int(w_full.shape[0])
        col_step = (out_n + self.spec.col_slices - 1) // self.spec.col_slices
        row_step = max(1, self.spec.slice_len)
        out_sh = list(x_full.shape)
        out_sh[-1] = out_n
        host_out = _alloc_host(out_sh, x_full.dtype, self.spec.pinned)
        for c0 in range(0, out_n, col_step):
            c1 = min(out_n, c0 + col_step)
            w_c = to_device(w_full.narrow(0, c0, c1 - c0).contiguous(), str(self.device))
            b_c = to_device(b_full.narrow(0, c0, c1 - c0).contiguous(), str(self.device)) if isinstance(b_full, Tensor) else None
            for r0 in range(0, total_m, row_step):
                rc = min(row_step, total_m - r0)
                x_r = _stage_input(_slice_along(x_full, self.spec.split_axis, r0, rc), self.device, self.transit)
                y_rc = NNF.linear(x_r, w_c, b_c)
                dst_row = host_out.narrow(self.spec.split_axis, r0, rc).narrow(len(out_sh) - 1, c0, c1 - c0)
                if self.transit is not None:
                    self.transit.copy_from_device(y_rc, dst_row)
                else:
                    dst_row.copy_(y_rc)
                del x_r, y_rc
            del w_c, b_c
        return {self.spec.host_output_tids[0]: host_out}

    def _infer_total(self, inputs: Mapping[str, Any]) -> int:
        for tid in self.spec.sliced_input_tids:
            t = _resolve_arg(tid, inputs, {})
            if isinstance(t, Tensor):
                ax = self.spec.split_axis + len(t.shape) if self.spec.split_axis < 0 else self.spec.split_axis
                if 0 <= ax < len(t.shape) and int(t.shape[ax]) > 1:
                    return int(t.shape[ax])
        return int(self.spec.total_extent)

    def _build_slice_env(self, inputs: Mapping[str, Any], start: int, cur: int) -> Dict[str, Any]:
        env: Dict[str, Any] = {}
        sliced = set(self.spec.sliced_input_tids)
        for k, v in inputs.items():
            if isinstance(v, Tensor) and (k in sliced or f"input::{k}" in sliced):
                env[k] = _stage_input(_slice_along(v, self.spec.split_axis, start, cur), self.device, self.transit)
            elif isinstance(v, Tensor):
                env[k] = to_device(v, str(self.device))
            else:
                env[k] = v
        return env

    def _eval_chain_on_device(self, env: Dict[str, Any], dev_w: Mapping[str, Any], cur: int, total: int) -> Dict[str, Any]:
        ops = self.dag["ops"]
        for uid in self.spec.op_uids:
            op = ops[uid]
            res = _eval_class1_op(op, env, dev_w, cur, total)
            outs = _op_output_tids(op)
            if isinstance(res, tuple):
                for tid, val in zip(outs, res):
                    env[tid] = val
            elif outs:
                env[outs[0]] = res
        return env

    def _run_class2(self, inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        ops = self.dag["ops"]
        dev_w = self._device_weights(weights)
        uids = self.spec.op_uids
        if len(uids) == 2 and _canonical_op(str(ops[uids[0]].get("op_type") or "")) in _CLASS2_UPSAMPLE:
            return self._run_upsample_conv(ops[uids[0]], ops[uids[1]], inputs, dev_w)
        if len(uids) == 1 and _canonical_op(str(ops[uids[0]].get("op_type") or "")) in _CLASS2_CONV:
            return self._run_single_conv(ops[uids[0]], inputs, dev_w)
        raise RuntimeError(f"ZERO FALLBACK: unsupported Class 2 pattern {uids}")

    def _run_single_conv(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        x_full = _resolve_arg(tids[0], inputs, dev_w)
        w_dev = _resolve_arg(tids[1], inputs, dev_w)
        b_dev = _resolve_arg(tids[2], inputs, dev_w) if len(tids) > 2 else None
        attrs = op.get("attrs") or op.get("attributes") or {}
        sp_dims = len(x_full.shape) - 2
        stride = tuple(_axis_param(attrs.get("stride", 1), i, 1) for i in range(sp_dims))
        padding = tuple(_axis_param(attrs.get("padding", 0), i, 0) for i in range(sp_dims))
        dilation = tuple(_axis_param(attrs.get("dilation", 1), i, 1) for i in range(sp_dims))
        groups = int(attrs.get("groups", 1))
        ax = self.spec.split_axis
        sp_i = ax - 2
        k_sp = int(w_dev.shape[ax])
        in_len = int(x_full.shape[ax])
        out_len = (in_len + 2 * padding[sp_i] - dilation[sp_i] * (k_sp - 1) - 1) // stride[sp_i] + 1
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            i0, i1, pl, pr = _conv_input_window(o0, o1, in_len, k_sp, stride[sp_i], padding[sp_i], dilation[sp_i])
            x_k = _stage_input(x_full.narrow(ax, i0, i1 - i0).contiguous(), self.device, self.transit)
            y_k = _run_conv_nd(x_k, w_dev, b_dev, sp_dims, stride, padding, dilation, groups, sp_i, pl, pr)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.dtype, self.spec.pinned)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_upsample_conv(
        self, up_op: Mapping[str, Any], conv_op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]
    ) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(up_op)[0], inputs, dev_w)
        up_attrs = up_op.get("attrs") or up_op.get("attributes") or {}
        c_tids = _op_input_tids(conv_op)
        w_dev = _resolve_arg(c_tids[1], inputs, dev_w)
        b_dev = _resolve_arg(c_tids[2], inputs, dev_w) if len(c_tids) > 2 else None
        c_attrs = conv_op.get("attrs") or conv_op.get("attributes") or {}
        sp_dims = len(x_full.shape) - 2
        scale = tuple(int(_axis_param(up_attrs.get("scale_factor", 2), i, 2)) for i in range(sp_dims))
        mode = str(up_attrs.get("mode", "nearest"))
        stride = tuple(_axis_param(c_attrs.get("stride", 1), i, 1) for i in range(sp_dims))
        padding = tuple(_axis_param(c_attrs.get("padding", 0), i, 0) for i in range(sp_dims))
        dilation = tuple(_axis_param(c_attrs.get("dilation", 1), i, 1) for i in range(sp_dims))
        groups = int(c_attrs.get("groups", 1))
        ax = self.spec.split_axis
        sp_i = ax - 2
        s_sp = scale[sp_i]
        up_len = int(x_full.shape[ax]) * s_sp
        k_sp = int(w_dev.shape[ax])
        out_len = (up_len + 2 * padding[sp_i] - dilation[sp_i] * (k_sp - 1) - 1) // stride[sp_i] + 1
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            u0, u1, pl, pr = _conv_input_window(o0, o1, up_len, k_sp, stride[sp_i], padding[sp_i], dilation[sp_i])
            i0 = u0 // s_sp
            i1 = min(int(x_full.shape[ax]), (u1 + s_sp - 1) // s_sp)
            x_k = _stage_input(x_full.narrow(ax, i0, i1 - i0).contiguous(), self.device, self.transit)
            up_k = NNF.interpolate(x_k, scale_factor=tuple(float(s) for s in scale), mode=mode)
            up_k = up_k.narrow(ax, u0 - i0 * s_sp, u1 - u0)
            y_k = _run_conv_nd(up_k, w_dev, b_dev, sp_dims, stride, padding, dilation, groups, sp_i, pl, pr)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.dtype, self.spec.pinned)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del x_k, up_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_class3(self, inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        op = self.dag["ops"][self.spec.op_uids[0]]
        name = _canonical_op(str(op.get("op_type") or ""))
        dev_w = self._device_weights(weights)
        if name in _CLASS3_GN:
            return self._run_group_norm_2pass(op, inputs, dev_w)
        if name in _CLASS3_SOFTMAX:
            return self._run_softmax_2pass(op, inputs, dev_w)
        if name in _CLASS3_RED:
            return self._run_reduction(name, op, inputs, dev_w)
        raise RuntimeError(f"ZERO FALLBACK: unsupported Class 3 op {name}")

    def _run_group_norm_2pass(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        x_full = _resolve_arg(tids[0], inputs, dev_w)
        w_dev = _resolve_arg(tids[1], inputs, dev_w) if len(tids) > 1 else None
        b_dev = _resolve_arg(tids[2], inputs, dev_w) if len(tids) > 2 else None
        attrs = op.get("attrs") or op.get("attributes") or {}
        groups = int(attrs.get("num_groups", attrs.get("group", 1)))
        eps = float(attrs.get("eps", 1e-5))
        ax = self.spec.split_axis
        total = int(x_full.shape[ax])
        step = max(1, self.spec.slice_len)

        def _gen():
            for s in range(0, total, step):
                yield _stage_input(x_full.narrow(ax, s, min(step, total - s)).contiguous(), self.device, self.transit)

        mean, rstd = norm_statistics_of_slices(_gen(), groups, eps)
        host_out = _alloc_host(x_full.shape, x_full.dtype, self.spec.pinned)
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit)
            y_k, _, _ = group_norm_apply(x_k, w_dev, b_dev, groups, mean, rstd)
            _write_slice_host(host_out, _cast_dtype(y_k, x_full.dtype), ax, s, cur, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_softmax_2pass(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(op)[0], inputs, dev_w)
        ax = self.spec.split_axis + len(x_full.shape) if self.spec.split_axis < 0 else self.spec.split_axis
        total = int(x_full.shape[ax])
        step = max(1, self.spec.slice_len)
        m_acc: Optional[Tensor] = None
        l_acc: Optional[Tensor] = None
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _cast_dtype(_stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit), _FP32)
            m_k = NF.amax(x_k, dim=ax, keepdim=True)
            if m_acc is None:
                m_acc = m_k
                l_acc = NF.sum(NF.exp(NF.sub(x_k, m_acc)), dim=ax, keepdim=True)
            else:
                m_new = NF.maximum(m_acc, m_k)
                l_acc = NF.add(NF.mul(l_acc, NF.exp(NF.sub(m_acc, m_new))), NF.sum(NF.exp(NF.sub(x_k, m_new)), dim=ax, keepdim=True))
                m_acc = m_new
            del x_k, m_k
        host_out = _alloc_host(x_full.shape, x_full.dtype, self.spec.pinned)
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _cast_dtype(_stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit), _FP32)
            y_k = _cast_dtype(NF.div(NF.exp(NF.sub(x_k, m_acc)), l_acc), x_full.dtype)
            _write_slice_host(host_out, y_k, ax, s, cur, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_reduction(self, name: str, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any]) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(op)[0], inputs, dev_w)
        attrs = op.get("attrs") or op.get("attributes") or {}
        keepdim = bool(attrs.get("keepdim", False))
        ax = self.spec.split_axis + len(x_full.shape) if self.spec.split_axis < 0 else self.spec.split_axis
        total = int(x_full.shape[ax])
        step = max(1, self.spec.slice_len)
        acc: Optional[Tensor] = None
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit)
            if name in ("sum", "mean"):
                part = NF.sum(_cast_dtype(x_k, _FP32), dim=ax, keepdim=keepdim)
                acc = part if acc is None else NF.add(acc, part)
            elif name == "amax":
                part = NF.amax(x_k, dim=ax, keepdim=keepdim)
                acc = part if acc is None else NF.maximum(acc, part)
            else:
                part = NF.neg(NF.amax(NF.neg(x_k), dim=ax, keepdim=keepdim))
                acc = part if acc is None else NF.minimum(acc, part)
            del x_k, part
        if name == "mean":
            acc = NF.div(acc, float(total))
        res = _cast_dtype(acc, x_full.dtype)
        host_out = _alloc_host(res.shape, res.dtype, self.spec.pinned)
        if self.transit is not None:
            self.transit.copy_from_device(res, host_out)
        else:
            host_out.copy_(res)
        return {self.spec.host_output_tids[0]: host_out}


class HostStagedPiece:
    """Streamed piece executed via `HostStagedSplitter`, exposing `ChunkedPiece`'s surface (zero torch)."""

    def __init__(
        self,
        dag: Dict[str, Any],
        holder: Any,
        spec: Union[HostStagedSpec, Mapping[str, Any]],
        make_executor: Optional[Callable[[Dict[str, Any], Any], Any]] = None,
    ) -> None:
        self._full = dag
        self._holder = holder
        self._spec = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
        self._make = make_executor
        self._protected: Set[str] = set()
        self._last_run: Dict[str, Any] = {}
        self._op_interceptors: Dict[str, Any] = {}
        self._uid_interceptors: Dict[str, Any] = {}
        self._loaded: bool = False

    @property
    def _dag(self) -> Dict[str, Any]:
        return getattr(self._holder, "_dag")

    @property
    def device(self) -> Any:
        return getattr(self._holder, "device", None)

    @property
    def _weights(self) -> Any:
        return getattr(self._holder, "_weights", {})

    @property
    def decoded_constants(self) -> Any:
        return getattr(self._holder, "decoded_constants", None)

    @decoded_constants.setter
    def decoded_constants(self, value: Any) -> None:
        self._holder.decoded_constants = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._holder, name)

    def protect_tensor_id(self, tid: str) -> None:
        self._protected.add(tid)
        self._holder.protect_tensor_id(tid)

    def register_op_interceptors(self, interceptors: Dict[str, Any]) -> None:
        self._op_interceptors.update(interceptors)
        self._holder.register_op_interceptors(interceptors)

    def register_triton_interceptors(self, interceptors: Dict[str, Any]) -> None:
        self._op_interceptors.update(interceptors)
        self._holder.register_triton_interceptors(interceptors)

    def drop_op_interceptors(self, op_types: Any, *, owner: Any = None) -> int:
        for t in op_types:
            self._op_interceptors.pop(t, None)
        return self._holder.drop_op_interceptors(op_types, owner=owner)

    def register_op_uid_interceptors(self, interceptors: Dict[str, Any], groups: Any = (), planned: Any = ()) -> None:
        self._uid_interceptors.update(interceptors)
        self._holder.register_op_uid_interceptors(interceptors, groups=groups, planned=planned)

    def drop_op_uid_interceptors(self, op_uids: Any) -> int:
        for u in op_uids:
            self._uid_interceptors.pop(u, None)
        return self._holder.drop_op_uid_interceptors(op_uids)

    def load_weights(self, nbx_path: str, component: str, *args: Any, **kwargs: Any) -> None:
        self._holder.load_weights(nbx_path, component, *args, **kwargs)
        self._loaded = True

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        if keep_compiled and isinstance(self._holder, GraphExecutor):
            self._holder.unload_weights(keep_compiled=True)
        else:
            self._holder.unload_weights()

    def reload_from_source_graph(self) -> None:
        if hasattr(self._holder, "reload_from_source_graph"):
            self._holder.reload_from_source_graph()

    def sliced_input_names(self) -> Set[str]:
        return {t[7:] if t.startswith("input::") else t for t in self._spec.sliced_input_tids}

    def tensors_of_last_run(self, tids: Sequence[str]) -> Dict[str, Any]:
        wanted = set(tids)
        return {k: v for k, v in self._last_run.items() if k in wanted}

    def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        splitter = HostStagedSplitter(self._spec, self._dag, device=self.device or "cpu", weights=self._weights)
        outs = splitter.run(feed)
        self._last_run = dict(outs)
        meta = (self._dag or {}).get("tensors") or {}
        return {output_key(meta.get(tid), tid): val for tid, val in outs.items()}
