"""Host-staged operation splitter (rung 3) for the Triton branch (NBXTensor-native, zero torch).

Streams activations slice-by-slice between host RAM and device memory while holding
chain weights once on device. Uses exclusively `Tensor.empty_host(..., pinned=...)`,
`to_host(pinned=...)`, `to_device(device)` and `Tensor.copy_` (never `.to("cpu")`,
never `torch`, never `nbxtensor._impl`). Supports real NeuroBrix TensorDAGs (`param::`,
`buffer::`, `constant::`, wrapped `attributes` via `op_arguments`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from nbxtensor import Device, Tensor, device as _nbx_device
from nbxtensor.dtype import parse_dtype
import nbxtensor.functional as NF
import nbxtensor.nn.functional as NNF

from neurobrix.core.runtime.graph_executor import GraphExecutor, output_key
from neurobrix.core.runtime.op_arguments import op_argument, optional_argument
from neurobrix.triton.strategies.tiled_norm import group_norm_apply, norm_statistics_of_slices
from neurobrix.triton.strategies.value_parking import to_device, to_host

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
_REFUSED_OPS: frozenset = frozenset({"sort", "argsort", "topk", "cumsum", "cumprod", "upsample_trilinear3d"})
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
    "upsample_linear1d", "upsample_bilinear2d", "interpolate",
})
_CLASS2_PAD: frozenset = frozenset({"replication_pad1d", "replication_pad2d", "replication_pad3d", "constant_pad_nd", "pad"})
_CLASS2_OPS: frozenset = _CLASS2_CONV | _CLASS2_UPSAMPLE | _CLASS2_PAD
_CLASS3_GN: frozenset = frozenset({"native_group_norm", "group_norm"})
_CLASS3_RED: frozenset = frozenset({"sum", "mean", "amax", "amin"})
_CLASS3_SOFTMAX: frozenset = frozenset({"softmax", "_softmax"})
_CLASS3_OPS: frozenset = _CLASS3_GN | _CLASS3_RED | _CLASS3_SOFTMAX
_FP32 = parse_dtype("float32")
_SCALAR_TYPE_MAP: Dict[int, str] = {
    0: "uint8", 1: "int8", 2: "int16", 3: "int32", 4: "int64",
    5: "float16", 6: "float32", 7: "float64", 11: "bool", 15: "bfloat16",
}


def _canonical_op(op_type: str) -> str:
    """Normalize an ATen op string to its base op name."""
    s = str(op_type or "").strip()
    if s.startswith("aten::"):
        s = s[6:]
    elif s.startswith("aten."):
        s = s[5:]
    return s.split(".", 1)[0] if "." in s else s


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


def _ops_map(dag: Mapping[str, Any]) -> Dict[str, Any]:
    """Return `{op_uid: op_dict}` whether `dag['ops']` is a dict or a list."""
    raw = dag.get("ops") or {}
    if isinstance(raw, dict):
        return raw
    return {str(o["op_uid"]): o for o in raw if isinstance(o, dict) and "op_uid" in o}


def _op_attrs(op: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the op's attributes dict (`attributes` preferred over `attrs`)."""
    raw = op.get("attributes")
    if isinstance(raw, dict) and raw:
        return raw
    alt = op.get("attrs")
    return alt if isinstance(alt, dict) else {}


def _is_weight_tid(tid: str, dag: Mapping[str, Any]) -> bool:
    """Return True if `tid` is a parameter, buffer, or constant in `dag`."""
    if tid.startswith(("param::", "buffer::", "constant::", "weight::")):
        return True
    if tid in (dag.get("weight_tensor_ids") or ()):
        return True
    meta = (dag.get("tensors") or {}).get(tid)
    if isinstance(meta, dict):
        return bool(meta.get("is_parameter") or meta.get("is_buffer") or meta.get("is_constant"))
    return False


def _strip_tid_prefix(tid: str) -> str:
    """Strip NeuroBrix tensor-id namespace prefix."""
    for pref in ("input::", "param::", "buffer::", "constant::", "weight::"):
        if tid.startswith(pref):
            return tid[len(pref):]
    return tid


def _parse_nbx_dtype(raw: Any) -> Any:
    """Parse a dtype spec (DType, string like 'torch.float16'/'float16', or ATen ScalarType int)."""
    if isinstance(raw, int) and raw in _SCALAR_TYPE_MAP:
        return parse_dtype(_SCALAR_TYPE_MAP[raw])
    if isinstance(raw, str):
        key = raw[6:] if raw.startswith("torch.") else raw
        return parse_dtype(key)
    return parse_dtype(raw)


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
            "op_uid": self.op_uid, "op_type": self.op_type,
            "required_bytes": int(self.required_bytes), "budget_bytes": int(self.budget_bytes),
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
            "first_op": self.first_op, "last_op": self.last_op, "op_uids": list(self.op_uids),
            "op_class": int(self.op_class), "split_axis": int(self.split_axis),
            "num_slices": int(self.num_slices), "slice_len": int(self.slice_len),
            "total_extent": int(self.total_extent), "halo": int(self.halo),
            "two_pass": bool(self.two_pass), "pinned": bool(self.pinned),
            "col_slices": int(self.col_slices), "weight_bytes": int(self.weight_bytes),
            "peak_device_bytes": int(self.peak_device_bytes), "in_host_bytes": int(self.in_host_bytes),
            "out_host_bytes": int(self.out_host_bytes), "h2d_bytes": int(self.h2d_bytes),
            "d2h_bytes": int(self.d2h_bytes), "widen": float(self.widen),
            "noncontig_bytes": int(self.noncontig_bytes),
            "sliced_input_tids": list(self.sliced_input_tids),
            "host_output_tids": list(self.host_output_tids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HostStagedSpec":
        return cls(
            first_op=str(data["first_op"]), last_op=str(data["last_op"]),
            op_uids=list(data.get("op_uids") or []), op_class=int(data["op_class"]),
            split_axis=int(data["split_axis"]), num_slices=int(data["num_slices"]),
            slice_len=int(data["slice_len"]), total_extent=int(data["total_extent"]),
            halo=int(data.get("halo", 0)), two_pass=bool(data.get("two_pass", False)),
            pinned=bool(data.get("pinned", True)), col_slices=int(data.get("col_slices", 1)),
            weight_bytes=int(data.get("weight_bytes", 0)),
            peak_device_bytes=int(data.get("peak_device_bytes", 0)),
            in_host_bytes=int(data.get("in_host_bytes", 0)),
            out_host_bytes=int(data.get("out_host_bytes", 0)),
            h2d_bytes=int(data.get("h2d_bytes", 0)), d2h_bytes=int(data.get("d2h_bytes", 0)),
            widen=float(data.get("widen", 1.0)), noncontig_bytes=int(data.get("noncontig_bytes", 0)),
            sliced_input_tids=list(data.get("sliced_input_tids") or []),
            host_output_tids=list(data.get("host_output_tids") or []),
        )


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
    """Return byte size of `tid` from `shapes` and `widths`, refusing missing width."""
    sh = shapes.get(tid)
    if not sh:
        return 0
    if tid not in widths:
        raise RuntimeError(f"ZERO FALLBACK: missing dtype width for tensor {tid!r}")
    elems = 1
    for d in sh:
        elems *= max(1, int(d))
    return elems * int(widths[tid])


def _axis_param(val: Any, idx: int) -> int:
    """Read an int or sequence parameter at spatial index `idx`."""
    if isinstance(val, (list, tuple)):
        return int(val[idx] if idx < len(val) else val[-1])
    return int(val)


def _conv_params(op: Mapping[str, Any], sp_dims: int, w_shape: Optional[Sequence[int]]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]:
    """Read `(kernel, stride, padding, dilation, groups)` for a conv op, refusing transposed or missing args."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = _op_attrs(op)
    is_aten_conv = name in ("convolution", "_convolution")
    if is_aten_conv and bool(optional_argument(attrs, "transposed", 6)):
        raise RuntimeError(f"ZERO FALLBACK: transposed convolution is not supported in HostStagedSplitter ({op.get('op_uid')})")
    stride_raw = op_argument(attrs, "stride", 3, op=name)
    pad_raw = op_argument(attrs, "padding", 4, op=name)
    dil_raw = op_argument(attrs, "dilation", 5, op=name)
    grp_raw = optional_argument(attrs, "groups", 8 if is_aten_conv else 6)
    groups = int(grp_raw) if grp_raw is not None else 1
    if w_shape is not None and len(w_shape) >= 2 + sp_dims:
        kernel = tuple(int(w_shape[2 + i]) for i in range(sp_dims))
    else:
        k_raw = op_argument(attrs, "kernel_size", None, op=name)
        kernel = tuple(_axis_param(k_raw, i) for i in range(sp_dims))
    stride = tuple(_axis_param(stride_raw, i) for i in range(sp_dims))
    padding = tuple(_axis_param(pad_raw, i) for i in range(sp_dims))
    dilation = tuple(_axis_param(dil_raw, i) for i in range(sp_dims))
    return kernel, stride, padding, dilation, groups


def _upsample_mode(name: str, attrs: Mapping[str, Any]) -> str:
    """Resolve interpolation mode from ATen op name or mandatory `mode` attribute."""
    if name.startswith("upsample_nearest"):
        return "nearest"
    if name == "upsample_linear1d":
        return "linear"
    if name == "upsample_bilinear2d":
        return "bilinear"
    mode = str(op_argument(attrs, "mode", None, op=name))
    if mode == "trilinear":
        raise RuntimeError("ZERO FALLBACK: trilinear interpolate is not supported in nbxtensor")
    return mode


def can_split_host_staged(
    op_type: str,
    op_spec: Optional[Mapping[str, Any]] = None,
    shapes: Optional[Mapping[str, Sequence[int]]] = None,
) -> bool:
    """Return True if `op_type` can be executed under host-staged slicing (Triton branch)."""
    if _op_class_of(op_type) < 0:
        return False
    name = _canonical_op(op_type)
    attrs = _op_attrs(op_spec) if op_spec else {}
    if name in ("convolution", "_convolution") and bool(optional_argument(attrs, "transposed", 6)):
        return False
    if name == "interpolate" and optional_argument(attrs, "mode", None) == "trilinear":
        return False
    if shapes and op_spec:
        tids = _op_input_tids(op_spec)
        first_sh = shapes.get(tids[0]) if tids else None
        if first_sh is not None and len(first_sh) == 0:
            return False
        if name in _CLASS3_GN and first_sh is not None and len(first_sh) < 3:
            return False
    return True


def price_host_staged_split(spec: Union[HostStagedSpec, Mapping[str, Any]]) -> Dict[str, Any]:
    """Return the pricing dictionary Prism consumes for a `HostStagedSpec`."""
    sp = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
    return {
        "peak_device_bytes": int(sp.peak_device_bytes), "in_host_bytes": int(sp.in_host_bytes),
        "out_host_bytes": int(sp.out_host_bytes), "h2d_bytes": int(sp.h2d_bytes),
        "d2h_bytes": int(sp.d2h_bytes), "widen": float(sp.widen),
        "noncontig_bytes": int(sp.noncontig_bytes), "num_slices": int(sp.num_slices),
        "slice_len": int(sp.slice_len), "halo": int(sp.halo), "two_pass": bool(sp.two_pass),
        "sliced_input_tids": list(sp.sliced_input_tids), "host_output_tids": list(sp.host_output_tids),
    }


def _choose_axis_and_extent(
    op: Mapping[str, Any],
    op_cls: int,
    shapes: Mapping[str, Sequence[int]],
) -> Tuple[int, int]:
    """Choose the split axis and total extent for the first compute op of a stretch."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = _op_attrs(op)
    out_tids, in_tids = _op_output_tids(op), _op_input_tids(op)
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
        if len(sh) < 3:
            return -1, 0
        ax = max(range(2, len(sh)), key=lambda i: sh[i])
        return ax, sh[ax]
    if name in ("batch_norm", "native_batch_norm"):
        if sh[0] > 1:
            return 0, sh[0]
        if len(sh) >= 3:
            ax = max(range(2, len(sh)), key=lambda i: sh[i])
            return ax, sh[ax]
        return -1, 0
    if name in _CLASS3_RED or name in _CLASS3_SOFTMAX:
        dim = optional_argument(attrs, "dim", 1)
        if dim is None:
            dim = optional_argument(attrs, "dims", 1)
        if isinstance(dim, (list, tuple)):
            if len(dim) != 1:
                return -1, 0
            dim = dim[0]
        if dim is None:
            return -1, 0
        ax = int(dim) + len(sh) if int(dim) < 0 else int(dim)
        return (ax, sh[ax]) if 0 <= ax < len(sh) else (-1, 0)
    if len(sh) >= 3 and sh[0] == 1:
        return 1, sh[1]
    return 0, sh[0]


def _compute_halo(op: Mapping[str, Any], split_axis: int, shapes: Mapping[str, Sequence[int]]) -> int:
    """Compute local halo along `split_axis` for a Class 2 op using weight shape."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = _op_attrs(op)
    if name in _CLASS2_CONV:
        in_tids = _op_input_tids(op)
        w_sh = shapes.get(in_tids[1]) if len(in_tids) > 1 else None
        sp_dims = max(1, (len(w_sh) - 2) if w_sh else (split_axis - 1))
        kernel, _st, _pad, dilation, _grp = _conv_params(op, sp_dims, w_sh)
        sp_i = max(0, split_axis - 2)
        return max(0, (kernel[sp_i] - 1) * dilation[sp_i])
    if name in _CLASS2_UPSAMPLE:
        mode = _upsample_mode(name, attrs)
        return 0 if mode == "nearest" else 1
    if name in _CLASS2_PAD:
        pad = optional_argument(attrs, "pad", 1) or ()
        sp_i = max(0, split_axis - 2)
        in_sh = shapes.get(_op_input_tids(op)[0]) if _op_input_tids(op) else ()
        sp_dims = max(1, len(in_sh) - 2)
        rev = (sp_dims - 1 - sp_i) * 2
        if rev + 1 < len(pad):
            return int(pad[rev]) + int(pad[rev + 1])
    return 0


def _stretch_io_tids(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
    split_axis: int,
    shapes: Mapping[str, Sequence[int]],
) -> Tuple[List[str], List[str], List[str]]:
    """Return `(sliced_inputs, unsliced_fixed_inputs, external_outputs)` of `chain_uids`."""
    produced: Set[str] = set()
    sliced_in: List[str] = []
    fixed_in: List[str] = []
    seen: Set[str] = set()
    for uid in chain_uids:
        op = ops[uid]
        name = _canonical_op(str(op.get("op_type") or ""))
        for pos, tid in enumerate(_op_input_tids(op)):
            if tid in produced or _is_weight_tid(tid, dag) or tid in seen:
                continue
            seen.add(tid)
            if name in _CLASS1_ATTN and pos in (1, 2):
                fixed_in.append(tid)
                continue
            if name in ("mm", "matmul", "bmm") and pos == 1 and split_axis == len(shapes.get(tid) or ()) - 2:
                fixed_in.append(tid)
                continue
            if name in ("addmm", "baddbmm") and pos == 2 and split_axis == len(shapes.get(tid) or ()) - 2:
                fixed_in.append(tid)
                continue
            sliced_in.append(tid)
        for tid in _op_output_tids(op):
            produced.add(tid)
    return sliced_in, fixed_in, _op_output_tids(ops[chain_uids[-1]])


def _has_external_consumer(
    op_outs: Sequence[str], chain_end_idx: int, order: Sequence[str], ops: Mapping[str, Any], dag: Mapping[str, Any]
) -> bool:
    """Return True if any tensor in `op_outs` is a DAG output or read after `chain_end_idx`."""
    out_set = set(op_outs)
    if out_set & set(dag.get("output_tensor_ids") or ()):
        return True
    for idx in range(chain_end_idx + 1, len(order)):
        if out_set & set(_op_input_tids(ops[order[idx]])):
            return True
    return False


def _can_extend_chain(
    base_cls: int,
    prev_op: Mapping[str, Any],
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
    next_name = _canonical_op(next_type)
    if base_cls == 1:
        if next_cls == 0:
            outs = _op_output_tids(next_op)
            sh = shapes.get(outs[0]) if outs else None
            return sh is not None and split_axis < len(sh) and int(sh[split_axis]) == total_extent
        if next_cls != 1 or next_name in _CLASS1_ATTN:
            return False
        outs = _op_output_tids(next_op)
        sh = shapes.get(outs[0]) if outs else None
        return sh is None or (split_axis < len(sh) and int(sh[split_axis]) == total_extent)
    if base_cls == 2:
        prev_name = _canonical_op(str(prev_op.get("op_type") or ""))
        return prev_name in (_CLASS2_UPSAMPLE | _CLASS2_PAD) and next_name in _CLASS2_CONV
    return False


def _slice_device_peak(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    total_extent: int,
    slice_len: int,
    halo: int,
) -> int:
    """Estimate peak device activation bytes for one slice (excluding weights already in w_total)."""
    ratio = min(1.0, float(slice_len + halo) / max(1, total_extent))
    peak = 0
    for uid in chain_uids:
        op = ops[uid]
        in_b = sum(_span_bytes(t, shapes, widths) for t in _op_input_tids(op) if not _is_weight_tid(t, dag))
        out_b = sum(_span_bytes(t, shapes, widths) for t in _op_output_tids(op))
        peak = max(peak, int(math.ceil((in_b + out_b) * ratio)))
    return max(peak, 1)


def _find_min_slices(
    chain_uids: Sequence[str],
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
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
        peak = _slice_device_peak(chain_uids, ops, dag, shapes, widths, total_extent, sl, halo)
        if peak <= avail_bytes:
            return k, sl, peak
    return None


def _extend_chain(
    order: Sequence[str],
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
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
    halo = _compute_halo(ops[uid0], split_axis, shapes)
    for idx in range(first_idx + 1, min(len(order), max_end_idx + 1)):
        if _has_external_consumer(_op_output_tids(ops[chain[-1]]), idx, order, ops, dag):
            break
        uid = order[idx]
        op = ops[uid]
        if not _can_extend_chain(eff_cls, ops[chain[-1]], op, split_axis, total_extent, shapes):
            break
        w_next = int(weight_bytes_of(uid))
        h_next = halo + _compute_halo(op, split_axis, shapes)
        if _find_min_slices(chain + [uid], ops, dag, shapes, widths, total_extent, h_next, budget_bytes - (w_total + w_next)) is None:
            break
        chain.append(uid)
        w_total += w_next
        halo = h_next
    return chain, w_total, halo


def _try_col_split(
    chain: Sequence[str],
    type0: str,
    w_total: int,
    fixed_bytes: int,
    ops: Mapping[str, Any],
    dag: Mapping[str, Any],
    shapes: Mapping[str, Sequence[int]],
    widths: Mapping[str, int],
    total_extent: int,
    halo: int,
    budget_bytes: int,
) -> Tuple[Optional[Tuple[int, int, int]], int, int]:
    """Try secondary N-column split for single linear/mm/addmm/matmul when weights approach budget."""
    if len(chain) != 1 or _canonical_op(type0) not in ("linear", "mm", "addmm", "matmul") or w_total <= 0:
        return None, 1, w_total
    for cs in (2, 4, 8, 16):
        w_cs = (w_total + cs - 1) // cs
        fit = _find_min_slices(chain, ops, dag, shapes, widths, total_extent, halo, budget_bytes - w_cs - fixed_bytes)
        if fit is not None:
            return fit, cs, w_cs
    return None, 1, w_total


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
    order, ops = dag.get("execution_order") or [], _ops_map(dag)
    uid0 = order[first_idx]
    op0 = ops[uid0]
    type0 = str(op0.get("op_type") or "")
    cls0 = _op_class_of(type0)
    if cls0 < 0 or not can_split_host_staged(type0, op0, shapes):
        req = int(weight_bytes_of(uid0)) + sum(_span_bytes(t, shapes, widths) for t in _op_input_tids(op0) + _op_output_tids(op0) if not _is_weight_tid(t, dag))
        return HostStagedRefusal(uid0, type0, req, int(budget_bytes), f"unsupported or refused op '{_canonical_op(type0)}'")
    compute_idx = first_idx
    while compute_idx <= min(len(order) - 1, max_end_idx) and _op_class_of(str(ops[order[compute_idx]].get("op_type") or "")) == 0:
        compute_idx += 1
    if compute_idx > min(len(order) - 1, max_end_idx):
        return HostStagedRefusal(uid0, type0, 0, int(budget_bytes), "pure view chain cannot be host-staged alone")
    comp_op = ops[order[compute_idx]]
    eff_cls = _op_class_of(str(comp_op.get("op_type") or ""))
    if eff_cls < 1:
        return HostStagedRefusal(order[compute_idx], str(comp_op.get("op_type") or ""), 0, int(budget_bytes), "unsupported compute op after view")
    split_axis, total_extent = _choose_axis_and_extent(comp_op, eff_cls, shapes)
    if split_axis < 0 or total_extent < 1:
        return HostStagedRefusal(order[compute_idx], str(comp_op.get("op_type") or ""), 0, int(budget_bytes), "no valid split axis")
    chain, w_total, halo = _extend_chain(
        order, ops, dag, first_idx, max_end_idx, eff_cls, split_axis, total_extent, shapes, widths, weight_bytes_of, budget_bytes
    )
    sliced_in, fixed_in, ext_out = _stretch_io_tids(chain, ops, dag, split_axis, shapes)
    fixed_bytes = sum(_span_bytes(t, shapes, widths) for t in fixed_in)
    fit = _find_min_slices(chain, ops, dag, shapes, widths, total_extent, halo, budget_bytes - w_total - fixed_bytes)
    col_slices = 1
    if fit is None:
        fit, col_slices, w_total = _try_col_split(chain, type0, w_total, fixed_bytes, ops, dag, shapes, widths, total_extent, halo, budget_bytes)
    if fit is None:
        min_peak = _slice_device_peak(chain, ops, dag, shapes, widths, total_extent, 1, halo)
        return HostStagedRefusal(uid0, type0, w_total + fixed_bytes + min_peak, int(budget_bytes), "exceeds budget even at slice_len=1")
    num_slices, slice_len, slice_peak = fit
    in_b = sum(_span_bytes(t, shapes, widths) for t in sliced_in)
    out_b = sum(_span_bytes(t, shapes, widths) for t in ext_out)
    two_pass = eff_cls == 3 and _canonical_op(str(comp_op.get("op_type") or "")) in (_CLASS3_GN | _CLASS3_SOFTMAX)
    return HostStagedSpec(
        first_op=chain[0], last_op=chain[-1], op_uids=chain, op_class=eff_cls,
        split_axis=split_axis, num_slices=num_slices, slice_len=slice_len, total_extent=total_extent,
        halo=halo, two_pass=two_pass, pinned=bool(pinned), col_slices=col_slices,
        weight_bytes=w_total, peak_device_bytes=w_total + fixed_bytes + slice_peak,
        in_host_bytes=in_b, out_host_bytes=out_b,
        h2d_bytes=int(math.ceil(in_b * (1.0 + halo / max(1, total_extent)))) * (2 if two_pass else 1) + fixed_bytes,
        d2h_bytes=out_b, widen=1.0 + (halo / max(1, slice_len)) if halo > 0 else 1.0,
        noncontig_bytes=0 if split_axis == 0 else slice_peak,
        sliced_input_tids=sliced_in, host_output_tids=ext_out,
    )


class _HostTransitStage:
    """Reusable pinned host transit staging for pageable (`pinned=False`) slabs."""

    def __init__(self, *, use_pinned: bool = True) -> None:
        self._bufs: Dict[Any, Tensor] = {}
        self._use_pinned = bool(use_pinned) and _nbx_device.available()
        self.allocations: int = 0
        self.buffer_bytes: int = 0

    def _ensure(self, numel: int, nbx_dt: Any, elem_bytes: int) -> Tensor:
        cur = self._bufs.get(nbx_dt)
        if cur is None or int(cur.shape[0]) < numel:
            cur = Tensor.empty_host((numel,), nbx_dt, pinned=self._use_pinned)
            self._bufs[nbx_dt] = cur
            self.allocations += 1
            self.buffer_bytes = max(self.buffer_bytes, numel * elem_bytes)
        return cur.narrow(0, 0, numel)

    def stage_to_device(self, host_slice: Tensor, device: Any) -> Tensor:
        contig = host_slice.contiguous()
        numel = math.prod(int(d) for d in contig.shape) if contig.shape else 1
        buf = self._ensure(numel, contig.nbx_dtype, contig.element_size()).reshape(contig.shape)
        buf.copy_(contig)
        return to_device(buf, str(device))

    def copy_from_device(self, dev_slice: Tensor, host_dst: Tensor) -> None:
        contig = dev_slice.contiguous()
        numel = math.prod(int(d) for d in contig.shape) if contig.shape else 1
        buf = self._ensure(numel, contig.nbx_dtype, contig.element_size()).reshape(contig.shape)
        buf.copy_(contig)
        host_dst.copy_(buf)


def _alloc_host(shape: Sequence[int], nbx_dt: Any, pinned: bool, device: Any = "cpu") -> Tensor:
    """Allocate a host Tensor via `Tensor.empty_host`, guarding `pinned` on GPU availability."""
    pin = bool(pinned) and _nbx_device.available() and Device.parse(str(device)).kind != "cpu"
    return Tensor.empty_host(tuple(int(d) for d in shape), nbx_dt, pinned=pin)


def _slice_along(t: Tensor, axis: int, start: int, length: int, ref_ndim: Optional[int] = None) -> Tensor:
    """Slice `t` along right-aligned `axis` if present and non-broadcast; return as-is if broadcast."""
    ndim = len(t.shape)
    base_ndim = ref_ndim if ref_ndim is not None else ndim
    ax = axis + base_ndim if axis < 0 else axis
    local_ax = ax - (base_ndim - ndim)
    if local_ax < 0 or local_ax >= ndim or int(t.shape[local_ax]) == 1:
        return t
    return t.narrow(local_ax, start, length).contiguous()


def _write_slice_host(
    dst: Tensor, src_dev: Tensor, axis: int, start: int, length: int, transit: Optional[_HostTransitStage]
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


def _resolve_arg(
    ref: Any,
    env: Mapping[str, Any],
    weights: Mapping[str, Any],
    constants: Mapping[str, Any],
    tensors_meta: Mapping[str, Any],
) -> Any:
    """Resolve a DAG tensor ID against `env`, `weights`, and `constants`, refusing unresolved IDs."""
    if not isinstance(ref, str):
        return ref
    if ref in env:
        return env[ref]
    if ref in weights:
        return weights[ref]
    if ref in constants:
        return constants[ref]
    short = _strip_tid_prefix(ref)
    if short in env:
        return env[short]
    if short in weights:
        return weights[short]
    if short in constants:
        return constants[short]
    meta = tensors_meta.get(ref)
    if isinstance(meta, dict):
        wname = meta.get("weight_name") or meta.get("input_name")
        if wname and wname in weights:
            return weights[wname]
        if wname and wname in env:
            return env[wname]
    raise RuntimeError(f"ZERO FALLBACK: unresolved tensor reference {ref!r} in HostStagedSplitter")


def _cast_dtype(x: Tensor, nbx_dt: Any) -> Tensor:
    """Cast `x` to `nbx_dt` without calling `.to(device)`."""
    if x.nbx_dtype == nbx_dt:
        return x
    return x.to(nbx_dt)


def _eval_view_op(
    name: str, args: List[Any], attrs: Mapping[str, Any], cur_len: int, total: int, split_axis: int
) -> Tensor:
    """Evaluate any pure view op on a slice; raises on unsupported view (ZERO FALLBACK)."""
    x = args[0]
    ndim = len(x.shape)
    if name in ("alias", "detach"):
        return x
    if name in ("view", "reshape", "_unsafe_view"):
        raw = list(optional_argument(attrs, "shape", 1) or optional_argument(attrs, "size", 1) or (args[1] if len(args) > 1 else ()))
        if not raw:
            raise RuntimeError(f"ZERO FALLBACK: {name} missing target shape")
        ax = split_axis + len(raw) if split_axis < 0 else split_axis
        out_sh = [int(d) for d in raw]
        if 0 <= ax < len(out_sh) and out_sh[ax] == total:
            out_sh[ax] = cur_len
        elif -1 not in out_sh and total != cur_len:
            prod = math.prod(abs(d) for d in out_sh)
            if prod > 0 and math.prod(int(d) for d in x.shape) != prod:
                out_sh[0] = -1
        return x.reshape(tuple(out_sh))
    if name == "unsqueeze":
        dim = int(op_argument(attrs, "dim", 1, op=name))
        sh = list(x.shape)
        sh.insert(dim + ndim + 1 if dim < 0 else dim, 1)
        return x.reshape(tuple(sh))
    if name == "squeeze":
        dim = optional_argument(attrs, "dim", 1)
        sh = list(x.shape)
        if dim is None:
            sh = [d for d in sh if d != 1]
        else:
            ax = int(dim) + ndim if int(dim) < 0 else int(dim)
            if sh[ax] == 1:
                sh.pop(ax)
        return x.reshape(tuple(sh))
    if name == "transpose":
        d0 = int(op_argument(attrs, "dim0", 1, op=name))
        d1 = int(op_argument(attrs, "dim1", 2, op=name))
        d0, d1 = (d0 + ndim if d0 < 0 else d0), (d1 + ndim if d1 < 0 else d1)
        dims = list(range(ndim))
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return NF.permute(x, tuple(dims))
    if name == "t":
        return NF.permute(x, (1, 0)) if ndim == 2 else x
    if name == "permute":
        return NF.permute(x, tuple(int(d) for d in op_argument(attrs, "dims", 1, op=name)))
    return _eval_slice_or_flatten_view(name, x, ndim, attrs, cur_len, total, split_axis)


def _eval_slice_or_flatten_view(
    name: str, x: Tensor, ndim: int, attrs: Mapping[str, Any], cur_len: int, total: int, split_axis: int
) -> Tensor:
    """Evaluate slice, narrow, select, flatten, unflatten, and expand views on a Triton Tensor."""
    if name == "narrow":
        return x.narrow(int(op_argument(attrs, "dim", 1, op=name)), int(op_argument(attrs, "start", 2, op=name)), int(op_argument(attrs, "length", 3, op=name)))
    if name == "slice":
        dim = int(optional_argument(attrs, "dim", 1) or 0)
        dim = dim + ndim if dim < 0 else dim
        st = int(optional_argument(attrs, "start", 2) or 0)
        en = optional_argument(attrs, "end", 3)
        en_i = int(x.shape[dim]) if en is None else min(int(en), int(x.shape[dim]))
        return x.narrow(dim, st, max(0, en_i - st))
    if name == "select":
        dim = int(op_argument(attrs, "dim", 1, op=name))
        dim = dim + ndim if dim < 0 else dim
        idx = int(op_argument(attrs, "index", 2, op=name))
        return x.narrow(dim, idx, 1).contiguous().reshape(tuple(int(d) for i, d in enumerate(x.shape) if i != dim))
    if name == "flatten":
        sd = int(optional_argument(attrs, "start_dim", 1) or 0)
        ed = optional_argument(attrs, "end_dim", 2)
        sd = sd + ndim if sd < 0 else sd
        ed_i = ndim - 1 if ed is None else (int(ed) + ndim if int(ed) < 0 else int(ed))
        sh = list(x.shape[:sd]) + [math.prod(int(d) for d in x.shape[sd:ed_i + 1])] + list(x.shape[ed_i + 1:])
        return x.reshape(tuple(sh))
    if name == "unflatten":
        dim = int(op_argument(attrs, "dim", 1, op=name))
        dim = dim + ndim if dim < 0 else dim
        szs = [int(d) for d in op_argument(attrs, "sizes", 2, op=name)]
        return x.reshape(tuple(list(x.shape[:dim]) + szs + list(x.shape[dim + 1:])))
    if name == "expand":
        sizes = [int(d) for d in op_argument(attrs, "size", 1, op=name)]
        ax = split_axis + len(sizes) if split_axis < 0 else split_axis
        if 0 <= ax < len(sizes) and sizes[ax] == total:
            sizes[ax] = cur_len
        return x.expand(tuple(sizes))
    raise RuntimeError(f"ZERO FALLBACK: unsupported view op {name!r} in HostStagedSplitter")


def _eval_class1_op(
    op: Mapping[str, Any],
    env: Mapping[str, Any],
    weights: Mapping[str, Any],
    constants: Mapping[str, Any],
    tensors_meta: Mapping[str, Any],
    cur_len: int,
    total: int,
    split_axis: int,
) -> Any:
    """Evaluate one Class 1 or pure-view op on a device slice (100% nbxtensor)."""
    name = _canonical_op(str(op.get("op_type") or ""))
    attrs = _op_attrs(op)
    args = [_resolve_arg(t, env, weights, constants, tensors_meta) for t in _op_input_tids(op)]
    if name in _PURE_VIEWS:
        return _eval_view_op(name, args, attrs, cur_len, total, split_axis)
    if name == "linear":
        return NNF.linear(args[0], args[1], args[2] if len(args) > 2 else None)
    if name in ("mm", "bmm", "matmul"):
        return getattr(NF, name)(args[0], args[1])
    if name in ("addmm", "baddbmm"):
        beta = optional_argument(attrs, "beta", 3)
        alpha = optional_argument(attrs, "alpha", 4)
        return getattr(NF, name)(args[0], args[1], args[2], beta=1 if beta is None else beta, alpha=1 if alpha is None else alpha)
    if name == "gelu":
        approx = optional_argument(attrs, "approximate", 1) or "none"
        return NNF.gelu(args[0], approximate=str(approx))
    if name in ("silu", "relu", "sigmoid", "tanh"):
        return getattr(NNF, name)(args[0])
    if name in ("neg", "abs", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "erf"):
        return getattr(NF, name)(args[0])
    if name == "clamp":
        return NF.clamp(args[0], min=optional_argument(attrs, "min", 1), max=optional_argument(attrs, "max", 2))
    if name in ("add", "sub"):
        rhs = args[1] if len(args) > 1 else op_argument(attrs, "other", 1, op=name)
        alpha = optional_argument(attrs, "alpha", 2)
        return getattr(NF, name)(args[0], rhs, alpha=1 if alpha is None else alpha)
    if name in ("mul", "div", "pow"):
        rhs = args[1] if len(args) > 1 else op_argument(attrs, "other", 1, op=name)
        return getattr(NF, name)(args[0], rhs)
    if name == "where":
        return NF.where(args[0], args[1], args[2])
    return _eval_class1_norm_and_mem(name, op, args, attrs, split_axis)


def _eval_class1_norm_and_mem(name: str, op: Mapping[str, Any], args: List[Any], attrs: Mapping[str, Any], split_axis: int) -> Any:
    """Evaluate Class 1 normalization, memory, and dtype conversion ops (100% nbxtensor)."""
    if name == "rms_norm":
        w = args[1] if len(args) > 1 else None
        eps = float(optional_argument(attrs, "eps", 2) or optional_argument(attrs, "epsilon", None) or 1e-6)
        ns = tuple(optional_argument(attrs, "normalized_shape", None) or (args[0].shape[-1],))
        return NNF.rms_norm(args[0], ns, w, eps=eps)
    if name in ("layer_norm", "native_layer_norm"):
        w, b = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else None)
        ns = tuple(optional_argument(attrs, "normalized_shape", 1) or (args[0].shape[-1],))
        y = NNF.layer_norm(args[0], ns, w, b, float(optional_argument(attrs, "eps", 4) or 1e-5))
        return (y, None, None) if len(_op_output_tids(op)) > 1 else y
    if name in ("batch_norm", "native_batch_norm"):
        w, b, rm, rv = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else None), args[-2], args[-1]
        y = NNF.batch_norm(args[0], rm, rv, w, b, training=False, eps=float(optional_argument(attrs, "eps", 7) or 1e-5))
        return (y, None, None) if len(_op_output_tids(op)) > 1 else y
    if name == "cat":
        dim = int(optional_argument(attrs, "dim", 1) or 0)
        if (dim + len(args[0].shape) if dim < 0 else dim) == split_axis:
            raise RuntimeError("ZERO FALLBACK: aten::cat along split_axis cannot be sliced across inputs")
        return NF.cat(args, dim=dim)
    if name in ("split", "split_with_sizes", "chunk"):
        dim = int(optional_argument(attrs, "dim", 2) or 0)
        if (dim + len(args[0].shape) if dim < 0 else dim) == split_axis:
            raise RuntimeError(f"ZERO FALLBACK: aten::{name} along split_axis is not supported")
        sz = op_argument(attrs, "split_size" if name == "split" else ("split_sizes" if name == "split_with_sizes" else "chunks"), 1, op=name)
        return NF.chunk(args[0], int(sz), dim=dim) if name == "chunk" else NF.split(args[0], sz, dim=dim)
    if name in ("clone", "contiguous"):
        return args[0].contiguous().clone()
    if name == "type_as":
        return _cast_dtype(args[0], args[1].nbx_dtype)
    if name in ("to", "_to_copy", "copy", "cast"):
        dt = optional_argument(attrs, "dtype", 1)
        return _cast_dtype(args[0], _parse_nbx_dtype(dt)) if dt is not None else args[0].clone()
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


def _upsample_slice_exact(
    x_full: Tensor,
    u0: int,
    u1: int,
    ax: int,
    scale: Tuple[float, ...],
    mode: str,
    align_corners: Optional[bool],
    device: Any,
    transit: Optional[_HostTransitStage],
) -> Tensor:
    """Upsample the minimal input window with exact `+-1` halo for linear/bilinear."""
    sp_i = ax - 2
    s_sp = scale[sp_i]
    in_len = int(x_full.shape[ax])
    halo_in = 0 if mode == "nearest" else 1
    i0 = max(0, int(math.floor(u0 / s_sp)) - halo_in)
    i1 = min(in_len, int(math.ceil(u1 / s_sp)) + halo_in)
    x_k = _stage_input(x_full.narrow(ax, i0, i1 - i0).contiguous(), device, transit)
    kw: Dict[str, Any] = {"scale_factor": scale, "mode": mode}
    if mode != "nearest":
        kw["align_corners"] = bool(align_corners) if align_corners is not None else False
    up_k = NNF.interpolate(x_k, **kw)
    del x_k
    local_start = int(round(u0 - i0 * s_sp))
    return up_k.narrow(ax, local_start, u1 - u0).contiguous()


def _upsample_scales(up_op: Mapping[str, Any], x_shape: Sequence[int]) -> Tuple[Tuple[float, ...], str, Optional[bool]]:
    """Extract `(scale_tuple, mode, align_corners)` from an upsample/interpolate op."""
    name = _canonical_op(str(up_op.get("op_type") or ""))
    attrs = _op_attrs(up_op)
    sp_dims = len(x_shape) - 2
    mode = _upsample_mode(name, attrs)
    align_corners = optional_argument(attrs, "align_corners", 2 if mode != "nearest" else None)
    size_raw = optional_argument(attrs, "output_size", 1) or optional_argument(attrs, "size", 1)
    sf_raw = optional_argument(attrs, "scale_factor", None) or optional_argument(attrs, "scales", None)
    if sf_raw is not None:
        scale = tuple(float(_axis_param(sf_raw, i)) if isinstance(sf_raw, (int, float)) else float(sf_raw[i]) for i in range(sp_dims))
    elif size_raw is not None:
        scale = tuple(float(size_raw[i]) / float(x_shape[2 + i]) for i in range(sp_dims))
    else:
        raise RuntimeError(f"ZERO FALLBACK: {name} missing output_size/scale_factor")
    return scale, mode, align_corners


class HostStagedSplitter:
    """Executes a `HostStagedSpec` slice-by-slice between host RAM and device (zero torch)."""

    def __init__(
        self,
        spec: Union[HostStagedSpec, Mapping[str, Any]],
        dag: Dict[str, Any],
        *,
        device: Any = "cpu",
        weights: Optional[Mapping[str, Any]] = None,
        constants: Optional[Mapping[str, Any]] = None,
        run_slice_fn: Optional[Callable[[Dict[str, Any], int, int], Dict[str, Any]]] = None,
    ) -> None:
        self.spec = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
        self.dag = dag
        self.device = device
        self._weights = dict(weights or {})
        self._constants = dict(constants or {})
        self._run_slice_fn = run_slice_fn
        self.transit = _HostTransitStage(use_pinned=Device.parse(str(device)).kind != "cpu") if not self.spec.pinned else None
        self._validate_ops()

    def _validate_ops(self) -> None:
        ops = _ops_map(self.dag)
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

    def _apply_weight_views(self, dev_w: Dict[str, Any], dev_c: Dict[str, Any]) -> None:
        """Evaluate any weight_views (`remake`) prefixed before `spec.op_uids[0]`."""
        order, ops = self.dag.get("execution_order") or [], _ops_map(self.dag)
        if not order or not self.spec.op_uids or self.spec.op_uids[0] not in order:
            return
        first_pos = order.index(self.spec.op_uids[0])
        meta = self.dag.get("tensors") or {}
        for uid in order[:first_pos]:
            op = ops[uid]
            res = _eval_class1_op(op, dev_w, dev_w, dev_c, meta, 1, 1, 0)
            for tid in _op_output_tids(op):
                dev_w[tid] = res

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
        ops, meta = _ops_map(self.dag), self.dag.get("tensors") or {}
        dev_w = self._device_weights(weights)
        dev_c = self._device_weights(self._constants)
        self._apply_weight_views(dev_w, dev_c)
        first_name = _canonical_op(str(ops[self.spec.op_uids[0]].get("op_type") or ""))
        if len(self.spec.op_uids) == 1 and first_name in _CLASS1_ATTN:
            return self._run_sdpa(ops[self.spec.op_uids[0]], inputs, dev_w, dev_c, meta)
        if len(self.spec.op_uids) == 1 and self.spec.col_slices > 1 and first_name in ("linear", "mm", "addmm", "matmul"):
            return self._run_col_split_linear(ops[self.spec.op_uids[0]], inputs, weights, dev_c, meta)
        host_outs: Dict[str, Tensor] = {}
        total, ref_ndim = self._infer_total_and_ndim(inputs, dev_w, dev_c, meta)
        step = max(1, self.spec.slice_len)
        for start in range(0, total, step):
            cur = min(step, total - start)
            env = self._build_slice_env(inputs, start, cur, ref_ndim)
            slice_out = self._run_slice_fn(env, start, cur) if self._run_slice_fn else self._eval_chain_on_device(env, dev_w, dev_c, meta, cur, total)
            for tid in self.spec.host_output_tids:
                part = slice_out[tid]
                if tid not in host_outs:
                    out_sh = list(part.shape)
                    ax = self.spec.split_axis + len(out_sh) if self.spec.split_axis < 0 else self.spec.split_axis
                    out_sh[ax] = total
                    host_outs[tid] = _alloc_host(out_sh, part.nbx_dtype, self.spec.pinned, self.device)
                _write_slice_host(host_outs[tid], part, self.spec.split_axis, start, cur, self.transit)
            env = slice_out = None
        return host_outs

    def _run_sdpa(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        q_full = _resolve_arg(tids[0], inputs, dev_w, dev_c, meta)
        k_dev = to_device(_resolve_arg(tids[1], inputs, dev_w, dev_c, meta), str(self.device))
        v_dev = to_device(_resolve_arg(tids[2], inputs, dev_w, dev_c, meta), str(self.device))
        mask_full = _resolve_arg(tids[3], inputs, dev_w, dev_c, meta) if len(tids) > 3 else None
        attrs = _op_attrs(op)
        is_causal = bool(optional_argument(attrs, "is_causal", 5) or False)
        scale = optional_argument(attrs, "scale", 6)
        axis = self.spec.split_axis if self.spec.split_axis >= 0 else len(q_full.shape) + self.spec.split_axis
        total, sk = int(q_full.shape[axis]), int(k_dev.shape[-2])
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for start in range(0, total, step):
            cur = min(step, total - start)
            q_k = _stage_input(_slice_along(q_full, axis, start, cur, len(q_full.shape)), self.device, self.transit)
            m_k = self._sdpa_slice_mask(mask_full, is_causal, start, cur, total, sk, q_k)
            part = NNF.scaled_dot_product_attention(q_k, k_dev, v_dev, attn_mask=m_k, is_causal=False, scale=scale)
            if host_out is None:
                out_sh = list(part.shape)
                out_sh[axis] = total
                host_out = _alloc_host(out_sh, part.nbx_dtype, self.spec.pinned, self.device)
            _write_slice_host(host_out, part, axis, start, cur, self.transit)
            del q_k, m_k, part
        return {self.spec.host_output_tids[0]: host_out}

    def _sdpa_slice_mask(
        self, mask_full: Optional[Tensor], is_causal: bool, start: int, cur: int, total: int, sk: int, q_k: Tensor
    ) -> Optional[Tensor]:
        m_k: Optional[Tensor] = None
        if isinstance(mask_full, Tensor):
            ndim_m = len(mask_full.shape)
            m_slice = mask_full.narrow(ndim_m - 2, start, cur).contiguous() if (ndim_m >= 2 and int(mask_full.shape[-2]) == total) else mask_full
            m_k = _stage_input(m_slice, self.device, self.transit)
        if not is_causal:
            return m_k
        rows = np.arange(start, start + cur, dtype=np.int64)[:, None]
        cols = np.arange(sk, dtype=np.int64)[None, :]
        causal_np = (cols <= rows)
        if m_k is None:
            return to_device(Tensor.from_numpy(causal_np, device="cpu"), str(self.device))
        if m_k.nbx_dtype == parse_dtype("bool"):
            c_t = to_device(Tensor.from_numpy(causal_np, device="cpu"), str(self.device))
            return NF.logical_and(m_k, c_t)
        add_np = np.where(causal_np, 0.0, -1e9).astype(np.float32)
        c_add = _cast_dtype(to_device(Tensor.from_numpy(add_np, device="cpu"), str(self.device)), m_k.nbx_dtype)
        return NF.add(m_k, c_add)

    def _run_col_split_linear(self, op: Mapping[str, Any], inputs: Mapping[str, Any], weights: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        name = _canonical_op(str(op.get("op_type") or ""))
        tids = _op_input_tids(op)
        if name == "addmm":
            b_full, x_full, w_full = _resolve_arg(tids[0], inputs, weights, dev_c, meta), _resolve_arg(tids[1], inputs, weights, dev_c, meta), _resolve_arg(tids[2], inputs, weights, dev_c, meta)
            transposed_w = False
        elif name in ("mm", "matmul"):
            x_full, w_full, b_full, transposed_w = _resolve_arg(tids[0], inputs, weights, dev_c, meta), _resolve_arg(tids[1], inputs, weights, dev_c, meta), None, False
        else:
            x_full, w_full = _resolve_arg(tids[0], inputs, weights, dev_c, meta), _resolve_arg(tids[1], inputs, weights, dev_c, meta)
            b_full = _resolve_arg(tids[2], inputs, weights, dev_c, meta) if len(tids) > 2 else None
            transposed_w = True
        total_m = int(x_full.shape[self.spec.split_axis])
        out_n = int(w_full.shape[0] if transposed_w else w_full.shape[-1])
        col_step = (out_n + self.spec.col_slices - 1) // self.spec.col_slices
        row_step = max(1, self.spec.slice_len)
        out_sh = list(x_full.shape)
        out_sh[-1] = out_n
        host_out = _alloc_host(out_sh, x_full.nbx_dtype, self.spec.pinned, self.device)
        for c0 in range(0, out_n, col_step):
            c1 = min(out_n, c0 + col_step)
            w_slice = w_full.narrow(0, c0, c1 - c0) if transposed_w else w_full.narrow(len(w_full.shape) - 1, c0, c1 - c0)
            w_c = to_device(w_slice.contiguous(), str(self.device))
            b_c = to_device(b_full.narrow(len(b_full.shape) - 1, c0, c1 - c0).contiguous(), str(self.device)) if isinstance(b_full, Tensor) else None
            for r0 in range(0, total_m, row_step):
                rc = min(row_step, total_m - r0)
                x_r = _stage_input(_slice_along(x_full, self.spec.split_axis, r0, rc, len(x_full.shape)), self.device, self.transit)
                y_rc = NNF.linear(x_r, w_c, b_c) if transposed_w else (NF.addmm(b_c, x_r, w_c) if name == "addmm" else NF.matmul(x_r, w_c))
                dst_row = host_out.narrow(self.spec.split_axis, r0, rc).narrow(len(out_sh) - 1, c0, c1 - c0)
                if self.transit is not None:
                    self.transit.copy_from_device(y_rc, dst_row)
                else:
                    dst_row.copy_(y_rc)
                del x_r, y_rc
            del w_c, b_c
        return {self.spec.host_output_tids[0]: host_out}

    def _infer_total_and_ndim(self, inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Tuple[int, int]:
        tensors = [t for tid in self.spec.sliced_input_tids for t in (_resolve_arg(tid, inputs, dev_w, dev_c, meta),) if isinstance(t, Tensor)]
        max_ndim = max((len(t.shape) for t in tensors), default=0)
        ax = self.spec.split_axis + max_ndim if self.spec.split_axis < 0 else self.spec.split_axis
        for t in tensors:
            loc = ax - (max_ndim - len(t.shape))
            if 0 <= loc < len(t.shape) and int(t.shape[loc]) > 1:
                return int(t.shape[loc]), max_ndim
        return int(self.spec.total_extent), max_ndim

    def _build_slice_env(self, inputs: Mapping[str, Any], start: int, cur: int, ref_ndim: int) -> Dict[str, Any]:
        env: Dict[str, Any] = {}
        sliced = set(self.spec.sliced_input_tids) | {_strip_tid_prefix(t) for t in self.spec.sliced_input_tids}
        for k, v in inputs.items():
            if isinstance(v, Tensor) and (k in sliced or f"input::{k}" in sliced):
                env[k] = _stage_input(_slice_along(v, self.spec.split_axis, start, cur, ref_ndim), self.device, self.transit)
            elif isinstance(v, Tensor):
                env[k] = to_device(v, str(self.device))
            else:
                env[k] = v
        return env

    def _eval_chain_on_device(
        self, env: Dict[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any], cur: int, total: int
    ) -> Dict[str, Any]:
        ops = _ops_map(self.dag)
        keep_outs = set(self.spec.host_output_tids)
        last_use: Dict[str, int] = {}
        for idx, uid in enumerate(self.spec.op_uids):
            for tid in _op_input_tids(ops[uid]):
                last_use[tid] = idx
        for idx, uid in enumerate(self.spec.op_uids):
            op = ops[uid]
            res = _eval_class1_op(op, env, dev_w, dev_c, meta, cur, total, self.spec.split_axis)
            outs = _op_output_tids(op)
            if isinstance(res, tuple):
                for tid, val in zip(outs, res):
                    env[tid] = val
            elif outs:
                env[outs[0]] = res
            for tid in _op_input_tids(op):
                if last_use.get(tid) == idx and tid in env and tid not in keep_outs:
                    del env[tid]
        return env

    def _run_class2(self, inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        ops, meta = _ops_map(self.dag), self.dag.get("tensors") or {}
        dev_w = self._device_weights(weights)
        dev_c = self._device_weights(self._constants)
        self._apply_weight_views(dev_w, dev_c)
        uids = self.spec.op_uids
        name0 = _canonical_op(str(ops[uids[0]].get("op_type") or ""))
        if len(uids) == 1 and name0 in _CLASS2_CONV:
            return self._run_single_conv(ops[uids[0]], inputs, dev_w, dev_c, meta)
        if len(uids) == 1 and name0 in _CLASS2_UPSAMPLE:
            return self._run_standalone_upsample(ops[uids[0]], inputs, dev_w, dev_c, meta)
        if len(uids) == 2 and name0 in _CLASS2_UPSAMPLE and _canonical_op(str(ops[uids[1]].get("op_type") or "")) in _CLASS2_CONV:
            return self._run_upsample_conv(ops[uids[0]], ops[uids[1]], inputs, dev_w, dev_c, meta)
        if len(uids) == 2 and name0 in _CLASS2_PAD and _canonical_op(str(ops[uids[1]].get("op_type") or "")) in _CLASS2_CONV:
            return self._run_pad_conv(ops[uids[0]], ops[uids[1]], inputs, dev_w, dev_c, meta)
        raise RuntimeError(f"ZERO FALLBACK: unsupported Class 2 pattern {uids}")

    def _run_single_conv(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        tids = _op_input_tids(op)
        x_full = _resolve_arg(tids[0], inputs, dev_w, dev_c, meta)
        w_dev = _resolve_arg(tids[1], inputs, dev_w, dev_c, meta)
        b_dev = _resolve_arg(tids[2], inputs, dev_w, dev_c, meta) if len(tids) > 2 else None
        sp_dims = len(x_full.shape) - 2
        kernel, stride, padding, dilation, groups = _conv_params(op, sp_dims, w_dev.shape)
        ax, sp_i = self.spec.split_axis, self.spec.split_axis - 2
        in_len = int(x_full.shape[ax])
        out_len = (in_len + 2 * padding[sp_i] - dilation[sp_i] * (kernel[sp_i] - 1) - 1) // stride[sp_i] + 1
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            i0, i1, pl, pr = _conv_input_window(o0, o1, in_len, kernel[sp_i], stride[sp_i], padding[sp_i], dilation[sp_i])
            x_k = _stage_input(x_full.narrow(ax, i0, i1 - i0).contiguous(), self.device, self.transit)
            y_k = _run_conv_nd(x_k, w_dev, b_dev, sp_dims, stride, padding, dilation, groups, sp_i, pl, pr)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.nbx_dtype, self.spec.pinned, self.device)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_standalone_upsample(self, up_op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(up_op)[0], inputs, dev_w, dev_c, meta)
        scale, mode, align_corners = _upsample_scales(up_op, x_full.shape)
        ax = self.spec.split_axis
        out_len = int(round(int(x_full.shape[ax]) * scale[ax - 2]))
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            y_k = _upsample_slice_exact(x_full, o0, o1, ax, scale, mode, align_corners, self.device, self.transit)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.nbx_dtype, self.spec.pinned, self.device)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_upsample_conv(
        self, up_op: Mapping[str, Any], conv_op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]
    ) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(up_op)[0], inputs, dev_w, dev_c, meta)
        c_tids = _op_input_tids(conv_op)
        w_dev = _resolve_arg(c_tids[1], inputs, dev_w, dev_c, meta)
        b_dev = _resolve_arg(c_tids[2], inputs, dev_w, dev_c, meta) if len(c_tids) > 2 else None
        sp_dims = len(x_full.shape) - 2
        scale, mode, align_corners = _upsample_scales(up_op, x_full.shape)
        kernel, stride, padding, dilation, groups = _conv_params(conv_op, sp_dims, w_dev.shape)
        ax, sp_i = self.spec.split_axis, self.spec.split_axis - 2
        up_len = int(round(int(x_full.shape[ax]) * scale[sp_i]))
        out_len = (up_len + 2 * padding[sp_i] - dilation[sp_i] * (kernel[sp_i] - 1) - 1) // stride[sp_i] + 1
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            u0, u1, pl, pr = _conv_input_window(o0, o1, up_len, kernel[sp_i], stride[sp_i], padding[sp_i], dilation[sp_i])
            up_k = _upsample_slice_exact(x_full, u0, u1, ax, scale, mode, align_corners, self.device, self.transit)
            y_k = _run_conv_nd(up_k, w_dev, b_dev, sp_dims, stride, padding, dilation, groups, sp_i, pl, pr)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.nbx_dtype, self.spec.pinned, self.device)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del up_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_pad_conv(
        self, pad_op: Mapping[str, Any], conv_op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]
    ) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(pad_op)[0], inputs, dev_w, dev_c, meta)
        pad_name = _canonical_op(str(pad_op.get("op_type") or ""))
        pad_attrs = _op_attrs(pad_op)
        pad_vec = [int(v) for v in op_argument(pad_attrs, "pad", 1, op=pad_name)]
        pad_mode = "replicate" if pad_name.startswith("replication_pad") else str(optional_argument(pad_attrs, "mode", 2) or "constant")
        pad_val = optional_argument(pad_attrs, "value", 2 if pad_name == "constant_pad_nd" else 3)
        c_tids = _op_input_tids(conv_op)
        w_dev, b_dev = _resolve_arg(c_tids[1], inputs, dev_w, dev_c, meta), (_resolve_arg(c_tids[2], inputs, dev_w, dev_c, meta) if len(c_tids) > 2 else None)
        sp_dims = len(x_full.shape) - 2
        kernel, stride, padding, dilation, groups = _conv_params(conv_op, sp_dims, w_dev.shape)
        ax, sp_i = self.spec.split_axis, self.spec.split_axis - 2
        rev = (sp_dims - 1 - sp_i) * 2
        p_left, p_right = (pad_vec[rev], pad_vec[rev + 1]) if rev + 1 < len(pad_vec) else (0, 0)
        padded_len = int(x_full.shape[ax]) + p_left + p_right
        out_len = (padded_len + 2 * padding[sp_i] - dilation[sp_i] * (kernel[sp_i] - 1) - 1) // stride[sp_i] + 1
        step = max(1, self.spec.slice_len)
        host_out: Optional[Tensor] = None
        for o0 in range(0, out_len, step):
            o1 = min(out_len, o0 + step)
            u0, u1, cl, cr = _conv_input_window(o0, o1, padded_len, kernel[sp_i], stride[sp_i], padding[sp_i], dilation[sp_i])
            i0, i1 = max(0, u0 - p_left), min(int(x_full.shape[ax]), u1 - p_left)
            el, er = max(0, p_left - u0), max(0, (u1 - p_left) - int(x_full.shape[ax]))
            x_k = _stage_input(x_full.narrow(ax, i0, max(1, i1 - i0)).contiguous(), self.device, self.transit)
            loc_pad = list(pad_vec)
            if rev + 1 < len(loc_pad):
                loc_pad[rev], loc_pad[rev + 1] = el, er
            x_k = NNF.pad(x_k, tuple(loc_pad), mode=pad_mode, value=0.0 if pad_val is None else float(pad_val))
            y_k = _run_conv_nd(x_k, w_dev, b_dev, sp_dims, stride, padding, dilation, groups, sp_i, cl, cr)
            if host_out is None:
                out_sh = list(y_k.shape)
                out_sh[ax] = out_len
                host_out = _alloc_host(out_sh, y_k.nbx_dtype, self.spec.pinned, self.device)
            _write_slice_host(host_out, y_k, ax, o0, o1 - o0, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_class3(self, inputs: Mapping[str, Any], weights: Mapping[str, Any]) -> Dict[str, Any]:
        ops, meta = _ops_map(self.dag), self.dag.get("tensors") or {}
        op = ops[self.spec.op_uids[0]]
        name = _canonical_op(str(op.get("op_type") or ""))
        dev_w = self._device_weights(weights)
        dev_c = self._device_weights(self._constants)
        self._apply_weight_views(dev_w, dev_c)
        if name in _CLASS3_GN:
            return self._run_group_norm_2pass(op, inputs, dev_w, dev_c, meta)
        if name in _CLASS3_SOFTMAX:
            return self._run_softmax_2pass(op, inputs, dev_w, dev_c, meta)
        if name in _CLASS3_RED:
            return self._run_reduction(name, op, inputs, dev_w, dev_c, meta)
        raise RuntimeError(f"ZERO FALLBACK: unsupported Class 3 op {name}")

    def _run_group_norm_2pass(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        if self.spec.split_axis < 2:
            raise RuntimeError(f"ZERO FALLBACK: group_norm requires split_axis >= 2, got {self.spec.split_axis}")
        tids = _op_input_tids(op)
        x_full = _resolve_arg(tids[0], inputs, dev_w, dev_c, meta)
        w_dev = _resolve_arg(tids[1], inputs, dev_w, dev_c, meta) if len(tids) > 1 else None
        b_dev = _resolve_arg(tids[2], inputs, dev_w, dev_c, meta) if len(tids) > 2 else None
        name, attrs = _canonical_op(str(op.get("op_type") or "")), _op_attrs(op)
        grp_pos = 6 if name == "native_group_norm" else 1
        groups_raw = optional_argument(attrs, "num_groups", grp_pos)
        if groups_raw is None:
            groups_raw = op_argument(attrs, "group", grp_pos, op=name)
        groups = int(groups_raw)
        eps = float(op_argument(attrs, "eps", 7 if name == "native_group_norm" else 4, op=name))
        ax, total, step = self.spec.split_axis, int(x_full.shape[self.spec.split_axis]), max(1, self.spec.slice_len)

        def _gen():
            for s in range(0, total, step):
                yield _stage_input(x_full.narrow(ax, s, min(step, total - s)).contiguous(), self.device, self.transit)

        mean, rstd = norm_statistics_of_slices(_gen(), groups, eps)
        host_out = _alloc_host(x_full.shape, x_full.nbx_dtype, self.spec.pinned, self.device)
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit)
            y_k, _, _ = group_norm_apply(x_k, w_dev, b_dev, groups, mean, rstd)
            _write_slice_host(host_out, _cast_dtype(y_k, x_full.nbx_dtype), ax, s, cur, self.transit)
            del x_k, y_k
        outs = {self.spec.host_output_tids[0]: host_out}
        if len(self.spec.host_output_tids) >= 3:
            pin_s = bool(self.spec.pinned) and _nbx_device.available()
            outs[self.spec.host_output_tids[1]] = to_host(mean, pinned=pin_s)
            outs[self.spec.host_output_tids[2]] = to_host(rstd, pinned=pin_s)
        return outs

    def _run_softmax_2pass(self, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(op)[0], inputs, dev_w, dev_c, meta)
        ax = self.spec.split_axis + len(x_full.shape) if self.spec.split_axis < 0 else self.spec.split_axis
        total, step = int(x_full.shape[ax]), max(1, self.spec.slice_len)
        m_acc: Optional[Tensor] = None
        l_acc: Optional[Tensor] = None
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _cast_dtype(_stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit), _FP32)
            m_k = NF.amax(x_k, dim=ax, keepdim=True)
            if m_acc is None:
                m_acc, l_acc = m_k, NF.sum(NF.exp(NF.sub(x_k, m_k)), dim=ax, keepdim=True)
            else:
                m_new = NF.maximum(m_acc, m_k)
                l_acc = NF.add(NF.mul(l_acc, NF.exp(NF.sub(m_acc, m_new))), NF.sum(NF.exp(NF.sub(x_k, m_new)), dim=ax, keepdim=True))
                m_acc = m_new
            del x_k, m_k
        host_out = _alloc_host(x_full.shape, x_full.nbx_dtype, self.spec.pinned, self.device)
        for s in range(0, total, step):
            cur = min(step, total - s)
            x_k = _cast_dtype(_stage_input(x_full.narrow(ax, s, cur).contiguous(), self.device, self.transit), _FP32)
            y_k = _cast_dtype(NF.div(NF.exp(NF.sub(x_k, m_acc)), l_acc), x_full.nbx_dtype)
            _write_slice_host(host_out, y_k, ax, s, cur, self.transit)
            del x_k, y_k
        return {self.spec.host_output_tids[0]: host_out}

    def _run_reduction(self, name: str, op: Mapping[str, Any], inputs: Mapping[str, Any], dev_w: Mapping[str, Any], dev_c: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        x_full = _resolve_arg(_op_input_tids(op)[0], inputs, dev_w, dev_c, meta)
        attrs = _op_attrs(op)
        keepdim = bool(optional_argument(attrs, "keepdim", 2) or False)
        ax = self.spec.split_axis + len(x_full.shape) if self.spec.split_axis < 0 else self.spec.split_axis
        total, step = int(x_full.shape[ax]), max(1, self.spec.slice_len)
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
                part = NF.min(x_k, dim=ax, keepdim=keepdim)[0]
                acc = part if acc is None else NF.minimum(acc, part)
            del x_k, part
        if name == "mean":
            acc = NF.div(acc, float(total))
        res = _cast_dtype(acc, x_full.nbx_dtype)
        host_out = _alloc_host(res.shape, res.nbx_dtype, self.spec.pinned, self.device)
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
        if name in ("_holder", "_spec") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._holder, name)

    def protect_tensor_id(self, tid: str) -> None:
        self._protected.add(tid)
        self._holder.protect_tensor_id(tid)

    def register_op_interceptors(self, interceptors: Dict[str, Any]) -> None:
        ops = _ops_map(self._dag)
        inside = {(ops.get(u) or {}).get("op_type") for u in self._spec.op_uids}
        hit = sorted(t for t in interceptors if t in inside)
        if hit:
            raise RuntimeError(f"ZERO FALLBACK: host-staged piece refuses op_type interceptor(s) {hit} on {self._spec.first_op}..{self._spec.last_op}")
        self._holder.register_op_interceptors(interceptors)

    def register_triton_interceptors(self, interceptors: Dict[str, Any]) -> None:
        ops = _ops_map(self._dag)
        inside = {(ops.get(u) or {}).get("op_type") for u in self._spec.op_uids}
        hit = sorted(t for t in interceptors if t in inside)
        if hit:
            raise RuntimeError(f"ZERO FALLBACK: host-staged piece refuses triton interceptor(s) {hit} on {self._spec.first_op}..{self._spec.last_op}")
        self._holder.register_triton_interceptors(interceptors)

    def drop_op_interceptors(self, op_types: Any, *, owner: Any = None) -> int:
        drop_fn = getattr(self._holder, "drop_op_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(f"ZERO FALLBACK: host-staged piece holder {type(self._holder).__name__} lacks drop_op_interceptors")
        return drop_fn(op_types, owner=owner)

    def drop_triton_interceptors(self, op_types: Any, *, owner: Any = None) -> int:
        drop_fn = getattr(self._holder, "drop_triton_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(f"ZERO FALLBACK: host-staged piece holder {type(self._holder).__name__} lacks drop_triton_interceptors")
        return drop_fn(op_types, owner=owner)

    def register_op_uid_interceptors(self, interceptors: Dict[str, Any], groups: Any = (), planned: Any = ()) -> None:
        inside = set(self._spec.op_uids)
        hit = sorted(u for u in planned if u in inside and u in interceptors)
        if hit:
            raise RuntimeError(f"ZERO FALLBACK: host-staged piece refuses planned op_uid interceptor(s) {hit[:4]} inside {self._spec.first_op}..{self._spec.last_op}")
        outside = {u: f for u, f in interceptors.items() if u not in inside}
        if outside:
            self._holder.register_op_uid_interceptors(
                outside, groups=[g for g in groups if g and g[0] not in inside],
                planned=[u for u in planned if u in outside],
            )

    def drop_op_uid_interceptors(self, op_uids: Any) -> int:
        inside = set(self._spec.op_uids)
        outside = [u for u in op_uids if u not in inside]
        return self._holder.drop_op_uid_interceptors(outside) if outside else 0

    def load_weights(self, nbx_path: str, component: str, *args: Any, **kwargs: Any) -> None:
        self._holder.load_weights(nbx_path, component, *args, **kwargs)
        self._loaded = True

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        self._last_run = {}
        self._loaded = False
        if keep_compiled and isinstance(self._holder, GraphExecutor):
            self._holder.unload_weights(keep_compiled=True)
        else:
            self._holder.unload_weights()

    def reload_from_source_graph(self) -> None:
        self._last_run = {}
        self._holder.reload_from_source_graph()

    def sliced_input_names(self) -> Set[str]:
        return {_strip_tid_prefix(t) for t in self._spec.sliced_input_tids}

    def tensors_of_last_run(self, tids: Sequence[str]) -> Dict[str, Any]:
        wanted = set(tids)
        return {k: v for k, v in self._last_run.items() if k in wanted}

    def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        bind_fn = getattr(self._holder, "_bind_tied_weights", None)
        if callable(bind_fn):
            bind_fn()
        consts = getattr(self._holder, "decoded_constants", None) or getattr(self._holder, "_constants", None) or {}
        splitter = HostStagedSplitter(
            self._spec, self._dag, device=self.device or "cpu", weights=self._weights, constants=consts
        )
        outs = splitter.run(feed)
        self._last_run = dict(outs)
        meta = (self._dag or {}).get("tensors") or {}
        return {output_key(meta.get(tid), tid): val for tid, val in outs.items()}
