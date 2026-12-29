"""Rotary position specification and graph extraction for KV cache span eviction.

Pure Python + numpy (zero Torch). Extracts `inv_freq` and rotary layout ("half" vs "interleaved")
directly from a component graph and container constants, and provides host-side float32 key
rotation matching `nbxtensor.memory.paged_kv.KeyRotation`.
"""
from __future__ import annotations

import base64
import json
import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.stored_constants import CONSTANTS_FILE

ROTARY_LAYOUTS = ("half", "interleaved")

_PASSTHROUGH_OPS = frozenset({
    "aten::to", "aten::_to_copy", "aten::unsqueeze", "aten::squeeze", "aten::expand",
    "aten::slice", "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::contiguous",
    "aten::repeat", "aten::repeat_interleave", "aten::cat", "aten::index", "aten::index_select",
    "aten::cast", "aten::clone", "aten::permute", "aten::transpose",
})
_UNWRAP_OPS = frozenset({"aten::to", "aten::_to_copy", "aten::contiguous", "aten::clone", "aten::cast"})
_INTERLEAVED_OUTER_OPS = frozenset({"aten::flatten", "aten::reshape", "aten::view", "aten::_unsafe_view"})
_PAIR_SPLIT_OPS = frozenset({"aten::chunk", "aten::split", "aten::split_with_sizes", "aten::tensor_split", "aten::unbind"})
_SLICE_SPLIT_OPS = frozenset({"aten::chunk", "aten::split", "aten::split_with_sizes", "aten::tensor_split"})
_BACKWARD_LAYOUT_OPS = _UNWRAP_OPS | frozenset({
    "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::transpose", "aten::permute",
    "aten::expand", "aten::unsqueeze", "aten::squeeze",
})
_SAFETENSORS_DTYPES = {"F32": "<f4", "F64": "<f8", "F16": "<f2", "BF16": "bfloat16"}
_RECORD_DTYPES = {"float32": "<f4", "float64": "<f8", "float16": "<f2", "bfloat16": "bfloat16"}


def normalize_rotary_layout(layout: str) -> str:
    """Normalize a rotary layout name to one of `ROTARY_LAYOUTS` ("half" or "interleaved")."""
    raw = str(layout).strip().lower()
    if raw == "halves":
        return "half"
    if raw in ROTARY_LAYOUTS:
        return raw
    raise ValueError(f"ZERO FALLBACK: unknown rotary layout {layout!r}; expected one of {ROTARY_LAYOUTS}")


@dataclass(frozen=True)
class RotarySpec:
    """A component's rotary position frequencies and pairing layout for KV cache key re-rotation."""
    inv_freq: np.ndarray
    layout: str
    leading: bool = False
    source: str = ""

    def __post_init__(self) -> None:
        arr = np.asarray(self.inv_freq, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"RotarySpec: inv_freq must be 1D non-empty finite float32, got shape {arr.shape}")
        object.__setattr__(self, "inv_freq", arr.copy())
        object.__setattr__(self, "layout", normalize_rotary_layout(self.layout))
        object.__setattr__(self, "leading", bool(self.leading))
        object.__setattr__(self, "source", str(self.source))

    def nbxtensor_layout(self) -> str:
        """Return the layout spelling expected by `nbxtensor.memory.paged_kv.KeyRotation`."""
        return "halves" if self.layout == "half" else "interleaved"

    def check(self, head_dim: int, where: str = "RotarySpec") -> None:
        """Refuse a head dimension these frequencies do not describe."""
        turned = 2 * int(self.inv_freq.size)
        if turned > int(head_dim) or (turned < int(head_dim) and not self.leading):
            raise ValueError(
                f"ZERO FALLBACK: {where}: {self.inv_freq.size} frequencies turn {turned} values and the "
                f"keys have {head_dim} (a rotary over the first values only is `leading`)"
            )

    def angles(self, shift: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(cos, sin)` in float32 for `shift` positions, one per frequency."""
        a = int(shift) * self.inv_freq.astype(np.float64)
        return np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)

    def turn(self, keys: np.ndarray, shift: int) -> np.ndarray:
        """Rotate host keys `[..., D]` by `shift` positions in float32, returning a new array."""
        n = int(self.inv_freq.size)
        cos, sin = self.angles(shift)
        out = np.array(keys, dtype=np.float32, copy=True)
        if self.layout == "interleaved":
            x_at, y_at = slice(0, 2 * n, 2), slice(1, 2 * n, 2)
        else:
            x_at, y_at = slice(0, n), slice(n, 2 * n)
        x, y = out[..., x_at].copy(), out[..., y_at].copy()
        out[..., x_at] = x * cos - y * sin
        out[..., y_at] = y * cos + x * sin
        return out


def _op_type(op: Mapping[str, Any]) -> str:
    return str(op.get("op_type") or op.get("type") or "")


def _op_inputs(op: Mapping[str, Any]) -> List[str]:
    raw = op.get("input_tensor_ids")
    if raw is None:
        raw = op.get("inputs") or []
    return [x for x in raw if isinstance(x, str)]


def _op_outputs(op: Mapping[str, Any]) -> List[str]:
    raw = op.get("output_tensor_ids")
    if raw is None:
        raw = op.get("outputs") or []
    return [x for x in raw if isinstance(x, str)]


def _op_attrs(op: Mapping[str, Any]) -> Mapping[str, Any]:
    return op.get("attributes") or op.get("params") or {}


def _scalar_arg(op: Mapping[str, Any], name: str, pos: int, default: Any = None) -> Any:
    attrs = _op_attrs(op)
    if name in attrs and attrs[name] is not None:
        return attrs[name]
    args = attrs.get("args")
    if isinstance(args, list) and pos < len(args):
        item = args[pos]
        if isinstance(item, dict) and item.get("type") == "scalar":
            return item.get("value", default)
        if not isinstance(item, dict):
            return item
    return default


def _unwrap_producer(tid: str, producers: Mapping[str, Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    seen = set()
    cur = tid
    while cur in producers and cur not in seen:
        seen.add(cur)
        op = producers[cur]
        if _op_type(op) not in _UNWRAP_OPS:
            return op
        ins = _op_inputs(op)
        if not ins:
            return None
        cur = ins[0]
    return None


def _is_half_pair(hi_tid: str, lo_tid: str, producers: Mapping[str, Mapping[str, Any]]) -> bool:
    hi_op = _unwrap_producer(hi_tid, producers)
    lo_op = _unwrap_producer(lo_tid, producers)
    if hi_op is None or lo_op is None:
        return False
    hi_t, lo_t = _op_type(hi_op), _op_type(lo_op)
    if hi_t == "aten::slice" and lo_t == "aten::slice":
        hi_start = _scalar_arg(hi_op, "start", 2, 0) or 0
        lo_start = _scalar_arg(lo_op, "start", 2, 0) or 0
        hi_step = _scalar_arg(hi_op, "step", 4, 1) or 1
        lo_step = _scalar_arg(lo_op, "step", 4, 1) or 1
        return int(hi_step) == 1 and int(lo_step) == 1 and int(hi_start) > 0 and int(lo_start) == 0
    if hi_op is lo_op and hi_t in _PAIR_SPLIT_OPS:
        return True
    if hi_t == "operator.getitem" and lo_t == "operator.getitem":
        hi_src = _unwrap_producer(_op_inputs(hi_op)[0], producers) if _op_inputs(hi_op) else None
        lo_src = _unwrap_producer(_op_inputs(lo_op)[0], producers) if _op_inputs(lo_op) else None
        return hi_src is not None and hi_src is lo_src and _op_type(hi_src) in _PAIR_SPLIT_OPS
    return False


def _is_interleaved_pair(odd_tid: str, even_tid: str, producers: Mapping[str, Mapping[str, Any]]) -> bool:
    odd_op = _unwrap_producer(odd_tid, producers)
    even_op = _unwrap_producer(even_tid, producers)
    if odd_op is None or even_op is None:
        return False
    odd_t, even_t = _op_type(odd_op), _op_type(even_op)
    if odd_t == "aten::slice" and even_t == "aten::slice":
        odd_start = _scalar_arg(odd_op, "start", 2, 0) or 0
        even_start = _scalar_arg(even_op, "start", 2, 0) or 0
        odd_step = _scalar_arg(odd_op, "step", 4, 1) or 1
        even_step = _scalar_arg(even_op, "step", 4, 1) or 1
        return int(odd_step) == 2 and int(even_step) == 2 and int(odd_start) == 1 and int(even_start) == 0
    if odd_t == "aten::select" and even_t == "aten::select":
        odd_idx = _scalar_arg(odd_op, "index", 2, -1)
        even_idx = _scalar_arg(even_op, "index", 2, -1)
        return int(odd_idx) == 1 and int(even_idx) == 0
    if odd_op is even_op and odd_t in _PAIR_SPLIT_OPS:
        return True
    if odd_t == "operator.getitem" and even_t == "operator.getitem":
        odd_src = _unwrap_producer(_op_inputs(odd_op)[0], producers) if _op_inputs(odd_op) else None
        even_src = _unwrap_producer(_op_inputs(even_op)[0], producers) if _op_inputs(even_op) else None
        return odd_src is not None and odd_src is even_src and _op_type(odd_src) in _PAIR_SPLIT_OPS
    return False


def _classify_rotated_operand(tid: str, producers: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    op = _unwrap_producer(tid, producers)
    if op is None:
        return None
    ot = _op_type(op)
    if ot == "aten::cat":
        ins = _op_inputs(op)
        if len(ins) != 2:
            return None
        neg_op = _unwrap_producer(ins[0], producers)
        if neg_op is not None and _op_type(neg_op) == "aten::neg" and _op_inputs(neg_op):
            if _is_half_pair(_op_inputs(neg_op)[0], ins[1], producers):
                return "half"
        return None
    if ot in _INTERLEAVED_OUTER_OPS and _op_inputs(op):
        stack_op = _unwrap_producer(_op_inputs(op)[0], producers)
        if stack_op is None or _op_type(stack_op) != "aten::stack":
            return None
        ins = _op_inputs(stack_op)
        if len(ins) != 2:
            return None
        neg_op = _unwrap_producer(ins[0], producers)
        if neg_op is not None and _op_type(neg_op) == "aten::neg" and _op_inputs(neg_op):
            if _is_interleaved_pair(_op_inputs(neg_op)[0], ins[1], producers):
                return "interleaved"
    return None


def _build_graph_index(
    ops: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, Mapping[str, Any]], Dict[str, List[Mapping[str, Any]]]]:
    producers: Dict[str, Mapping[str, Any]] = {}
    consumers: Dict[str, List[Mapping[str, Any]]] = {}
    for op in ops.values():
        if not isinstance(op, Mapping):
            continue
        for out_id in _op_outputs(op):
            producers[out_id] = op
        for in_id in _op_inputs(op):
            consumers.setdefault(in_id, []).append(op)
    return producers, consumers


def _mul_rotary_layouts(
    tid: str,
    ins: List[str],
    producers: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    out = []
    for other in ins:
        if other == tid:
            continue
        layout = _classify_rotated_operand(other, producers)
        if layout is not None:
            out.append(layout)
    return out


def _scan_sin_consumers(
    sin_op: Mapping[str, Any],
    producers: Mapping[str, Mapping[str, Any]],
    consumers: Mapping[str, List[Mapping[str, Any]]],
) -> set:
    found = set()
    queue = deque(_op_outputs(sin_op))
    seen = set(queue)
    while queue:
        tid = queue.popleft()
        for cop in consumers.get(tid, ()):
            cot, ins = _op_type(cop), _op_inputs(cop)
            if cot == "custom::rope_fused":
                found.add("half")
                continue
            if cot == "aten::mul" and len(ins) >= 2:
                found.update(_mul_rotary_layouts(tid, ins, producers))
                continue
            if cot not in _PASSTHROUGH_OPS and not (cot == "aten::mul" and len(ins) == 1):
                continue
            fresh = [out_id for out_id in _op_outputs(cop) if out_id not in seen]
            seen.update(fresh)
            queue.extend(fresh)
    return found


def detect_rotary_layout(graph: Mapping[str, Any], *, where: str = "graph.json") -> str:
    """Detect the rotary pairing layout ("half" or "interleaved") structurally from `graph["ops"]`."""
    ops = graph.get("ops") or {}
    producers, consumers = _build_graph_index(ops)
    found = set()
    for op in ops.values():
        if not isinstance(op, Mapping):
            continue
        ot = _op_type(op)
        if ot == "aten::sin":
            found.update(_scan_sin_consumers(op, producers, consumers))
        elif ot == "custom::rope_fused":
            found.add("half")
    if len(found) == 1:
        return next(iter(found))
    if len(found) > 1:
        raise ContractRefusal(f"ZERO FALLBACK: {where}: conflicting rotary layouts detected: {sorted(found)}")
    raise ContractRefusal(f"ZERO FALLBACK: {where}: could not detect rotary layout from graph ops")


def _is_inv_freq_record(tid: str, record: Mapping[str, Any]) -> bool:
    candidates = [str(c) for c in (record.get("weight_name"), record.get("name"), tid) if c]
    for text in candidates:
        leaf = text.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if leaf == "original_inv_freq" or leaf.endswith("_original_inv_freq"):
            return False
    for text in candidates:
        if text == "inv_freq" or text.endswith(".inv_freq") or text.endswith("::inv_freq") or text.endswith("_inv_freq"):
            return True
    return False


def _decode_raw_f32(raw: bytes, np_dt: str) -> np.ndarray:
    if np_dt == "bfloat16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << np.uint32(16)).view("<f4").reshape(-1).copy()
    return np.frombuffer(raw, dtype=np_dt).astype(np.float32).reshape(-1)


def _read_constant_f32(record: Mapping[str, Any], constants_dir: Optional[Path], where: str) -> Optional[np.ndarray]:
    if record.get("constant_inline") is not None:
        dtype_name = str(record.get("dtype") or "float32").replace("torch.", "")
        np_dt = _RECORD_DTYPES.get(dtype_name)
        if np_dt is None:
            raise ContractRefusal(f"ZERO FALLBACK: {where}: unsupported inline inv_freq dtype {dtype_name!r}")
        raw = base64.b64decode(record["constant_inline"])
        return _decode_raw_f32(raw, np_dt)
    key = record.get("constant_key")
    if key:
        if constants_dir is None:
            raise ContractRefusal(
                f"ZERO FALLBACK: {where}: inv_freq tensor has constant_key {key!r} but constants_dir was not provided"
            )
        sf_path = Path(constants_dir) / CONSTANTS_FILE
        if not sf_path.is_file():
            raise ContractRefusal(f"ZERO FALLBACK: {where}: missing {sf_path} for inv_freq constant_key {key!r}")
        with open(sf_path, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len).decode("utf-8"))
            entry = header.get(key)
            if entry is None:
                raise ContractRefusal(f"ZERO FALLBACK: {where}: constant_key {key!r} absent from {sf_path}")
            np_dt = _SAFETENSORS_DTYPES.get(str(entry.get("dtype", "F32")))
            if np_dt is None:
                raise ContractRefusal(f"ZERO FALLBACK: {where}: unsupported inv_freq dtype {entry.get('dtype')!r}")
            start, end = entry["data_offsets"]
            fh.seek(8 + header_len + int(start))
            raw = fh.read(int(end) - int(start))
        return _decode_raw_f32(raw, np_dt)
    return None


def _lm_config_rope_type(lm_config: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not isinstance(lm_config, Mapping):
        return None
    rs = lm_config.get("rope_scaling")
    rp = lm_config.get("rope_parameters")
    for candidate in (
        lm_config.get("rope_type"),
        rs.get("rope_type") if isinstance(rs, Mapping) else None,
        rs.get("type") if isinstance(rs, Mapping) else None,
        rp.get("rope_type") if isinstance(rp, Mapping) else None,
        rp.get("type") if isinstance(rp, Mapping) else None,
    ):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return None


def _lm_config_partial_rotary_factor(lm_config: Optional[Mapping[str, Any]]) -> Any:
    if not isinstance(lm_config, Mapping):
        return None
    for container in (lm_config, lm_config.get("rope_scaling"), lm_config.get("rope_parameters")):
        if isinstance(container, Mapping) and container.get("partial_rotary_factor") is not None:
            return container.get("partial_rotary_factor")
    return None


def _extract_graph_inv_freq(
    tensors: Mapping[str, Any],
    constants_dir: Optional[Path],
    where: str,
) -> Optional[Tuple[np.ndarray, str]]:
    found: List[Tuple[np.ndarray, str]] = []
    for tid, record in tensors.items():
        if not isinstance(record, Mapping) or not _is_inv_freq_record(str(tid), record):
            continue
        arr = _read_constant_f32(record, constants_dir, where)
        if arr is None:
            continue
        label = str(record.get("weight_name") or record.get("name") or tid)
        kind = "graph" if record.get("constant_inline") is not None else "constants"
        found.append((arr, f"{kind}:{label}"))
    if not found:
        return None
    ref_arr, ref_source = found[0]
    for other_arr, other_source in found[1:]:
        if other_arr.shape != ref_arr.shape or not np.array_equal(other_arr, ref_arr):
            raise ContractRefusal(
                f"ZERO FALLBACK: {where}: multiple distinct inv_freq constants in graph "
                f"({ref_source} shape={ref_arr.shape} vs {other_source} shape={other_arr.shape}); "
                f"per-layer rotary targeting is required"
            )
    return ref_arr, ref_source


def _resolve_rot_dim(head_dim: int, lm_config: Optional[Mapping[str, Any]], where: str) -> Tuple[int, Any]:
    prf = _lm_config_partial_rotary_factor(lm_config)
    if prf is None:
        return head_dim, None
    if isinstance(prf, bool) or not isinstance(prf, (int, float)) or not np.isfinite(prf) or not (0.0 < float(prf) <= 1.0):
        raise ContractRefusal(f"ZERO FALLBACK: {where}: invalid partial_rotary_factor={prf!r} in lm_config")
    rot_dim = int(head_dim * float(prf))
    if rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        raise ContractRefusal(
            f"ZERO FALLBACK: {where}: partial_rotary_factor={prf} on head_dim={head_dim} yields invalid rot_dim={rot_dim}"
        )
    return rot_dim, float(prf)


def extract_inv_freq_f32(
    graph: Mapping[str, Any],
    *,
    constants_dir: Optional[Path] = None,
    lm_config: Optional[Mapping[str, Any]] = None,
    kv_entry: Optional[Mapping[str, Any]] = None,
    where: str = "decoder",
) -> Tuple[np.ndarray, str]:
    """Extract 1D float32 `inv_freq` from graph constants or compute it from `lm_config['rope_theta']`."""
    from_graph = _extract_graph_inv_freq(graph.get("tensors") or {}, constants_dir, where)
    if from_graph is not None:
        return from_graph
    rope_type = _lm_config_rope_type(lm_config)
    if rope_type is not None and rope_type.lower() != "default":
        raise ContractRefusal(
            f"ZERO FALLBACK: {where}: lm_config declares non-default rope_type={rope_type!r} "
            f"with no graph inv_freq constant; cannot synthesize unscaled frequencies"
        )
    theta = None if lm_config is None else lm_config.get("rope_theta")
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not np.isfinite(theta) or float(theta) <= 0.0:
        raise ContractRefusal(
            f"ZERO FALLBACK: {where}: no readable inv_freq constant in graph and missing/invalid lm_config['rope_theta']"
        )
    head_dim = kv_entry.get("k_dim") if (kv_entry is not None and kv_entry.get("k_dim") is not None) else (
        None if lm_config is None else lm_config.get("head_dim")
    )
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0 or head_dim % 2 != 0:
        raise ContractRefusal(
            f"ZERO FALLBACK: {where}: missing/invalid even positive head_dim ({head_dim!r}) for rope_theta={theta}"
        )
    rot_dim, prf = _resolve_rot_dim(head_dim, lm_config, where)
    inv_freq = (1.0 / (float(theta) ** (np.arange(0, rot_dim, 2, dtype=np.float64) / float(rot_dim)))).astype(
        np.float32
    )
    if rot_dim < head_dim:
        return inv_freq, f"config:rope_theta={float(theta)},partial_rotary_factor={prf}"
    return inv_freq, f"config:rope_theta={float(theta)}"


def _is_last_dim(op: Mapping[str, Any], tid_for_shape: str, tensors: Mapping[str, Any]) -> bool:
    dim = _scalar_arg(op, "dim", 1, -1)
    if dim is None:
        return True
    try:
        dim_i = int(dim)
    except (TypeError, ValueError):
        return False
    if dim_i == -1:
        return True
    rec = tensors.get(tid_for_shape)
    if isinstance(rec, Mapping):
        shape = rec.get("shape")
        if isinstance(shape, (list, tuple)) and len(shape) > 0:
            return dim_i == len(shape) - 1
    return dim_i >= 3


def _rotated_base_from_operand(tid: str, producers: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    op = _unwrap_producer(tid, producers)
    if op is None:
        return None
    ot = _op_type(op)
    if ot == "aten::cat" and len(_op_inputs(op)) == 2:
        branch_op = _unwrap_producer(_op_inputs(op)[1], producers)
    elif ot in _INTERLEAVED_OUTER_OPS and _op_inputs(op):
        stack_op = _unwrap_producer(_op_inputs(op)[0], producers)
        if stack_op is None or _op_type(stack_op) != "aten::stack" or len(_op_inputs(stack_op)) != 2:
            return None
        branch_op = _unwrap_producer(_op_inputs(stack_op)[1], producers)
    else:
        return None
    if branch_op is None:
        return None
    if _op_type(branch_op) == "operator.getitem" and _op_inputs(branch_op):
        branch_op = _unwrap_producer(_op_inputs(branch_op)[0], producers)
    return _op_inputs(branch_op)[0] if (branch_op is not None and _op_inputs(branch_op)) else None


def _collect_sin_rotary_endpoints(
    sin_op: Mapping[str, Any],
    producers: Mapping[str, Mapping[str, Any]],
    consumers: Mapping[str, List[Mapping[str, Any]]],
) -> Tuple[List[str], List[str]]:
    bases: List[str] = []
    outputs: List[str] = []
    queue = deque(_op_outputs(sin_op))
    seen = set(queue)
    while queue:
        tid = queue.popleft()
        for cop in consumers.get(tid, ()):
            cot, ins = _op_type(cop), _op_inputs(cop)
            if cot == "custom::rope_fused":
                bases.extend(ins[:2])
                outputs.extend(_op_outputs(cop))
                continue
            if cot == "aten::mul" and len(ins) >= 2:
                _record_mul_rotary_endpoints(tid, cop, producers, consumers, bases, outputs)
                continue
            if cot not in _PASSTHROUGH_OPS and not (cot == "aten::mul" and len(ins) == 1):
                continue
            fresh = [out_id for out_id in _op_outputs(cop) if out_id not in seen]
            seen.update(fresh)
            queue.extend(fresh)
    return bases, outputs


def _record_mul_rotary_endpoints(
    sin_tid: str,
    mul_op: Mapping[str, Any],
    producers: Mapping[str, Mapping[str, Any]],
    consumers: Mapping[str, List[Mapping[str, Any]]],
    bases: List[str],
    outputs: List[str],
) -> None:
    matched = False
    for other in _op_inputs(mul_op):
        if other == sin_tid or _classify_rotated_operand(other, producers) is None:
            continue
        matched = True
        base = _rotated_base_from_operand(other, producers)
        if base is not None:
            bases.append(base)
    if not matched:
        return
    for mul_out in _op_outputs(mul_op):
        for add_op in consumers.get(mul_out, ()):
            if _op_type(add_op) == "aten::add":
                outputs.extend(_op_outputs(add_op))


def _check_base_not_trailing(
    base: str,
    producers: Mapping[str, Mapping[str, Any]],
    tensors: Mapping[str, Any],
    where: str,
) -> None:
    cur, seen = base, set()
    while cur in producers and cur not in seen:
        seen.add(cur)
        op = producers[cur]
        ot, ins = _op_type(op), _op_inputs(op)
        if ot in _BACKWARD_LAYOUT_OPS and ins:
            cur = ins[0]
            continue
        if ot == "aten::slice" and ins and _is_last_dim(op, ins[0], tensors):
            start = int(_scalar_arg(op, "start", 2, 0) or 0)
            step = int(_scalar_arg(op, "step", 4, 1) or 1)
            if step == 1 and start > 0:
                raise ContractRefusal(
                    f"ZERO FALLBACK: {where}: partial rotary operates on trailing slice starting at {start}; "
                    f"only leading [0, 2*n) partial rotary is supported"
                )
        elif ot == "operator.getitem" and ins:
            idx = _scalar_arg(op, "index", 1, None)
            idx = _op_attrs(op).get("idx") if idx is None else idx
            src = _unwrap_producer(ins[0], producers)
            src_in = _op_inputs(src)[0] if (src is not None and _op_inputs(src)) else ""
            if idx is not None and int(idx) > 0 and src is not None and _op_type(src) in _SLICE_SPLIT_OPS and _is_last_dim(src, src_in, tensors):
                raise ContractRefusal(
                    f"ZERO FALLBACK: {where}: partial rotary operates on trailing split output index {idx}; "
                    f"only leading [0, 2*n) partial rotary is supported"
                )
        elif ot in _SLICE_SPLIT_OPS:
            outs = _op_outputs(op)
            if cur in outs and outs.index(cur) > 0 and _is_last_dim(op, ins[0] if ins else "", tensors):
                raise ContractRefusal(
                    f"ZERO FALLBACK: {where}: partial rotary operates on trailing split output index {outs.index(cur)}; "
                    f"only leading [0, 2*n) partial rotary is supported"
                )
        return


def _check_output_not_trailing_cat(
    out_tid: str,
    consumers: Mapping[str, List[Mapping[str, Any]]],
    tensors: Mapping[str, Any],
    where: str,
) -> None:
    queue, seen = deque([out_tid]), {out_tid}
    while queue:
        cur = queue.popleft()
        for cop in consumers.get(cur, ()):
            cot, c_ins = _op_type(cop), _op_inputs(cop)
            if cot == "aten::cat" and cur in c_ins and c_ins.index(cur) > 0 and _is_last_dim(cop, cur, tensors):
                raise ContractRefusal(
                    f"ZERO FALLBACK: {where}: partial rotary output is concatenated in trailing position "
                    f"(index {c_ins.index(cur)}); only leading [0, 2*n) partial rotary is supported"
                )
            if cot in _BACKWARD_LAYOUT_OPS:
                fresh = [o for o in _op_outputs(cop) if o not in seen]
                seen.update(fresh)
                queue.extend(fresh)


def _verify_leading_rotary_slice(graph: Mapping[str, Any], *, where: str) -> None:
    """Refuse trailing partial rotary slices (e.g. MLA k_pe at [nope_dim, k_dim)) when `leading` is inferred."""
    ops = graph.get("ops") or {}
    tensors = graph.get("tensors") or {}
    producers, consumers = _build_graph_index(ops)
    rotated_bases: List[str] = []
    rotary_outputs: List[str] = []
    for op in ops.values():
        if not isinstance(op, Mapping):
            continue
        ot = _op_type(op)
        if ot == "custom::rope_fused":
            rotated_bases.extend(_op_inputs(op)[:2])
            rotary_outputs.extend(_op_outputs(op))
        elif ot == "aten::sin":
            b, o = _collect_sin_rotary_endpoints(op, producers, consumers)
            rotated_bases.extend(b)
            rotary_outputs.extend(o)
    for base in rotated_bases:
        _check_base_not_trailing(base, producers, tensors, where)
    for out_tid in rotary_outputs:
        _check_output_not_trailing_cat(out_tid, consumers, tensors, where)


def read_rotary_spec(
    graph: Mapping[str, Any],
    *,
    constants_dir: Optional[Path] = None,
    lm_config: Optional[Mapping[str, Any]] = None,
    kv_entry: Optional[Mapping[str, Any]] = None,
    head_dim: Optional[int] = None,
    where: str = "decoder",
) -> RotarySpec:
    """Build and validate a `RotarySpec` from a component graph and optional constants/config."""
    layout = detect_rotary_layout(graph, where=where)
    inv_freq, source = extract_inv_freq_f32(
        graph, constants_dir=constants_dir, lm_config=lm_config, kv_entry=kv_entry, where=where
    )
    dim = head_dim
    if dim is None and kv_entry is not None:
        dim = kv_entry.get("k_dim")
    if dim is None and lm_config is not None:
        dim = lm_config.get("head_dim")
    leading = bool(dim is not None and 2 * int(inv_freq.size) < int(dim))
    if leading:
        _verify_leading_rotary_slice(graph, where=where)
    spec = RotarySpec(inv_freq=inv_freq, layout=layout, leading=leading, source=source)
    if dim is not None:
        spec.check(int(dim), where=where)
    return spec


__all__ = [
    "ROTARY_LAYOUTS",
    "RotarySpec",
    "detect_rotary_layout",
    "extract_inv_freq_f32",
    "normalize_rotary_layout",
    "read_rotary_spec",
]
