"""PyTorch Kernel Fusion Store — fused ops and DAG-level fusion pass for CompiledSequence."""
from __future__ import annotations

import os
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.dtype.engine import rms_norm_fp32


def _mul_after_act(act: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Multiply a fresh activation buffer by ``up`` with operand-aware promotion and broadcast safety."""
    if act.dtype != up.dtype:
        dt = torch.result_type(act, up)
        if act.dtype != dt:
            act = act.to(dt)
        if up.dtype != dt:
            up = up.to(dt)
    if act.shape == up.shape or torch.broadcast_shapes(act.shape, up.shape) == act.shape:
        return act.mul_(up)
    return act * up


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation: ``silu(gate) * up`` with safe in-place multiply on the fresh activation buffer."""
    return _mul_after_act(F.silu(gate), up)


def fused_geglu(gate: torch.Tensor, up: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """Fused GeGLU activation: ``gelu(gate, approximate=...) * up`` with safe in-place multiply."""
    return _mul_after_act(F.gelu(gate, approximate=approximate), up)


def fused_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm returning ``(normed, updated_residual)``."""
    res = torch.add(x, residual)
    return rms_norm_fp32(res, weight, eps), res


def _is_tensor_tid(tid: Any, tensors: Dict[str, Any]) -> bool:
    return isinstance(tid, str) and tid in tensors


def _add_alpha_is_one(op_data: Dict[str, Any]) -> bool:
    attrs = op_data.get("attributes") or {}
    alpha = attrs.get("alpha")
    if alpha is None:
        alpha = (attrs.get("kwargs") or {}).get("alpha")
    if isinstance(alpha, dict):
        alpha = alpha.get("value")
    if alpha is not None:
        try:
            return float(alpha) == 1.0
        except (TypeError, ValueError):
            return False
    args = attrs.get("args") or op_data.get("args") or []
    if len(args) >= 3:
        a2 = args[2].get("value") if isinstance(args[2], dict) else args[2]
        if a2 is not None:
            try:
                return float(a2) == 1.0
            except (TypeError, ValueError):
                return False
    return True


def _gelu_approximate(op_data: Dict[str, Any]) -> Optional[str]:
    attrs = op_data.get("attributes") or {}
    v = attrs.get("approximate")
    if v is None:
        v = (attrs.get("kwargs") or {}).get("approximate")
    if isinstance(v, dict):
        v = v.get("value")
    if v is None:
        return "none"
    return v if v in ("none", "tanh") else None


def _rms_epsilon(op_data: Dict[str, Any]) -> float:
    attrs = op_data.get("attributes") or {}
    eps = attrs.get("epsilon")
    if eps is None:
        eps = (attrs.get("kwargs") or {}).get("epsilon", 1e-6)
    if isinstance(eps, dict):
        eps = eps.get("value", 1e-6)
    return float(eps)


def _is_pure_fp32_cast(op_data: Dict[str, Any]) -> bool:
    """True when op is a device-preserving ``aten::_to_copy(..., dtype=torch.float32)``."""
    if op_data.get("op_type") != "aten::_to_copy":
        return False
    in_tids = op_data.get("input_tensor_ids") or ()
    out_tids = op_data.get("output_tensor_ids") or ()
    if len(in_tids) != 1 or len(out_tids) != 1:
        return False
    attrs = op_data.get("attributes") or {}
    kwargs = attrs.get("kwargs") or {}
    if "device" in kwargs:
        return False
    dt = kwargs.get("dtype", attrs.get("dtype"))
    if isinstance(dt, dict):
        dt = dt.get("value")
    return dt in ("torch.float32", "float32")


def _build_consumer_maps(
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    consumer_count: Dict[str, int] = {}
    first_consumer_pos: Dict[str, int] = {}
    for pos, uid in enumerate(execution_order):
        op_data = ops_metadata.get(uid)
        if not op_data:
            continue
        for tid in op_data.get("input_tensor_ids") or ():
            if isinstance(tid, str):
                consumer_count[tid] = consumer_count.get(tid, 0) + 1
                if tid not in first_consumer_pos:
                    first_consumer_pos[tid] = pos
    return consumer_count, first_consumer_pos


def _is_mutating_op(op_type: str) -> bool:
    base = op_type.split("::", 1)[-1].split(".", 1)[0]
    return base.endswith("_")


def _has_intervening_mutation(
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
    pos: int,
    c_pos: int,
) -> bool:
    for mid_pos in range(pos + 1, c_pos):
        mid_op = ops_metadata.get(execution_order[mid_pos])
        if mid_op and _is_mutating_op(mid_op.get("op_type", "")):
            return True
    return False


def apply_pytorch_fusion_store(
    dag: Dict[str, Any],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    graph_output_ids: Set[str],
    fp32_op_uids: FrozenSet[str] = frozenset(),
    excluded_op_uids: FrozenSet[str] = frozenset(),
    excluded_op_types: FrozenSet[str] = frozenset(),
) -> Dict[str, int]:
    """Rewrite redundant norm fp32 casts, SwiGLU, GeGLU, and residual+RMSNorm chains in place."""
    counts = {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0}
    if os.environ.get("NBX_DISABLE_FUSION") == "1" or not execution_order:
        return counts
    blocked_uids = fp32_op_uids | excluded_op_uids

    protected: Set[str] = set(graph_output_ids)
    for tid, tmeta in tensors.items():
        if isinstance(tmeta, dict) and tmeta.get("is_output"):
            protected.add(tid)

    consumer_count, first_consumer_pos = _build_consumer_maps(execution_order, ops_metadata)
    cast_drop_uids: Set[str] = set()

    # Step A: Elide single-consumer fp32 aten::_to_copy casts feeding custom::rms_norm so
    # rms_norm_fp32 hits native F.rms_norm and aten::add -> custom::rms_norm is exposed.
    for pos, uid in enumerate(execution_order):
        if uid in blocked_uids:
            continue
        op_data = ops_metadata.get(uid)
        if not op_data or op_data.get("op_type", "") in excluded_op_types or not _is_pure_fp32_cast(op_data):
            continue
        src_tid = op_data["input_tensor_ids"][0]
        out_tid = op_data["output_tensor_ids"][0]
        if not _is_tensor_tid(src_tid, tensors) or not isinstance(out_tid, str) or out_tid in protected:
            continue
        if consumer_count.get(out_tid, 0) != 1:
            continue
        c_pos = first_consumer_pos.get(out_tid)
        if c_pos is None or c_pos <= pos:
            continue
        c_uid = execution_order[c_pos]
        if c_uid in blocked_uids:
            continue
        c_op = ops_metadata.get(c_uid)
        if not c_op or c_op.get("op_type") not in ("custom::rms_norm", "rms_norm"):
            continue
        if c_op.get("op_type", "") in excluded_op_types:
            continue
        if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
            continue
        c_in = c_op.get("input_tensor_ids") or ()
        if len(c_in) != 2 or c_in[0] != out_tid:
            continue
        c_op["input_tensor_ids"] = [src_tid, c_in[1]]
        c_attrs = c_op.get("attributes")
        if isinstance(c_attrs, dict) and isinstance(c_attrs.get("args"), list) and c_attrs["args"]:
            arg0 = c_attrs["args"][0]
            if isinstance(arg0, dict) and arg0.get("tensor_id") == out_tid:
                arg0["tensor_id"] = src_tid
        cast_drop_uids.add(uid)
        counts["norm_cast"] += 1

    if cast_drop_uids:
        execution_order[:] = [uid for uid in execution_order if uid not in cast_drop_uids]
        consumer_count, first_consumer_pos = _build_consumer_maps(execution_order, ops_metadata)

    drop_uids: Set[str] = set()

    # Pass 1: SwiGLU / GeGLU (silu/gelu -> mul) and residual_rms_norm (add -> custom::rms_norm)
    for pos, uid in enumerate(execution_order):
        if uid in drop_uids or uid in blocked_uids:
            continue
        op_data = ops_metadata.get(uid)
        if not op_data:
            continue
        op_type = op_data.get("op_type", "")
        if op_type in excluded_op_types:
            continue
        in_tids = op_data.get("input_tensor_ids") or ()
        out_tids = op_data.get("output_tensor_ids") or ()
        if len(out_tids) != 1:
            continue
        out_tid = out_tids[0]
        if not isinstance(out_tid, str) or out_tid in protected:
            continue

        if op_type in ("aten::silu", "aten::gelu") and len(in_tids) == 1:
            if consumer_count.get(out_tid, 0) != 1:
                continue
            c_pos = first_consumer_pos.get(out_tid)
            if c_pos is None or c_pos <= pos:
                continue
            c_uid = execution_order[c_pos]
            if c_uid in drop_uids or c_uid in blocked_uids:
                continue
            c_op = ops_metadata.get(c_uid)
            if not c_op or c_op.get("op_type") != "aten::mul" or "aten::mul" in excluded_op_types:
                continue
            if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
                continue
            c_in = c_op.get("input_tensor_ids") or ()
            if len(c_in) != 2 or not (_is_tensor_tid(c_in[0], tensors) and _is_tensor_tid(c_in[1], tensors)):
                continue
            other = c_in[1] if c_in[0] == out_tid else c_in[0]
            if other == out_tid or not _is_tensor_tid(in_tids[0], tensors):
                continue
            fused_args = [
                {"type": "tensor", "tensor_id": in_tids[0]},
                {"type": "tensor", "tensor_id": other},
            ]
            if op_type == "aten::silu":
                c_op["op_type"] = "custom::swiglu"
                c_op["attributes"] = {"args": fused_args}
                counts["swiglu"] += 1
            else:
                approx = _gelu_approximate(op_data)
                if approx is None:
                    continue
                c_op["op_type"] = "custom::geglu"
                c_op["attributes"] = {"args": fused_args, "approximate": approx}
                counts["geglu"] += 1
            c_op["input_tensor_ids"] = [in_tids[0], other]
            c_op["args"] = []
            drop_uids.add(uid)

        elif op_type == "aten::add" and len(in_tids) == 2:
            if not (_is_tensor_tid(in_tids[0], tensors) and _is_tensor_tid(in_tids[1], tensors)):
                continue
            if not _add_alpha_is_one(op_data):
                continue
            c_pos = first_consumer_pos.get(out_tid)
            if c_pos is None or c_pos <= pos:
                continue
            c_uid = execution_order[c_pos]
            if c_uid in drop_uids or c_uid in blocked_uids:
                continue
            c_op = ops_metadata.get(c_uid)
            if not c_op or c_op.get("op_type") not in ("custom::rms_norm", "rms_norm"):
                continue
            if c_op.get("op_type", "") in excluded_op_types:
                continue
            if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
                continue
            c_in = c_op.get("input_tensor_ids") or ()
            c_out = c_op.get("output_tensor_ids") or ()
            if len(c_in) != 2 or c_in[0] != out_tid or len(c_out) != 1:
                continue
            weight_tid = c_in[1]
            if not isinstance(weight_tid, str) or not weight_tid.startswith("param::"):
                continue
            op_data["op_type"] = "custom::residual_rms_norm"
            op_data["input_tensor_ids"] = [in_tids[0], in_tids[1], weight_tid]
            op_data["output_tensor_ids"] = [c_out[0], out_tid]
            op_data["args"] = []
            op_data["attributes"] = {
                "args": [
                    {"type": "tensor", "tensor_id": in_tids[0]},
                    {"type": "tensor", "tensor_id": in_tids[1]},
                    {"type": "tensor", "tensor_id": weight_tid},
                ],
                "epsilon": _rms_epsilon(c_op),
            }
            drop_uids.add(c_uid)
            counts["residual_rms_norm"] += 1

    if drop_uids:
        execution_order[:] = [uid for uid in execution_order if uid not in drop_uids]

    return counts
