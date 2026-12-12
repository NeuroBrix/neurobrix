"""Triton Kernel Fusion Store backed by public `nbxtensor` fused kernels."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Set, Tuple


def _build_io_index(
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, int]]:
    producer: Dict[str, str] = {}
    consumers: Dict[str, List[str]] = {}
    order_pos: Dict[str, int] = {}
    for idx, op_uid in enumerate(execution_order):
        order_pos[op_uid] = idx
        od = ops_metadata.get(op_uid)
        if od is None:
            continue
        for t in od.get("output_tensor_ids", []):
            producer[t] = op_uid
        for t in od.get("input_tensor_ids", []):
            consumers.setdefault(t, []).append(op_uid)
    return producer, consumers, order_pos


def _resolve_fused_swiglu(gate, up):
    import nbxtensor

    return nbxtensor.fused_swiglu(gate, up)


def _resolve_fused_geglu(gate, up, approximate: str = "none"):
    import nbxtensor

    return nbxtensor.fused_geglu(gate, up, approximate=approximate)


def _resolve_fused_residual_rms_norm(x, residual, weight=None, epsilon: float = 1e-6):
    import nbxtensor

    return nbxtensor.fused_residual_rms_norm(x, residual, weight, eps=float(epsilon))


FUSION_KERNEL_STORE: Dict[str, Callable[..., Any]] = {
    "custom::swiglu_fused": _resolve_fused_swiglu,
    "swiglu_fused": _resolve_fused_swiglu,
    "custom::geglu_fused": _resolve_fused_geglu,
    "geglu_fused": _resolve_fused_geglu,
    "custom::residual_rms_norm_fused": _resolve_fused_residual_rms_norm,
    "residual_rms_norm_fused": _resolve_fused_residual_rms_norm,
}


def resolve_fused_kernel(op_type: str) -> Callable[..., Any] | None:
    """Return the public `nbxtensor` fused kernel for `op_type`, or None."""
    fn = FUSION_KERNEL_STORE.get(op_type)
    if fn is not None:
        return fn
    bare = op_type.split("::")[-1] if "::" in op_type else op_type
    return FUSION_KERNEL_STORE.get(bare)


def _extract_kw(op_data: Dict[str, Any], name: str, default: Any) -> Any:
    kw = (op_data.get("attributes") or {}).get("kwargs") or {}
    val = kw.get(name, default)
    if isinstance(val, dict) and "value" in val:
        return val["value"]
    return val


def _rewrite_execution_order(
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    to_drop: Set[str],
    replacements: Dict[str, Tuple[str, Dict[str, Any]]],
) -> int:
    if not replacements:
        return 0
    new_order: List[str] = []
    for uid in execution_order:
        if uid in replacements:
            new_uid, fused_op = replacements[uid]
            ops_metadata[new_uid] = fused_op
            new_order.append(new_uid)
        elif uid not in to_drop:
            new_order.append(uid)
    for uid in to_drop:
        ops_metadata.pop(uid, None)
    execution_order[:] = new_order
    return len(replacements)


def _match_glu_pair(
    act_uid: str,
    act_op_type: str,
    ops_metadata: Dict[str, Any],
    consumers: Dict[str, List[str]],
) -> Tuple[str, Dict[str, Any], str, str, str] | None:
    act_op = ops_metadata.get(act_uid)
    if act_op is None or act_op.get("op_type") != act_op_type:
        return None
    act_ins = act_op.get("input_tensor_ids", [])
    act_outs = act_op.get("output_tensor_ids", [])
    if len(act_ins) != 1 or len(act_outs) != 1:
        return None
    gate_tid, act_out_tid = act_ins[0], act_outs[0]
    cs = consumers.get(act_out_tid, [])
    if len(cs) != 1:
        return None
    mul_uid = cs[0]
    mul_op = ops_metadata.get(mul_uid)
    if mul_op is None or mul_op.get("op_type") != "aten::mul":
        return None
    mul_ins = mul_op.get("input_tensor_ids", [])
    mul_outs = mul_op.get("output_tensor_ids", [])
    if len(mul_ins) != 2 or len(mul_outs) != 1 or act_out_tid not in mul_ins:
        return None
    up_tid = mul_ins[0] if mul_ins[1] == act_out_tid else mul_ins[1]
    return mul_uid, mul_op, gate_tid, up_tid, mul_outs[0]


def _build_glu_op(
    new_uid: str,
    op_type: str,
    gate_tid: str,
    up_tid: str,
    out_tid: str,
    act_op: Dict[str, Any],
    mul_op: Dict[str, Any],
    tensors: Dict[str, Any],
    kwargs: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "op_uid": new_uid,
        "op_type": op_type,
        "input_tensor_ids": [gate_tid, up_tid],
        "output_tensor_ids": [out_tid],
        "input_shapes": [
            tensors.get(gate_tid, {}).get("shape", []),
            tensors.get(up_tid, {}).get("shape", []),
        ],
        "output_shapes": [mul_op.get("output_shapes", [None])[0]],
        "input_dtypes": [
            tensors.get(gate_tid, {}).get("dtype"),
            tensors.get(up_tid, {}).get("dtype"),
        ],
        "output_dtypes": mul_op.get("output_dtypes", []),
        "device": mul_op.get("device") or act_op.get("device"),
        "attributes": {
            "args": [
                {"type": "tensor", "tensor_id": gate_tid},
                {"type": "tensor", "tensor_id": up_tid},
            ],
            "kwargs": kwargs or {},
        },
    }


def fuse_swiglu_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
) -> int:
    """Fuse `aten::silu(gate) * up` pairs into `custom::swiglu_fused`."""
    _, consumers, _ = _build_io_index(ops_metadata, execution_order)
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fuse_idx = 0
    for silu_uid in list(execution_order):
        matched = _match_glu_pair(silu_uid, "aten::silu", ops_metadata, consumers)
        if matched is None:
            continue
        mul_uid, mul_op, gate_tid, up_tid, out_tid = matched
        new_uid = f"custom.swiglu_fused::{fuse_idx}"
        fuse_idx += 1
        fused_op = _build_glu_op(
            new_uid, "custom::swiglu_fused", gate_tid, up_tid, out_tid,
            ops_metadata[silu_uid], mul_op, tensors,
        )
        to_drop.add(silu_uid)
        to_drop.add(mul_uid)
        replacements[mul_uid] = (new_uid, fused_op)
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def fuse_geglu_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
) -> int:
    """Fuse `aten::gelu(gate) * up` pairs into `custom::geglu_fused`."""
    _, consumers, _ = _build_io_index(ops_metadata, execution_order)
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fuse_idx = 0
    for gelu_uid in list(execution_order):
        matched = _match_glu_pair(gelu_uid, "aten::gelu", ops_metadata, consumers)
        if matched is None:
            continue
        mul_uid, mul_op, gate_tid, up_tid, out_tid = matched
        g_shape = tensors.get(gate_tid, {}).get("shape", [])
        u_shape = tensors.get(up_tid, {}).get("shape", [])
        if not g_shape or g_shape != u_shape:
            continue
        if tensors.get(gate_tid, {}).get("dtype") != tensors.get(up_tid, {}).get("dtype"):
            continue
        gelu_op = ops_metadata[gelu_uid]
        approx = str(_extract_kw(gelu_op, "approximate", "none") or "none")
        if approx not in ("none", "tanh"):
            continue
        new_uid = f"custom.geglu_fused::{fuse_idx}"
        fuse_idx += 1
        fused_op = _build_glu_op(
            new_uid, "custom::geglu_fused", gate_tid, up_tid, out_tid,
            gelu_op, mul_op, tensors,
            kwargs={"approximate": {"type": "scalar", "value": approx}},
        )
        to_drop.add(gelu_uid)
        to_drop.add(mul_uid)
        replacements[mul_uid] = (new_uid, fused_op)
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def _find_downstream_rms_norm(
    sum_tid: str,
    add_pos: int,
    ops_metadata: Dict[str, Any],
    consumers: Dict[str, List[str]],
    order_pos: Dict[str, int],
    fp32_op_uids: Set[str],
    used_ops: Set[str],
) -> str | None:
    for cid in consumers.get(sum_tid, []):
        c_pos = order_pos.get(cid)
        if c_pos is None or c_pos < add_pos:
            continue
        cop = ops_metadata.get(cid)
        if cop is not None and cop.get("op_type") == "custom::rms_norm":
            if cid in used_ops or cid in fp32_op_uids:
                return None
            return cid
    return None


def _build_residual_rms_op(
    x_tid: str,
    res_tid: str,
    sum_tid: str,
    add_op: Dict[str, Any],
    rms_op: Dict[str, Any],
    tensors: Dict[str, Any],
) -> Dict[str, Any]:
    rms_ins = rms_op["input_tensor_ids"]
    rms_outs = rms_op["output_tensor_ids"]
    w_tid, norm_tid = rms_ins[1], rms_outs[0]
    x_dt = tensors.get(x_tid, {}).get("dtype")
    eps = float(_extract_kw(rms_op, "epsilon", 1e-6) or 1e-6)
    return {
        "op_uid": "",
        "op_type": "custom::residual_rms_norm_fused",
        "input_tensor_ids": [x_tid, res_tid, w_tid],
        "output_tensor_ids": [norm_tid, sum_tid],
        "input_shapes": [
            tensors.get(x_tid, {}).get("shape", []),
            tensors.get(res_tid, {}).get("shape", []),
            tensors.get(w_tid, {}).get("shape", []),
        ],
        "output_shapes": [
            rms_op.get("output_shapes", [None])[0],
            add_op.get("output_shapes", [None])[0],
        ],
        "input_dtypes": [x_dt, x_dt, tensors.get(w_tid, {}).get("dtype")],
        "output_dtypes": [x_dt, x_dt],
        "device": rms_op.get("device") or add_op.get("device"),
        "attributes": {
            "args": [
                {"type": "tensor", "tensor_id": x_tid},
                {"type": "tensor", "tensor_id": res_tid},
                {"type": "tensor", "tensor_id": w_tid},
            ],
            "kwargs": {"epsilon": {"type": "scalar", "value": eps}},
        },
    }


def _match_residual_rms_pair(
    add_uid: str,
    ops_metadata: Dict[str, Any],
    tensors: Dict[str, Any],
    producer: Dict[str, str],
    consumers: Dict[str, List[str]],
    order_pos: Dict[str, int],
    fp32_op_uids: Set[str],
    used_ops: Set[str],
) -> Tuple[str, Dict[str, Any]] | None:
    add_op = ops_metadata.get(add_uid)
    if add_op is None or add_op.get("op_type") != "aten::add" or add_uid in used_ops:
        return None
    add_ins, add_outs = add_op.get("input_tensor_ids", []), add_op.get("output_tensor_ids", [])
    if len(add_ins) != 2 or len(add_outs) != 1:
        return None
    x_tid, res_tid, sum_tid = add_ins[0], add_ins[1], add_outs[0]
    x_shape = tensors.get(x_tid, {}).get("shape", [])
    if not x_shape or x_shape != tensors.get(res_tid, {}).get("shape", []):
        return None
    x_dt = tensors.get(x_tid, {}).get("dtype")
    if x_dt != tensors.get(res_tid, {}).get("dtype"):
        return None
    add_pos = order_pos[add_uid]
    rms_uid = _find_downstream_rms_norm(
        sum_tid, add_pos, ops_metadata, consumers, order_pos, fp32_op_uids, used_ops
    )
    if rms_uid is None:
        return None
    rms_op = ops_metadata[rms_uid]
    rms_ins, rms_outs = rms_op.get("input_tensor_ids", []), rms_op.get("output_tensor_ids", [])
    if len(rms_ins) != 2 or len(rms_outs) != 1 or rms_ins[0] != sum_tid:
        return None
    w_prod = producer.get(rms_ins[1])
    if w_prod is not None and order_pos.get(w_prod, add_pos) >= add_pos:
        return None
    out_dts = rms_op.get("output_dtypes") or []
    if out_dts and out_dts[0] != x_dt:
        return None
    return rms_uid, _build_residual_rms_op(x_tid, res_tid, sum_tid, add_op, rms_op, tensors)


def fuse_residual_rms_norm_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> int:
    """Fuse `aten::add(x, residual)` + `custom::rms_norm` into `custom::residual_rms_norm_fused`."""
    producer, consumers, order_pos = _build_io_index(ops_metadata, execution_order)
    fp32_set = set(fp32_op_uids or ())
    used_ops: Set[str] = set()
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fuse_idx = 0
    for add_uid in list(execution_order):
        matched = _match_residual_rms_pair(
            add_uid, ops_metadata, tensors, producer, consumers, order_pos, fp32_set, used_ops
        )
        if matched is None:
            continue
        rms_uid, fused_op = matched
        new_uid = f"custom.residual_rms_norm_fused::{fuse_idx}"
        fuse_idx += 1
        fused_op["op_uid"] = new_uid
        used_ops.update((add_uid, rms_uid))
        to_drop.update((add_uid, rms_uid))
        replacements[add_uid] = (new_uid, fused_op)
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def apply_fusion_store_passes(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> None:
    """Apply enabled Triton Kernel Fusion Store graph passes."""
    if os.environ.get("NBX_DISABLE_GEGLU_FUSION") != "1":
        fuse_geglu_ops(tensors, ops_metadata, execution_order)
    if os.environ.get("NBX_DISABLE_RESIDUAL_RMSNORM_FUSION") != "1":
        fuse_residual_rms_norm_ops(tensors, ops_metadata, execution_order, fp32_op_uids)
