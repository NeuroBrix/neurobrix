"""Triton Kernel Fusion Store backed by public `nbxtensor` fused kernels."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from neurobrix.core.runtime.op_arguments import adds_unscaled, asks_only_a_dtype, op_argument, optional_argument, stated_argument

_log = logging.getLogger(__name__)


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


def _resolve_fused_residual_rms_norm(x, residual, weight, epsilon: float, *, weight_dtype=None):
    import nbxtensor

    return nbxtensor.fused_residual_rms_norm(x, residual, weight, eps=float(epsilon), weight_dtype=weight_dtype)


def _resolve_fused_adaln_modulate(x_normed, scale, shift):
    import nbxtensor

    return nbxtensor.fused_adaln_modulate(x_normed, scale, shift)


def _resolve_fused_indexed_bmm(weight, indices, x, contract_half: bool = False):
    """Compute ``nbxtensor.bmm(nbxtensor.index_select(weight, 0, indices), x)`` in bounded <=64 MB chunks. The
    product's store width is the DtypeEngine's decision for the fused op (`contract_half`, bound at compile;
    conservative without it)."""
    import nbxtensor

    n = int(indices.shape[0])
    m, k = int(weight.shape[1]), int(weight.shape[2])
    elem_bytes = max(1, int(getattr(getattr(weight, "nbx_dtype", None), "itemsize", 2)))
    chunk = max(1, min(n, (64 * 1024 * 1024) // max(1, m * k * elem_bytes)))
    if n <= chunk:
        return nbxtensor.bmm(nbxtensor.index_select(weight, 0, indices), x, contract_half=contract_half)
    parts = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        parts.append(nbxtensor.bmm(nbxtensor.index_select(weight, 0, indices[s:e]), x[s:e],
                                   contract_half=contract_half))
    return nbxtensor.cat(parts, dim=0)


FUSION_KERNEL_STORE: Dict[str, Callable[..., Any]] = {
    "custom::adaln_modulate_fused": _resolve_fused_adaln_modulate,
    "adaln_modulate_fused": _resolve_fused_adaln_modulate,
    "custom::swiglu_fused": _resolve_fused_swiglu,
    "swiglu_fused": _resolve_fused_swiglu,
    "custom::geglu_fused": _resolve_fused_geglu,
    "geglu_fused": _resolve_fused_geglu,
    "custom::residual_rms_norm_fused": _resolve_fused_residual_rms_norm,
    "residual_rms_norm_fused": _resolve_fused_residual_rms_norm,
    "custom::indexed_bmm": _resolve_fused_indexed_bmm,
    "indexed_bmm": _resolve_fused_indexed_bmm,
}


def resolve_fused_kernel(op_type: str) -> Callable[..., Any] | None:
    """Return the public `nbxtensor` fused kernel for `op_type`, or None."""
    fn = FUSION_KERNEL_STORE.get(op_type)
    if fn is not None:
        return fn
    bare = op_type.split("::")[-1] if "::" in op_type else op_type
    return FUSION_KERNEL_STORE.get(bare)


def _is_pure_fp32_cast(op_data: Dict[str, Any]) -> bool:
    if op_data.get("op_type") != "aten::_to_copy":
        return False
    if len(op_data.get("input_tensor_ids") or ()) != 1 or len(op_data.get("output_tensor_ids") or ()) != 1:
        return False
    attrs = op_data.get("attributes") or {}
    return asks_only_a_dtype(attrs) and optional_argument(attrs, "dtype", None) in ("torch.float32", "float32")


def _has_intervening_mutation(
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
    pos: int,
    c_pos: int,
) -> bool:
    for mid_pos in range(pos + 1, c_pos):
        mid_op = ops_metadata.get(execution_order[mid_pos])
        op_type = (mid_op or {}).get("op_type", "")
        base = op_type.split("::", 1)[-1].split(".", 1)[0]
        if base.endswith("_"):
            return True
    return False


def _rewrite_execution_order(
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    to_drop: Set[str],
    replacements: Dict[str, Tuple[str, Dict[str, Any]]],
) -> int:
    if not replacements and not to_drop:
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


def _try_elide_one_norm_cast(
    pos: int,
    uid: str,
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    consumers: Dict[str, List[str]],
    order_pos: Dict[str, int],
    fp32_set: Set[str],
) -> bool:
    op_data = ops_metadata.get(uid)
    if op_data is None or uid in fp32_set or not _is_pure_fp32_cast(op_data):
        return False
    src_tid = op_data["input_tensor_ids"][0]
    out_tid = op_data["output_tensor_ids"][0]
    cs = consumers.get(out_tid, [])
    if len(cs) != 1:
        return False
    c_uid = cs[0]
    c_pos = order_pos.get(c_uid)
    c_op = ops_metadata.get(c_uid)
    if c_pos is None or c_pos <= pos or c_op is None:
        return False
    if c_op.get("op_type") != "custom::rms_norm" or c_uid in fp32_set:
        return False
    if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
        return False
    c_in = c_op.get("input_tensor_ids") or []
    if len(c_in) != 2 or c_in[0] != out_tid:
        return False
    c_op["input_tensor_ids"] = [src_tid, c_in[1]]
    c_attrs = c_op.get("attributes")
    if isinstance(c_attrs, dict) and isinstance(c_attrs.get("args"), list) and c_attrs["args"]:
        arg0 = c_attrs["args"][0]
        if isinstance(arg0, dict) and arg0.get("tensor_id") == out_tid:
            arg0["tensor_id"] = src_tid
    return True


def elide_norm_casts(
    _tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> int:
    """Elide single-consumer fp32 `aten::_to_copy` casts feeding `custom::rms_norm`.

    Safe because `nbxtensor` `rms_norm` and `fused_residual_rms_norm` accumulate variance in fp32 internally.
    """
    _, consumers, order_pos = _build_io_index(ops_metadata, execution_order)
    fp32_set = set(fp32_op_uids or ())
    to_drop: Set[str] = set()
    for pos, uid in enumerate(list(execution_order)):
        if _try_elide_one_norm_cast(pos, uid, ops_metadata, execution_order, consumers, order_pos, fp32_set):
            to_drop.add(uid)
    _rewrite_execution_order(ops_metadata, execution_order, to_drop, {})
    return len(to_drop)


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


def _glu_pair_eligible(
    act_uid: str,
    mul_uid: str,
    order_pos: Dict[str, int],
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
    fp32_set: Set[str],
    replacements: Dict[str, Tuple[str, Dict[str, Any]]],
) -> bool:
    if mul_uid in fp32_set or mul_uid in replacements:
        return False
    act_pos = order_pos.get(act_uid)
    mul_pos = order_pos.get(mul_uid)
    if act_pos is None or mul_pos is None or mul_pos <= act_pos:
        return False
    return not _has_intervening_mutation(execution_order, ops_metadata, act_pos, mul_pos)


def fuse_swiglu_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> int:
    """Fuse `aten::silu(gate) * up` pairs into `custom::swiglu_fused`."""
    _, consumers, order_pos = _build_io_index(ops_metadata, execution_order)
    fp32_set = set(fp32_op_uids or ())
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fuse_idx = 0
    for silu_uid in list(execution_order):
        if silu_uid in fp32_set:
            continue
        matched = _match_glu_pair(silu_uid, "aten::silu", ops_metadata, consumers)
        if matched is None:
            continue
        mul_uid, mul_op, gate_tid, up_tid, out_tid = matched
        if not _glu_pair_eligible(silu_uid, mul_uid, order_pos, execution_order, ops_metadata, fp32_set, replacements):
            continue
        new_uid = f"custom.swiglu_fused::{fuse_idx}"
        fuse_idx += 1
        fused_op = _build_glu_op(
            new_uid, "custom::swiglu_fused", gate_tid, up_tid, out_tid,
            ops_metadata[silu_uid], mul_op, tensors,
        )
        to_drop.update((silu_uid, mul_uid))
        replacements[mul_uid] = (new_uid, fused_op)
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def fuse_geglu_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> int:
    """Fuse `aten::gelu(gate) * up` pairs into `custom::geglu_fused`."""
    _, consumers, order_pos = _build_io_index(ops_metadata, execution_order)
    fp32_set = set(fp32_op_uids or ())
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fuse_idx = 0
    for gelu_uid in list(execution_order):
        if gelu_uid in fp32_set:
            continue
        matched = _match_glu_pair(gelu_uid, "aten::gelu", ops_metadata, consumers)
        if matched is None:
            continue
        mul_uid, mul_op, gate_tid, up_tid, out_tid = matched
        if not _glu_pair_eligible(gelu_uid, mul_uid, order_pos, execution_order, ops_metadata, fp32_set, replacements):
            continue
        g_shape = tensors.get(gate_tid, {}).get("shape", [])
        u_shape = tensors.get(up_tid, {}).get("shape", [])
        if not g_shape or g_shape != u_shape:
            continue
        if tensors.get(gate_tid, {}).get("dtype") != tensors.get(up_tid, {}).get("dtype"):
            continue
        gelu_op = ops_metadata[gelu_uid]
        approx = op_argument(gelu_op.get("attributes") or {}, "approximate", None, op="aten::gelu", when_none="none")
        if approx not in ("none", "tanh"):
            continue
        new_uid = f"custom.geglu_fused::{fuse_idx}"
        fuse_idx += 1
        fused_op = _build_glu_op(
            new_uid, "custom::geglu_fused", gate_tid, up_tid, out_tid,
            gelu_op, mul_op, tensors,
            kwargs={"approximate": {"type": "scalar", "value": approx}},
        )
        to_drop.update((gelu_uid, mul_uid))
        replacements[mul_uid] = (new_uid, fused_op)
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def _find_downstream_rms_norm(
    sum_tid: str,
    add_pos: int,
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    consumers: Dict[str, List[str]],
    order_pos: Dict[str, int],
    fp32_op_uids: Set[str],
    used_ops: Set[str],
) -> str | None:
    for cid in consumers.get(sum_tid, []):
        c_pos = order_pos.get(cid)
        if c_pos is None or c_pos <= add_pos:
            continue
        cop = ops_metadata.get(cid)
        if cop is None or cop.get("op_type") != "custom::rms_norm":
            continue
        if cid in used_ops or cid in fp32_op_uids:
            return None
        if _has_intervening_mutation(execution_order, ops_metadata, add_pos, c_pos):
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
    rms_in_dts = rms_op.get("input_dtypes") or ()
    w_dt = rms_in_dts[1] if len(rms_in_dts) >= 2 and rms_in_dts[1] else tensors.get(w_tid, {}).get("dtype")
    add_in_dts = add_op.get("input_dtypes") or ()
    res_dt = (
        add_in_dts[1]
        if len(add_in_dts) >= 2 and add_in_dts[1]
        else (tensors.get(res_tid, {}).get("dtype") or x_dt)
    )
    eps = float(stated_argument(rms_op.get("attributes") or {}, "epsilon", "custom::rms_norm"))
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
        "input_dtypes": [x_dt, res_dt, w_dt],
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
    execution_order: List[str],
    tensors: Dict[str, Any],
    producer: Dict[str, str],
    consumers: Dict[str, List[str]],
    order_pos: Dict[str, int],
    fp32_op_uids: Set[str],
    used_ops: Set[str],
) -> Tuple[str, Dict[str, Any]] | None:
    add_op = ops_metadata.get(add_uid)
    if add_op is None or add_op.get("op_type") != "aten::add" or add_uid in used_ops or add_uid in fp32_op_uids:
        return None
    if not adds_unscaled(add_op):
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
        sum_tid, add_pos, ops_metadata, execution_order, consumers, order_pos, fp32_op_uids, used_ops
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
            add_uid, ops_metadata, execution_order, tensors, producer, consumers, order_pos, fp32_set, used_ops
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


def fuse_adaln_modulate_ops(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> int:
    """Fuse `norm_out * (scale + 1) + shift` chains (adaLN) into `custom::adaln_modulate_fused`."""
    from neurobrix.core.optim.adaln_match import find_adaln_chains
    to_drop: Set[str] = set()
    replacements: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for idx, ch in enumerate(find_adaln_chains(tensors, ops_metadata, execution_order, set(fp32_op_uids or ()))):
        last = ops_metadata[ch.shift_add_uid]
        ins = [ch.x_tid, ch.scale_tid, ch.shift_tid]
        replacements[ch.shift_add_uid] = (f"custom.adaln_modulate_fused::{idx}", {
            "op_uid": f"custom.adaln_modulate_fused::{idx}",
            "op_type": "custom::adaln_modulate_fused",
            "input_tensor_ids": ins,
            "output_tensor_ids": [ch.out_tid],
            "input_shapes": [tensors.get(t, {}).get("shape", []) for t in ins],
            "output_shapes": last.get("output_shapes", []),
            "input_dtypes": [tensors.get(t, {}).get("dtype") for t in ins],
            "output_dtypes": last.get("output_dtypes", []),
            "device": last.get("device"),
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins], "kwargs": {}},
        })
        to_drop.update((ch.scale_add_uid, ch.mul_uid, ch.shift_add_uid))   # the replaced op's record goes too
    return _rewrite_execution_order(ops_metadata, execution_order, to_drop, replacements)


def apply_fusion_store_passes(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: Set[str] | None = None,
) -> None:
    """Apply enabled Triton Kernel Fusion Store graph passes and log counts."""
    geglu_n = 0
    elided_n = 0
    res_rms_n = 0
    adaln_n = 0
    if os.environ.get("NBX_DISABLE_ADALN_FUSION") != "1":
        adaln_n = fuse_adaln_modulate_ops(tensors, ops_metadata, execution_order, fp32_op_uids)
    if os.environ.get("NBX_DISABLE_GEGLU_FUSION") != "1":
        geglu_n = fuse_geglu_ops(tensors, ops_metadata, execution_order, fp32_op_uids)
    if os.environ.get("NBX_DISABLE_RESIDUAL_RMSNORM_FUSION") != "1":
        elided_n = elide_norm_casts(tensors, ops_metadata, execution_order, fp32_op_uids)
        res_rms_n = fuse_residual_rms_norm_ops(tensors, ops_metadata, execution_order, fp32_op_uids)
    swiglu_n = sum(1 for uid in execution_order if uid.startswith("custom.swiglu_fused::"))
    if swiglu_n or geglu_n or res_rms_n or elided_n or adaln_n:
        _log.info(
            "[FusionStore] triton: swiglu=%d geglu=%d residual_rms_norm=%d elided_norm_casts=%d adaln_modulate=%d",
            swiglu_n, geglu_n, res_rms_n, elided_n, adaln_n,
        )


def apply_sequence_fusion_passes(
    dag: Dict[str, Any],
    tensors: Dict[str, Any],
    ops_by_uid: Dict[str, Any],
    exec_order: List[str],
    fp32_op_uids: Optional[Set[str]],
) -> None:
    """Run Triton sequence fusion passes (SwiGLU + fusion store) unless a calibration census is active.

    NBX_DISABLE_SWIGLU_FUSION=1 is the diagnostic gate to isolate fused SwiGLU
    from the unfused silu -> fp16-store -> mul chain.
    """
    from neurobrix.core.dtype import calibration as _cal
    if _cal.census_exists(dag.get("component_name")):
        return
    if os.environ.get("NBX_DISABLE_SWIGLU_FUSION") != "1":
        fuse_swiglu_ops(tensors, ops_by_uid, exec_order, fp32_op_uids)
    apply_fusion_store_passes(tensors, ops_by_uid, exec_order, fp32_op_uids)


def apply_sequence_rope_fusion(
    component_name: Optional[str],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: FrozenSet[str] | Set[str] | None = frozenset(),
    op_uid_interceptors: Iterable[str] = (),
    op_interceptors: Iterable[str] = (),
    skip_fusion_store: bool = False,
) -> int:
    """THE RoPE fusion rule of the Triton branch: fuse Q/K rotate_half pairs into ``custom::rope_fused``
    unless NBX_DISABLE_ROPE_FUSION=1, `skip_fusion_store` is True, or a calibration census exists for
    `component_name`, and never over an op pinned in `fp32_op_uids` or intercepted by uid or op_type.
    Returns the number of pairs fused."""
    from neurobrix.core.dtype import calibration as _cal
    from neurobrix.core.optim.passes.rope_fusion import fuse_rope_ops
    if (
        os.environ.get("NBX_DISABLE_ROPE_FUSION") == "1"
        or skip_fusion_store
        or _cal.census_exists(component_name)
    ):
        return 0
    typed = frozenset(op_interceptors)
    blocked = (
        set(fp32_op_uids or ())
        | set(op_uid_interceptors)
        | {u for u in execution_order if (ops_metadata.get(u) or {}).get("op_type") in typed}
    )
    return fuse_rope_ops(tensors, ops_metadata, execution_order, blocked)
