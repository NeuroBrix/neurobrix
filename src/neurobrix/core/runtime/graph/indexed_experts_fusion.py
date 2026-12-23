"""Stacked experts a routed batch gathers by index: `aten::index` of a [E, M, K] parameter by the routed expert ids, then
one `aten::bmm`. Recognised as routing that is already dynamic, and fused into one op that never materializes the
gathered [N, M, K] weights. Imports the standard library alone, as the rest of the MoE fusion."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Set

# The ops between a router's expert ids and the gather that keep the ids what they are.
_INDEX_VIEWS = frozenset(("aten::view", "aten::reshape", "aten::clamp", "aten::flatten", "aten::_to_copy"))


def _reads_stacked_param(op: Dict[str, Any], tensors: Dict[str, Any]) -> bool:
    """True when the op's first input is a 3D parameter, the experts stacked on their first axis."""
    in_tids = op.get("input_tensor_ids") or []
    if not in_tids or not str(in_tids[0]).startswith("param::"):
        return False
    return len((tensors.get(in_tids[0]) or {}).get("shape") or []) == 3


def _applies_gathered_experts(op: Dict[str, Any], ops: Dict[str, Any], tensors: Dict[str, Any],
                              consumer_map: Dict[str, List[str]]) -> bool:
    """True when the op gathers stacked experts for a bmm, or is the fused op of that pair."""
    kind = op.get("op_type")
    if kind not in ("custom::indexed_bmm", "aten::index") or not _reads_stacked_param(op, tensors):
        return False
    return kind == "custom::indexed_bmm" or any(
        (ops.get(gc) or {}).get("op_type") == "aten::bmm"
        for go in op.get("output_tensor_ids") or ()
        for gc in consumer_map.get(go, ()))


def gathers_stacked_experts(
    topk_uid: str, ops: Dict[str, Any], tensors: Dict[str, Any], consumer_map: Dict[str, List[str]]
) -> bool:
    """True when topk_uid dynamically gathers top-k experts from a 3D stacked expert parameter via aten::index."""
    outs = (ops.get(topk_uid) or {}).get("output_tensor_ids") or []
    if len(outs) < 2:
        return False
    frontier = [outs[1]]
    seen = set(frontier)
    for _ in range(4):
        readers = [ops.get(cid) or {} for tid in frontier for cid in consumer_map.get(tid, ())]
        if any(_applies_gathered_experts(op, ops, tensors, consumer_map) for op in readers):
            return True
        reached = {tid for op in readers if op.get("op_type") in _INDEX_VIEWS
                   for tid in op.get("output_tensor_ids") or ()}
        frontier = sorted(reached - seen)
        seen |= reached
    return False


class _IndexedPair(NamedTuple):
    """An `aten::index` of stacked experts and the one `aten::bmm` that reads it."""
    index_uid: str
    bmm_uid: str
    weight_tid: str
    ids_tid: str
    x_tid: str


def _indexed_pair(idx_uid: str, ops: Dict[str, Any], tensors: Dict[str, Any],
                  consumers: Dict[str, List[str]]) -> Optional[_IndexedPair]:
    """The pair `idx_uid` opens, or None: W[E, M, K] gathered by idx[N], its only reader a bmm on the left."""
    idx_op = ops.get(idx_uid)
    if not idx_op or idx_op.get("op_type") != "aten::index":
        return None
    in_tids = idx_op.get("input_tensor_ids") or []
    out_tids = idx_op.get("output_tensor_ids") or []
    if len(in_tids) != 2 or len(out_tids) != 1:
        return None
    w_shape, i_shape = ((tensors.get(tid) or {}).get("shape") or [] for tid in in_tids)
    if len(w_shape) != 3 or len(i_shape) != 1:
        return None
    readers = consumers.get(out_tids[0]) or []
    if len(readers) != 1:
        return None
    bmm_op = ops.get(readers[0])
    if not bmm_op or bmm_op.get("op_type") != "aten::bmm":
        return None
    bmm_ins = bmm_op.get("input_tensor_ids") or []
    if len(bmm_ins) != 2 or bmm_ins[0] != out_tids[0]:
        return None
    return _IndexedPair(idx_uid, readers[0], in_tids[0], in_tids[1], bmm_ins[1])


def _rewrite_bmm(pair: _IndexedPair, ops: Dict[str, Any], tensors: Dict[str, Any]) -> None:
    """Turn the pair's bmm into `custom::indexed_bmm(W, idx, x)`, the reader of what the gather read."""
    idx_op, bmm_op = ops[pair.index_uid], ops[pair.bmm_uid]
    w_tid, i_tid, x_tid = pair.weight_tid, pair.ids_tid, pair.x_tid
    w_meta, i_meta, x_meta = (tensors.get(tid) or {} for tid in (w_tid, i_tid, x_tid))
    x_shape = x_meta.get("shape") or (bmm_op.get("input_shapes") or [None, []])[1]
    w_dtype = w_meta.get("dtype") or (idx_op.get("input_dtypes") or [None, None])[0]
    i_dtype = i_meta.get("dtype") or (idx_op.get("input_dtypes") or [None, None])[1]
    x_dtype = x_meta.get("dtype") or (bmm_op.get("input_dtypes") or [None, None])[1]
    bmm_op["op_type"] = "custom::indexed_bmm"
    bmm_op["input_tensor_ids"] = [w_tid, i_tid, x_tid]
    bmm_op["input_shapes"] = [list(w_meta["shape"]), list(i_meta["shape"]), list(x_shape)]
    bmm_op["input_dtypes"] = [w_dtype, i_dtype, x_dtype]
    bmm_op["attributes"] = {
        "args": [
            {"type": "tensor", "tensor_id": w_tid},
            {"type": "tensor", "tensor_id": i_tid},
            {"type": "tensor", "tensor_id": x_tid},
        ],
        "kwargs": {},
    }
    for t_ref in (w_tid, i_tid):
        t_meta = tensors.get(t_ref)
        if isinstance(t_meta, dict) and isinstance(t_meta.get("consumer_op_uids"), list):
            t_meta["consumer_op_uids"] = [
                pair.bmm_uid if c == pair.index_uid else c for c in t_meta["consumer_op_uids"]
            ]


def fuse_indexed_bmm_pairs(ops: Dict[str, Any], execution_order: List[str], tensors: Dict[str, Any],
                           consumers: Dict[str, List[str]]) -> None:
    """Fuse single-consumer ``aten::index(W[E, M, K], [idx[N]]) -> aten::bmm(w_sel, x[N, K, P])``
    into ``custom::indexed_bmm(W, idx, x)`` so prefill never materializes ``[N, M, K]``."""
    remove_uids: Set[str] = set()
    for idx_uid in list(execution_order):
        pair = _indexed_pair(idx_uid, ops, tensors, consumers)
        if pair is None:
            continue
        _rewrite_bmm(pair, ops, tensors)
        tensors.pop(ops[idx_uid]["output_tensor_ids"][0], None)
        remove_uids.add(idx_uid)
    if remove_uids:
        for u in remove_uids:
            ops.pop(u, None)
        execution_order[:] = [u for u in execution_order if u not in remove_uids]
