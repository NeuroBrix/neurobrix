"""Stacked experts a routed batch gathers by index: `aten::index` of a [E, M, K] parameter by the routed expert ids, then
one `aten::bmm`. A whole layer of that form is the stacked-expert `custom::moe_fused` every dispatcher runs; a pair
outside such a layer is fused into one op that never materializes the gathered [N, M, K] weights. Imports the standard
library alone, as the rest of the MoE fusion."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Set

from ..op_arguments import optional_argument
from .moe_choice_fusion import (
    RESHAPE_OPS, emit_and_place_moe_op, first_input_tid, only_consumer_uid, op_input_tids, resolve_moe_router_seeds,
    same_shape, split_halves_from_graph, tensor_shape, verify_moe_closure, walk_plain_router_weights,
)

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


class _LayerWalk:
    """The walk of one gathered layer: every op it steps over is interior to the layer, whose sizes it holds."""

    def __init__(self, ops, tensors, consumers, producers, E: int, k: int):
        self.ops, self.tensors, self.consumers, self.producers = ops, tensors, consumers, producers
        self.E, self.k = E, k
        self.interior: Set[str] = set()

    def shape(self, tid: Optional[str]) -> List[int]:
        """The declared shape of a tensor, empty when the graph describes none."""
        return tensor_shape(self.tensors, tid) or []

    def after(self, tid: str, kinds) -> Optional[str]:
        """The output of the ONLY reader of `tid` when it is one of `kinds`; None otherwise."""
        uid = only_consumer_uid(self.consumers, tid)
        return self._step(uid, kinds, forward=True)

    def before(self, tid: str, kinds) -> Optional[str]:
        """The first input of the producer of `tid` when it is one of `kinds`; None otherwise."""
        return self._step(self.producers.get(tid), kinds, forward=False)

    def _step(self, uid: Optional[str], kinds, forward: bool) -> Optional[str]:
        op = self.ops.get(uid) or {}
        if op.get("op_type") not in kinds:
            return None
        self.interior.add(uid)
        return op["output_tensor_ids"][0] if forward else first_input_tid(op)

    def column_of(self, tid: Optional[str]) -> Optional[str]:
        """The [N, W] rows (or the [N] scalars) that `tid` holds with one trailing axis of size 1 added."""
        return self.before(tid, _COLUMN) if tid else None

    def rows_of(self, tid: str) -> Optional[str]:
        """The [N, M] rows of an [N, M, 1] product, its trailing axis of size 1 dropped."""
        rows = self.after(tid, _UNCOLUMN)
        return rows if rows and self.shape(tid) == self.shape(rows) + [1] else None


_COLUMN = frozenset({"aten::unsqueeze"}) | RESHAPE_OPS
# How many expert ids each integer dtype tells apart.
_IDS_HELD = {"int8": 1 << 7, "uint8": 1 << 8, "int16": 1 << 15, "int32": 1 << 31, "int64": 1 << 63}
_UNCOLUMN = frozenset({"aten::squeeze"}) | RESHAPE_OPS


def _gathers_of(walk: _LayerWalk, ids_tid: str) -> Optional[List[str]]:
    """The gathers that read the routed ids, reached through views that leave every id what it is; None when an op on
    the way could change one."""
    readers = [u for u in walk.consumers.get(ids_tid, ()) if (walk.ops.get(u) or {}).get("op_type") in _INDEX_VIEWS]
    if len(readers) != 1:
        return None
    uid = readers[0]
    while uid is not None:
        op = walk.ops[uid]
        if op["op_type"] == "aten::clamp":
            low, high = (optional_argument(op.get("attributes") or {}, name, at)
                         for name, at in (("min", 1), ("max", 2)))
            if (low is not None and low > 0) or (high is not None and high < walk.E - 1):
                return None
        out = op["output_tensor_ids"][0]
        if op["op_type"] == "aten::_to_copy":
            held = str((walk.tensors.get(out) or {}).get("dtype")).replace("torch.", "")
            if _IDS_HELD.get(held, 0) < walk.E:
                return None
        walk.interior.add(uid)
        uid = only_consumer_uid(walk.consumers, out)
        if (walk.ops.get(uid) or {}).get("op_type") not in _INDEX_VIEWS:
            break
    return list(walk.consumers.get(out, ()))


def _hidden_of(walk: _LayerWalk, rows_tid: str) -> Optional[str]:
    """The [T, H] hidden states whose every row `rows_tid` [T * k, H] repeats k times in a row."""
    H = walk.shape(rows_tid)[-1]
    cur = walk.before(rows_tid, RESHAPE_OPS)
    while cur is not None and (walk.ops.get(walk.producers.get(cur)) or {}).get("op_type") in RESHAPE_OPS:
        cur = walk.before(cur, RESHAPE_OPS)
    lone = walk.before(cur, frozenset({"aten::expand"})) if cur else None
    hidden = walk.before(lone, _COLUMN) if lone else None
    if hidden is None or len(walk.shape(hidden)) != 2:
        return None
    T = walk.shape(hidden)[0]
    shapes = [walk.shape(t) for t in (hidden, lone, cur, rows_tid)]
    return hidden if shapes == [[T, H], [T, 1, H], [T, walk.k, H], [T * walk.k, H]] else None


def _combine_of(walk: _LayerWalk, rows_tid: str, hidden_tid: str):
    """`(weights, exit)` of the weighted sum over the k experts of each token; None when it is another combine."""
    mul = walk.ops.get(only_consumer_uid(walk.consumers, rows_tid)) or {}
    out = walk.after(rows_tid, frozenset({"aten::mul"}))
    others = [t for t in op_input_tids(mul) if t != rows_tid]
    scalars = walk.column_of(others[0]) if out and len(others) == 1 else None
    if scalars and walk.shape(others[0]) != [walk.shape(rows_tid)[0], 1]:
        return None                                 # broadcast along the hidden axis: not one weight per row
    weights = walk.before(scalars, RESHAPE_OPS) if scalars else None
    routed = weights and walk.shape(weights) == [walk.shape(hidden_tid)[0], walk.k]
    grouped = walk.after(out, RESHAPE_OPS) if routed else None
    if grouped is None:
        return None
    total = walk.ops.get(only_consumer_uid(walk.consumers, grouped)) or {}
    exit_tid = walk.after(grouped, frozenset({"aten::sum"}))
    if exit_tid is None or optional_argument(total.get("attributes") or {}, "dim", 1) not in ([1], 1, [-2], -2):
        return None
    return (weights, exit_tid) if same_shape(walk.tensors, exit_tid, hidden_tid) else None


def fuse_gathered_stacked_layer(
    dag, ops, execution_order, tensors, consumer_map, producer_map, topk_uid, *, declared_norm, tok, declined_cls,
    stacked_fused_op_fn,
):
    """Fuse a MoE layer that gathers its two stacked slabs by the routed ids, one `aten::bmm` per routed row, into the
    stacked `custom::moe_fused`; the ids and the final weights stay the ones the graph computes."""
    seeds = resolve_moe_router_seeds(ops, tensors, topk_uid, None, declined_cls)
    if isinstance(seeds, declined_cls):
        return seeds
    E, k, ids_tid, _ = seeds
    walk = _LayerWalk(ops, tensors, consumer_map, producer_map, E, k)
    pairs = [_indexed_pair(u, ops, tensors, consumer_map) for u in _gathers_of(walk, ids_tid) or ()]
    if len(pairs) != 2 or None in pairs:
        return declined_cls("the routed ids do not gather exactly two stacked slabs, each read by one aten::bmm")
    first, last = sorted(pairs, key=lambda p: execution_order.index(p.bmm_uid))
    walk.interior |= {u for p in pairs for u in (p.index_uid, p.bmm_uid)}
    (E_in, wide, H), (E_out, H_out, F) = walk.shape(first.weight_tid), walk.shape(last.weight_tid)
    if (E_in, E_out, H_out, wide) != (E, E, H, 2 * F):
        return declined_cls(f"the slabs {[E_in, wide, H]} and {[E_out, H_out, F]} are not a gated pair of {E} experts")
    rows = walk.column_of(first.x_tid)
    hidden_tid = _hidden_of(walk, rows) if rows else None
    if hidden_tid is None:
        return declined_cls(f"{first.bmm_uid} does not read each token's hidden state once per routed expert")

    split_uid = only_consumer_uid(consumer_map, walk.rows_of(ops[first.bmm_uid]["output_tensor_ids"][0]) or "")
    halves = split_halves_from_graph(ops, consumer_map, split_uid, tensors, F, declined_cls)
    if isinstance(halves, declined_cls):
        return halves
    gate_offset, act_uid, gated_uid, activation = halves
    walk.interior |= {split_uid, act_uid, gated_uid}
    if walk.column_of(last.x_tid) != ops[gated_uid]["output_tensor_ids"][0]:
        return declined_cls(f"the gated activation does not feed {last.bmm_uid}")

    down = walk.rows_of(ops[last.bmm_uid]["output_tensor_ids"][0])
    combine = _combine_of(walk, down, hidden_tid) if down else None
    if combine is None:
        return declined_cls("the expert rows are not weighted and summed over the k experts of each token")
    weights_tid, exit_tid = combine
    # as every stacked layer: the dispatchers weight the rows in the slabs' dtype
    dtypes = {t: (tensors.get(t) or {}).get("dtype") for t in (first.weight_tid, last.weight_tid, down, weights_tid)}
    if None in dtypes.values() or len(set(dtypes.values())) != 1:
        return declined_cls(f"the slabs, the expert rows and their weights are not of one dtype: {dtypes}")
    routed = walk_plain_router_weights(
        ops, tensors, consumer_map, ops[topk_uid]["output_tensor_ids"][0], None, declined_cls, stop_tid=weights_tid)
    if isinstance(routed, declined_cls):
        return routed
    err = verify_moe_closure(
        dag, ops, consumer_map, producer_map, walk.interior,
        {hidden_tid, ids_tid, weights_tid, first.weight_tid, last.weight_tid}, exit_tid, declined_cls)
    if err is not None:
        return err
    return emit_and_place_moe_op(
        ops, execution_order, tensors, consumer_map, producer_map, topk_uid, None, declared_norm, tok, walk.interior,
        hidden_tid, exit_tid, first.weight_tid, last.weight_tid, E, k, H, F, 1, gate_offset, 1, activation, ids_tid,
        weights_tid, routed[1], stacked_fused_op_fn, declined_cls)
