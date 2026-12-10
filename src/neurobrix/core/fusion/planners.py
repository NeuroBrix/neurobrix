"""Pure-Python DAG fusion planners (horizontal, vertical, and pattern)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from neurobrix.core.fusion.plan import (
    HorizontalFusionGroup,
    PatternFusionGroup,
    VerticalFusionGroup,
)
from neurobrix.core.optim.passes.fusion_horizontal import plan_fusion_horizontal
from neurobrix.core.optim.passes.fusion_vertical import (
    LAYOUT_TRANSPARENT,
    gelu_approximate,
    graph_output,
)

_VERTICAL_ANCHORS = ("aten::mm", "aten::addmm", "aten::bmm")
_UNARY_EPILOGUES = {
    "aten::silu": "silu",
    "aten::gelu": "gelu",
    "aten::relu": "relu",
    "aten::tanh": "tanh",
    "aten::sigmoid": "sigmoid",
}
_BINARY_EPILOGUES = {
    "aten::add": "add",
    "aten::mul": "mul",
}
_MAX_HOPS = 6


def _build_consumers_and_producers(dag: Dict[str, Any]) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    ops = dag.get("ops") or {}
    order = dag.get("execution_order") or []
    consumers: Dict[str, List[str]] = {}
    producer_pos: Dict[str, int] = {}
    for pos, uid in enumerate(order):
        op = ops.get(uid)
        if op is None:
            continue
        for tid in op.get("input_tensor_ids") or ():
            consumers.setdefault(tid, []).append(uid)
        for tid in op.get("output_tensor_ids") or ():
            producer_pos[tid] = pos
    return consumers, producer_pos


def _is_const_weight(tid: str, tensors: Dict[str, Any]) -> bool:
    t = tensors.get(tid) or {}
    return bool(t.get("is_parameter") or t.get("is_constant"))


def _plan_sibling_groups(
    dag: Dict[str, Any],
    op_type: str,
    src_idx: int,
    w_idx: int,
    bias_idx: Optional[int],
) -> List[HorizontalFusionGroup]:
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    buckets: Dict[Tuple[str, Tuple[int, ...]], List[Tuple[str, str, str, Optional[str]]]] = {}
    for uid in dag.get("execution_order") or ():
        op = ops.get(uid)
        if op is None or op.get("op_type") != op_type:
            continue
        ins = op.get("input_tensor_ids") or ()
        outs = op.get("output_tensor_ids") or ()
        if len(ins) <= max(src_idx, w_idx) or len(outs) != 1:
            continue
        src_tid, w_tid = ins[src_idx], ins[w_idx]
        if not _is_const_weight(w_tid, tensors):
            continue
        b_tid = ins[bias_idx] if bias_idx is not None and len(ins) > bias_idx else None
        if b_tid is not None and not _is_const_weight(b_tid, tensors):
            continue
        w_shape = tuple((tensors.get(w_tid) or {}).get("shape") or ())
        buckets.setdefault((src_tid, w_shape), []).append((uid, w_tid, outs[0], b_tid))
    groups: List[HorizontalFusionGroup] = []
    for (src_tid, _), items in buckets.items():
        if len(items) < 2:
            continue
        groups.append(HorizontalFusionGroup(
            op_type=op_type,
            source_tid=src_tid,
            op_uids=tuple(x[0] for x in items),
            weight_tids=tuple(x[1] for x in items),
            output_tids=tuple(x[2] for x in items),
            bias_tids=tuple(x[3] for x in items if x[3] is not None),
        ))
    return groups


def plan_horizontal(dag: Dict[str, Any]) -> List[HorizontalFusionGroup]:
    """Plan horizontal sibling fusion for aten::mm, aten::addmm, and aten::bmm."""
    groups: List[HorizontalFusionGroup] = []
    mm_plan = plan_fusion_horizontal(dag)
    if mm_plan:
        for g in mm_plan.get("groups", ()):
            groups.append(HorizontalFusionGroup(
                op_type="aten::mm",
                source_tid=g["source_tid"],
                op_uids=tuple(g["op_uids"]),
                weight_tids=tuple(g["weight_tids"]),
                output_tids=tuple(g["output_tids"]),
            ))
    groups.extend(_plan_sibling_groups(dag, "aten::addmm", src_idx=1, w_idx=2, bias_idx=0))
    groups.extend(_plan_sibling_groups(dag, "aten::bmm", src_idx=0, w_idx=1, bias_idx=None))
    return groups


def _binary_attrs_clean(e_op: Dict[str, Any]) -> bool:
    attrs = e_op.get("attributes") or {}
    kwargs = attrs.get("kwargs") or {}
    if set(attrs.keys()) - {"alpha", "kwargs"}:
        return False
    if set(kwargs.keys()) - {"alpha"}:
        return False
    alpha = attrs.get("alpha", kwargs.get("alpha"))
    if isinstance(alpha, dict):
        alpha = alpha.get("value")
    return alpha is None or alpha == 1 or alpha == 1.0


def _binary_other_ready(
    e_op: Dict[str, Any],
    chain_tid: str,
    e_pos: int,
    producer_pos: Dict[str, int],
    tensors: Dict[str, Any],
) -> Optional[str]:
    if not _binary_attrs_clean(e_op):
        return None
    ins = e_op.get("input_tensor_ids") or ()
    if len(ins) != 2 or chain_tid not in ins:
        return None
    other = ins[1] if ins[0] == chain_tid else ins[0]
    if other == chain_tid:
        return None
    p_pos = producer_pos.get(other)
    if p_pos is not None and p_pos >= e_pos:
        return None
    t_shape = (tensors.get(chain_tid) or {}).get("shape")
    o_shape = (tensors.get(other) or {}).get("shape")
    if t_shape and o_shape and tuple(t_shape) != tuple(o_shape):
        return None
    return other


def _collect_pinned_tids(ops: Dict[str, Any]) -> set[str]:
    """Collect tensor IDs pinned by custom:: contracts or in-place mutators."""
    pinned: set[str] = set()

    def collect_ids(node: Any) -> None:
        if isinstance(node, dict):
            tid = node.get("tensor_id")
            if isinstance(tid, str):
                pinned.add(tid)
            for v in node.values():
                collect_ids(v)
        elif isinstance(node, list):
            for v in node:
                collect_ids(v)
            if all(isinstance(x, str) for x in node):
                pinned.update(x for x in node if "::" in x)

    for op in ops.values():
        op_type = str(op.get("op_type", ""))
        if not op_type.startswith("aten::"):
            pinned.update(op.get("input_tensor_ids") or ())
            collect_ids(op.get("attributes", {}))
        elif op_type.endswith("_"):
            pinned.update(op.get("input_tensor_ids") or ())
            pinned.update(op.get("output_tensor_ids") or ())
    return pinned


def _build_vertical_group(
    anchor_uid: str,
    anchor_op_type: str,
    chain_tid: str,
    nxt_uid: str,
    nxt: Dict[str, Any],
    hops: int,
    tensors: Dict[str, Any],
    graph_outputs: set[str],
    pinned: set[str],
    producer_pos: Dict[str, int],
    pos_of_uid: Dict[str, int],
) -> Optional[VerticalFusionGroup]:
    nxt_type = nxt.get("op_type", "")
    e_outs = nxt.get("output_tensor_ids") or ()
    if len(e_outs) != 1 or graph_output(e_outs[0], graph_outputs, tensors) or e_outs[0] in pinned:
        return None
    if nxt_type in _UNARY_EPILOGUES:
        e_ins = nxt.get("input_tensor_ids") or ()
        if len(e_ins) != 1:
            return None
        approx = gelu_approximate(nxt) if nxt_type == "aten::gelu" else "none"
        if approx is None:
            return None
        return VerticalFusionGroup(
            anchor_uid=anchor_uid, anchor_op_type=anchor_op_type,
            epilogue_uid=nxt_uid, epilogue=_UNARY_EPILOGUES[nxt_type],
            gelu_tanh=(approx == "tanh"), via_hops=hops,
        )
    if nxt_type in _BINARY_EPILOGUES:
        if hops > 0:
            return None  # never fold binary epilogue across layout/shape hops
        other = _binary_other_ready(nxt, chain_tid, pos_of_uid.get(nxt_uid, 0), producer_pos, tensors)
        if other is None:
            return None
        return VerticalFusionGroup(
            anchor_uid=anchor_uid, anchor_op_type=anchor_op_type,
            epilogue_uid=nxt_uid, epilogue=_BINARY_EPILOGUES[nxt_type],
            via_hops=hops, other_input_tid=other,
        )
    return None


def _walk_vertical_chain(
    uid: str,
    ops: Dict[str, Any],
    tensors: Dict[str, Any],
    graph_outputs: set[str],
    pinned: set[str],
    consumers: Dict[str, List[str]],
    producer_pos: Dict[str, int],
    pos_of_uid: Dict[str, int],
    claimed: set[str],
) -> Optional[VerticalFusionGroup]:
    cur = ops[uid]
    for hops in range(_MAX_HOPS + 1):
        outs = cur.get("output_tensor_ids") or ()
        if len(outs) != 1 or graph_output(outs[0], graph_outputs, tensors) or outs[0] in pinned:
            return None
        cons = consumers.get(outs[0], ())
        if len(cons) != 1 or cons[0] in claimed or cons[0] not in ops:
            return None
        nxt_uid, nxt = cons[0], ops[cons[0]]
        nxt_type = nxt.get("op_type", "")
        if nxt_type in _UNARY_EPILOGUES or nxt_type in _BINARY_EPILOGUES:
            return _build_vertical_group(
                uid, ops[uid]["op_type"], outs[0], nxt_uid, nxt, hops,
                tensors, graph_outputs, pinned, producer_pos, pos_of_uid,
            )
        if nxt_type not in LAYOUT_TRANSPARENT:
            return None
        cur = nxt
    return None


def plan_vertical(dag: Dict[str, Any]) -> List[VerticalFusionGroup]:
    """Plan vertical matmul-anchor + epilogue chains with fail-closed safety guards."""
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    order = dag.get("execution_order") or []
    graph_outputs = set(dag.get("output_tensor_ids") or ())
    pinned = _collect_pinned_tids(ops)
    consumers, producer_pos = _build_consumers_and_producers(dag)
    pos_of_uid = {uid: i for i, uid in enumerate(order)}
    groups: List[VerticalFusionGroup] = []
    claimed: set[str] = set()
    for uid in order:
        op = ops.get(uid)
        if op is None or uid in claimed or op.get("op_type") not in _VERTICAL_ANCHORS:
            continue
        grp = _walk_vertical_chain(
            uid, ops, tensors, graph_outputs, pinned, consumers, producer_pos, pos_of_uid, claimed
        )
        if grp is not None:
            groups.append(grp)
            claimed.add(grp.anchor_uid)
            claimed.add(grp.epilogue_uid)
    return groups


def plan_swiglu(dag: Dict[str, Any]) -> List[PatternFusionGroup]:
    """Plan `aten::silu(x) * y` SwiGLU pattern pairs."""
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    order = dag.get("execution_order") or []
    graph_outputs = set(dag.get("output_tensor_ids") or ())
    consumers, _ = _build_consumers_and_producers(dag)
    groups: List[PatternFusionGroup] = []
    for uid in order:
        op = ops.get(uid)
        if op is None or op.get("op_type") != "aten::silu":
            continue
        outs = op.get("output_tensor_ids") or ()
        if len(outs) != 1 or graph_output(outs[0], graph_outputs, tensors):
            continue
        cons = consumers.get(outs[0], ())
        if len(cons) != 1:
            continue
        mul_op = ops.get(cons[0])
        if mul_op is None or mul_op.get("op_type") != "aten::mul":
            continue
        mul_outs = mul_op.get("output_tensor_ids") or ()
        if len(mul_outs) != 1:
            continue
        groups.append(PatternFusionGroup(
            pattern="swiglu",
            anchor_uid=uid,
            member_uids=(uid, cons[0]),
            output_tid=mul_outs[0],
        ))
    return groups


def plan_rope(dag: Dict[str, Any]) -> List[PatternFusionGroup]:
    """Plan HF-style `rotate_half` RoPE (`neg` -> `cat` -> `mul`/`add`) patterns."""
    ops = dag.get("ops") or {}
    order = dag.get("execution_order") or []
    consumers, _ = _build_consumers_and_producers(dag)
    groups: List[PatternFusionGroup] = []
    for uid in order:
        op = ops.get(uid)
        if op is None or op.get("op_type") != "aten::neg":
            continue
        outs = op.get("output_tensor_ids") or ()
        if len(outs) != 1:
            continue
        cons = consumers.get(outs[0], ())
        if len(cons) != 1:
            continue
        cat_op = ops.get(cons[0])
        if cat_op is None or cat_op.get("op_type") != "aten::cat":
            continue
        cat_outs = cat_op.get("output_tensor_ids") or ()
        if len(cat_outs) != 1:
            continue
        groups.append(PatternFusionGroup(
            pattern="rope",
            anchor_uid=uid,
            member_uids=(uid, cons[0]),
            output_tid=cat_outs[0],
        ))
    return groups
