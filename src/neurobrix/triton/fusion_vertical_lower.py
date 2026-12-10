"""Triton-branch vertical fusion lowering (Phase -0.28).

Re-verifies planner-annotated matmul+unary-epilogue groups on live op
state (post-swiglu/rope) and mutates verified anchors into
`custom::mm_epilogue` / `custom::addmm_epilogue`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from neurobrix.core.optim.passes.fusion_vertical import (
    LAYOUT_TRANSPARENT,
    graph_output,
)

_ANCHORS = ("aten::mm", "aten::addmm")
_UNARY_EPILOGUES = frozenset({"aten::silu", "aten::gelu", "aten::relu", "aten::tanh", "aten::sigmoid"})


def _lower_one_vertical_group(
    group: Dict[str, Any],
    graph_outputs: Set[str],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    consumers: Dict[str, List[str]],
    rewire: Dict[str, str],
    drops: Set[str],
) -> bool:
    """Re-verify one planned vertical group on live ops and mutate its anchor in place."""
    a_op = ops_metadata.get(group["anchor_uid"])
    e_op = ops_metadata.get(group["epilogue_uid"])
    if a_op is None or e_op is None or a_op.get("op_type") not in _ANCHORS or e_op.get("op_type") not in _UNARY_EPILOGUES:
        return False

    cur, hops, reached = a_op, 0, False
    while hops <= 6:
        outs = cur.get("output_tensor_ids") or []
        if len(outs) != 1 or graph_output(outs[0], graph_outputs, tensors):
            break
        cons = consumers.get(outs[0], [])
        if len(cons) != 1:
            break
        if cons[0] == group["epilogue_uid"]:
            reached = True
            break
        nxt = ops_metadata.get(cons[0])
        if nxt is None or nxt.get("op_type") not in LAYOUT_TRANSPARENT:
            break
        cur = nxt
        hops += 1

    e_outs = e_op.get("output_tensor_ids") or []
    e_ins = e_op.get("input_tensor_ids") or []
    if not reached or len(e_outs) != 1 or len(e_ins) != 1 or graph_output(e_outs[0], graph_outputs, tensors):
        return False

    base = a_op["op_type"].split("::")[-1]
    a_op["op_type"] = f"custom::{base}_epilogue"
    kwargs = a_op.setdefault("attributes", {}).setdefault("kwargs", {})
    kwargs["epilogue"] = {"type": "scalar", "value": group["epilogue"]}
    kwargs["approximate"] = {"type": "scalar", "value": "tanh" if group.get("gelu_tanh") else "none"}
    rewire[e_outs[0]] = e_ins[0]
    drops.add(group["epilogue_uid"])
    return True


def lower_fusion_vertical_groups(
    plan: Dict[str, Any],
    graph_outputs: Set[str],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
) -> Tuple[Dict[str, str], Set[str], int, int]:
    """Re-verify planned vertical groups on live ops and mutate anchors into `custom::*_epilogue`."""
    consumers: Dict[str, List[str]] = {}
    for op_uid in execution_order:
        od = ops_metadata.get(op_uid)
        if od is not None:
            for t in od.get("input_tensor_ids", []):
                consumers.setdefault(t, []).append(op_uid)

    fused, skipped = 0, 0
    rewire: Dict[str, str] = {}
    drops: Set[str] = set()
    for group in plan.get("groups", []):
        if _lower_one_vertical_group(group, graph_outputs, tensors, ops_metadata, consumers, rewire, drops):
            fused += 1
        else:
            skipped += 1
    return rewire, drops, fused, skipped
