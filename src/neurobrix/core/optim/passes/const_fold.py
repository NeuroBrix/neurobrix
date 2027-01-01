"""const_fold - shared planner for load-time constant folding (Phase 2).

EXACT-gate pass (policy.py). Engine-neutral half: pure-dict analysis of
the graph a sequence compiles. It finds the operations that read weights
only and give the same value at every step; it never computes a value
and never imports torch (R33-compatible). Both sequences plan it at
their first compile, in the step they share (`core/runtime/
sequence_steps.SequenceSteps._extract_const_fold_partition`), where the
interceptors are known.

The PER-ENGINE half executes the partition ONCE through the mode's own
op machinery when the weights are bound and keeps the frontier values
as constants - byte-identical to the per-forward computation by
construction, because the same op callables run in the same order on
the same inputs under the same precision contract.

What never folds:
  - transpose/permute/detach class: owned by the per-engine view-based
    passes (`pretransposed` contract).
  - a view the running graph reads: it is free, and keeping it as a
    constant would keep the whole weight it looks at. It runs in the
    partition too when a folded computation reads it.
  - symbolic ops: an op whose attributes or output shape carry a
    symbol depends on a runtime extent; folding it would freeze the
    build value (the slice-attrs doctrine).
  - tensors a custom:: op touches: fused ops (custom::moe_fused)
    consume them through attribute contracts the planner does not model.
  - tensors that may share storage with one the graph writes into: the
    producer gave a fresh value at every step, the constant would keep
    the write.
  - an op an interceptor holds: its function is not the graph's own.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Set

from neurobrix.core.optim.passes.cse import NONDETERMINISTIC, VIEW_CLASS, mutates, written_storage

PASS_NAME = "const_fold"
PLAN_KEY = "_optim_const_fold"

# Owned by the existing per-engine view-based passes.
_VIEW_OWNED = {"aten::t", "aten::transpose", "aten::permute", "aten::detach"}


def _has_symbol(node) -> bool:
    if isinstance(node, dict):
        return node.get("type") == "symbol" or any(_has_symbol(v) for v in node.values())
    return isinstance(node, list) and any(_has_symbol(v) for v in node)


def attribute_tensor_ids(node, id_lists: bool = False) -> Set[str]:
    """Every tensor id an attribute subtree names; `id_lists` adds the plain lists of ids of the custom:: ops."""
    if isinstance(node, dict):
        found = {node["tensor_id"]} if isinstance(node.get("tensor_id"), str) else set()
        found.update(t for t in node.get("tensor_ids") or [] if isinstance(t, str))
        return found.union(*(attribute_tensor_ids(v, id_lists) for v in node.values()))
    if isinstance(node, list):
        found = {x for x in node if isinstance(x, str) and "::" in x} if id_lists else set()
        return found.union(*(attribute_tensor_ids(v, id_lists) for v in node))
    return set()


def _pinned_tensors(ops: Dict[str, Any], order: List[str], returned: Set[str]) -> Set[str]:
    """The tensors that must keep their producer: returned, written into, or read by a custom:: op."""
    pinned = returned | written_storage(ops, order)
    for uid in order:
        op = ops[uid]
        op_type = str(op.get("op_type", ""))
        if op_type.startswith("aten::") and not mutates(op_type):
            continue
        pinned.update(op.get("input_tensor_ids") or [], op.get("output_tensor_ids") or [])
        if not op_type.startswith("aten::"):
            pinned |= attribute_tensor_ids(op.get("attributes", {}), id_lists=True)
    return pinned


def plan_const_fold(dag: dict, intercepted: Optional[Callable[[str], bool]] = None) -> dict | None:
    """The foldable partition of `dag`, or None when nothing is foldable.

      op_uids        the ops executed once at bind time, in order
      hot_uids       those of them the running graph keeps too (views it reads)
      frontier_tids  the tensors that become load constants
      ops            a copy of the partition's ops: later passes rename the
                     graph's own, and a dropped producer is not folded away
    `intercepted(uid)`: whether an interceptor holds the op. The dag is not
    rewritten here.
    """
    ops: dict = dag.get("ops", {})
    tensors: dict = dag.get("tensors", {})
    order = [u for u in dag.get("execution_order", []) if u in ops]
    pinned = _pinned_tensors(ops, order, set(dag.get("output_tensor_ids") or []))

    reads = {u: set(ops[u].get("input_tensor_ids") or []) | attribute_tensor_ids(ops[u].get("attributes", {}))
             for u in order}
    readers: Dict[str, List[str]] = {}
    for uid in order:
        for tid in reads[uid]:
            readers.setdefault(tid, []).append(uid)

    const_tids = {tid for tid, t in tensors.items() if (t or {}).get("is_parameter") and tid not in pinned}
    const_ops: Set[str] = set()
    for uid in order:
        op = ops[uid]
        op_type = str(op.get("op_type", ""))
        outs = op.get("output_tensor_ids") or []
        if (not reads[uid] or not reads[uid] <= const_tids or not op_type.startswith("aten::")
                or op_type in NONDETERMINISTIC or op_type in _VIEW_OWNED or mutates(op_type)
                or any(o in pinned for o in outs) or _has_symbol(op.get("attributes", {}))
                or any(_has_symbol(((tensors.get(o) or {}).get("symbolic_shape") or {}).get("dims")) for o in outs)
                or (intercepted is not None and intercepted(uid))):
            continue
        const_ops.add(uid)
        const_tids.update(outs)

    # From the end: what the running graph reads. An op nobody reads stays in it, as before the fold.
    hot = {u for u in order if u not in const_ops}
    partition: Set[str] = set()
    frontier: List[str] = []
    for uid in reversed(order):
        if uid not in const_ops:
            continue
        outs = ops[uid].get("output_tensor_ids") or []
        read_by = {r for o in outs for r in readers.get(o, ())}
        if read_by & partition:
            partition.add(uid)
        if not read_by:
            hot.add(uid)
        elif read_by & hot:
            if ops[uid]["op_type"] in VIEW_CLASS:
                hot.add(uid)
            else:
                partition.add(uid)
                frontier.extend(o for o in outs if any(r in hot for r in readers.get(o, ())))
    if not frontier:
        return None
    op_uids = [u for u in order if u in partition]
    return {
        "pass": PASS_NAME,
        "op_uids": op_uids,
        "hot_uids": [u for u in op_uids if u in hot],
        "frontier_tids": sorted(frontier),
        "ops": {u: copy.deepcopy(ops[u]) for u in op_uids},
    }


def keep_requested(plan: dict, tids) -> List[str]:
    """The tensors of `tids` only the partition computes, added to its frontier: asked for after it was planned (a
    protected tensor), they are read at their own name like the others."""
    hot = set(plan["hot_uids"])
    inside = {t for u, op in plan["ops"].items() if u not in hot for t in op.get("output_tensor_ids") or []}
    added = sorted((inside & set(tids)) - set(plan["frontier_tids"]))
    plan["frontier_tids"] = sorted([*plan["frontier_tids"], *added])
    return added


def outside_inputs(plan: dict) -> List[str]:
    """The tensors the partition reads and does not compute, in order of first use."""
    produced = {t for op in plan["ops"].values() for t in op.get("output_tensor_ids") or []}
    tids: List[str] = []
    for u in plan["op_uids"]:
        op = plan["ops"][u]
        tids.extend(op.get("input_tensor_ids") or [])
        tids.extend(sorted(attribute_tensor_ids(op.get("attributes", {}))))
    return list(dict.fromkeys(t for t in tids if t not in produced))


def consumed_tensor_ids(dag: dict) -> Optional[List[str]]:
    """Every tensor id read by `dag` across `execution_order` and its `const_fold` partition, or None if unreadable."""
    ops = dag.get("ops")
    order = dag.get("execution_order")
    plan = dag.get(PLAN_KEY)
    has_fold = isinstance(plan, dict) and isinstance(plan.get("ops"), dict) and bool(plan.get("op_uids"))
    if not isinstance(ops, dict) or not isinstance(order, list) or (not order and not has_fold):
        return None
    tids: List[str] = []
    for op_uid in order:
        op = ops.get(op_uid) or {}
        tids.extend(op.get("input_tensor_ids") or ())
        tids.extend(sorted(attribute_tensor_ids(op.get("attributes", {}))))
    if has_fold:
        tids.extend(outside_inputs(plan))
    return tids


def partition_dag(dag: dict, plan: dict) -> dict:
    """The graph a nested sequence compiles to compute the frontier of `plan`: its own ops (a compile rewrites
    them), the tensors without their `folded_const` stamp, and no plan of its own."""
    frontier = set(plan["frontier_tids"])
    return {
        "ops": copy.deepcopy(plan["ops"]),
        "execution_order": list(plan["op_uids"]),
        "tensors": {tid: ({k: v for k, v in meta.items() if k != "folded_const"} if tid in frontier else meta)
                    for tid, meta in dag.get("tensors", {}).items()},
        "output_tensor_ids": list(plan["frontier_tids"]),
        "torch_dtype": dag.get("torch_dtype", ""),
        PLAN_KEY: None,
    }
