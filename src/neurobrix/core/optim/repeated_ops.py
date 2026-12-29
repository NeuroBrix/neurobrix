"""The ops a compile takes out because another tensor already holds their value, and what stays on the card for it.

One rule for the sequences, which take the ops out (`SequenceSteps._alias_repeated_ops`), and for Prism, which counts
the memory of the run they leave (`held_by_the_passes`). Graph analysis only: no tensor is read.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional

from neurobrix.core.optim.passes import algebraic, const_fold, cse


class Merged(NamedTuple):
    renamed: Dict[str, str]     # a tensor no op makes any more -> the one that holds its value
    computed_by: Dict[str, str]     # an op taken out -> the one that computes for it
    dropped: Dict[str, int]     # pass -> how many ops it took out


def merge_repeated_ops(dag: Dict[str, Any], execution_order: List[str],
                       distinct: Optional[Callable[[str], Any]] = None) -> Merged:
    """Take out of `dag` the ops whose output another tensor already holds: identities (`algebraic`), then repeated
    computations (`cse`). Their readers are rewritten to that tensor and they leave `execution_order` (the graph's own
    list). `distinct`: see `cse.plan_cse`."""
    ops = dag.get("ops", {})
    returned = set(dag.get("output_tensor_ids") or [])
    merged = Merged({}, {}, {})
    for planner in (algebraic.plan_algebraic, cse.plan_cse):
        plan = planner(dag, distinct)
        if not plan:
            continue
        rename: Dict[str, str] = {}
        for merge in plan["merges"]:            # in execution order: what an op reads is already renamed
            rename.update((gone, rename.get(kept, kept)) for gone, kept in merge["alias"])
            if merge["keep"]:
                merged.computed_by[merge["drop"]] = merge["keep"]
        lost = sorted(returned & rename.keys())
        if lost:
            raise RuntimeError(f"ZERO FALLBACK: {plan['pass']} would alias graph output {lost[0]!r} - the "
                               f"positional output contract is frozen")
        dropped = {merge["drop"] for merge in plan["merges"]}
        execution_order[:] = [u for u in execution_order if u not in dropped]
        for uid in execution_order:
            if uid in ops:
                cse.rename_tensor_refs(ops[uid], rename)
        for gone, kept in merged.renamed.items():
            merged.renamed[gone] = rename.get(kept, kept)
        merged.renamed.update(rename)
        merged.dropped[plan["pass"]] = len(dropped)
    return merged


class Held(NamedTuple):
    renamed: Dict[str, str]     # a tensor that is no buffer -> the one its readers read, alive to the last of them
    folded: FrozenSet[str]      # tensors a folded op makes once at load: no buffer in the run
    constants: List[str]        # the folded values the run reads: on the card from its first op to its last


def held_by_the_passes(dag: Dict[str, Any]) -> Held:
    """What the exact passes change in the memory of a run of `dag`, which is left as it is. Before a compile nobody
    knows its interceptors nor its precision contract: a repeated op one of them would keep apart is counted merged."""
    plan = dag[const_fold.PLAN_KEY] if const_fold.PLAN_KEY in dag else const_fold.plan_const_fold(dag)
    ops, gone, constants = dag.get("ops", {}), set(), []
    if plan:
        gone, constants = set(plan["op_uids"]) - set(plan["hot_uids"]), list(plan["frontier_tids"])
    order = [u for u in dag.get("execution_order", []) if u in ops and u not in gone]
    left = {**dag, "ops": {u: copy.deepcopy(ops[u]) for u in order}, "execution_order": order}
    folded = frozenset(t for u in gone for t in (ops.get(u) or {}).get("output_tensor_ids") or [])
    return Held(merge_repeated_ops(left, order).renamed, folded, constants)
