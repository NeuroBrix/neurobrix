"""FirstBlockRun: bind a first-block cache to one compiled sequence, for either branch.

One responsibility: from a compiled sequence's graph, ops (`op_uid`, `output_slots`, `kill_slots`) and slot map,
resolve the arena slots that hold the stream after the first block and after the last, the ops that stand in for
the tail, and what the loop's per-op hook does (`after_op`). The cache decides (`first_block_cache.py`), the cut
comes from dataflow (`core/optim/block_cut.py`); the three tensor callbacks are the branch's (nbxtensor on the
Triton branch, torch on the PyTorch one), so this module imports no tensor library.

Contract. `plan_first_block_run(cache, dag, ops, tid_to_slot, tensor_fns)` returns a `FirstBlockRun`, refusing by name
(ZERO FALLBACK) a graph with no repeated block stack.
"""
from __future__ import annotations

from typing import Any, Callable, List, NamedTuple, Optional

from neurobrix.core.flow.first_block_cache import FirstBlockCache
from neurobrix.core.optim.block_cut import FirstBlockCutUnavailable, find_first_block_cut


class TensorFns(NamedTuple):
    """The three tensor operations a branch lends the cache."""
    rel_l1: Callable[[Any, Any], float]
    add: Callable[[Any, Any], Any]
    sub: Callable[[Any, Any], Any]


class FirstBlockRun:
    def __init__(self, cache: FirstBlockCache, fns: TensorFns, head_idx: int, tail_idx: int, head_slot: int,
                 tail_slot: int, skip_flags: List[bool], freed_on_skip: List[int]):
        self.cache, self.fns, self.head_idx, self.tail_idx = cache, fns, head_idx, tail_idx
        self.head_slot, self.tail_slot = head_slot, tail_slot
        self.skip_flags, self.freed_on_skip = skip_flags, freed_on_skip
        self._head: Any = None

    def after_op(self, op_idx: int, arena, free: Callable[[Any], None], base_skip: Optional[List[bool]]):
        """Called after every op: at the first block's end decide and (on a skip) stand in for the tail; at the
        tail's end (executed) record the residual. Returns the per-op skip list the loop reads from now on.
        `free(tensor)` releases what a skipped op would have released."""
        if op_idx == self.head_idx:
            head = arena[self.head_slot]
            if self.cache.decide(head, self.fns.rel_l1):
                arena[self.tail_slot] = self.cache.stand_in(head, self.fns.add)
                for s in self.freed_on_skip:
                    if arena[s] is not None:
                        free(arena[s])
                        arena[s] = None
                self._head = None
                return self.skip_flags if base_skip is None else [a or b for a, b in zip(base_skip, self.skip_flags)]
            self._head = head
        elif op_idx == self.tail_idx and self._head is not None:
            self.cache.record(self._head, arena[self.tail_slot], self.fns.sub)
            self._head = None
        return base_skip


def plan_first_block_run(cache: FirstBlockCache, dag: dict, ops, tid_to_slot: dict, fns: TensorFns) -> FirstBlockRun:
    """`dag` is the graph as the sequence runs it (compile rewrote it in place); `ops` its compiled ops."""
    tensors, ops_by_uid, order = dag["tensors"], dag["ops"], dag["execution_order"]
    try:
        cut = find_first_block_cut({"tensors": tensors, "ops": ops_by_uid, "execution_order": order,
                                    "output_tensor_ids": dag.get("output_tensor_ids", [])})
    except FirstBlockCutUnavailable as why:
        raise RuntimeError(f"ZERO FALLBACK: the first-block cache needs a repeated block stack, and this component "
                           f"has none: {why}") from None
    at = {op.op_uid: i for i, op in enumerate(ops)}
    flags = [False] * len(ops)
    for i in cut.skip:
        flags[at[order[i]]] = True
    head_slot, tail_slot = tid_to_slot[cut.head_tid], tid_to_slot[cut.tail_tid]
    made = {s for i in cut.skip for s in ops[at[order[i]]].output_slots}
    freed = sorted({s for i in cut.skip for s in ops[at[order[i]]].kill_slots if s != tail_slot and s not in made})
    return FirstBlockRun(cache, fns, at[order[cut.head_end]], at[order[cut.tail_end]], head_slot, tail_slot,
                         flags, freed)
