"""BlockCut: find, from dataflow alone, the span of a denoiser that repeats and can be skipped.

One responsibility: from a component graph (tensors, ops, execution order) return the two cuts of its
repeated-block stack, `FirstBlockCut(head_end, tail_end, head_tid, tail_tid, units, skip)`: the head is every op up to
and including the FIRST repeated unit (its output `head_tid` is the residual stream), the tail is the
remaining units, ending at `tail_tid`, a tensor of the same shape and dtype as `head_tid`. A cache that
knows `tail_out - head_out` of an executed step can then stand in for the tail on a similar step.

Contract. Input: the graph dict (`tensors`, `ops`, `execution_order`); standard library only, no model,
family or layer-type name: the stream is the large activation that crosses a cut alone, a unit is what
repeats between such cuts (compared by op types). Output: a `FirstBlockCut`. Refusals, by name:
`FirstBlockCutUnavailable` when the graph has no repeated stack (a non-DiT graph), when the tail does not
hand exactly one tensor to what follows it, or when the stream changes shape across the tail.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Dict, List, Optional, Sequence, Tuple


class FirstBlockCutUnavailable(RuntimeError):
    """The graph has no span a first-block cache can stand in for (named, never a fallback)."""


@dataclass(frozen=True)
class FirstBlockCut:
    head_end: int        # execution-order index of the op that produces head_tid (the first unit's last)
    tail_end: int        # index of the op that produces tail_tid (the last unit's last)
    head_tid: str        # the stream after the first unit
    tail_tid: str        # the stream after the last unit (same shape and dtype as head_tid)
    units: int           # repeated units in the stack (the tail holds units - 1 of them)
    skip: Tuple[int, ...]  # the execution-order indices a cache replaces: the tail's ops that read the stream


_MIN_UNITS = 3           # fewer repeats than this is not a stack worth a cache


def _numel(meta: Dict[str, Any]) -> int:
    shape = meta.get("shape") or []
    return prod(int(d) for d in shape) if shape and all(isinstance(d, int) for d in shape) else 0


def _crossings(tensors: Dict[str, Any], ops: Dict[str, Any], order: Sequence[str]) -> List[List[str]]:
    """For each position p: the produced activations alive across the cut after op p."""
    produced_at: Dict[str, int] = {}
    last_use: Dict[str, int] = {}
    for i, uid in enumerate(order):
        op = ops.get(uid) or {}
        for t in op.get("input_tensor_ids") or []:
            last_use[t] = i
        for t in op.get("output_tensor_ids") or []:
            produced_at[t] = i
    starts: Dict[int, List[str]] = {}
    for t, born in produced_at.items():
        if last_use.get(t, born) > born:
            starts.setdefault(born, []).append(t)
    alive: set = set()
    out: List[List[str]] = []
    ends: Dict[int, List[str]] = {}
    for t, born in produced_at.items():
        if last_use.get(t, born) > born:
            ends.setdefault(last_use[t], []).append(t)
    for i in range(len(order)):
        alive.update(starts.get(i, ()))
        alive.difference_update(ends.get(i, ()))        # read for the last time by op i: it does not cross the cut
        out.append(sorted(alive))
    return out


def find_first_block_cut(graph: Dict[str, Any]) -> FirstBlockCut:
    tensors, ops = graph.get("tensors") or {}, graph.get("ops") or {}
    order = list(graph.get("execution_order") or [])
    if len(order) < 8:
        raise FirstBlockCutUnavailable("the graph is too short to hold a repeated block stack")
    cross = _crossings(tensors, ops, order)
    sizes = {t: _numel(tensors.get(t) or {}) for row in cross for t in row}
    if not sizes or max(sizes.values()) == 0:
        raise FirstBlockCutUnavailable("no activation of known size crosses the graph")
    # the stream is the large size that stays alive the longest across the graph (a residual is held through its
    # whole block; an expanded hidden state lives for a few ops): the size with the most cut-crossings
    held: Dict[int, int] = {}
    for row in cross:
        for t in row:
            if sizes[t] * 16 >= max(sizes.values()):
                held[sizes[t]] = held.get(sizes[t], 0) + 1
    stream = max(held, key=lambda n: (held[n], n))
    # a stream boundary: one activation of at least the stream's size crosses alone (the small ones are conditioning)
    cuts: List[Tuple[int, str]] = []
    for p, row in enumerate(cross):
        big = [t for t in row if sizes[t] >= stream]
        if len(big) == 1 and sizes[big[0]] == stream and (not cuts or cuts[-1][1] != big[0]):
            cuts.append((p, big[0]))
    if len(cuts) < _MIN_UNITS + 1:
        raise FirstBlockCutUnavailable("no repeated block stack: too few stream boundaries")
    # the segment between two boundaries, as its op types; a unit is the smallest group that repeats
    sigs = [tuple((ops.get(u) or {}).get("op_type", "") for u in order[cuts[i][0] + 1:cuts[i + 1][0] + 1])
            for i in range(len(cuts) - 1)]
    best: Optional[Tuple[int, int, int]] = None          # (units, first segment index, group size m)
    for m in range(1, min(8, len(sigs) // _MIN_UNITS) + 1):
        i = 0
        while i + m < len(sigs):
            j = i
            while j + m < len(sigs) and sigs[j] == sigs[j + m]:
                j += 1
            reps = (j - i) // m + 1                       # whole groups in the run [i, j + m)
            if reps >= _MIN_UNITS and (best is None or reps * m > best[0] * best[2]):
                best = (reps, i, m)
            i = max(j, i) + 1
    if best is None:
        raise FirstBlockCutUnavailable("no repeated block stack: no segment group repeats")
    reps, first, m = best
    head_pos, head_tid = cuts[first + m]                  # after the first group
    tail_pos, tail_tid = cuts[first + reps * m]           # after the last whole group
    hm, tm = tensors.get(head_tid) or {}, tensors.get(tail_tid) or {}
    if hm.get("shape") != tm.get("shape") or hm.get("dtype") != tm.get("dtype"):
        raise FirstBlockCutUnavailable(f"the stream changes shape or dtype across the tail ({head_tid} -> {tail_tid})")
    # the ops a cache replaces: those of the tail that read the stream (the conditioning ops the graph happens to
    # place in the tail do not, and keep running); they must hand what follows exactly the one tail tensor
    made_at = {t: i for i, u in enumerate(order) for t in (ops.get(u) or {}).get("output_tensor_ids") or []}
    head_pos, tail_pos = made_at[head_tid], made_at[tail_tid]      # the ops that PRODUCE the two stream tensors
    reach = {head_tid}
    skip: List[int] = []
    for i in range(head_pos + 1, tail_pos + 1):
        op = ops.get(order[i]) or {}
        if reach.intersection(op.get("input_tensor_ids") or []):
            skip.append(i)
            reach.update(op.get("output_tensor_ids") or [])
    skipped_out = {t for i in skip for t in (ops.get(order[i]) or {}).get("output_tensor_ids") or []}
    in_skip = set(skip)
    leaks = sorted({t for i, u in enumerate(order) if i not in in_skip
                    for t in (ops.get(u) or {}).get("input_tensor_ids") or [] if t in skipped_out and t != tail_tid})
    outs = sorted(t for t in (graph.get("output_tensor_ids") or []) if t in skipped_out and t != tail_tid)
    if leaks or outs or tail_tid not in skipped_out:
        raise FirstBlockCutUnavailable(f"the tail hands more than the stream to what follows it: {(leaks + outs)[:3]}")
    return FirstBlockCut(head_pos, tail_pos, head_tid, tail_tid, reps, tuple(skip))
