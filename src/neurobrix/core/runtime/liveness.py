"""The liveness of a graph - ONE rule for every engine that frees a tensor or prices its lifetime.

Three copies of this rule existed and drifted (stage B P1, 2026-10-10): the placement estimate
(pytorch/prism/profiler.py) read an op's `input_tensor_ids`, the Triton sequence and the compiled
sequential executor read the tensors the op's `attributes` args/kwargs reference - the ones the
op actually receives. Over the 49 containers (610 811 ops) the two sources agree on every
activation; they differ only on 62 `aten::lift_fresh` ops of one graph, whose `param::` constant
named by `input_tensor_ids` is not the one the args pass - constants are never freed, so no
lifetime moves. The rule below reads the args/kwargs: what the runtime frees is what the
simulation prices.

A tensor dies after the last op that references it. A tensor produced and never referenced by any
op dies at the op that produced it (the dead-output rule: a text encoder's ~1 041 detach results,
a VAE's never-read conv-cache clones, a transformer's layer-norm statistics would otherwise live to
the end of the pass). The caller passes its own execution order - after its own fusions - and
removes what it never frees (weights, graph inputs, graph outputs) through `dead_at_op`.

Plain graph data only, no torch and no tensor library: imported by the Triton branch (R33) and by the compiled engine alike.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

from neurobrix.core.aten_names import STORAGE_SHARERS
from neurobrix.core.runtime.op_arguments import graph_argument


def _collect(arg: Any, out: List[str]) -> None:
    if not isinstance(arg, dict):
        return
    kind = arg.get("type")
    if kind in ("tensor", "tensor_ref"):
        tid = arg.get("tensor_id")
        if tid:
            out.append(tid)
    elif kind == "tensor_tuple":
        out.extend(arg.get("tensor_ids", []))
    elif kind == "list":
        for item in arg.get("value", []):
            _collect(item, out)


def op_tensor_refs(op: Mapping[str, Any]) -> List[str]:
    """The tensor ids an op receives, in argument order: its args, then its kwargs."""
    out: List[str] = []
    attrs = op.get("attributes") or {}
    for arg in attrs.get("args", []):
        _collect(arg, out)
    for arg in (attrs.get("kwargs") or {}).values():
        _collect(arg, out)
    return out


def last_uses(execution_order: Sequence[str], ops: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    """tensor id -> index in `execution_order` of the op after which it is dead."""
    last: Dict[str, int] = {}
    for idx, uid in enumerate(execution_order):
        op = ops.get(uid)
        if op is None:
            continue
        for tid in op_tensor_refs(op):
            last[tid] = idx
    for idx, uid in enumerate(execution_order):
        op = ops.get(uid)
        if op is None:
            continue
        for tid in op.get("output_tensor_ids", []):
            if tid not in last:
                last[tid] = idx
    return last


def slot_last_uses(last: Mapping[str, int], tid_to_slot: Mapping[str, int]) -> Dict[int, int]:
    """`last_uses` mapped onto an arena: a slot dies after the last op that needs ANY tensor it holds
    (a slot shared by aliases - an eliminated detach reuses its input's slot - lives to the latest)."""
    out: Dict[int, int] = {}
    for tid, idx in last.items():
        s = tid_to_slot.get(tid)
        if s is not None and idx > out.get(s, -1):
            out[s] = idx
    return out


def dead_at_op(last: Mapping[Any, int], protected: Iterable[Any]) -> Dict[int, List[Any]]:
    """op index -> the keys freed after it, `protected` (never freed) left out."""
    keep = set(protected)
    out: Dict[int, List[Any]] = {}
    for key, idx in last.items():
        if key not in keep:
            out.setdefault(idx, []).append(key)
    return out


#: the views whose values keep their source's layout, and those that cut it along one dimension (its schema position)
_KEEPS_RUNS = frozenset({"aten::view", "aten::_unsafe_view", "aten::unsqueeze", "aten::squeeze", "aten::alias"})
_CUTS = {"aten::split": 2, "aten::split_with_sizes": 2, "aten::chunk": 2, "aten::unbind": 1}
_CUTS_ONE = {"aten::slice": 1, "aten::select": 1, "aten::narrow": 1}


def allocation_event(logs: Iterable[Any], kind: str, tid: Any, size: int = 0) -> None:
    """One allocation or free of a walk, written in each of its logs that is kept (None: not asked)."""
    for log in logs:
        if log is not None:
            log.append((kind, tid, size))


class ViewStorage:
    """The bytes a walk of a graph still holds for the tensors it freed: a view shares its source's storage, which both
    engines free with the last tensor that reads it, so a value cut in two and dead by its name is held whole while one
    part lives. A walk counts each view at its own size once it is made. Where the view's values lie in one run, those
    bytes are the storage's own: the rest of the storage alone is added. A part of a cut across its rows is copied by the
    kernel that reads it, and that copy is not in the graph: the bytes counted for it are the copy's, and the whole
    storage is added. `alias`: {tensor: the buffer it lives in}; `logs`: the walk's allocation logs."""

    def __init__(self, alias: Mapping[Any, Any] = {}, logs: Iterable[Any] = ()) -> None:
        self._alias, self._logs = alias, tuple(logs)
        self._source: Dict[Any, Any] = {}               # view -> the storage it reads
        self._views: Dict[Any, Dict[Any, int]] = {}     # storage -> {live view: its bytes of the storage, 0 for a copy's}
        self._scattered: set = set()                    # the views whose values do not lie in one run
        self._dead: Dict[Any, int] = {}
        self._held: Dict[Any, int] = {}

    def made(self, op: Mapping[str, Any], view: Any, live: Mapping[Any, int], shape_of: Any) -> None:
        """`op` made `view`, counted in `live` at its bytes: remembered when it reads the storage of a live tensor."""
        kind, source = op.get("op_type"), (op.get("input_tensor_ids") or (None,))[0]
        if kind not in STORAGE_SHARERS or view in self._alias:
            return
        while source in self._alias:
            source = self._alias[source]
        if source not in live:
            return
        scattered = source in self._scattered or not self._in_one_run(kind, op.get("attributes") or {}, shape_of, source)
        if scattered:
            self._scattered.add(view)
        root = self._source[view] = self._source.get(source, source)
        self._views.setdefault(root, {})[view] = 0 if scattered and kind in _CUTS else live[view]

    @staticmethod
    def _in_one_run(kind: str, attrs: Dict[str, Any], shape_of: Any, source: Any) -> bool:
        position = _CUTS.get(kind, _CUTS_ONE.get(kind))
        if position is None:
            return kind in _KEEPS_RUNS
        shape, dim = list(shape_of(source)), int(graph_argument(attrs, "dim", position, 0))
        one_step = kind != "aten::slice" or graph_argument(attrs, "step", 4, 1) == 1
        return one_step and all(int(n) == 1 for n in shape[:dim if dim >= 0 else len(shape) + dim])

    def freed(self, tid: Any, size: int) -> int:
        """What the storage of `tid` adds to the live bytes (or gives back) once the walk frees `tid`, counted at `size`."""
        root = self._source.get(tid, tid)
        if root == tid:
            self._dead[tid] = size
        else:
            self._views[root].pop(tid, None)
        left, before = self._views.get(root), self._held.get(root, 0)
        now = self._held[root] = max(0, self._dead[root] - sum(left.values())) if left and root in self._dead else 0
        if before and before != now:
            allocation_event(self._logs, "free", ("held", root))
        if now and before != now:
            allocation_event(self._logs, "alloc", ("held", root), now)
        return now - before
