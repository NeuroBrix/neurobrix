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

import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from neurobrix.core.aten_names import (
    READ_STRETCHED_IN_PLACE, STORAGE_SHARERS, TORCH_COPIES_APART, TORCH_COPIES_STRETCHED, ZERO_ALLOC_OP_TYPES)
from neurobrix.core.runtime.op_arguments import op_argument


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


#: the ops that cut their input along one dimension: its schema position
_CUTS = {"aten::split": 2, "aten::split_with_sizes": 2, "aten::chunk": 2, "aten::unbind": 1, "aten::slice": 1,
         "aten::select": 1, "aten::narrow": 1}
#: the op uid of a temporal stream's state outputs (`stream.state_out::<k>`): the stream's own boundary, where a chunk's
#: state is copied out (`core/module/temporal_stream_runner.materialize_state`) and what the chunk before made is dead
STATE_OUT_PREFIX = "stream.state_out::"


def allocation_event(logs: Iterable[Any], kind: str, tid: Any, size: int = 0) -> None:
    """One allocation or free of a walk, written in each of its logs that is kept (None: not asked)."""
    for log in logs:
        if log is not None:
            log.append((kind, tid, size))


class ViewStorage:
    """The bytes a walk of a graph holds for a storage read by views: both engines free it with the last tensor that
    reads it, so a value cut in two and dead by its name is held whole while one part lives. A walk counts each view at
    its own size once it is made; what the storage holds beyond the views left is added here once its owner is freed.
    A stream's state is copied where it is made (`STATE_OUT_PREFIX`): no view. `alias`: {tensor: the buffer it lives
    in}; `logs`: the walk's allocation logs."""

    def __init__(self, alias: Mapping[Any, Any] = {}, logs: Iterable[Any] = ()) -> None:
        self._alias, self._logs = alias, tuple(logs)
        self._source: Dict[Any, Any] = {}               # view -> the storage it reads
        self._views: Dict[Any, Dict[Any, int]] = {}     # storage -> {live view: its bytes}
        self._strided: Dict[Any, int] = {}              # a part cut across the rows of its storage -> its bytes
        self._stretched: Dict[Any, float] = {}          # a view longer than what it reads -> the bytes of a dense copy
        self._dead: Dict[Any, int] = {}
        self._held: Dict[Any, int] = {}

    def made(self, uid: str, op: Mapping[str, Any], view: Any, live: Mapping[Any, int], shape_of: Any) -> None:
        """`op` made `view`, counted in `live` at its bytes: remembered when it reads the storage of a live tensor."""
        kind, source = op.get("op_type"), (op.get("input_tensor_ids") or (None,))[0]
        if kind not in STORAGE_SHARERS or view in self._alias or uid.startswith(STATE_OUT_PREFIX):
            return
        while source in self._alias:
            source = self._alias[source]
        if source not in live:
            return
        root = self._source[view] = self._source.get(source, source)
        self._views.setdefault(root, {})[view] = live[view]
        if source in self._strided or (kind in _CUTS and self._across_the_rows(kind, op.get("attributes") or {}, shape_of(source))):
            self._strided[view] = live[view]
        read, dense = math.prod(shape_of(source)), self._stretched.get(source, live[source])
        if source in self._stretched or (kind in ZERO_ALLOC_OP_TYPES and math.prod(shape_of(view)) != read):
            self._stretched[view] = dense * math.prod(shape_of(view)) / max(1, read)

    @staticmethod
    def _across_the_rows(kind: str, attrs: Dict[str, Any], shape: Sequence[int]) -> bool:
        dim = int(op_argument(attrs, "dim", _CUTS[kind], op=kind, when_none=0))
        stepped = kind == "aten::slice" and op_argument(attrs, "step", 4, op="aten::slice", when_none=1) != 1
        return stepped or any(int(n) != 1 for n in shape[:dim])

    def copied(self, op: Mapping[str, Any]) -> int:
        """The bytes a kernel of the tensor library copies while `op` runs: each part it reads that is cut across the rows
        of its storage, brought to one run first, and each stretched one (`READ_STRETCHED_IN_PLACE`: but by these). A view
        reads nothing."""
        kind = op.get("op_type")
        return 0 if kind in STORAGE_SHARERS else self._dense(op, True, kind not in READ_STRETCHED_IN_PLACE)

    def copied_by_torch(self, op: Mapping[str, Any]) -> int:
        """`copied`, of the PyTorch engine: its kernels read an operand with its strides, but for the ones named."""
        kind = op.get("op_type")
        return self._dense(op, kind in TORCH_COPIES_APART, kind in TORCH_COPIES_STRETCHED)

    def _dense(self, op: Mapping[str, Any], cut: bool, stretched: bool) -> int:
        reads = set(op.get("input_tensor_ids") or ())
        return int(sum((self._strided.get(t, 0) if cut else 0) + (self._stretched.get(t, 0) if stretched else 0) for t in reads))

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
