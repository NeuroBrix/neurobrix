"""How each value of a graph lies in memory, followed through its views, for the walks that price a plan.

A transpose, a cut or an expand holds nothing of its own, but some kernels bring what it shows to one row-major run before
they read it: a copy as large as the view, beside everything else, until the op returns. How a result lies and what a
kernel copies are facts of the engine that runs the graph, so each branch hands its own rules (`LayoutRules`):
`triton/prism/operand_rules.py` asks the tensor library, `pytorch/prism/operand_rules.py` asks torch. Here they are
followed from op to op. No torch, no tensor library."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

from neurobrix.core.aten_names import STORAGE_SHARERS, VIEW_OP_TYPES

Numbers = Tuple[int, ...]


class Laid(NamedTuple):
    """How a value lies: its shape, and its strides in elements."""
    shape: Numbers
    strides: Numbers


def _sizes(shape: Iterable[Any]) -> Numbers:
    return tuple(int(n) for n in shape)


class LayoutRules(Protocol):
    """What one engine does of a value that does not lie row-major."""

    def row_major(self, shape: Numbers) -> Laid:
        """A value of `shape` that lies row-major."""

    def result(self, uid: str, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Optional[Laid]:
        """How the result of `op`, of `shape`, lies; None: row-major."""

    def copies_a_row_major_one(self, op_type: str) -> bool:
        """Whether the op may copy an operand that lies row-major: it walks it in another order."""

    def copied(self, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Iterable[int]:
        """The positions of the operands `op` copies to one row-major run before it reads them, each as many times as it
        is copied. `shape`: its result's, which decides whether a view is one or a copy."""

    def writes_in_its_copy(self, op_type: str) -> bool:
        """Whether the op writes its result in the copy it makes of its first operand, when both have one width."""


class OperandLayouts:
    """The values of one walk that do not lie row-major, each remembered when the op that makes it runs."""

    def __init__(self, rules: LayoutRules) -> None:
        self._rules = rules
        self._laid: Dict[Any, Laid] = {}

    def of(self, tid: Any, shape_of: Any, row_major: bool = False) -> Laid:
        """How the value `tid` lies, once the op that makes it ran."""
        laid = self._laid.get(tid)
        return laid if laid is not None and not row_major else self._rules.row_major(_sizes(shape_of(tid)))

    def made(self, uid: str, op: Mapping[str, Any], out: Any, shape_of: Any) -> None:
        """`op` made `out`: remembered when it does not lie row-major."""
        reads = [t for t in op.get("input_tensor_ids") or () if t is not None]
        if reads and (op.get("op_type") in STORAGE_SHARERS or any(t in self._laid for t in reads)):
            laid = self._rules.result(uid, op, [self.of(t, shape_of) for t in reads], _sizes(shape_of(out)))
            if laid is not None:
                self._laid[out] = laid

    def is_copied_by(self, op: Mapping[str, Any], out: Any, shape_of: Any) -> bool:
        """Whether `op`, a view by its name, copies what it is asked to show in `out`."""
        laid = self._laid.get((op.get("input_tensor_ids") or (None,))[0])
        return laid is not None and 0 in self._rules.copied(op, [laid], _sizes(shape_of(out)))

    def copied(self, op: Mapping[str, Any], shape_of: Any, bytes_of: Any, cast: Mapping[Any, int] = {}) -> int:
        """The bytes `op` copies of its operands before it reads them, a value it reads twice once. `bytes_of(tensor)`: what
        its elements take; `cast`: {operand: its bytes once the engine converted it, which leaves it row-major}."""
        reads = [t for t in op.get("input_tensor_ids") or () if t is not None]
        if not (self._rules.copies_a_row_major_one(op.get("op_type") or "") or any(t in self._laid for t in reads)):
            return 0
        operands, shape = [self.of(t, shape_of, t in cast) for t in reads], _sizes(shape_of(op["output_tensor_ids"][0]))
        times: Dict[Any, int] = {}
        for i, n in Counter(self._rules.copied(op, operands, shape)).items():
            times[reads[i]] = max(n, times.get(reads[i], 0))
        if (reads[0] in times and op["op_type"] not in VIEW_OP_TYPES and self._rules.writes_in_its_copy(op["op_type"])
                and bytes_of(op["output_tensor_ids"][0]) == bytes_of(reads[0])):
            del times[reads[0]]                                 # the copy is the result, counted already (a view's is not while it runs)
        return sum(n * int(cast[t] if t in cast else bytes_of(t)) for t, n in times.items())
