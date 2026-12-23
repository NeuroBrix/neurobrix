"""The state a request keeps on objects other requests share, held per request while their units interleave.

A request run as a generator (`core/runtime/steps.py`) leaves the device between two units, and another request's units
run there. What a unit reads from its executor (the variable resolver it bound, the helpers, the KV interceptors its ops
call, a module's random stream) must be the state of ITS request, not the one that ran last. A `SharedState` names those
slots once, for one shared object (an executor). Each request is a `RequestScope` on it; `turn()` is entered around every
unit. The slots change hands ONLY when the request that runs is not the one that ran last, so one request alone pays
nothing and the bytes of a request that runs alone do not change.

A request's first turn runs on whatever the previous one left: it sets up its own state from its inputs, as a request
always did. What the scope adds is the other half: the state a request holds is read back when another takes the object
over, and put back when it resumes.

Some requests cannot share an object at all (a served session's one cache wrapper, a sampling draw from one process-wide
stream, speculation): such a request `demand_alone`s by name, and a request that starts while it lives is refused by that
name. ZERO FALLBACK: never a silent serialisation.

stdlib only (no Torch, no library): both branches import it. One thread drives the units (the worker loop); a scope is
not a lock.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Generator, List, NamedTuple, Optional, Sequence


class MustWait(RuntimeError):
    """A refusal that means "not beside the requests that run now": the request may start once they have ended (the object
    belongs to a live request that needs it alone, or the card has no room for a second cache). A scheduler that holds
    the request until a sibling ends reads it; alone, it is the request's refusal by name, as any RuntimeError."""


class Slot(NamedTuple):
    """One piece of shared state: `read()` returns its current value, `write(value)` installs one."""
    name: str
    read: Callable[[], Any]
    write: Callable[[Any], None]


def attribute_slots(owner: Any, names: Sequence[str]) -> List[Slot]:
    """The slots that are plain attributes of `owner` (an absent attribute reads as None)."""
    return [Slot(n, (lambda n=n: getattr(owner, n, None)), (lambda v, n=n: setattr(owner, n, v))) for n in names]


class SharedState:
    """The slots one shared object keeps for whichever request runs on it, and the requests alive on it."""

    def __init__(self, slots: Sequence[Slot], name: str = "executor"):
        self.name = name
        self._slots = tuple(slots)
        self._owner: Optional["RequestScope"] = None     # the scope whose state the slots hold now
        self._live: List["RequestScope"] = []

    def scope(self, label: str) -> "RequestScope":
        """A request on this object, not yet alive: it is admitted when its first unit runs (`RequestScope.run`), so a
        request that never starts holds nothing."""
        return RequestScope(self, label)

    def admit(self, scope: "RequestScope") -> None:
        """The request goes alive, refused by name when a live one demanded to run alone."""
        for other in self._live:
            if other.alone_reason is not None:
                raise MustWait(
                    f"ZERO FALLBACK: a request cannot start on this {self.name} while '{other.label}' runs: it needs the "
                    f"{self.name} to itself ({other.alone_reason}); wait for it to finish")
        self._live.append(scope)

    @property
    def has_live(self) -> bool:
        return bool(self._live)

    def others_live(self, scope: "RequestScope") -> List["RequestScope"]:
        return [s for s in self._live if s is not scope]

    def acquire(self, scope: "RequestScope") -> None:
        """Make `scope` the request the slots hold: the one that ran before keeps what it left, `scope` gets back what it
        held (nothing yet for a first turn, which sets its own state up)."""
        if self._owner is scope:
            return
        if self._owner is not None:
            self._owner.state = [s.read() for s in self._slots]
        if scope.state is not None:
            for slot, value in zip(self._slots, scope.state):
                slot.write(value)
        self._owner = scope

    def release(self, scope: "RequestScope") -> None:
        if scope in self._live:
            self._live.remove(scope)
        if self._owner is scope:
            self._owner = None                    # what it left stays where it is, as a request that ran alone left it
        scope.state = None


class RequestScope:
    """One request on a `SharedState`: what it holds while another runs, and whether it needs the object to itself."""

    def __init__(self, shared: SharedState, label: str):
        self.shared = shared
        self.label = label
        self.state: Optional[list] = None
        self.alone_reason: Optional[str] = None
        #: what runs when this request ends, however it ends (after its steps closed, before it leaves the object): what
        #: the request made for itself alone, taken back. A cleanup is registered with `ends.append(cleanup)`; they run
        #: last made first (`_end`).
        self.ends: List[Callable[[], None]] = []

    @contextmanager
    def turn(self) -> Generator[None, None, None]:
        """Entered around each unit of the request."""
        self.shared.acquire(self)
        yield

    def _end(self) -> None:
        """The request's cleanups, last made first. Every one runs; the first that raised is raised after them."""
        pending, self.ends = self.ends, []
        failed: List[BaseException] = []
        for cleanup in reversed(pending):
            try:
                cleanup()
            except BaseException as error:           # noqa: BLE001 - an interrupt too: the others still run, the first is re-raised below
                failed.append(error)
        if failed:
            raise failed[0]

    def alone(self) -> bool:
        """No other request is alive on the object."""
        return not self.shared.others_live(self)

    def demand_alone(self, reason: str) -> None:
        """This request needs the object to itself for as long as it lives; refused by name when another is alive."""
        others = self.shared.others_live(self)
        if others:
            raise MustWait(
                f"ZERO FALLBACK: '{self.label}' needs the {self.shared.name} to itself ({reason}) and "
                f"{', '.join(repr(o.label) for o in others)} "
                f"{'is' if len(others) == 1 else 'are'} running on it; run it alone, or after them")
        self.alone_reason = reason

    def run(self, steps):
        """The request's units: `steps` (a generator) advanced one unit per turn, a yield between two, and the request
        closed (its steps closed inside a turn, so their cleanup sees this request's state) however it ends."""
        self.shared.admit(self)
        try:
            while True:
                with self.turn():
                    try:
                        next(steps)
                    except StopIteration as done:
                        return done.value
                yield
        finally:
            try:
                with self.turn():
                    steps.close()
            finally:
                try:
                    self._end()
                finally:
                    self.shared.release(self)       # a cleanup that raises is seen, and the request still leaves the object


def executor_slots(executor: Any, attributes: Sequence[str], extra: Sequence[Slot] = ()) -> List[Slot]:
    """The slots of an executor: the attributes its requests set up (`attributes`), the interceptors every graph executor
    it holds calls (a request's KV cache is installed that way), and `extra` (a module's process-wide state)."""
    from neurobrix.core.runtime.held_interceptors import held, hold

    def read():
        return {k: held(g) for k, g in (getattr(executor, "executors", None) or {}).items()}

    def write(state):
        for k, h in (state or {}).items():
            hold(executor.executors[k], h)

    return attribute_slots(executor, attributes) + [Slot("interceptors", read, write), *extra]
