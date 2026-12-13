"""The token-budget scheduler: several requests, one device, each tick runs at most one unit of work per request within
a budget of tokens.

A request is a chain of PHASES (a chunked prefill, then a decode). Each phase is a generator that yields after each unit
of work (`core/runtime/steps`); the scheduler advances it one `next()` at a time and runs another request's unit between
two of them. What the scheduler decides, and nothing else:

  budget    a tick's work is bounded by `token_budget` tokens, counted from what each unit COST (measured from the value it
            yielded), not from what it was expected to cost. Before running a unit the phase's `estimate` must fit in what
            is left of the budget;
  order     lower `priority` first (a decode before a prefill chunk, so a running request is not stalled behind a long
            prompt), then the request that waited longest;
  progress  the first unit of a tick always runs, and a request skipped for budget runs first, over budget if it must, on
            the next tick: a long chunk is never starved by a stream of short ones;
  failure   a request whose unit raises fails alone, its generators closed; the others go on.

Contexts a unit needs come in two kinds. State of the REQUEST (a recurrent-state reset on error) lives inside the phase's
generator: it stays entered across the yields and is left when the generator ends, fails or is cancelled (`close()` runs
its `finally`). State of the THREAD (Torch's inference mode) must not be held across a yield: two requests' generators
interleave on one thread, their exits no longer nest, and one request would run on without the mode the other left. It is
the phase's `around`, entered by the scheduler around each unit and left before the next request's unit. The scheduler
enters nothing else. The budget is the caller's: it is a constructor argument with no default."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, Dict, Generator, List, Optional, Sequence

WAITING, RUNNING, DONE, FAILED, CANCELLED = "waiting", "running", "done", "failed", "cancelled"
_ENDED = (DONE, FAILED, CANCELLED)


def cumulative(previous: Optional[int], now: int) -> int:
    """Cost of a unit whose generator yields a running total (a chunked prefill yields the rows run so far)."""
    return int(now) - int(previous or 0)


def per_step(tokens: int) -> Callable[[Any, Any], int]:
    """Cost of a unit that is always `tokens` (a decode step is one token), whatever it yielded."""
    return lambda previous, now: tokens


@dataclass(frozen=True)
class Phase:
    """One stretch of a request. `start(carry)` returns its generator, `carry` being what the previous phase returned
    (None for the first); `estimate` is the tokens a unit is expected to cost, `measure(previous, now)` the tokens it
    cost, from its two last yields; `around()`, when given, returns the context manager (the thread's inference mode) the
    scheduler enters around each unit of this phase."""
    name: str
    start: Callable[[Any], Generator]
    estimate: int
    measure: Callable[[Any, Any], int]
    priority: int = 0
    around: Optional[Callable[[], ContextManager]] = None


@dataclass(frozen=True)
class Unit:
    """One unit the scheduler ran: whose, in which phase, at what cost."""
    job_id: str
    phase: str
    cost: int


class Job:
    """A request's progress through its phases."""

    def __init__(self, job_id: str, phases: Sequence[Phase], order: int):
        self.id, self.phases, self.order = job_id, list(phases), order
        self.state, self.result, self.error = WAITING, None, None
        self.tokens = 0
        self.skipped = False
        self._index, self._gen, self._carry, self._last = 0, None, None, None

    @property
    def phase(self) -> Phase:
        return self.phases[self._index]

    @property
    def ended(self) -> bool:
        return self.state in _ENDED

    def close(self, state: str) -> None:
        """End the job in `state`; the open generator is closed so its `finally` clauses run now."""
        gen, self._gen, self.state = self._gen, None, state
        if gen is not None:
            gen.close()

    def advance(self) -> int:
        """Run until the next yield (its cost) or the end of the last phase (cost of nothing: 0). A raise ends the job."""
        self.state = RUNNING
        try:
            return self._advance()
        except Exception as error:
            self.error = error
            self.close(FAILED)
            return 0

    def _advance(self) -> int:
        while True:
            if self._gen is None:
                self._gen, self._last = self.phase.start(self._carry), None
            try:
                with (self.phase.around or nullcontext)():
                    now = next(self._gen)
            except StopIteration as done:
                self._carry, self._gen = done.value, None
                self._index += 1
                if self._index == len(self.phases):
                    self.result = self._carry
                    self.state = DONE
                    return 0
                continue
            cost = int(self.phase.measure(self._last, now))
            self._last, self.tokens = now, self.tokens + cost
            return cost


class TokenBudgetScheduler:
    """Runs jobs' units, `tick` by `tick`, within a token budget."""

    def __init__(self, token_budget: int):
        if int(token_budget) <= 0:
            raise ValueError(f"the token budget must be positive, got {token_budget!r}")
        self.token_budget = int(token_budget)
        self.jobs: Dict[str, Job] = {}
        self._submitted = 0

    @property
    def active(self) -> List[Job]:
        return [job for job in self.jobs.values() if not job.ended]

    @property
    def idle(self) -> bool:
        return not self.active

    def submit(self, job_id: str, phases: Sequence[Phase]) -> Job:
        if job_id in self.jobs:
            raise ValueError(f"job {job_id!r} is already submitted")
        if not phases:
            raise ValueError(f"job {job_id!r} has no phase to run")
        self._submitted += 1
        self.jobs[job_id] = job = Job(job_id, phases, self._submitted)
        return job

    def cancel(self, job_id: str) -> bool:
        """Cancel a job that has not ended; its generator is closed. False when it had already ended."""
        job = self.jobs[job_id]
        if job.ended:
            return False
        job.close(CANCELLED)
        return True

    def tick(self) -> List[Unit]:
        """One pass: each active job gets at most one unit, in order, while the budget lasts."""
        ran: List[Unit] = []
        left = self.token_budget
        for job in sorted(self.active, key=lambda j: (j.phase.priority, not j.skipped, j.order)):
            if ran and not job.skipped and job.phase.estimate > left:
                job.skipped = True
                continue
            phase = job.phase.name
            cost = job.advance()
            job.skipped = False
            left -= cost
            ran.append(Unit(job.id, phase, cost))
        return ran

    def run(self) -> List[List[Unit]]:
        """Tick until every job has ended; the units of each tick, in order."""
        ticks: List[List[Unit]] = []
        while not self.idle:
            ticks.append(self.tick())
        return ticks
