"""One batch of stepped requests: their units interleaved on the worker's thread until every one has ended.

The worker (serving/worker.py) keeps the queue and its barriers; a `Batch` is what runs between two barriers. It starts the
stepped jobs the worker hands it while there is room (`max_concurrent`), advances them one unit each per tick of a
`TokenBudgetScheduler`, ends each with its outcome, holds a request refused with `MustWait` while others are live and starts
it again when one of them ends, and, when a unit raises what the scheduler does not catch (an interrupt), ends every live
and held job with that error so the thread goes on, as a plain call's job does.

stdlib only (and the scheduler, itself stdlib only): it carries jobs, never compute.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Optional

from neurobrix.core.serving.request_scope import MustWait
from neurobrix.core.serving.scheduler import DONE, Phase, TokenBudgetScheduler, per_step


class Batch:
    """`take()` returns the next queued stepped job or None; `ended(job)` is called once per job when it is over (its
    `result` or `error` set)."""

    def __init__(self, max_concurrent: int, token_budget: int, take: Callable[[], Optional[Any]], ended: Callable[[Any], None]):
        self._max = max_concurrent
        self._take, self._ended = take, ended
        self._sched = TokenBudgetScheduler(token_budget)
        self._live: Dict[str, Any] = {}
        self._held: List[Any] = []
        self._keys = itertools.count(1)          # the scheduler's keys: unique across the batch, never a client's op id

    def run(self, first) -> None:
        self._start(first)
        while self._live or self._held:
            self._fill()
            if not self._live:
                continue
            try:
                self._sched.tick()
            except BaseException as error:        # an interrupt in a unit: Job.advance catches Exception only
                self._abort(error)
                continue
            self._reap()

    def _fill(self) -> None:
        while len(self._live) < self._max:
            if self._held and not self._live:
                self._start(self._held.pop(0))
                continue
            nxt = self._take()
            if nxt is None:
                break
            self._start(nxt)

    def _reap(self) -> None:
        """End the jobs the tick finished; for each request that really ended, one held request starts again."""
        really_ended = 0
        for key in [k for k in self._live if self._sched.jobs[k].ended]:
            deferred = len(self._held)
            self._finish(key)
            really_ended += len(self._held) == deferred      # a request that was held did not end
        for _ in range(min(really_ended, len(self._held))):
            self._start(self._held.pop(0))

    def _start(self, job) -> None:
        work = job.stepped
        try:
            with work.around():
                began = work.begin()
        except BaseException as error:            # a begin that raises ends the job with it
            job.error = error
            self._ended(job)
            return
        if not began:
            job.result = (None, None)
            self._ended(job)
            return
        key = f"{job.name}#{next(self._keys)}"
        self._sched.submit(key, [Phase("request", lambda carry, w=work: w.steps(), 1, per_step(1), around=work.around)])
        self._live[key] = job

    def _finish(self, key: str) -> None:
        job, sj = self._live.pop(key), self._sched.jobs.pop(key)       # retired from the scheduler: nothing accumulates
        if sj.state != DONE and isinstance(sj.error, MustWait) and self._live:
            self._held.append(job)                # not beside the others: it starts again when one of them ends
            return
        try:
            with job.stepped.around():
                job.result = job.stepped.end(sj.result, sj.error)
        except BaseException as error:
            job.error = error
        self._ended(job)

    def _abort(self, error: BaseException) -> None:
        """Every live and held job ends with `error`; the worker thread goes on."""
        for key in list(self._live):
            try:
                self._sched.cancel(key)
            except BaseException:                 # noqa: BLE001 - the jobs end with the first error; the others are closed all the same
                pass
            job = self._live.pop(key)
            self._sched.jobs.pop(key, None)
            try:
                with job.stepped.around():
                    job.stepped.end(None, error)
            except BaseException:                 # noqa: BLE001 - the error handed to the caller is the unit's own
                pass
            job.error = error
            self._ended(job)
        while self._held:
            job = self._held.pop(0)
            job.error = error
            self._ended(job)
