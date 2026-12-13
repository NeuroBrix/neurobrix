"""The daemon's one inference thread.

Every engine call of a daemon - the load, every work request from either door (the Unix socket and the HTTP
door), the device sync that acknowledges a stop, `new_chat`, the unload - runs on ONE long-lived thread, in
prefix-affinity order bounded by FIFO barriers and a starvation guard. The connection threads only parse,
submit, wait, and send back what the work produced.

Why one thread and not "whichever connection thread holds the lock": a device runtime may keep per-thread state
that a thread hop leaks. On Metal a Python thread has no autorelease pool of its own, so what the driver autoreleases
outside a pool is never released (nbxtensor's backend/triton_ext_driver.py, the note before its
`objc.autorelease_pool()`: arenas kept for good). One long-lived thread makes the engine's view of threads the same
as `neurobrix run`'s: one.

Lifecycle/control jobs (`prefix_key=None`) are strict FIFO barriers: no queued job jumps over a barrier. Among
consecutive text-generation jobs ahead of the next barrier, the worker prefers the queued job sharing the longest
prefix with the most recently executed job, bounded by `max_skips` to prevent starvation.

Continuous batching (`max_concurrent` > 1, the daemon's `--max-concurrent`): a job submitted as a STEPPED work
(`SteppedWork`: the request as a generator of units, `core/runtime/steps`) joins a batch the worker ticks with the
`TokenBudgetScheduler` - one unit of each live request per tick, their units interleaved on this one thread. The queue
keeps its FIFO barriers: the batch takes the next queued job only when it is a stepped one, stops taking at the first
barrier (a load, an unload, a stateful chat, a sampling request ...), runs every live request to its end, and only then
runs the barrier alone. A request refused with `MustWait` while others are live (the object belongs to a request that
needs it alone, the card has no room beside them) is HELD and started again when one of them ends; alone, the refusal is
its answer. With `max_concurrent` 1 nothing of this runs: every job is one call, as before.

stdlib only (and the scheduler, itself stdlib only): it carries jobs, never compute.
"""

from __future__ import annotations

from collections import deque
import logging
import threading
from contextlib import AbstractContextManager
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from neurobrix.core.serving.request_scope import MustWait
from neurobrix.core.serving.scheduler import DONE, Phase, TokenBudgetScheduler, per_step

_log = logging.getLogger(__name__)
PrefixKey = Tuple[str, ...]


def request_prefix_key(method: str, payload: Optional[Dict[str, Any]] = None) -> Optional[PrefixKey]:
    """Build a compact prefix-affinity key from `messages` or `prompt` for text generation requests."""
    if method not in ("generate", "complete", "chat") or not isinstance(payload, dict):
        return None
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        parts = []
        for msg in messages[:8]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            if isinstance(content, str):
                text = content[:256]
            else:
                text = str(content)[:256]
            parts.append(f"{role}:{text}")
        return tuple(parts) if parts else None
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt:
        return tuple(prompt[i:i + 128] for i in range(0, min(len(prompt), 1024), 128))
    return None


def _shared_prefix_len(a: Optional[PrefixKey], b: Optional[PrefixKey]) -> int:
    if not a or not b:
        return 0
    n = min(len(a), len(b))
    matched = 0
    for i in range(n):
        if a[i] != b[i]:
            break
        matched += 1
    return matched


class SteppedWork:
    """A request the worker can interleave with others: its four moments, each a callable the owner of the request wrote.

    `begin()`   the request starts (False: it was stopped while it waited, nothing ran; `end` is not called);
    `steps()`   the request's units, a generator that returns the request's result (a new one at each (re)start);
    `around()`  the context entered around EVERY unit and around `begin` and `end` - the request's own thread-local state
                (its stream listener, its stop flag, its consent), so that no unit reads another request's;
    `end(result, error)`  after the last unit, whatever ended it: what the job's `result` is (its `error` stays the
                job's only when `end` raises)."""

    def __init__(self, begin: Callable[[], bool], steps: Callable[[], Any],
                 around: Callable[[], AbstractContextManager], end: Callable[[Any, Optional[BaseException]], Any]) -> None:
        self.begin, self.steps, self.around, self.end = begin, steps, around, end


class Work:
    """A request's work: callable (the engine call, run to its end) and, for a request that may run beside others, its
    `steps` (a zero-argument factory of the same request's units, returning what the call returns). A door that does not
    know about interleaving keeps calling it."""

    def __init__(self, call: Callable[[], Any], steps: Optional[Callable[[], Any]] = None) -> None:
        self.call, self.steps = call, steps

    def __call__(self) -> Any:
        return self.call()


class Job:
    """One submitted call: its result or its exception, and the moment it ended."""

    def __init__(
        self,
        fn: Optional[Callable[[], Any]],
        name: str,
        *,
        prefix_key: Optional[PrefixKey] = None,
        stepped: Optional[SteppedWork] = None,
    ) -> None:
        self.fn = fn
        self.name = name
        self.stepped = stepped
        self.prefix_key = prefix_key
        self.skips = 0
        self.done = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None

    def outcome(self) -> Any:
        """The call's return value; its exception re-raised in the caller's thread."""
        if not self.done.is_set():
            raise RuntimeError(f"job {self.name} has not ended")
        if self.error is not None:
            raise self.error
        return self.result


_STOP = object()


class InferenceWorker:
    """One thread, one FIFO-barrier + prefix-affinity job queue."""

    def __init__(self, name: str = "nbx-inference", *, max_skips: int = 4, max_concurrent: int = 1,
                 token_budget: Optional[int] = None) -> None:
        self._name = name
        if int(max_concurrent) < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        self._max_concurrent = int(max_concurrent)
        if self._max_concurrent > 1 and (token_budget is None or int(token_budget) <= 0):
            raise ValueError(f"ZERO FALLBACK: max_concurrent {max_concurrent} needs a positive token budget, got {token_budget!r}")
        self._token_budget = int(token_budget) if token_budget else 0
        if int(max_skips) < 1:
            raise ValueError(f"max_skips must be >= 1, got {max_skips}")
        self._max_skips = int(max_skips)
        self._jobs: Deque[Any] = deque()
        self._cv = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()
        self.idle = threading.Event()        # set while no job is queued or running (a drain waits on it)
        self.idle.set()
        self._pending = 0
        self._last_prefix_key: Optional[PrefixKey] = None

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def thread(self) -> Optional[threading.Thread]:
        return self._thread

    def start(self) -> None:
        """Start the thread once; a second call is a no-op."""
        with self._start_lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    def submit(
        self,
        fn: Callable[[], Any],
        name: str = "job",
        *,
        prefix_key: Optional[PrefixKey] = None,
    ) -> Job:
        """Queue `fn`; it runs on the worker thread respecting barriers and prefix affinity."""
        self.start()
        job = Job(fn, name, prefix_key=prefix_key)
        with self._cv:
            self._pending += 1
            self.idle.clear()
            self._jobs.append(job)
            self._cv.notify()
        return job

    def submit_stepped(self, work: SteppedWork, name: str = "job", *, prefix_key: Optional[PrefixKey] = None) -> Job:
        """Queue a request as stepped work: interleaved with the others when `max_concurrent` > 1, else run to its end as
        one job (the same units, drained)."""
        self.start()
        job = Job(None, name, prefix_key=prefix_key, stepped=work)
        with self._cv:
            self._pending += 1
            self.idle.clear()
            self._jobs.append(job)
            self._cv.notify()
        return job

    def call(self, fn: Callable[[], Any], name: str = "job") -> Any:
        """Run `fn` on the worker and return its result (its exception re-raised here). Called FROM the
        worker thread itself, it runs inline: a job never waits on a job queued behind it."""
        if threading.current_thread() is self._thread:
            return fn()
        job = self.submit(fn, name)
        job.done.wait()
        return job.outcome()

    def stop(self) -> None:
        """End the thread after the jobs already queued."""
        if self._thread is not None:
            with self._cv:
                self._jobs.append(_STOP)
                self._cv.notify()

    def _pop_next_locked(self) -> Any:
        while not self._jobs:
            self._cv.wait()
        head = self._jobs[0]
        if head is _STOP or head.prefix_key is None:
            self._last_prefix_key = None
            return self._jobs.popleft()
        if self._last_prefix_key is None or head.skips >= self._max_skips:
            chosen = self._jobs.popleft()
            self._last_prefix_key = chosen.prefix_key
            return chosen
        best_idx = 0
        best_score = _shared_prefix_len(self._last_prefix_key, head.prefix_key)
        for idx in range(1, len(self._jobs)):
            cand = self._jobs[idx]
            if cand is _STOP or cand.prefix_key is None:
                break
            score = _shared_prefix_len(self._last_prefix_key, cand.prefix_key)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx > 0 and best_score > 0:
            for idx in range(best_idx):
                self._jobs[idx].skips += 1
            chosen = self._jobs[best_idx]
            del self._jobs[best_idx]
        else:
            chosen = self._jobs.popleft()
        self._last_prefix_key = chosen.prefix_key
        return chosen

    def _loop(self) -> None:
        while True:
            with self._cv:
                job = self._pop_next_locked()
            if job is _STOP:
                return
            if job.stepped is not None:
                self._run_stepped(job)
                continue
            try:
                job.result = job.fn()
            except BaseException as e:   # handed to the caller, which decides; never swallowed here
                job.error = e
            finally:
                self._ended(job)

    def _ended(self, job: Job) -> None:
        job.done.set()
        with self._cv:
            self._pending -= 1
            if self._pending == 0:
                self.idle.set()

    def _take_stepped(self) -> Optional[Job]:
        """The next queued job when it is a stepped one (never one past a barrier), else None; never blocks."""
        with self._cv:
            if self._jobs and self._jobs[0] is not _STOP and self._jobs[0].stepped is not None:
                return self._jobs.popleft()
        return None

    def _run_stepped(self, first: Job) -> None:
        """`first`, and the stepped jobs that follow it in the queue, run as one batch to its end. With `max_concurrent`
        1 the batch is the one job (its units one after the other, as a plain call)."""
        sched = TokenBudgetScheduler(self._token_budget or 1)
        live: Dict[str, Job] = {}
        held: List[Job] = []
        attempts: Dict[int, int] = {}

        def start(job: Job) -> None:
            work = job.stepped
            try:
                with work.around():
                    began = work.begin()
            except BaseException as error:        # a begin that raises ends the job with it
                job.error = error
                self._ended(job)
                return
            if not began:
                job.result = (None, None)
                self._ended(job)
                return
            attempts[id(job)] = attempts.get(id(job), 0) + 1
            key = f"{job.name}#{attempts[id(job)]}"
            sched.submit(key, [Phase("request", lambda carry, w=work: w.steps(), 1, per_step(1), around=work.around)])
            live[key] = job

        def finish(key: str) -> None:
            job, sj = live.pop(key), sched.jobs[key]
            if sj.state != DONE and isinstance(sj.error, MustWait) and live:
                held.append(job)                  # not beside the others: it starts again when one of them ends
                return
            result, error = sj.result, sj.error
            try:
                with job.stepped.around():
                    job.result = job.stepped.end(result, error)
            except BaseException as e:
                job.error = e
            self._ended(job)

        start(first)
        while live or held:
            while len(live) < self._max_concurrent:
                if held and not live:
                    start(held.pop(0))
                    continue
                nxt = self._take_stepped()
                if nxt is None:
                    break
                start(nxt)
            if not live:
                continue
            sched.tick()
            ended = False
            for key in [k for k in live if sched.jobs[k].ended]:
                deferred = len(held)
                finish(key)
                ended = ended or len(held) == deferred      # a request that was held did not end
            if ended and held:                    # one ended: what was held starts again
                start(held.pop(0))
