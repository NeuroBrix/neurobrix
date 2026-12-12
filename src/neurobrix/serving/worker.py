"""The daemon's one inference thread.

Every engine call of a daemon — the load, every work request from either door (the Unix socket and the HTTP
door), the device sync that acknowledges a stop, `new_chat`, the unload — runs on ONE long-lived thread.
Control and non-LLM jobs run in strict FIFO order; contiguous queued LLM jobs may be ordered by cached
prefix length when a prefix scorer is registered.

stdlib only: it carries jobs, never compute.
"""

from __future__ import annotations

from collections import deque
import logging
import threading
from typing import Any, Callable, Optional, Sequence

_log = logging.getLogger(__name__)


class Job:
    """One submitted call: its result or its exception, and the moment it ended."""

    def __init__(self, fn: Callable[[], Any], name: str,
                 prompt_tokens: Optional[Sequence[int]] = None) -> None:
        self.fn = fn
        self.name = name
        self.prompt_tokens = tuple(int(t) for t in prompt_tokens) if prompt_tokens is not None else None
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
    """One thread, FIFO for control jobs and cache-aware prefix ordering for queued LLM jobs."""

    def __init__(self, name: str = "nbx-inference") -> None:
        self._name = name
        self._jobs: deque = deque()
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()
        self._prefix_score_fn: Optional[Callable[[Sequence[int]], int]] = None
        self.idle = threading.Event()
        self.idle.set()
        self._pending = 0
        self._pending_lock = threading.Lock()

    def set_prefix_score_fn(self, fn: Optional[Callable[[Sequence[int]], int]]) -> None:
        """Register an optional scorer returning matched prefix length for queued LLM jobs."""
        with self._cond:
            self._prefix_score_fn = fn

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

    def submit(self, fn: Callable[[], Any], name: str = "job",
               prompt_tokens: Optional[Sequence[int]] = None) -> Job:
        """Queue `fn`; LLM jobs with `prompt_tokens` may be reordered among contiguous queued LLM jobs."""
        self.start()
        job = Job(fn, name, prompt_tokens=prompt_tokens)
        with self._pending_lock:
            self._pending += 1
            self.idle.clear()
        with self._cond:
            self._jobs.append(job)
            self._cond.notify()
        return job

    def call(self, fn: Callable[[], Any], name: str = "job",
             prompt_tokens: Optional[Sequence[int]] = None) -> Any:
        """Run `fn` on the worker and return its result (its exception re-raised here)."""
        if threading.current_thread() is self._thread:
            return fn()
        job = self.submit(fn, name, prompt_tokens=prompt_tokens)
        job.done.wait()
        return job.outcome()

    def stop(self) -> None:
        """End the thread after the jobs already queued."""
        if self._thread is not None:
            with self._cond:
                self._jobs.append(_STOP)
                self._cond.notify()

    def _pop_next(self) -> Any:
        with self._cond:
            while not self._jobs:
                self._cond.wait()
            head = self._jobs[0]
            if head is _STOP or getattr(head, "prompt_tokens", None) is None or self._prefix_score_fn is None:
                return self._jobs.popleft()
            best_idx = 0
            best_score = int(self._prefix_score_fn(head.prompt_tokens))
            for idx in range(1, len(self._jobs)):
                cand = self._jobs[idx]
                if cand is _STOP or getattr(cand, "prompt_tokens", None) is None:
                    break
                score = int(self._prefix_score_fn(cand.prompt_tokens))
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx == 0:
                return self._jobs.popleft()
            job = self._jobs[best_idx]
            del self._jobs[best_idx]
            return job

    def _loop(self) -> None:
        while True:
            job = self._pop_next()
            if job is _STOP:
                return
            try:
                job.result = job.fn()
            except BaseException as e:
                job.error = e
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0:
                        self.idle.set()
                job.done.set()
