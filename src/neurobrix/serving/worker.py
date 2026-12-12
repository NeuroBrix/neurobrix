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

stdlib only: it carries jobs, never compute.
"""

from __future__ import annotations

from collections import deque
import logging
import threading
from typing import Any, Callable, Deque, Dict, Optional, Tuple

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


class Job:
    """One submitted call: its result or its exception, and the moment it ended."""

    def __init__(
        self,
        fn: Callable[[], Any],
        name: str,
        *,
        prefix_key: Optional[PrefixKey] = None,
    ) -> None:
        self.fn = fn
        self.name = name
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

    def __init__(self, name: str = "nbx-inference", *, max_skips: int = 4) -> None:
        self._name = name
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
            try:
                job.result = job.fn()
            except BaseException as e:   # handed to the caller, which decides; never swallowed here
                job.error = e
            finally:
                job.done.set()
                with self._cv:
                    self._pending -= 1
                    if self._pending == 0:
                        self.idle.set()
