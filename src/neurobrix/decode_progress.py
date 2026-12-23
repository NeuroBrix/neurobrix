"""In-process per-token decode progress sink - observability, both engines.

Grows the NBX_DECODE_PROGRESS file diagnostic (src/neurobrix/project guidelines §8)
into a first-class in-process channel: a consumer (the serving daemon's
streaming RPC) registers a listener for the duration of one request, and
the autoregressive generators emit one event per sampled token at the same
site as the file diagnostic. This is what makes real TTFT measurable over
the daemon RPC instead of estimated from wall-clock.

Doctrine notes:
  - Observability only, never compute - this module does NOT bridge the
    compiled and triton compute paths (they share the NBX container, the
    Prism plan, the flow contract, and observability surfaces; never
    compute code).
  - stdlib-only: R33-safe (zero torch) and R34-safe (zero vendor import),
    importable from core/ and triton/ alike.
  - Listener exceptions PROPAGATE (no silent failure): a broken consumer
    (e.g. client disconnected mid-stream) aborts the request cleanly at
    the daemon boundary instead of decoding into the void.
  - Thread-local: a listener registered by one request thread is invisible
    to any other thread. Default state is "no listener" - the emit site is
    a getattr + None-check, zero hot-path cost when unused.
"""

import os
import threading
import time
from typing import Callable, Optional

# Listener signature: fn(step_idx, n_generated, token_id, is_done) -> None
TokenListener = Callable[[int, int, int, bool], None]
# What hears a sound as it is made: fn(samples on the host, one channel) -> None
SoundListener = Callable[[object], None]

_local = threading.local()

# The run's token tally - always on, process-wide: the monotonic instant of
# every token the run emitted, in order (their count is the run's tokens, the
# last one its last token, two neighbours a decode step). The FIRST token's
# instant the run's timings read is the `flow.first_token` phase mark, stamped
# from this emit site for every flow that decodes (core/runtime/phase_trace.py),
# so the phase trace and the run's timings read the same instant. A request
# opens a fresh tally by clearing it (`instants.clear()`, core/runtime/run_timings.py);
# `emit` alone appends to it, `tally()` reads it.
instants: list = []


def tally() -> dict:
    """{"n": tokens emitted since the reset, "last": monotonic instant of the last one, "at": every token's instant,
    in emit order}."""
    return {"n": len(instants), "last": instants[-1] if instants else None, "at": tuple(instants)}


def set_listener(fn: TokenListener) -> None:
    """Register the per-token listener for the current thread."""
    _local.listener = fn


def clear_listener() -> None:
    """Remove the current thread's listener (always pair with set_listener)."""
    _local.listener = None


class hearing:
    """`with hearing(fn):` the pieces of a sound made on this thread are given to `fn` as they are made, in order; None
    hears nothing. What heard before hears again on exit."""

    def __init__(self, fn: Optional[SoundListener]) -> None:
        self._fn = fn

    def __enter__(self):
        self._before = getattr(_local, "sound", None)
        _local.sound = self._fn
        return self

    def __exit__(self, *exc):
        _local.sound = self._before
        return False


def sound_is_heard() -> bool:
    """Whether a listener hears the sound this thread makes: only then is a piece made, or read back, before its time."""
    return getattr(_local, "sound", None) is not None


def emit_sound(sound, read: Callable[[object], object] = lambda sound: sound):
    """`sound`, one more piece of the request's, told as `read` gives it back on the host to a listener alone."""
    fn: Optional[SoundListener] = getattr(_local, "sound", None)
    if fn is not None:
        fn(read(sound))
    return sound


class withheld:
    """`with withheld():` a decode the request's listener must not see (a serving turn's own summary request, written
    before the reply): its tokens reach no listener and leave the run's tally untouched; the listener and the tally are
    back as they were on exit, whatever the decode raised."""

    def __enter__(self):
        self._listener = getattr(_local, "listener", None)
        self._instants = list(instants)
        _local.listener = None
        return self

    def __exit__(self, *exc):
        _local.listener = self._listener
        instants[:] = self._instants
        return False


def emit(step_idx: int, n_generated: int, token_id: int, is_done: bool) -> None:
    """Emit one per-token event to the current thread's listener, if any, and
    count it in the run's tally (the first one marks `flow.first_token`)."""
    now = time.monotonic()
    if not instants:
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        _phase_mark("flow.first_token")
    instants.append(now)
    fn: Optional[TokenListener] = getattr(_local, "listener", None)
    if fn is not None:
        fn(step_idx, n_generated, token_id, is_done)


def record(step_idx: int, n_generated: int, token_id: int, is_done: bool) -> None:
    """One per-token decode event on BOTH channels: the buffer-immune
    `NBX_DECODE_PROGRESS` file (src/neurobrix/project guidelines section 8) and the
    in-process listener above.

    A flow that keeps its own decode loop calls this instead of writing the line
    itself, so every flow's trajectory has one shape and one site. The
    autoregressive and encoder_decoder flows emit their trajectory; the audio_llm
    flow kept its own loop and emitted none, so a decode rate could not be measured
    on any audio row at all (2026-09-08) - the harness saw a run that succeeded and
    left no trajectory, and reported no rate.

    Observability only: no numerical effect, default-off for the file, and a getattr
    plus a None test when nobody listens.
    """
    path = os.environ.get("NBX_DECODE_PROGRESS")
    if path:
        with open(path, "a", encoding="utf-8") as pf:
            pf.write(f"t={time.time():.3f} step={step_idx} "
                     f"n={n_generated} last={token_id} done={is_done}\n")
    emit(step_idx, n_generated, token_id, is_done)
