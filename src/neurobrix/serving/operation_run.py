"""One work request's run on the inference worker: what binds it to the thread, what ends it, and how its tokens reach its
client.

The daemon runs a request in one of two ways. `whole(work)` is one job: the request's engine call, run to its end with the
stream listener, the stop flag and the consent bound on the worker thread around it. `stepped(steps)` is the request as
the units of a generator (`SteppedWork`) that the worker interleaves with other live requests: the same bindings, entered
around EACH unit and left before another request's unit runs, so a stream listener, a stop flag or a consent is never
another request's. Both end the same way (`_settle`): the devices synced BEFORE the operation is finished, then its
terminal state.

The module carries state and calls the daemon's own seams; it computes nothing (stdlib and the two thread-local seams)."""
from __future__ import annotations

import queue
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from neurobrix import decode_progress, decode_stop
from neurobrix.core.slow_consent import request_consent
from neurobrix.serving.operations import Operation
from neurobrix.serving.worker import SteppedWork


def asked_consent(failure: Optional[BaseException]) -> Optional[Dict[str, Any]]:
    """The record of the slow-plan consent a failed request was asked mid-way (a re-plan's slower plan,
    `Replan.consent`), for its door's structured answer; None for any other failure."""
    from neurobrix.core.runtime.replan import first_in_chain
    from neurobrix.core.slow_consent import SlowPlanConsentRequired
    asked = first_in_chain(failure, lambda e: isinstance(e, SlowPlanConsentRequired) and not e.engine)
    return asked.to_record() if asked is not None else None


@dataclass(frozen=True)
class Seams:
    """What the daemon lends a request's run: its operation table and engine, and the daemon's own calls (the weights
    brought back after a keep-alive unload, the sticky-fault check, the Intel-GPU reload, the keep-alive 0 unload, the
    activity stamp)."""
    ops: Any
    engine: Callable[[], Any]       # the daemon's engine NOW (a reload after an Intel GPU refusal replaces it)
    ensure_loaded: Callable[[], None]
    check_sticky_fault: Callable[[BaseException], Any]
    reload_after_refusal: Callable[[BaseException], Optional[str]]
    unload_weights: Callable[[str], None]
    unload_after_each: bool
    touch: Callable[[], None]


class OperationRun:
    """`op` run through the daemon's `seams`: its per-token events delivered to `deliver`, the pieces of its sound to
    `hear`, both on the connection's thread."""

    def __init__(self, seams: Seams, op: Operation, deliver=None, hear=None) -> None:
        self.seams, self.op, self.deliver, self.hear = seams, op, deliver, hear
        self._events: "queue.Queue" = queue.Queue()
        self._end = object()
        self._binding = decode_stop.Binding(op.stop_event)
        self._early: list = []

    # -- what the thread holds while this request runs ----------------------------------------------------------------
    def _on_token(self, step: int, n: int, token_id: int, done: bool) -> None:
        self.seams.ops.step(self.op, n)
        if self.deliver is not None:
            self._events.put((self.deliver, step, n, token_id, done))

    def _hearing(self):
        """The pieces of the request's sound queued for its listener, where it has one."""
        return decode_progress.hearing(None if self.hear is None else lambda sound: self._events.put((self.hear, sound)))

    @contextmanager
    def _around(self):
        """This request's thread-local state - its stream listener, its stop flag, its consent - around one unit."""
        decode_progress.set_listener(self._on_token)
        try:
            with self._binding, self._hearing(), request_consent(self.op.accept_slow):
                yield
        finally:
            decode_progress.clear_listener()

    # -- how it ends ---------------------------------------------------------------------------------------------------
    def _failure(self, e: Exception):
        """What a request's failure is told as: (error, api_code, failure), the engine's recovery run first."""
        d = self.seams
        traceback.print_exception(type(e), e, e.__traceback__)
        api_code = getattr(e, "api_code", None)        # the request's fault, said as such to the door
        d.check_sticky_fault(e)
        try:                                           # on the worker: the daemon's engine thread
            said = d.reload_after_refusal(e)
            return (f"{said} This request was not served: send it again." if said else str(e)), api_code, e
        except Exception as e2:                        # the reload itself failed: both are the answer
            traceback.print_exc()
            d.check_sticky_fault(e2)
            return f"{e}; and the reload after the Intel GPU's refusal failed: {e2}", None, e

    def _settle(self, result, error, api_code, failure, honoured):
        """The devices are synced BEFORE the operation is finished: a cancel waiting on `op.done` is acknowledged only
        after this returns."""
        d = self.seams
        try:
            d.engine().sync_devices()
        except Exception as e:
            traceback.print_exc()
            d.check_sticky_fault(e)
            error = f"{error}; device sync failed: {e}" if error else f"device sync failed: {e}"
            api_code = None                                # an engine failure: never answered as the request's 400
            failure = e                                    # nor as the consent the request was asked (409)
            honoured = None   # an unsynced device is never an acknowledged stop
        d.touch()
        if d.unload_after_each:
            d.unload_weights("keep-alive=0")
        return d.ops.finish(self.op, honoured, error, api_code, asked_consent(failure)), result

    # -- the two ways to run ------------------------------------------------------------------------------------------
    def whole(self, work) -> Any:
        """The request as one job on the worker."""
        d = self.seams
        try:
            if not d.ops.start(self.op):
                return None, None                          # stopped while it waited behind other work: nothing ran
            decode_progress.set_listener(self._on_token)
            decode_stop.bind(self.op.stop_event)
            result, error, api_code, failure = None, None, None, None
            try:
                d.ensure_loaded()
                with self._hearing(), request_consent(self.op.accept_slow):          # this request's consent, for its work only
                    result = work()
            except Exception as e:
                error, api_code, failure = self._failure(e)
            finally:
                honoured = decode_stop.honoured_at()
                decode_stop.unbind()
                decode_progress.clear_listener()
            return self._settle(result, error, api_code, failure, honoured)
        finally:
            self._events.put(self._end)

    def stepped(self, steps) -> SteppedWork:
        """The request as units the worker may interleave with other requests' (`steps()` makes its generator)."""
        def begin() -> bool:
            if not self.seams.ops.start(self.op):
                self._events.put(self._end)
                return False
            try:
                self.seams.ensure_loaded()
            except Exception as e:                         # the load failed: the request's first unit says so
                self._early.append(e)
            return True

        def units():
            if self._early:
                raise self._early.pop()
            return (yield from steps())

        def end(result, error):
            try:
                if error is not None:
                    message, api_code, failure = self._failure(error)
                    return self._settle(None, message, api_code, failure, None)
                return self._settle(result, None, None, None, self._binding.honoured_at)
            finally:
                self._events.put(self._end)
        return SteppedWork(begin, units, self._around, end)

    def deliver_until_end(self, job):
        """On the connection's thread: the per-token events and the pieces of sound, in order, while the job runs; then its
        outcome."""
        while True:
            item = self._events.get()
            if item is self._end:
                break
            listener, *event = item
            listener(*event)
        job.done.wait()
        return job.outcome()
