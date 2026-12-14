"""The decode loop's run-ahead on the Triton branch: the step of token t+1 is queued on the device before token t is
read on the host.

A token's decode step does not depend on the token's value on the host: its id stays on the device (sampled there,
fed to the next step there) and the step's host work (positions, cache bookkeeping, dispatch) reads only lengths the
host already knows. So the loop samples token t, queues its copy into pinned host memory behind an event, queues the
step of token t+1, and only then waits for the event - the host prepares step t+1 while the device still runs step t,
and the only per-token wait is the token's own readback. When token t ends the generation (EOS, the length bound or
a stop), the step that ran ahead is dropped: its cache rows are truncated, so the cache holds exactly what the
per-token loop leaves.

The run-ahead is taken only where that rewind is exact; anywhere else the loop reads each token before the next
step and says once, by name, why (`refusal`). Torch-free: the copy, the pinned slot and the event are the library's
(`nbxtensor.memory.copy_async`, `Tensor.empty_host(pinned=True)`, `nbxtensor.memory.Event`).
"""
import os
from contextlib import contextmanager
from typing import Optional, Tuple

from nbxtensor import Tensor, device as _nbx_device
from nbxtensor.memory import Event, copy_async

from neurobrix.core.flow.autoregressive import log
from neurobrix.kernels import census as _census

DISABLE_SWITCH = "NBX_DISABLE_DECODE_RUN_AHEAD"
_SAID = set()


@contextmanager
def _on_device(index: int):
    """Work queued inside runs on card `index`'s stream (the token's), the caller's card selected again after."""
    before = _nbx_device.current()
    _nbx_device.select(index)
    try:
        yield
    finally:
        _nbx_device.select(before)


def _pinned_slot(dtype) -> Tensor:
    """One element of `dtype` in page-locked host memory: the destination of the token's queued copy."""
    return Tensor.empty_host((1,), dtype, pinned=True)


class TokenReadback:
    """One token's copy to pinned host memory, queued behind the device's work, and an event to wait on it."""

    def __init__(self, index: int, host, event):
        self.index, self._host, self._event = index, host, event

    @classmethod
    def on(cls, token) -> Tuple[Optional["TokenReadback"], str]:
        """The readback for `token`'s card, or None and why it cannot read a token without holding the host. The
        event is recorded and waited once here, so a backend that refuses it is refused before the loop relies on it."""
        where = token.device
        if where.kind == "cpu":
            return None, "the token is sampled on the host: there is no device work to run ahead of"
        try:
            with _on_device(where.index):
                host = _pinned_slot(token.nbx_dtype)
                event = Event()
                event.record()
                event.synchronize()
        except (RuntimeError, OSError, TypeError, ValueError) as e:
            return None, f"no pinned host memory or event for {where.kind} devices ({type(e).__name__}: {e})"
        return cls(where.index, host, event), ""

    def start(self, token) -> None:
        """Queue the token's copy to the host and mark the point the host will wait for."""
        with _on_device(self.index):
            copy_async(token.reshape(-1).narrow(0, 0, 1), self._host, non_blocking=True)
            self._event.record()

    def token(self) -> int:
        """The token, once its copy has landed (the device's later work goes on)."""
        self._event.synchronize()
        return int(self._host.numpy().reshape(-1)[0])


def refusal(session, batch_size: int, debug: bool) -> str:
    """Why this request's decode cannot run ahead ('' when it can): the step that runs past the last token must be
    dropped exactly, which takes a paged KV cache that truncates its rows, no recurrent state (it does not rewind) and
    no host tier (a spill would outlive the rewind); the readback reads one token, so one sequence; a census shadow
    moves the cache past whole bucket classes after each token, which a rewind of one step does not undo."""
    if os.environ.get(DISABLE_SWITCH, "0") == "1":
        return f"{DISABLE_SWITCH}=1"
    if debug:
        return "NBX_DEBUG_DECODE reads each token as it is sampled"
    if _census.active():
        return "a census shadow skips the cache past each bucket class after a token"
    if batch_size != 1:
        return f"a batch of {batch_size} sequences (the readback reads one token)"
    if getattr(session, "recurrent_state", None) is not None:
        return "a recurrent state does not rewind a step"
    cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
    if cache is None or not hasattr(cache, "truncate"):
        return "no paged KV cache to rewind a step"
    if getattr(cache, "host_spill", None) is not None:
        return "a KV host tier (a spill would outlive the rewind)"
    return ""


def readback_for(session, batch_size: int, token, debug: bool) -> Optional[TokenReadback]:
    """The request's token readback for its first sampled `token`'s card, or None after saying once, by name, why the
    decode reads each token first."""
    why = refusal(session, batch_size, debug)
    readback = None
    if not why:
        readback, why = TokenReadback.on(token)
    if readback is None and why not in _SAID:
        _SAID.add(why)
        log.info(f"[DecodeRunAhead] each decode token is read before the next step is queued - {why}")
    return readback
