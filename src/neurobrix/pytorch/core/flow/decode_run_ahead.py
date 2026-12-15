"""The decode loop's run-ahead: the step of token t+1 is queued on the device before token t is read on the host.

A token's decode step does not depend on the token's value on the host: its id stays on the device (sampled there,
fed to the next step there) and the step's host work (positions, cache bookkeeping, dispatch) reads only lengths the
host already knows. So the loop samples token t, queues its copy into pinned host memory behind an event, queues the
step of token t+1, and only then waits for the event - the host prepares step t+1 while the device still runs step t,
and the only per-token wait is the token's own readback. When token t ends the generation (EOS, the length bound or
a stop), the step that ran ahead is dropped: its cache rows are truncated, so the cache holds exactly what the
per-token loop leaves.

The first token is read before any decode step is queued, as the per-token loop reads it: the first decode steps are
the ones that compile and capture their step, and queueing one ahead of the first token's read puts that host work in
the time to the first token. The run-ahead starts at the second token.

The run-ahead is taken only where that rewind is exact; anywhere else the loop reads each token before the next
step and says once, by name, why (`refusal`).
"""
import os
from typing import Optional, Tuple

import torch

from neurobrix.core.flow.autoregressive import log

DISABLE_SWITCH = "NBX_DISABLE_DECODE_RUN_AHEAD"
_SAID = set()


class TokenReadback:
    """One token's copy to pinned host memory, queued behind the device's work, and an event to wait on it."""

    def __init__(self, device: torch.device, host: torch.Tensor, event):
        self.device, self._host, self._event = device, host, event

    @classmethod
    def on(cls, device: torch.device) -> Tuple[Optional["TokenReadback"], str]:
        """The readback for `device`, or None and why it cannot read a token without holding the host."""
        if device.type != "cuda":           # torch's cuda device type: its streams and events (CUDA and ROCm builds)
            return None, (f"the run-ahead queues on the cuda stream and event model, which {device.type} devices are "
                          f"not driven by: each token is read before the next step")
        try:
            host = torch.empty((1,), dtype=torch.long, pin_memory=True)
            event = torch.Event(device=device)
        except (RuntimeError, TypeError, ValueError) as e:
            return None, f"no pinned host memory or event for {device.type} devices ({type(e).__name__}: {e})"
        return cls(device, host, event), ""

    def start(self, token: torch.Tensor) -> None:
        """Queue the token's copy to the host and mark the point the host will wait for."""
        self._host.copy_(token.reshape(-1)[:1], non_blocking=True)
        self._event.record()

    def token(self) -> int:
        """The token, once its copy has landed (the device's later work goes on)."""
        self._event.synchronize()
        return int(self._host[0])


def refusal(session, batch_size: int, debug: bool) -> str:
    """Why this request's decode cannot run ahead ('' when it can): the step that runs past the last token must be
    dropped exactly, which takes a paged KV cache that truncates its rows, no recurrent state (it does not rewind) and
    no host tier (a spill would outlive the rewind); the readback reads one token, so one sequence."""
    if os.environ.get(DISABLE_SWITCH, "0") == "1":
        return f"{DISABLE_SWITCH}=1"
    if debug:
        return "NBX_DEBUG_DECODE reads each token as it is sampled"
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


def readback_for(session, batch_size: int, token: torch.Tensor, debug: bool) -> Optional[TokenReadback]:
    """The request's token readback for its first sampled `token`'s device, or None after saying once, by name, why the
    decode reads each token first."""
    why = refusal(session, batch_size, debug)
    readback = None
    if not why:
        readback, why = TokenReadback.on(token.device)
    if readback is None and why not in _SAID:
        _SAID.add(why)
        log.info(f"[DecodeRunAhead] each decode token is read before the next step is queued - {why}")
    return readback
