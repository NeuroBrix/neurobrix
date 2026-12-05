"""The streamed pieces Prism holds in host memory between their component's runs (`plan.layer_stream_host_held`,
`layer_partition.hold_on_host`): each read from the container once, at its first run, and uploaded from host memory at
every later run; released with the component, never at the end of a run.

The bookkeeping only, one rule for both engines: which pieces are held, the reads, the bytes, page-locked or pageable,
and the release. What a held piece IS and how it reaches the card is each engine's loader's
(`GraphExecutor._native_held` with `pytorch/strategies/pinned_block.py`; `GraphExecutor._triton_held` with
`triton/weight_loader.py`). Standard library only: no torch, no library, no device — a host without a card runs it.

A piece the plan meant page-locked (`"pinned"`) whose page-locking is refused — the driver refuses the registration,
the engine cannot page-lock it, or the bytes would pass the process's pinned-memory cap — stays in pageable memory
with the same bytes, never an error, and the component says so once in the log. `NBX_FORCE_PIN_REFUSAL=1` refuses every
page-locking here, as a driver would: the switch a proof uses to measure the pageable path on a machine that pins.
"""
from __future__ import annotations

import logging
import os
import weakref
from typing import Any, Callable, Dict, Optional

_log = logging.getLogger(__name__)

#: The proof's switch: every page-locking of a held piece refused, read by `pin_refusal_forced` alone.
FORCE_PIN_REFUSAL = "NBX_FORCE_PIN_REFUSAL"


def pin_refusal_forced() -> bool:
    """True when `NBX_FORCE_PIN_REFUSAL=1`: the held pieces meant page-locked are refused it (the pageable path)."""
    return os.environ.get(FORCE_PIN_REFUSAL, "") == "1"


#: Every component's held pieces alive in this process: the pinned-memory cap is the process's (`cpu_config.
#: pinned_cap_mb`), so a page-locking is judged against what all of them hold page-locked (`pinned_in_process`). Weak:
#: a component dropped without its release leaves the count with the memory it held, when it is collected.
_LIVE: "weakref.WeakSet[HostHeldPieces]" = weakref.WeakSet()


def pinned_in_process() -> int:
    """The bytes the held pieces of every live component of this process hold page-locked."""
    return sum(t.pinned_bytes() for t in list(_LIVE))


class HeldPiece:
    """One streamed piece's host copy: `host` (the engine's object, None until the first run read it), its `nbytes`,
    whether it is page-locked, and the container reads it cost (one)."""

    def __init__(self, owner: "HostHeldPieces", index: int, meant_pinned: bool):
        self.owner, self.index, self.meant_pinned = owner, index, meant_pinned
        self.host: Any = None
        self.lock: Any = None          # what keeps the page-locking (released with the piece)
        self.nbytes = 0
        self.pinned = False
        self.reads = 0

    def keep(self, host: Any, nbytes: int, pin: Optional[Callable[[Any], Any]]) -> Any:
        """Hold `host`, the piece as its engine's loader read it from the container (`nbytes`), and page-lock it with
        `pin(host)` when the plan meant it so — None: the engine cannot. A refusal leaves it pageable. Returns it."""
        self.host, self.nbytes, self.reads = host, int(nbytes), self.reads + 1
        if self.meant_pinned:
            self.pinned = self.owner.page_lock(self, pin)
        return host

    def release(self) -> None:
        self.host = self.lock = None
        self.nbytes, self.pinned = 0, False


class HostHeldPieces:
    """One component's held pieces, from its plan entry (`{"pieces", "pinned", ...}`), within the process's
    pinned-memory cap `cap_bytes` (None: no cap stated), shared with every live component (`pinned_in_process`)."""

    def __init__(self, component: str, entry: Dict[str, Any], cap_bytes: Optional[int] = None):
        pinned = set(entry.get("pinned") or ())
        self.component, self.cap_bytes = component, cap_bytes
        self.pieces = {int(i): HeldPiece(self, int(i), i in pinned) for i in entry.get("pieces") or ()}
        self._said = False
        _LIVE.add(self)

    def piece(self, index: int) -> Optional[HeldPiece]:
        """The piece `index` when it is held in host memory, else None (the disk serves it)."""
        return self.pieces.get(index)

    def page_lock(self, piece: HeldPiece, pin: Optional[Callable[[Any], Any]]) -> bool:
        """Page-lock `piece` (True), or keep it pageable and say why once (False)."""
        if pin_refusal_forced():
            why = f"{FORCE_PIN_REFUSAL}=1"
        elif pin is None:
            why = "this engine places its pieces from pageable host bytes"
        elif self.cap_bytes is not None and pinned_in_process() + piece.nbytes > self.cap_bytes:
            why = f"{(pinned_in_process() + piece.nbytes) / 2 ** 20:,.0f} MB page-locked by this process's held " \
                  f"pieces, every component's, would pass the process's pinned-memory cap " \
                  f"({self.cap_bytes / 2 ** 20:,.0f} MB)"
        else:
            try:
                piece.lock = pin(piece.host)
                return True
            except (RuntimeError, OSError) as exc:  # the driver's refusal (cudaHostRegister, its ctypes call)
                why = str(exc) or type(exc).__name__
        if not self._said:
            self._said = True
            _log.info(f"   [host tier] '{self.component}': page-locking a held piece was refused ({why}); the pieces "
                      f"meant page-locked are held in pageable host memory, same bytes, a staged copy each run")
        return False

    def held_bytes(self) -> int:
        return sum(p.nbytes for p in self.pieces.values())

    def pinned_bytes(self) -> int:
        return sum(p.nbytes for p in self.pieces.values() if p.pinned)

    def reads(self) -> int:
        return sum(p.reads for p in self.pieces.values())

    def release(self) -> None:
        """Every held piece's host memory given back (the component is released): the next run reads them again."""
        for p in self.pieces.values():
            p.release()

