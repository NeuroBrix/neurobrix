"""The streamed pieces Prism holds in host memory between their component's runs (`plan.layer_stream_host_held`,
`layer_partition.hold_on_host`): each read from the container once, at its first run, and uploaded from host memory at
every later run; released with the component, never at the end of a run.

The bookkeeping only, one rule for both engines: which pieces are held, the reads, the bytes, page-locked or pageable,
and the release. What a held piece IS and how it reaches the card is each engine's loader's (`GraphExecutor.
_load_weights_native` with `pytorch/strategies/pinned_block.held_weights`; `GraphExecutor._load_weights_triton` with
`triton/weight_loader.held_component_weights`). Standard library only: no torch, no library, no device — a host
without a card runs it.

A piece the plan meant page-locked (`"pinned"`) whose page-locking is refused — the device has no page-locking (the
engine hands no `pin`), the driver refuses the registration (the pin's answer is not `pinned`), or the bytes would pass
the process's pinned-memory cap — stays in pageable memory with the same bytes, never an error, and the component says
so once in the log. A pin is a named answer, never an exception: `pinned` (page-locked by this call) and `reason`.
"""
from __future__ import annotations

import logging
import weakref
from typing import Any, Callable, Dict, Optional

_log = logging.getLogger(__name__)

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
        # a weak reference: the tier owns its pieces, so a tier dropped without `release()` goes, its page-locks with
        # it, when its last reference does, never at a later garbage-collection pass
        self.owner, self.index, self.meant_pinned = weakref.proxy(owner), index, meant_pinned
        self.host: Any = None
        self.lock: Any = None          # what keeps the page-locking (released with the piece)
        self.nbytes = 0
        self.pinned = False
        self.reads = 0

    def keep(self, host: Any, nbytes: int, pin: Optional[Callable[[Any], Any]]) -> Any:
        """Hold `host`, the piece as its engine's loader read it from the container (`nbytes`), and page-lock it with
        `pin(host)` when the plan meant it so — None: the device has no page-locking. A refusal leaves it pageable.
        Returns it."""
        self.host, self.nbytes, self.reads = host, int(nbytes), self.reads + 1
        if self.meant_pinned:
            self.pinned = self.owner.page_lock(self, pin)
        return host

    def release(self) -> None:
        self.host = self.lock = None
        self.nbytes, self.pinned = 0, False


class HostHeldPieces:
    """One component's held pieces, from its plan entry (`{"pieces", "pinned", ...}`), within the process's
    pinned-memory cap `cap_bytes` (None: no cap stated), shared with every live component (`pinned_in_process`).
    `pieces`: {index: HeldPiece}; a piece not in it is not held (the disk serves it)."""

    def __init__(self, component: str, entry: Dict[str, Any], cap_bytes: Optional[int] = None):
        pinned = set(entry.get("pinned") or ())
        self.component, self.cap_bytes = component, cap_bytes
        self.pieces = {int(i): HeldPiece(self, int(i), i in pinned) for i in entry.get("pieces") or ()}
        self._said = False
        _LIVE.add(self)

    def page_lock(self, piece: HeldPiece, pin: Optional[Callable[[Any], Any]]) -> bool:
        """Page-lock `piece` (True), or keep it pageable and say why once (False). `pin(host)` answers by name: its
        `pinned` (the lock, kept with the piece) or its `reason` (the refusal)."""
        if pin is None:
            why = "the device this engine places on has no page-locking"
        elif self.cap_bytes is not None and pinned_in_process() + piece.nbytes > self.cap_bytes:
            why = f"{(pinned_in_process() + piece.nbytes) / 2 ** 20:,.0f} MB page-locked by this process's held " \
                  f"pieces, every component's, would pass the process's pinned-memory cap " \
                  f"({self.cap_bytes / 2 ** 20:,.0f} MB)"
        else:
            answer = pin(piece.host)
            if answer is not None and answer.pinned:
                piece.lock = answer
                return True
            why = getattr(answer, "reason", "") or "nothing to page-lock"
        if not self._said:
            self._said = True
            _log.info(f"   [host tier] '{self.component}': page-locking a held piece was refused ({why}); the pieces "
                      f"meant page-locked are held in pageable host memory, same bytes, a staged copy each run")
        return False

    def pinned_bytes(self) -> int:
        return sum(p.nbytes for p in self.pieces.values() if p.pinned)

    def release(self) -> None:
        """Every held piece's host memory given back (the component is released): the next run reads them again."""
        for p in self.pieces.values():
            p.release()

