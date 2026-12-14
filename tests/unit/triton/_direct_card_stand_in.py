"""A card for the Triton loader's tests, card-free: the calls nbxtensor's direct reader makes on one card
(`nbxtensor.io.direct._Card`), its page-locked staging slots in host bytes and every upload and on-card narrowing made
at once through the library's own placement calls (`safetensors.DeviceAllocator.memcpy`, `safetensors.half_in_place`),
which each test stands in for. Every slot asked for is logged (`pinned`), so a test reads the ring it was given.

`stand_in_cards(monkeypatch, unified=False)`: installs the stand-in for every card a load names and returns
{device: StandInCard}."""
from __future__ import annotations

import numpy as np


class StandInCard:
    def __init__(self, index: int, unified: bool = False):
        self.index, self._unified = index, unified
        self.pinned_sizes, self.freed, self._slots, self._ev = [], [], {}, 0

    def unified(self) -> bool:
        return self._unified

    def select(self) -> None:
        pass

    def pinned(self, nbytes: int) -> int:
        buf = np.zeros(nbytes, np.uint8)
        self._slots[buf.ctypes.data] = buf
        self.pinned_sizes.append(nbytes)
        return buf.ctypes.data

    def free_pinned(self, ptr: int) -> None:
        self.freed.append(self._slots.pop(ptr).nbytes)

    def upload(self, dst: int, src: int, nbytes: int) -> None:
        from nbxtensor.io import safetensors as SF
        SF.DeviceAllocator.memcpy(dst, src, nbytes, kind=1)

    def half_in_place(self, ptr: int, count: int) -> None:
        from nbxtensor.io import safetensors as SF
        SF.half_in_place(ptr, count, self.index)

    def record(self) -> int:
        self._ev += 1
        return self._ev

    def wait(self, event: int) -> None:
        pass

    def alloc(self, nbytes: int):
        buf = np.zeros(max(nbytes, 1), np.uint8)
        return buf.ctypes.data, buf


def stand_in_cards(monkeypatch, unified: bool = False) -> dict:
    from nbxtensor.io import direct
    made: dict = {}

    def card(index):
        return made.setdefault(index, StandInCard(index, unified))
    monkeypatch.setattr(direct, "_Card", card)
    return made
