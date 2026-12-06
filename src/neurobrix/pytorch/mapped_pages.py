"""Mapped expert shard pages for the PyTorch branch (stdlib `mmap` only, zero `nbxtensor`).

Twin of `nbxtensor.io.mapped_shards` (`can_drop_pages`, `drop_pages`, `ShardMaps`) for compiled expert-store
views (`core/runtime/expert_files.py`).
"""
from __future__ import annotations

import mmap
from typing import Dict, Tuple


def can_drop_pages() -> bool:
    """Whether this OS and Python mmap module can advise the kernel to reclaim mapped file pages
    (`mmap.mmap.madvise(mmap.MADV_DONTNEED)`)."""
    return hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED")


def drop_pages(m: mmap.mmap, offset: int, nbytes: int) -> Tuple[int, int]:
    """Reclaim the page-aligned range around `nbytes` at `offset` in `m`; returns `(start, length)`."""
    if not can_drop_pages():
        raise RuntimeError(
            "ZERO FALLBACK: this platform's mmap carries no madvise/MADV_DONTNEED — a mapped weight's "
            "pages cannot be given back after a copy"
        )
    start = offset - offset % mmap.PAGESIZE
    length = offset + nbytes - start
    m.madvise(mmap.MADV_DONTNEED, start, length)
    return start, length


def _view_key(view) -> int:
    import torch

    if isinstance(view, torch.Tensor):
        return int(view.data_ptr())
    raise RuntimeError(
        f"ZERO FALLBACK: mapped_pages expected a torch.Tensor with data_ptr(), got {type(view).__name__}"
    )


class ShardMaps:
    """Each shard mapped once for the views' lifetime, and the spans its views were built over."""

    def __init__(self, access: int = mmap.ACCESS_COPY):
        self._access = access
        self._maps: Dict[str, mmap.mmap] = {}
        self._spans: Dict[int, Tuple[mmap.mmap, int, int]] = {}

    def map(self, shard: str) -> mmap.mmap:
        """Return the shared `mmap.mmap` for `shard`, opening it once."""
        existing = self._maps.get(shard)
        if existing is not None:
            return existing
        with open(shard, "rb") as handle:
            mapping = mmap.mmap(handle.fileno(), 0, access=self._access)
        self._maps[shard] = mapping
        return mapping

    def __len__(self) -> int:
        return len(self._maps)

    def note(self, view, shard: str, offset: int, nbytes: int) -> None:
        """Record that `view` covers `nbytes` at `offset` in `shard` so its pages can be reclaimed."""
        self._spans[_view_key(view)] = (self.map(shard), int(offset), int(nbytes))

    def give_back(self, view) -> Tuple[int, int]:
        """Reclaim the pages of the span noted for `view` via `drop_pages`."""
        span = self._spans.get(_view_key(view))
        if span is None:
            raise RuntimeError(
                "ZERO FALLBACK: a copied host tensor is no view of a mapped weight file — nothing to "
                "give back, and nothing should have been copied from it"
            )
        return drop_pages(*span)
