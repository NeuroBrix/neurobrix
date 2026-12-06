"""Mapped file page-cache release capability for the PyTorch branch (R34 twin of `nbxtensor.io.mapped_shards.can_drop_pages`)."""
from __future__ import annotations

import mmap


def can_drop_pages() -> bool:
    """Whether this OS and Python mmap module can advise the kernel to reclaim mapped file pages
    (`mmap.mmap.madvise(mmap.MADV_DONTNEED)`)."""
    return hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED")
