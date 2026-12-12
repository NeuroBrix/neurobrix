"""Mapped expert shard pages for the PyTorch branch (stdlib `mmap` only).

`can_drop_pages`, `drop_pages` and `ShardMaps` for the compiled expert-store views
(`core/runtime/expert_files.py`).
"""
from __future__ import annotations

import ctypes
import mmap
import os
import sys
from typing import Dict, Tuple, Union

#: macOS fcntl command to bypass/evict the unified buffer cache for a file descriptor.
F_NOCACHE = 48


def can_drop_pages() -> bool:
    """Whether this OS and Python mmap module can advise the kernel to reclaim mapped file pages
    (`mmap.mmap.madvise(mmap.MADV_DONTNEED)`)."""
    return hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED")


def drop_pages(m: mmap.mmap, offset: int, nbytes: int) -> Tuple[int, int]:
    """Reclaim the page-aligned range around `nbytes` at `offset` in `m`; returns `(start, length)`."""
    if not can_drop_pages():
        raise RuntimeError(
            "ZERO FALLBACK: this platform's mmap carries no madvise/MADV_DONTNEED \u2014 a mapped weight's "
            "pages cannot be given back after a copy"
        )
    start = offset - offset % mmap.PAGESIZE
    length = offset + nbytes - start
    m.madvise(mmap.MADV_DONTNEED, start, length)
    return start, length


def _view_key(view) -> int:
    import torch

    if not isinstance(view, torch.Tensor):
        raise RuntimeError(f"ZERO FALLBACK: mapped_pages expected a torch.Tensor, got {type(view).__name__}")
    return id(view)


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
                "ZERO FALLBACK: a copied host tensor is no view of a mapped weight file \u2014 nothing to "
                "give back, and nothing should have been copied from it"
            )
        return drop_pages(*span)


def advise_nocache_fd(fd: int) -> bool:
    """Advise the OS kernel not to retain file reads in page cache for `fd`.

    Uses `fcntl(F_NOCACHE, 1)` on macOS and `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on Linux.
    Returns `True` when the kernel accepted the hint, `False` on unsupported platforms or `OSError`.
    """
    try:
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(int(fd), F_NOCACHE, 1)
            return True
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(int(fd), 0, 0, os.POSIX_FADV_DONTNEED)
            return True
    except OSError:
        return False
    return False


_MS_INVALIDATE = getattr(mmap, "MS_INVALIDATE", 2)
_PROT_READ = getattr(mmap, "PROT_READ", 1)
_MAP_SHARED = getattr(mmap, "MAP_SHARED", 1)


def _evict_darwin_pages(fd: int, offset: int, nbytes: int) -> bool:
    """Evict already-resident pages on macOS via `F_NOCACHE` + `msync(MS_INVALIDATE)`."""
    import fcntl
    fcntl.fcntl(fd, F_NOCACHE, 1)
    st_size = os.fstat(fd).st_size
    if st_size <= 0:
        return True
    page = mmap.PAGESIZE
    start = max(0, int(offset))
    aligned = (start // page) * page
    if aligned >= st_size:
        return True
    span = (st_size - aligned) if nbytes <= 0 else min(st_size - aligned, (start - aligned) + int(nbytes))
    if span <= 0:
        return True
    libc = ctypes.CDLL(None)
    libc.mmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mmap.restype = ctypes.c_size_t
    libc.msync.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    libc.msync.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    addr = libc.mmap(0, span, _PROT_READ, _MAP_SHARED, fd, aligned)
    map_failed = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1
    if not addr or addr == map_failed:
        return False
    try:
        return libc.msync(addr, span, _MS_INVALIDATE) == 0
    finally:
        libc.munmap(addr, span)


def evict_file_pages(fd: int, offset: int = 0, nbytes: int = 0) -> bool:
    """Evict cached file pages for `[offset, offset + nbytes)` (or whole file when `nbytes == 0`).

    Uses `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on Linux and `F_NOCACHE` + `msync(MS_INVALIDATE)`
    on macOS. Returns `True` when the kernel accepted the hint, `False` on unsupported platforms or `OSError`.
    """
    try:
        if sys.platform == "darwin":
            return _evict_darwin_pages(int(fd), max(0, int(offset)), max(0, int(nbytes)))
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(int(fd), max(0, int(offset)), max(0, int(nbytes)), os.POSIX_FADV_DONTNEED)
            return True
    except OSError:
        return False
    return False


def evict_path_pages(path: Union[str, os.PathLike], offset: int = 0, nbytes: int = 0) -> bool:
    """Open `path` read-only, issue `evict_file_pages`, and close the descriptor."""
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        return evict_file_pages(fd, offset=offset, nbytes=nbytes)
    finally:
        os.close(fd)
