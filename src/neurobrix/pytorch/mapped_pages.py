"""Mapped shard pages for the PyTorch branch (stdlib `mmap`; torch only where a tensor is built).

`can_drop_pages`, `drop_pages` and `ShardMaps` for the compiled expert-store views
(`core/runtime/expert_files.py`), and `read_mapped_tensor`, the bounded read of one span of a mapped shard
onto a device with its pages given back (`pytorch/strategies/disk_tensor_stream.py`); the torch copy of
`triton/mapped_pages.read_mapped_tensor`.
"""
from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
import sys
from typing import Dict, Tuple, Union

_log = logging.getLogger(__name__)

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
            "ZERO FALLBACK: this platform's mmap carries no madvise/MADV_DONTNEED - a mapped weight's "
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
    """Each shard mapped once for the views' lifetime, and the spans its views were built over.

    `access` stays `mmap.ACCESS_COPY` (private, copy-on-write, never written) where a torch tensor is built over the
    buffer: `torch.frombuffer` wants a writable object. `no_cache=True` evicts the shard's cached file pages when it is
    mapped and each given-back span's pages from the page cache too (`evict_path_pages`), so a streamed read leaves
    neither mapped nor cached pages behind."""

    def __init__(self, access: int = mmap.ACCESS_COPY, no_cache: bool = False):
        self._access = access
        self._no_cache = bool(no_cache)
        self._maps: Dict[str, mmap.mmap] = {}
        self._spans: Dict[int, Tuple[mmap.mmap, int, int, str]] = {}

    def map(self, shard: str) -> mmap.mmap:
        """Return the shared `mmap.mmap` for `shard`, opening it once."""
        existing = self._maps.get(shard)
        if existing is not None:
            return existing
        if self._no_cache and not evict_path_pages(shard):
            _log.warning("[mapped_pages] no_cache page eviction failed for shard %s", shard)
        with open(shard, "rb") as handle:
            mapping = mmap.mmap(handle.fileno(), 0, access=self._access)
        self._maps[shard] = mapping
        return mapping

    def __len__(self) -> int:
        return len(self._maps)

    def note(self, view, shard: str, offset: int, nbytes: int) -> None:
        """Record that `view` covers `nbytes` at `offset` in `shard` so its pages can be reclaimed."""
        self._spans[_view_key(view)] = (self.map(shard), int(offset), int(nbytes), shard)

    def give_back(self, view, *, forget: bool = False) -> Tuple[int, int]:
        """Reclaim the pages of the span noted for `view` via `drop_pages` (and evict them from the page cache when
        `no_cache=True`). When `forget=True`, the noted span record is also removed in `finally`."""
        key = _view_key(view)
        span = self._spans.get(key)
        if span is None:
            raise RuntimeError(
                "ZERO FALLBACK: a copied host tensor is no view of a mapped weight file - nothing to "
                "give back, and nothing should have been copied from it"
            )
        mapping, offset, nbytes, shard = span
        try:
            start, length = drop_pages(mapping, offset, nbytes)
            if self._no_cache:
                evict_start = int(offset) - int(offset) % mmap.PAGESIZE
                evict_end = ((int(offset) + int(nbytes) + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
                if not evict_path_pages(shard, evict_start, evict_end - evict_start):
                    _log.warning("[mapped_pages] no_cache span eviction failed for %s [%d:%d]", shard, evict_start, evict_end)
            return start, length
        finally:
            if forget:
                self._spans.pop(key, None)


def read_mapped_tensor(
    shard_maps: ShardMaps,
    shard_path: str,
    offset: int,
    shape: Tuple[int, ...],
    sf_dtype: str,
    *,
    device: str,
):
    """Read `shape` of `sf_dtype` from `shard_path` at `offset` onto `device` and give back the mapped pages."""
    import torch
    from neurobrix.pytorch.torch_dtypes import from_safetensors

    try:
        dtype = getattr(torch, from_safetensors(sf_dtype))
    except ValueError:
        raise ValueError(f"Unsupported safetensors dtype for mapped read: {sf_dtype!r}") from None
    elem_count = math.prod(int(d) for d in shape)
    nbytes = elem_count * dtype.itemsize
    if nbytes <= 0:
        return torch.empty(tuple(shape), dtype=dtype, device=device)
    mapping = shard_maps.map(shard_path)
    host_tensor = torch.frombuffer(mapping, dtype=dtype, count=elem_count, offset=int(offset)).view(tuple(shape))
    shard_maps.note(host_tensor, shard_path, offset, nbytes)
    try:
        return host_tensor.to(device=device, copy=True)
    finally:
        shard_maps.give_back(host_tensor, forget=True)


_MS_INVALIDATE = getattr(mmap, "MS_INVALIDATE", 2)
_PROT_READ = getattr(mmap, "PROT_READ", 1)
_MAP_SHARED = getattr(mmap, "MAP_SHARED", 1)


def _evict_darwin_pages(fd: int, offset: int = 0, length: int = 0) -> bool:
    """Evict the file's already-resident pages on macOS via `F_NOCACHE` + `msync(MS_INVALIDATE)`: `length` bytes from
    the page holding `offset`, or the rest of the file from there when `length` is 0."""
    import fcntl
    fcntl.fcntl(fd, F_NOCACHE, 1)
    start = int(offset) - int(offset) % mmap.PAGESIZE
    size = os.fstat(fd).st_size
    span = min(size, int(offset) + int(length)) - start if length > 0 else size - start
    if span <= 0:
        return True
    libc = ctypes.CDLL(None)
    libc.mmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mmap.restype = ctypes.c_size_t
    libc.msync.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    libc.msync.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    addr = libc.mmap(0, span, _PROT_READ, _MAP_SHARED, fd, start)
    map_failed = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1
    if not addr or addr == map_failed:
        return False
    try:
        return libc.msync(addr, span, _MS_INVALIDATE) == 0
    finally:
        libc.munmap(addr, span)


def evict_file_pages(fd: int, offset: int = 0, length: int = 0) -> bool:
    """Evict the file's cached pages: `length` bytes at `offset`, the whole file with the defaults (length 0 reaches
    the end of the file).

    Uses `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on Linux and `F_NOCACHE` + `msync(MS_INVALIDATE)`
    on macOS. Returns `True` when the kernel accepted the hint, `False` on unsupported platforms or `OSError`.
    """
    try:
        if sys.platform == "darwin":
            return _evict_darwin_pages(int(fd), int(offset), int(length))
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(int(fd), int(offset), int(length), os.POSIX_FADV_DONTNEED)
            return True
    except OSError:
        return False
    return False


def evict_path_pages(path: Union[str, os.PathLike], offset: int = 0, length: int = 0) -> bool:
    """Open `path` read-only, issue `evict_file_pages` over `length` bytes at `offset` (the whole file with the
    defaults), and close the descriptor."""
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        return evict_file_pages(fd, offset, length)
    finally:
        os.close(fd)
