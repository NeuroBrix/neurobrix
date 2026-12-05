"""OS-level page-cache eviction and cold storage read-rate helpers.

Pure Python OS I/O helpers (``os``, ``fcntl``, ``ctypes``/``msync``) used by
autodetection ETA estimation and profiling tools. Zero torch, zero nbxtensor.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PIECE = 16 << 20
_DEFAULT_SAMPLE_BYTES = 256 << 20
_MAX_PREAD_BYTES = 0x7FFF0000


def _bypass_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and sys.platform != "darwin":
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    elif sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE


def _evict_file(path: str, size: int) -> None:
    """Drop cached pages for ``path`` from the OS page cache."""
    fd = os.open(path, os.O_RDONLY)
    try:
        if sys.platform == "darwin":
            import ctypes
            import ctypes.util
            libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
            libc.mmap.restype = ctypes.c_size_t
            libc.mmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
            libc.msync.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
            libc.munmap.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
            addr = libc.mmap(0, size, 1, 1, fd, 0)
            if addr in (0, ctypes.c_size_t(-1).value):
                raise OSError(ctypes.get_errno(), f"mmap {path}")
            try:
                if libc.msync(addr, size, 2) != 0:
                    raise OSError(ctypes.get_errno(), f"msync(MS_INVALIDATE) {path}")
            finally:
                libc.munmap(addr, size)
        elif hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def evict(paths) -> None:
    """Evict cached pages for every non-empty file in ``paths``."""
    for item in paths:
        path = str(item)
        size = os.stat(path).st_size
        if size > 0:
            _evict_file(path, size)


def cold_read_gbps(path) -> float:
    """Return sequential cold-read throughput in GB/s for ``path``."""
    path_str = str(path)
    size = os.stat(path_str).st_size
    evict([path_str])
    fd = os.open(path_str, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        t0 = time.perf_counter()
        while os.read(fd, 64 << 20):
            pass
        return size / (time.perf_counter() - t0) / 1e9
    finally:
        os.close(fd)


def _sample_chunks(files, max_bytes: int):
    chunks, total = [], 0
    for path in files:
        size = os.stat(path).st_size
        offset = 0
        while offset < size and total < max_bytes:
            n = min(PIECE, size - offset)
            chunks.append((path, offset, n))
            total += n
            offset += n
        if total >= max_bytes:
            break
    return chunks, total


def _read_at(fd: int, view: memoryview, offset: int, lock: threading.Lock) -> int:
    if hasattr(os, "preadv"):
        chunk = view[:_MAX_PREAD_BYTES] if len(view) > _MAX_PREAD_BYTES else view
        return os.preadv(fd, [chunk], offset)
    if hasattr(os, "pread"):
        n = min(len(view), _MAX_PREAD_BYTES)
        data = os.pread(fd, n, offset)
        view[:len(data)] = data
        return len(data)
    with lock:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, min(len(view), 0x7FFFFFFF))
    view[:len(data)] = data
    return len(data)


def _trial(pieces, workers: int) -> float:
    evict({p for p, _, _ in pieces})
    fds = {}
    locks = {}
    try:
        for path, _, _ in pieces:
            if path not in fds:
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                fds[path] = fd
                locks[path] = threading.Lock()
                _bypass_cache(fd)
        bufs = [bytearray(PIECE) for _ in range(workers)]

        def read(i: int) -> int:
            path, off, n = pieces[i]
            buf = memoryview(bufs[i % workers])[:n]
            got = 0
            while got < n:
                step = _read_at(fds[path], buf[got:], off + got, locks[path])
                if step <= 0:
                    break
                got += step
            return got

        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            total = sum(pool.map(read, range(len(pieces))))
        dt = time.perf_counter() - t0
    finally:
        for fd in fds.values():
            os.close(fd)
    return total / dt


def read_seconds(directory, nbytes: int) -> float:
    """Estimate seconds to read ``nbytes`` uncached from ``directory`` safetensors."""
    files = sorted(str(f) for f in Path(directory).rglob("*.safetensors"))
    ps, _total = _sample_chunks(files, _DEFAULT_SAMPLE_BYTES)
    return nbytes / _trial(ps, 1)
