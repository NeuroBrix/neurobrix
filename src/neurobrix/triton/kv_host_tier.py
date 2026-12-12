"""Triton-branch KV host-tier backend re-exported from `nbxtensor.memory` + L3 SSD page store."""
from __future__ import annotations

import logging
import mmap
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from nbxtensor.io import advise_no_cache
from nbxtensor.memory import HostPages, HostSpill, spill_bytes_per_position
from nbxtensor.memory.kv_host_tier import HostPagePool, PrefixIndex, host_tier_pages, sequence_pages
_log = logging.getLogger(__name__)
from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_slice


class L3PageStore:
    """SSD-backed L3 KV page store using `ShardMaps(no_cache=True)` + `advise_no_cache`."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        self._meta: Dict[str, Tuple[Path, Tuple[int, ...], str, int]] = {}
        self.writes = 0
        self.reads = 0
        self.evictions = 0

    def _safe_key(self, page_key: str) -> str:
        return str(page_key).replace("/", "_").replace("\\", "_").replace("..", "_")

    def write_page(self, page_key: str, arr: np.ndarray) -> Path:
        """Persist `arr` to an L3 page file and drop OS page cache via `advise_no_cache`."""
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        path = self.root / f"{self._safe_key(page_key)}.kvpage"
        with open(path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            advise_no_cache(fh.fileno())
        self._meta[str(page_key)] = (path, tuple(c_arr.shape), str(c_arr.dtype), len(raw))
        self.writes += 1
        return path

    def read_page(self, page_key: str) -> Optional[np.ndarray]:
        """Read an L3 page via `read_mapped_slice` (`ShardMaps.give_back` after copy)."""
        meta = self._meta.get(str(page_key))
        if meta is None:
            return None
        path, shape, dtype_s, nbytes = meta
        if not path.is_file():
            self._meta.pop(str(page_key), None)
            return None
        actual_size = path.stat().st_size
        if actual_size < nbytes:
            raise RuntimeError(f"ZERO FALLBACK: L3 page {path} truncated ({actual_size} < {nbytes} bytes)")
        arr = read_mapped_slice(self._shard_maps, str(path), 0, nbytes, np.dtype(dtype_s)).reshape(shape)
        if arr.nbytes != nbytes:
            raise RuntimeError(f"ZERO FALLBACK: L3 page {path} size mismatch ({arr.nbytes} != {nbytes} bytes)")
        self.reads += 1
        return arr

    def evict_page(self, page_key: str) -> bool:
        """Remove an L3 page from disk and metadata."""
        meta = self._meta.pop(str(page_key), None)
        if meta is None:
            return False
        path = meta[0]
        if path.exists():
            path.unlink()
        self.evictions += 1
        return True

    def close(self) -> None:
        """Release tracked L3 page metadata and log any cleanup error."""
        try:
            self._meta.clear()
        except Exception as exc:
            _log.warning("L3PageStore.close cleanup warning: %s", exc)


__all__ = [
    "HostPagePool",
    "HostPages",
    "HostSpill",
    "L3PageStore",
    "PrefixIndex",
    "host_tier_pages",
    "sequence_pages",
    "spill_bytes_per_position",
]
