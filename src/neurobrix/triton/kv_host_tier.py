"""Triton-branch KV host-tier backend re-exported from `nbxtensor.memory` + L3 SSD page store."""
from __future__ import annotations

import hashlib
import logging
import mmap
import os
import uuid
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from nbxtensor.io import advise_no_cache
from nbxtensor.memory import HostPages, HostSpill, spill_bytes_per_position
from nbxtensor.memory.kv_host_tier import HostPagePool, PrefixIndex, host_tier_pages, sequence_pages

_log = logging.getLogger(__name__)
from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_slice


class L3PageStore:
    """SSD-backed L3 KV page store using `ShardMaps(no_cache=True)` + `advise_no_cache`."""

    def __init__(self, root_dir: str | Path):
        self._base_dir = str(root_dir)
        self.root_dir = os.path.join(self._base_dir, f"store_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        os.makedirs(self.root_dir, exist_ok=False)
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        self._files: Dict[str, str] = {}
        self._gen: int = 0

    @staticmethod
    def _key(prefix_ids: Sequence[int]) -> str:
        raw = ",".join(str(int(t)) for t in prefix_ids).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def put(self, prefix_ids: Sequence[int], page_bytes: np.ndarray) -> None:
        """Persist `page_bytes` to an L3 page file and drop OS page cache via `advise_no_cache`."""
        key = self._key(prefix_ids)
        self._gen += 1
        old_path = self._files.get(key)
        path = os.path.join(self.root_dir, f"{key}.v{self._gen}.kvpage")
        tmp = f"{path}.{os.getpid()}.tmp"
        raw = np.ascontiguousarray(page_bytes, dtype=np.uint8).tobytes()
        try:
            with open(tmp, "wb") as fh:
                fh.write(raw)
                fh.flush()
                advise_no_cache(fh.fileno())
            os.replace(tmp, path)
            self._files[key] = path
            if old_path and old_path != path and os.path.isfile(old_path):
                try:
                    os.unlink(old_path)
                except OSError:
                    pass
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def has(self, prefix_ids: Sequence[int]) -> bool:
        """Return True when the L3 page for `prefix_ids` is present on disk."""
        key = self._key(prefix_ids)
        path = self._files.get(key)
        return bool(path and os.path.isfile(path))

    def get(self, prefix_ids: Sequence[int], expected_bytes: int) -> Optional[np.ndarray]:
        """Read an L3 page via `read_mapped_slice` (`ShardMaps.give_back`); refuse size mismatch."""
        key = self._key(prefix_ids)
        path = self._files.get(key)
        if not path or not os.path.isfile(path):
            return None
        size = os.path.getsize(path)
        if size != int(expected_bytes):
            raise RuntimeError(
                f"ZERO FALLBACK: L3PageStore size mismatch for {path}: got={size} expected={int(expected_bytes)}"
            )
        if size == 0:
            return np.empty((0,), dtype=np.uint8)
        return read_mapped_slice(self._shard_maps, path, 0, size, np.dtype(np.uint8))

    def close(self) -> None:
        """Unlink tracked L3 page files, retain failed entries for retry, and raise on cleanup failure."""
        if hasattr(self._shard_maps, "close"):
            self._shard_maps.close()
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        first_err: Optional[OSError] = None
        for key, path in list(self._files.items()):
            try:
                if os.path.isfile(path):
                    os.unlink(path)
                self._files.pop(key, None)
            except OSError as exc:
                _log.warning("[L3PageStore] failed to unlink %s: %s", path, exc)
                if first_err is None:
                    first_err = exc
        try:
            os.rmdir(self.root_dir)
        except OSError:
            pass
        if first_err is not None:
            raise first_err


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
