"""Triton-branch KV host-tier backend re-exported from `nbxtensor.memory` + L3 SSD page store."""
from __future__ import annotations

import hashlib
import json
import logging
import mmap
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from nbxtensor.dtype.itemsize import itemsize
from nbxtensor.io import ShardMaps, advise_no_cache
from nbxtensor.memory import KV_STAGE_BYTES, HostPages, HostSpill, kv_stage_bytes, spill_bytes_per_position
from nbxtensor.memory.kv_host_tier import HostPagePool, PrefixIndex, host_tier_pages, sequence_pages
from neurobrix.triton.mapped_pages import read_mapped_slice

_log = logging.getLogger(__name__)


class L3PageStore:
    """SSD-backed L3 KV page store using short-lived `ShardMaps(no_cache=True)` + `advise_no_cache`."""

    def __init__(self, root_dir: str | Path, kept: str = ""):
        self.kept = str(kept)                       # the format its pages hold, part of each page's key
        self._base_dir = str(root_dir)
        self.root_dir = os.path.join(self._base_dir, f"store_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        os.makedirs(self.root_dir, exist_ok=False)
        self._files: Dict[str, str] = {}
        self._gen: int = 0

    def _key(self, prefix_ids: Sequence[int], rope_regime: Any = ("native",)) -> str:
        regime_tag = json.dumps(rope_regime, separators=(",", ":"))
        tokens_tag = ",".join(str(int(t)) for t in prefix_ids)
        raw = f"{self.kept}|{regime_tag}|{tokens_tag}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def put(self, prefix_ids: Sequence[int], page_bytes: np.ndarray, rope_regime: Any = ("native",)) -> None:
        """Persist `page_bytes` to a versioned L3 page file and drop OS page cache via `advise_no_cache`."""
        key = self._key(prefix_ids, rope_regime=rope_regime)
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
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        if old_path and old_path != path and os.path.isfile(old_path):
            os.unlink(old_path)

    def has(self, prefix_ids: Sequence[int], rope_regime: Any = ("native",)) -> bool:
        """Return True when the L3 page for `prefix_ids` is present on disk."""
        key = self._key(prefix_ids, rope_regime=rope_regime)
        path = self._files.get(key)
        return bool(path and os.path.isfile(path))

    def get(self, prefix_ids: Sequence[int], expected_bytes: int,
            rope_regime: Any = ("native",)) -> Optional[np.ndarray]:
        """Read an L3 page via a short-lived `ShardMaps` (`read_mapped_slice`); refuse size mismatch."""
        key = self._key(prefix_ids, rope_regime=rope_regime)
        path = self._files.get(key)
        if not path or not os.path.isfile(path):
            return None
        size = os.path.getsize(path)
        if size != int(expected_bytes):
            raise RuntimeError(
                f"ZERO FALLBACK: L3PageStore size mismatch for {path}: got={size} expected={int(expected_bytes)}"
            )
        shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        return read_mapped_slice(shard_maps, path, 0, size, np.dtype(np.uint8))

    def close(self) -> None:
        """Unlink tracked L3 page files, retain failed entries for retry, and raise on cleanup failure."""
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
    "KV_STAGE_BYTES",
    "L3PageStore",
    "PrefixIndex",
    "host_tier_pages",
    "itemsize",
    "kv_stage_bytes",
    "sequence_pages",
    "spill_bytes_per_position",
]
