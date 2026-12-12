"""Triton HiCache L1 (VRAM) -> L2 (CPU RAM) -> L3 (NVMe/SSD via ShardMaps + O_DIRECT/madvise) keyed by slot_id."""
from __future__ import annotations

import hashlib
import mmap
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from nbxtensor.io import advise_no_cache
from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_slice


class HiCacheManager:
    """3-tier KV cache hierarchy keyed by `slot_id: str` (zero torch)."""

    def __init__(
        self,
        l3_dir: Optional[Path | str] = None,
        *,
        l1_capacity: int = 16,
        l2_capacity: int = 64,
        l2_capacity_bytes: int = 0,
    ):
        self.l1_capacity = max(1, int(l1_capacity))
        self.l2_capacity = max(1, int(l2_capacity))
        self.l2_capacity_bytes = max(0, int(l2_capacity_bytes))
        self._l1: OrderedDict[str, np.ndarray] = OrderedDict()
        self._l2: OrderedDict[str, np.ndarray] = OrderedDict()
        self._l3_meta: Dict[str, Tuple[str, Tuple[int, ...], str, int]] = {}
        self.l3_errors: int = 0
        self._l3_dir = Path(l3_dir) if l3_dir is not None else None
        if self._l3_dir is not None:
            self._l3_dir.mkdir(parents=True, exist_ok=True)
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)

    def put(self, slot_id: str, payload) -> None:
        """Store `payload` under `slot_id` in L1, demoting LRU entries to L2 and spilling L2 overflow to L3 SSD."""
        sid = str(slot_id)
        arr = np.asarray(payload)
        if sid in self._l1:
            self._l1.move_to_end(sid)
            self._l1[sid] = arr
            return
        self._l1[sid] = arr
        while len(self._l1) > self.l1_capacity:
            old_sid, old_v = self._l1.popitem(last=False)
            self._put_l2(old_sid, old_v)

    def _put_l2(self, sid: str, arr: np.ndarray) -> None:
        self._l2[sid] = arr
        self._l2.move_to_end(sid)
        while len(self._l2) > self.l2_capacity or (self.l2_capacity_bytes > 0 and self.l2_used_bytes() > self.l2_capacity_bytes and len(self._l2) > 0):
            old_sid, old_v = self._l2.popitem(last=False)
            if self._l3_dir is not None:
                self._spill_l3(old_sid, old_v)

    def _spill_l3(self, sid: str, arr: np.ndarray) -> None:
        digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
        path = self._l3_dir / f"kv_{digest}.bin"
        raw = np.ascontiguousarray(arr).tobytes()
        try:
            with open(path, "wb") as fh:
                fh.write(raw)
                fh.flush()
                advise_no_cache(fh.fileno())
            self._l3_meta[sid] = (str(path), tuple(arr.shape), str(arr.dtype), len(raw))
        except OSError:
            self.l3_errors += 1
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    # Best-effort cleanup of partial L3 cache file after write failure.
                    self.l3_errors += 1

    def get(self, slot_id: str) -> Optional[np.ndarray]:
        """Retrieve `slot_id` payload from L1/L2/L3, promoting hits to L1 (None if absent)."""
        sid = str(slot_id)
        if sid in self._l1:
            self._l1.move_to_end(sid)
            return self._l1[sid]
        if sid in self._l2:
            arr = self._l2.pop(sid)
            self.put(sid, arr)
            return arr
        meta = self._l3_meta.get(sid)
        if meta is not None:
            path, shape, dtype_s, nbytes = meta
            try:
                arr = read_mapped_slice(self._shard_maps, path, 0, nbytes, np.dtype(dtype_s)).reshape(shape)
            except OSError:
                self.l3_errors += 1
                return None
            self.put(sid, arr)
            return arr
        return None

    def tier_of(self, slot_id: str) -> Optional[str]:
        """Return current tier (`l1`, `l2`, `l3`) for `slot_id`, or `None`."""
        sid = str(slot_id)
        if sid in self._l1:
            return "l1"
        if sid in self._l2:
            return "l2"
        if sid in self._l3_meta:
            return "l3"
        return None

    def l1_used_bytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self._l1.values())

    def l2_used_bytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self._l2.values())

    def l3_used_bytes(self) -> int:
        return sum(int(meta[3]) for meta in self._l3_meta.values())

    def remove(self, slot_id: str) -> None:
        """Remove `slot_id` from L1, L2, and L3 metadata if present."""
        sid = str(slot_id)
        self._l1.pop(sid, None)
        self._l2.pop(sid, None)
        self._l3_meta.pop(sid, None)

    def close(self) -> None:
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
