"""L+1 predictive MoE expert prefetch with 3-tier LRU residency (VRAM -> RAM -> DISK) for Triton."""
from __future__ import annotations

import hashlib
import mmap
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from nbxtensor.io import advise_no_cache
from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_slice


@dataclass
class _ExpertEntry:
    tier: str
    payload: Optional[np.ndarray] = None
    disk_path: Optional[str] = None
    shape: Tuple[int, ...] = ()
    dtype: str = "float32"
    nbytes: int = 0


@dataclass
class ExpertLookaheadStats:
    """Counters for expert cache hits, demotions, and L+1 prefetches."""

    vram_hits: int = 0
    ram_hits: int = 0
    disk_hits: int = 0
    misses: int = 0
    prefetches: int = 0


class ExpertLookaheadCache:
    """3-tier LRU expert cache (`VRAM -> RAM -> DISK`) with async L+1 predictive prefetch."""

    def __init__(
        self,
        *,
        vram_capacity: int = 8,
        ram_capacity: int = 32,
        disk_dir: Optional[Path | str] = None,
        loader_fn: Optional[Callable[[int, int], np.ndarray]] = None,
    ):
        self.vram_capacity = max(1, int(vram_capacity))
        self.ram_capacity = max(1, int(ram_capacity))
        self._vram: OrderedDict[Tuple[int, int], _ExpertEntry] = OrderedDict()
        self._ram: OrderedDict[Tuple[int, int], _ExpertEntry] = OrderedDict()
        self._disk: Dict[Tuple[int, int], _ExpertEntry] = {}
        self._disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self._disk_dir is not None:
            self._disk_dir.mkdir(parents=True, exist_ok=True)
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        self._loader_fn = loader_fn
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._inflight: Dict[Tuple[int, int], Future] = {}
        self.stats = ExpertLookaheadStats()

    def put(self, layer_idx: int, expert_id: int, weights: np.ndarray) -> str:
        """Insert or update an expert in VRAM, demoting LRU entries to RAM -> DISK."""
        key = (int(layer_idx), int(expert_id))
        arr = np.asarray(weights)
        if key in self._vram:
            self._vram[key].payload = arr
            self._vram.move_to_end(key)
            return "VRAM"
        self._vram[key] = _ExpertEntry(tier="VRAM", payload=arr, shape=tuple(arr.shape), dtype=str(arr.dtype), nbytes=arr.nbytes)
        while len(self._vram) > self.vram_capacity:
            old_k, old_e = self._vram.popitem(last=False)
            self._demote_to_ram(old_k, old_e)
        return "VRAM"

    def _demote_to_ram(self, key: Tuple[int, int], entry: _ExpertEntry) -> None:
        entry.tier = "RAM"
        self._ram[key] = entry
        self._ram.move_to_end(key)
        while len(self._ram) > self.ram_capacity:
            old_k, old_e = self._ram.popitem(last=False)
            if self._disk_dir is not None and old_e.payload is not None:
                self._spill_to_disk(old_k, old_e)

    def _spill_to_disk(self, key: Tuple[int, int], entry: _ExpertEntry) -> None:
        digest = hashlib.sha256(f"{key[0]}:{key[1]}".encode("utf-8")).hexdigest()[:20]
        path = self._disk_dir / f"exp_{digest}.bin"
        raw = np.ascontiguousarray(entry.payload).tobytes()
        with open(path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            advise_no_cache(fh.fileno())
        self._disk[key] = _ExpertEntry(
            tier="DISK",
            payload=None,
            disk_path=str(path),
            shape=entry.shape,
            dtype=entry.dtype,
            nbytes=len(raw),
        )

    def get(self, layer_idx: int, expert_id: int) -> Tuple[Optional[np.ndarray], str]:
        """Fetch an expert, promoting RAM/DISK/loader hits into VRAM."""
        key = (int(layer_idx), int(expert_id))
        fut = self._inflight.pop(key, None)
        if fut is not None:
            arr = fut.result()
            self.put(layer_idx, expert_id, arr)
            self.stats.ram_hits += 1
            return arr, "RAM"

        if key in self._vram:
            self._vram.move_to_end(key)
            self.stats.vram_hits += 1
            return self._vram[key].payload, "VRAM"
        if key in self._ram:
            entry = self._ram.pop(key)
            arr = entry.payload
            self.put(layer_idx, expert_id, arr)
            self.stats.ram_hits += 1
            return arr, "RAM"
        if key in self._disk:
            entry = self._disk.pop(key)
            arr = read_mapped_slice(self._shard_maps, entry.disk_path, 0, entry.nbytes, np.dtype(entry.dtype)).reshape(entry.shape)
            self.put(layer_idx, expert_id, arr)
            self.stats.disk_hits += 1
            return arr, "DISK"
        if self._loader_fn is not None:
            arr = self._loader_fn(layer_idx, expert_id)
            self.put(layer_idx, expert_id, arr)
            self.stats.misses += 1
            return arr, "MISS"
        self.stats.misses += 1
        return None, "MISS"

    def prefetch_next_layer(self, next_layer_idx: int, expert_ids: Sequence[int]) -> int:
        """Schedule background L+1 prefetch via `loader_fn` for uncached experts."""
        if self._loader_fn is None:
            return 0
        scheduled = 0
        for eid in expert_ids:
            key = (int(next_layer_idx), int(eid))
            if key in self._vram or key in self._ram or key in self._inflight:
                continue
            self._inflight[key] = self._pool.submit(self._loader_fn, int(next_layer_idx), int(eid))
            self.stats.prefetches += 1
            scheduled += 1
        return scheduled

    def close(self) -> None:
        for fut in list(self._inflight.values()):
            fut.result()
        self._inflight.clear()
        self._pool.shutdown(wait=True)
        self._shard_maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
