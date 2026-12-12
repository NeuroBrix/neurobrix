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

from nbxtensor import Tensor
from nbxtensor.io import advise_no_cache
from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_slice


@dataclass
class _ExpertEntry:
    tier: str
    tensor: Optional[Tensor] = None
    payload: Optional[np.ndarray] = None
    disk_path: Optional[str] = None
    shape: Tuple[int, ...] = ()
    dtype: str = ""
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
        vram_capacity: int,
        ram_capacity: int,
        device: str,
        disk_dir: Optional[Path | str] = None,
        loader_fn: Optional[Callable[[int, int], np.ndarray]] = None,
    ):
        if int(vram_capacity) < 1:
            raise ValueError(f"vram_capacity must be >= 1, got {vram_capacity}")
        if int(ram_capacity) < 1:
            raise ValueError(f"ram_capacity must be >= 1, got {ram_capacity}")
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"device must be a non-empty device string, got {device!r}")
        self.vram_capacity = int(vram_capacity)
        self.ram_capacity = int(ram_capacity)
        self.device = device.strip()
        self._vram: OrderedDict[Tuple[int, int], _ExpertEntry] = OrderedDict()
        self._ram: OrderedDict[Tuple[int, int], _ExpertEntry] = OrderedDict()
        self._disk: Dict[Tuple[int, int], _ExpertEntry] = {}
        self._disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self._disk_dir is not None:
            self._disk_dir.mkdir(parents=True, exist_ok=True)
        self._loader_fn = loader_fn
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._inflight: Dict[Tuple[int, int], Future] = {}
        self.stats = ExpertLookaheadStats()

    def _to_device_tensor(self, value: Tensor | np.ndarray) -> Tuple[Tensor, Tuple[int, ...], str, int]:
        if isinstance(value, Tensor):
            t = value if str(value.device) == self.device else value.to(self.device)
            return t, tuple(t.shape), str(t.dtype).split(".")[-1], int(t.nbytes())
        arr = np.asarray(value)
        t = Tensor.from_numpy(arr, device=self.device)
        return t, tuple(arr.shape), str(arr.dtype), int(arr.nbytes)

    def put(self, layer_idx: int, expert_id: int, weights: Tensor | np.ndarray) -> str:
        """Insert or update an expert in device VRAM, demoting LRU entries to RAM -> DISK."""
        key = (int(layer_idx), int(expert_id))
        t, shape, dt_name, nbytes = self._to_device_tensor(weights)
        if key in self._vram:
            self._vram[key].tensor = t
            self._vram[key].shape = shape
            self._vram[key].dtype = dt_name
            self._vram[key].nbytes = nbytes
            self._vram.move_to_end(key)
            return "VRAM"
        self._vram[key] = _ExpertEntry(
            tier="VRAM", tensor=t, payload=None, shape=shape, dtype=dt_name, nbytes=nbytes,
        )
        while len(self._vram) > self.vram_capacity:
            old_k, old_e = self._vram.popitem(last=False)
            self._demote_to_ram(old_k, old_e)
        return "VRAM"

    def _demote_to_ram(self, key: Tuple[int, int], entry: _ExpertEntry) -> None:
        host_arr = entry.tensor.to("cpu").numpy() if entry.tensor is not None else entry.payload
        entry.tensor = None
        entry.payload = host_arr
        entry.tier = "RAM"
        self._ram[key] = entry
        self._ram.move_to_end(key)
        while len(self._ram) > self.ram_capacity:
            old_k, old_e = self._ram.popitem(last=False)
            if self._disk_dir is None:
                raise RuntimeError(
                    "ZERO FALLBACK: RAM capacity exceeded and no disk_dir configured for expert spill"
                )
            if old_e.payload is None:
                raise RuntimeError(f"ZERO FALLBACK: evicted RAM expert {old_k} has no host payload")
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
            tensor=None,
            payload=None,
            disk_path=str(path),
            shape=entry.shape,
            dtype=entry.dtype,
            nbytes=len(raw),
        )

    def get(self, layer_idx: int, expert_id: int) -> Tuple[Optional[Tensor], str]:
        """Fetch an expert as a device Tensor, promoting RAM/DISK/prefetch/loader hits into VRAM."""
        key = (int(layer_idx), int(expert_id))
        fut = self._inflight.pop(key, None)
        if fut is not None:
            arr = fut.result()
            self.put(layer_idx, expert_id, arr)
            return self._vram[key].tensor, "PREFETCH"

        if key in self._vram:
            self._vram.move_to_end(key)
            self.stats.vram_hits += 1
            return self._vram[key].tensor, "VRAM"
        if key in self._ram:
            entry = self._ram.pop(key)
            arr = entry.payload
            self.put(layer_idx, expert_id, arr)
            self.stats.ram_hits += 1
            return self._vram[key].tensor, "RAM"
        if key in self._disk:
            entry = self._disk.pop(key)
            smaps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
            arr = read_mapped_slice(
                smaps, entry.disk_path, 0, entry.nbytes, np.dtype(entry.dtype)
            ).reshape(entry.shape).copy()
            del smaps
            Path(entry.disk_path).unlink(missing_ok=True)
            self.put(layer_idx, expert_id, arr)
            self.stats.disk_hits += 1
            return self._vram[key].tensor, "DISK"
        if self._loader_fn is not None:
            arr = self._loader_fn(layer_idx, expert_id)
            self.put(layer_idx, expert_id, arr)
            self.stats.misses += 1
            return self._vram[key].tensor, "MISS"
        self.stats.misses += 1
        return None, "MISS"

    def prefetch_next_layer(self, next_layer_idx: int, expert_ids: Sequence[int]) -> int:
        """Schedule background L+1 prefetch via `loader_fn` for uncached experts."""
        if self._loader_fn is None:
            return 0
        scheduled = 0
        for eid in expert_ids:
            key = (int(next_layer_idx), int(eid))
            if key in self._vram or key in self._ram or key in self._disk or key in self._inflight:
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
        for entry in list(self._disk.values()):
            if entry.disk_path:
                Path(entry.disk_path).unlink(missing_ok=True)
        self._disk.clear()
        self._ram.clear()
        self._vram.clear()
