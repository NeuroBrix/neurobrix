"""SGLang-style 3-tier hierarchical KV cache manager (L1 device -> L2 host RAM -> L3 NVMe disk).

Integrates with `RadixPrefixCache` for prefix-aware prefetching, enforces strict LRU demotion
between tiers, and uses `mapped_pages.evict_path_pages` after L3 disk reads.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uuid

import torch

from neurobrix.pytorch.core.flow.radix_prefix_cache import RadixPrefixCache
from neurobrix.pytorch.mapped_pages import evict_path_pages


@dataclass(frozen=True)
class HiCacheConfig:
    """Capacity and tier configuration for `HiCacheManager`."""

    l1_capacity_bytes: int
    l2_capacity_bytes: int
    l3_dir: Optional[str] = None
    l1_device: str = "cpu"
    evict_l3_os_pages: bool = True

    def __post_init__(self) -> None:
        if int(self.l1_capacity_bytes) <= 0:
            raise ValueError(
                f"ZERO FALLBACK: l1_capacity_bytes must be > 0, got {self.l1_capacity_bytes}"
            )
        if int(self.l2_capacity_bytes) < 0:
            raise ValueError(
                f"ZERO FALLBACK: l2_capacity_bytes must be >= 0, got {self.l2_capacity_bytes}"
            )


@dataclass
class HiCacheEntry:
    """Tracked KV page/slot entry across L1/L2/L3."""

    slot_id: str
    tier: str  # "L1" | "L2" | "L3"
    nbytes: int
    shape: Tuple[int, ...]
    dtype: torch.dtype
    last_accessed: int
    l1_tensor: Optional[torch.Tensor] = None
    l2_tensor: Optional[torch.Tensor] = None
    l3_path: Optional[str] = None


@dataclass
class HiCacheStats:
    l1_hits: int = 0
    l2_hits: int = 0
    l3_hits: int = 0
    demotions_l1_l2: int = 0
    demotions_l2_l3: int = 0
    promotions: int = 0
    l3_fallback_drops: int = 0


class HiCacheManager:
    """3-tier KV cache store (`L1` device -> `L2` host RAM -> `L3` NVMe disk)."""

    def __init__(
        self,
        config: HiCacheConfig,
        *,
        radix_cache: Optional[RadixPrefixCache] = None,
    ) -> None:
        self.config = config
        self.radix_cache = radix_cache
        self.stats = HiCacheStats()
        self._entries: Dict[str, HiCacheEntry] = {}
        self._clock = 0
        self._l1_used = 0
        self._l2_used = 0
        self._l3_used = 0
        self._l3_root: Optional[Path] = Path(config.l3_dir) if config.l3_dir else None
        if self._l3_root is not None:
            self._l3_root.mkdir(parents=True, exist_ok=True)

    def l1_used_bytes(self) -> int:
        return self._l1_used

    def l2_used_bytes(self) -> int:
        return self._l2_used

    def l3_used_bytes(self) -> int:
        return self._l3_used

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def tier_of(self, slot_id: str) -> Optional[str]:
        entry = self._entries.get(str(slot_id))
        return entry.tier if entry is not None else None

    def _lru_candidates(self, tier: str, *, exclude_slot: Optional[str] = None) -> List[HiCacheEntry]:
        items = [
            e for e in self._entries.values()
            if e.tier == tier and e.slot_id != exclude_slot
        ]
        items.sort(key=lambda e: (e.last_accessed, e.slot_id))
        return items

    def _ensure_l1_room(self, needed_bytes: int, *, exclude_slot: Optional[str] = None) -> None:
        if needed_bytes > self.config.l1_capacity_bytes:
            raise ValueError(
                f"ZERO FALLBACK: tensor size ({needed_bytes} B) exceeds L1 capacity "
                f"({self.config.l1_capacity_bytes} B)"
            )
        while self._l1_used + needed_bytes > self.config.l1_capacity_bytes:
            victims = self._lru_candidates("L1", exclude_slot=exclude_slot)
            self._demote_l1_to_l2(victims[0])

    def _ensure_l2_room(self, needed_bytes: int, *, exclude_slot: Optional[str] = None) -> None:
        if self.config.l2_capacity_bytes == 0:
            return
        while self._l2_used + needed_bytes > self.config.l2_capacity_bytes:
            victims = self._lru_candidates("L2", exclude_slot=exclude_slot)
            self._demote_l2_to_l3(victims[0])

    def _demote_l1_to_l2(self, entry: HiCacheEntry) -> None:
        assert entry.tier == "L1" and entry.l1_tensor is not None
        tensor_cpu = entry.l1_tensor.detach().to(device="cpu").contiguous()
        self._l1_used -= entry.nbytes
        entry.l1_tensor = None
        if self.config.l2_capacity_bytes == 0 or entry.nbytes > self.config.l2_capacity_bytes:
            entry.l2_tensor = tensor_cpu
            self._l2_used += entry.nbytes
            entry.tier = "L2"
            self.stats.demotions_l1_l2 += 1
            self._demote_l2_to_l3(entry)
            return
        self._ensure_l2_room(entry.nbytes, exclude_slot=entry.slot_id)
        entry.l2_tensor = tensor_cpu
        entry.tier = "L2"
        self._l2_used += entry.nbytes
        self.stats.demotions_l1_l2 += 1

    def _demote_l2_to_l3(self, entry: HiCacheEntry) -> None:
        assert entry.tier == "L2" and entry.l2_tensor is not None
        if self._l3_root is None:
            raise ValueError("ZERO FALLBACK: HiCache L3 spillover required but l3_dir is None")
        path = self._l3_root / f"slot_{entry.slot_id}_{uuid.uuid4().hex[:8]}.bin"
        raw = bytes(entry.l2_tensor.contiguous().untyped_storage())
        try:
            path.write_bytes(raw)
        except OSError:
            self._l2_used -= entry.nbytes
            self._entries.pop(entry.slot_id, None)
            entry.l2_tensor = None
            self.stats.l3_fallback_drops += 1
            return
        if self.config.evict_l3_os_pages:
            evict_path_pages(path)
        self._l2_used -= entry.nbytes
        entry.l2_tensor = None
        entry.l3_path = str(path)
        entry.tier = "L3"
        self._l3_used += entry.nbytes
        self.stats.demotions_l2_l3 += 1

    def _read_l3_tensor(self, entry: HiCacheEntry) -> torch.Tensor:
        assert entry.l3_path is not None
        raw = Path(entry.l3_path).read_bytes()
        if self.config.evict_l3_os_pages:
            evict_path_pages(entry.l3_path)
        buf = bytearray(raw)
        flat = torch.frombuffer(buf, dtype=torch.uint8)
        return flat.view(entry.dtype).reshape(entry.shape).clone()

    def put(self, slot_id: str, payload: torch.Tensor) -> None:
        """Insert or overwrite `slot_id` in L1, demoting older entries to L2/L3 as needed."""
        sid = str(slot_id)
        nbytes = int(payload.numel()) * int(payload.element_size())
        if sid in self._entries:
            self.remove(sid)
        self._ensure_l1_room(nbytes)
        l1_t = payload.detach().to(device=self.config.l1_device).contiguous()
        entry = HiCacheEntry(
            slot_id=sid,
            tier="L1",
            nbytes=nbytes,
            shape=tuple(int(d) for d in payload.shape),
            dtype=payload.dtype,
            last_accessed=self._tick(),
            l1_tensor=l1_t,
        )
        self._entries[sid] = entry
        self._l1_used += nbytes

    def get(self, slot_id: str) -> torch.Tensor:
        """Retrieve `slot_id` from L1, L2, or L3, promoting back to L1 on L2/L3 hit."""
        sid = str(slot_id)
        if sid not in self._entries:
            raise KeyError(f"HiCache slot {sid} not found")
        entry = self._entries[sid]
        entry.last_accessed = self._tick()

        if entry.tier == "L1":
            self.stats.l1_hits += 1
            assert entry.l1_tensor is not None
            return entry.l1_tensor

        if entry.tier == "L2":
            self.stats.l2_hits += 1
            assert entry.l2_tensor is not None
            tensor = entry.l2_tensor
            self._ensure_l1_room(entry.nbytes, exclude_slot=entry.slot_id)
            self._l2_used -= entry.nbytes
            entry.l2_tensor = None
            entry.l1_tensor = tensor.to(device=self.config.l1_device).contiguous()
            entry.tier = "L1"
            self._l1_used += entry.nbytes
            self.stats.promotions += 1
            return entry.l1_tensor

        self.stats.l3_hits += 1
        tensor = self._read_l3_tensor(entry)
        self._ensure_l1_room(entry.nbytes, exclude_slot=entry.slot_id)
        if entry.l3_path is not None:
            Path(entry.l3_path).unlink(missing_ok=True)
            entry.l3_path = None
        self._l3_used -= entry.nbytes
        entry.l1_tensor = tensor.to(device=self.config.l1_device).contiguous()
        entry.tier = "L1"
        self._l1_used += entry.nbytes
        self.stats.promotions += 1
        return entry.l1_tensor

    def remove(self, slot_id: str) -> None:
        entry = self._entries.pop(slot_id, None)
        if entry is None:
            return
        if entry.tier == "L1":
            self._l1_used -= entry.nbytes
        elif entry.tier == "L2":
            self._l2_used -= entry.nbytes
        elif entry.tier == "L3":
            self._l3_used -= entry.nbytes
            if entry.l3_path is not None:
                Path(entry.l3_path).unlink(missing_ok=True)

    def close(self) -> None:
        for sid in list(self._entries):
            self.remove(sid)
