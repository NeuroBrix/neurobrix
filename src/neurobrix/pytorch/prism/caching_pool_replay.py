"""torch's caching allocator replayed on an allocation sequence: the bytes one of its pools keeps reserved (PyTorch Prism
only: the Triton engine allocates through the library, whose pool its own Prism replays).

The rules replayed, torch's own (c10/core/AllocatorConfig.h and c10/cuda/CUDACachingAllocator.cpp of the torch the
compiled engine runs):

* a request is rounded up to `MIN_BLOCK` (512 B); one of at most `SMALL_SIZE` (1 MiB) is a small block, a larger one a
  large block, and each class keeps blocks of its own;
* a request takes the smallest free block of its class that holds it (the lowest address among equal sizes), split
  as torch's `shouldSplit` splits it: a small block or any block of an expandable segment from `MIN_BLOCK` of rest on,
  a fixed segment's large block only where its rest exceeds `SMALL_SIZE` (a smaller rest stays inside the block, held
  with it and freed with it); a freed block merges with its free neighbours;
* when no free block holds it, the pool takes more from the device. Under fixed segments (torch's default), a new
  segment: `SMALL_BUFFER` (2 MiB) for a small block, `LARGE_BUFFER` (20 MiB) for a large one under `MIN_LARGE_ALLOC`
  (10 MiB), the request rounded up to `ROUND_LARGE` (2 MiB) above. Under expandable segments (`expandable_segments:True`)
  the class's one segment maps pages at its end, `SMALL_BUFFER` pages for small blocks and `LARGE_BUFFER` pages for
  large ones, its last block grown into them when that block is free;
* nothing goes back to the device while the pool lives: a captured graph's private pool keeps its blocks for the life of
  the graph, and a stream's freed blocks stay cached for that stream.

`reserved_bytes(events, expandable)`: what the pool holds after `events` - its peak, since it never shrinks.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

MIN_BLOCK = 512
SMALL_SIZE = 1 << 20
SMALL_BUFFER = 2 << 20
LARGE_BUFFER = 20 << 20
MIN_LARGE_ALLOC = 10 << 20
ROUND_LARGE = 2 << 20


def _up(n: int, unit: int) -> int:
    return -(-int(n) // unit) * unit


#: the allocator settings that change no byte a device pool reserves (c10/core/AllocatorConfig.h and
#: c10/cuda/CUDAAllocatorConfig.h of torch 2.14): the pinned host cache's, the allocator's lock, and the cap on the
#: device's memory (an allocation past it fails, its size unchanged); `backend` only as torch's own caching allocator
NEUTRAL_SETTINGS = frozenset({
    "pinned_use_cuda_host_register", "pinned_use_hip_host_register", "pinned_num_register_threads",
    "pinned_use_background_threads", "pinned_max_cached_size_mb", "pinned_max_round_threshold_mb",
    "pinned_reserve_segment_size_mb", "pinned_free_catch_all", "release_lock_on_cudamalloc", "release_lock_on_hipmalloc",
    "per_process_memory_fraction"})


def expandable_segments(settings: Optional[str]) -> bool:
    """Whether the allocator settings string `settings` ("key:value,key:value", torch's form) turns expandable
    segments on. A setting that changes how the allocator sizes, splits, rounds or frees its blocks and that this
    replay does not model (`max_split_size_mb`, `roundup_power2_divisions`, `garbage_collection_threshold`, ...) is
    refused by name: the replay would price another allocator than the one the run sets."""
    expandable = False
    for item in str(settings or "").split(","):
        key, _, value = (part.strip() for part in item.partition(":"))
        if not key or key in NEUTRAL_SETTINGS or (key == "backend" and value == "native"):
            continue
        if key != "expandable_segments":
            raise ValueError(f"ZERO FALLBACK: the caching allocator setting {key}:{value} changes the blocks a pool "
                             f"reserves and the captured decode step's price does not model it (settings {settings!r})")
        expandable = value.lower() == "true"
    return expandable


class _Block:
    __slots__ = ("segment", "start", "size", "free")

    def __init__(self, segment: List["_Block"], start: int, size: int):
        self.segment, self.start, self.size, self.free = segment, start, size, True


class CachingPool:
    """One pool of torch's caching allocator (module docstring): `alloc` and `free` by key, `reserved` its bytes."""

    def __init__(self, expandable: bool):
        self.expandable = bool(expandable)
        self.reserved = 0
        self._segments: Dict[bool, List[List[_Block]]] = {True: [], False: []}     # small? -> its segments
        self._held: Dict[object, _Block] = {}

    def alloc(self, key, nbytes: int) -> None:
        if int(nbytes) <= 0:
            return
        size = _up(max(int(nbytes), MIN_BLOCK), MIN_BLOCK)
        small = size <= SMALL_SIZE
        block = self._best_fit(small, size) or self._grow(small, size)
        rest = block.size - size
        if rest > SMALL_SIZE if not (small or self.expandable) else rest >= MIN_BLOCK:
            seg = block.segment
            seg.insert(seg.index(block) + 1, _Block(seg, block.start + size, rest))
            block.size = size
        block.free = False
        self._held[key] = block

    def free(self, key) -> None:
        block = self._held.pop(key, None)
        if block is None:
            return
        block.free = True
        seg = block.segment
        i = seg.index(block)
        if i + 1 < len(seg) and seg[i + 1].free:
            block.size += seg.pop(i + 1).size
        if i > 0 and seg[i - 1].free:
            seg[i - 1].size += seg.pop(i).size

    def _best_fit(self, small: bool, size: int) -> Optional[_Block]:
        fits = [b for seg in self._segments[small] for b in seg if b.free and b.size >= size]
        return min(fits, key=lambda b: (b.size, b.start)) if fits else None

    def _grow(self, small: bool, size: int) -> _Block:
        """The block a request no free block holds is served from: a new fixed segment, or the expandable segment's
        last block grown by whole pages (a new block at its end when the last one is held)."""
        segments = self._segments[small]
        if not self.expandable:
            grant = SMALL_BUFFER if small else (LARGE_BUFFER if size < MIN_LARGE_ALLOC else _up(size, ROUND_LARGE))
            seg: List[_Block] = []
            seg.append(_Block(seg, sum(s[-1].start + s[-1].size for s in segments), grant))
            segments.append(seg)
            self.reserved += grant
            return seg[0]
        if not segments:
            segments.append([])
        seg = segments[0]
        last = seg[-1] if seg and seg[-1].free else None
        grant = _up(size - (last.size if last else 0), SMALL_BUFFER if small else LARGE_BUFFER)
        self.reserved += grant
        if last is not None:
            last.size += grant
            return last
        seg.append(_Block(seg, seg[-1].start + seg[-1].size if seg else 0, grant))
        return seg[-1]


def reserved_bytes(events: Iterable[Tuple], expandable: bool) -> int:
    """The bytes a pool reserves for `events`, in order: ("alloc", key, bytes) or ("free", key)."""
    pool = CachingPool(expandable)
    for event in events:
        if event[0] == "alloc":
            pool.alloc(event[1], event[2])
        else:
            pool.free(event[1])
    return pool.reserved
