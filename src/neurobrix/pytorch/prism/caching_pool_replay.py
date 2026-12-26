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

from bisect import bisect_left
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
    __slots__ = ("small", "start", "size", "free", "prev", "next")

    def __init__(self, small: bool, start: int, size: int,
                 prev: Optional["_Block"] = None, nxt: Optional["_Block"] = None):
        self.small = small
        self.start = start
        self.size = size
        self.free = True
        self.prev = prev
        self.next = nxt


class CachingPool:
    """One pool of torch's caching allocator (module docstring): `alloc` and `free` by key, `reserved` its bytes."""

    def __init__(self, expandable: bool):
        self.expandable = bool(expandable)
        self.reserved = 0
        self._free_keys: Dict[bool, List[Tuple[int, int]]] = {True: [], False: []}
        self._free_blocks: Dict[bool, List[_Block]] = {True: [], False: []}
        self._tail: Dict[bool, Optional[_Block]] = {True: None, False: None}
        self._next_start: Dict[bool, int] = {True: 0, False: 0}
        self._held: Dict[object, _Block] = {}

    def _add_free(self, block: _Block) -> None:
        keys = self._free_keys[block.small]
        blocks = self._free_blocks[block.small]
        key = (block.size, block.start)
        idx = bisect_left(keys, key)
        keys.insert(idx, key)
        blocks.insert(idx, block)

    def _remove_free(self, block: _Block) -> None:
        keys = self._free_keys[block.small]
        blocks = self._free_blocks[block.small]
        idx = bisect_left(keys, (block.size, block.start))
        keys.pop(idx)
        blocks.pop(idx)

    def alloc(self, key, nbytes: int) -> None:
        if int(nbytes) <= 0:
            return
        size = _up(max(int(nbytes), MIN_BLOCK), MIN_BLOCK)
        small = size <= SMALL_SIZE
        block = self._best_fit(small, size)
        if block is not None:
            self._remove_free(block)
        else:
            block = self._grow(small, size)
        rest = block.size - size
        if rest > SMALL_SIZE if not (small or self.expandable) else rest >= MIN_BLOCK:
            rem = _Block(small, block.start + size, rest, prev=block, nxt=block.next)
            if block.next is not None:
                block.next.prev = rem
            elif self.expandable:
                self._tail[small] = rem
            block.next = rem
            block.size = size
            self._add_free(rem)
        block.free = False
        self._held[key] = block

    def free(self, key) -> None:
        block = self._held.pop(key, None)
        if block is None:
            return
        block.free = True
        nxt = block.next
        if nxt is not None and nxt.free:
            self._remove_free(nxt)
            block.size += nxt.size
            block.next = nxt.next
            if nxt.next is not None:
                nxt.next.prev = block
            elif self.expandable:
                self._tail[block.small] = block
        prv = block.prev
        if prv is not None and prv.free:
            self._remove_free(prv)
            prv.size += block.size
            prv.next = block.next
            if block.next is not None:
                block.next.prev = prv
            elif self.expandable:
                self._tail[block.small] = prv
            block = prv
        self._add_free(block)

    def _best_fit(self, small: bool, size: int) -> Optional[_Block]:
        keys = self._free_keys[small]
        idx = bisect_left(keys, (size, -1))
        if idx >= len(keys):
            return None
        return self._free_blocks[small][idx]

    def _grow(self, small: bool, size: int) -> _Block:
        """The block a request no free block holds is served from: a new fixed segment, or the expandable segment's
        last block grown by whole pages (a new block at its end when the last one is held)."""
        if not self.expandable:
            grant = SMALL_BUFFER if small else (LARGE_BUFFER if size < MIN_LARGE_ALLOC else _up(size, ROUND_LARGE))
            start = self._next_start[small]
            self._next_start[small] = start + grant
            self.reserved += grant
            return _Block(small, start, grant)
        tail = self._tail[small]
        last = tail if (tail is not None and tail.free) else None
        grant = _up(size - (last.size if last is not None else 0), SMALL_BUFFER if small else LARGE_BUFFER)
        self.reserved += grant
        self._next_start[small] += grant
        if last is not None:
            self._remove_free(last)
            last.size += grant
            return last
        start = self._next_start[small] - grant
        block = _Block(small, start, grant, prev=tail)
        if tail is not None:
            tail.next = block
        self._tail[small] = block
        return block


def reserved_bytes(events: Iterable[Tuple], expandable: bool) -> int:
    """The bytes a pool reserves for `events`, in order: ("alloc", key, bytes) or ("free", key)."""
    pool = CachingPool(expandable)
    for event in events:
        if event[0] == "alloc":
            pool.alloc(event[1], event[2])
        else:
            pool.free(event[1])
    return pool.reserved
