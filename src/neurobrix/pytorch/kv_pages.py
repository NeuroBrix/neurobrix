"""The compiled paged KV cache's page bookkeeping: which page holds which position, who holds a page, and when a
released page may be granted again (state engine step 2, docs/design/state-engine.md §4.3 and §4.5).

The compiled cache (core/runtime/graph/paged_kv_cache.py) keeps its own pages (red line R34); the rules (PagePool,
PageTable) are the Triton branch's cache's, and `tests/unit/tiling/test_the_pytorch_tiling_sizes_equal_the_librarys.py`
drives both through one script and holds every state equal. Pure bookkeeping (the standard library only): the pages
themselves are the cache's torch tensors.

Release: on a device whose pages are written only by work on the queue that reads them, a released page is free at
once; a device that declares `async_release` keeps it in the release queue under the fence the engine names until the
engine reports that fence completed.
"""
from __future__ import annotations

from typing import List, Optional, Tuple


#: The device bytes a host-tier copy gathers (or scatters) at once: the Triton twin's library setting
#: (`nbxtensor.memory.KV_STAGE_BYTES`, measured there on V100 16 GB and Apple M4 Pro, 2026-12-24), one rule on both
#: branches (`tests/unit/state/test_kv_tier_park_returns_pages_and_prism_stages_kv.py` holds the two equal).
KV_STAGE_BYTES = 128 << 20


def kv_stage_bytes(layers: int, k_page_bytes: int, v_page_bytes: int, pages: int, bound: Optional[int] = None) -> int:
    """The bytes one card stages to copy `pages` pages of its `layers` layers to or from the host tier, nothing
    allocated: the whole pages that fit in `bound` (None: `KV_STAGE_BYTES`), at least one page and at most `pages`. The
    same for any number of pages past one buffer (the library's `kv_stage_bytes`, the PyTorch branch's own copy)."""
    bound = KV_STAGE_BYTES if bound is None else int(bound)
    if bound <= 0:
        raise ValueError(f"kv_pages.kv_stage_bytes: a bound of {bound} B holds nothing")
    if layers <= 0 or k_page_bytes <= 0 or v_page_bytes <= 0 or pages < 0:
        raise ValueError(f"kv_pages.kv_stage_bytes: {pages} pages of {layers} layers x ({k_page_bytes} + "
                         f"{v_page_bytes}) B")
    page = int(layers) * (int(k_page_bytes) + int(v_page_bytes))
    return min(int(pages), max(1, bound // page)) * page


class PagePool:
    """`num_pages` fixed pages of `tokens_per_page` positions. Grants pages, counts their holders, and frees them through
    the release queue."""

    def __init__(self, num_pages: int, tokens_per_page: int, async_release: bool):
        if num_pages <= 0 or tokens_per_page <= 0:
            raise ValueError(f"PagePool: {num_pages} pages of {tokens_per_page} positions")
        self.num_pages = int(num_pages)
        self.tokens_per_page = int(tokens_per_page)
        self.async_release = bool(async_release)
        self._free: List[int] = list(range(self.num_pages - 1, -1, -1))   # pop() grants page 0 first
        self._refs: List[int] = [0] * self.num_pages
        self._pending: List[Tuple[int, int]] = []                         # (fence, page), fences ascending
        self._completed_fence = -1

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def grant(self, n: int) -> List[int]:
        """`n` pages, each held once. Refused by name, granting nothing, when the free list cannot cover them; a page
        still waiting for its fence is not free."""
        if n > len(self._free):
            raise RuntimeError(
                f"ZERO FALLBACK: the state pool has {len(self._free)} free pages of {self.tokens_per_page} positions, "
                f"{n} asked ({len(self._pending)} wait for their release fence, {self.num_pages} in all)")
        pages = [self._free.pop() for _ in range(n)]
        for p in pages:
            self._refs[p] = 1
        return pages

    def grow(self, n: int) -> range:
        """`n` more pages, appended free at the end (ids num_pages .. num_pages+n-1): the cache has extended its torch
        pools by as many pages (growing toward its ceiling). Returns the new ids."""
        if n <= 0:
            raise ValueError(f"PagePool.grow: {n} pages")
        first = self.num_pages
        self.num_pages += int(n)
        self._refs.extend([0] * int(n))
        self._free[:0] = list(range(self.num_pages - 1, first - 1, -1))   # granted after the pages already free
        return range(first, self.num_pages)

    def release(self, page: int, fence: Optional[int] = None) -> None:
        """One holder lets `page` go. When it was the last, the page is free at once on a synchronous device; on an
        asynchronous one it waits under `fence` (required: the engine's id of the last command that used the page)."""
        if self._refs[page] <= 0:
            raise RuntimeError(f"PagePool.release: page {page} is not granted")
        self._refs[page] -= 1
        if self._refs[page]:
            return
        if not self.async_release:
            self._free.append(page)
            return
        if fence is None:
            raise RuntimeError(f"PagePool.release: page {page} released on an asynchronous device without a fence")
        if fence <= self._completed_fence:
            self._free.append(page)
        else:
            self._pending.append((int(fence), page))

    def fence_completed(self, fence: int) -> int:
        """The engine reports every command up to `fence` completed: the pages waiting under it are free. Returns how
        many came back."""
        self._completed_fence = max(self._completed_fence, int(fence))
        back = [p for f, p in self._pending if f <= self._completed_fence]
        self._pending = [(f, p) for f, p in self._pending if f > self._completed_fence]
        self._free.extend(back)
        return len(back)


class PageTable:
    """One sequence's pages: position i lives in page `pages[i // tokens_per_page]` at slot `i % tokens_per_page`."""

    def __init__(self, pool: PagePool):
        self.pool = pool
        self.pages: List[int] = []
        self.length = 0

    def reserve(self, new_length: int) -> List[int]:
        """Grow to hold `new_length` positions, granting only the pages it lacks. Returns the pages granted."""
        tpp = self.pool.tokens_per_page
        need = -(-int(new_length) // tpp) - len(self.pages)
        granted = self.pool.grant(need) if need > 0 else []
        self.pages.extend(granted)
        self.length = max(self.length, int(new_length))
        return granted

    def free(self, fence: Optional[int] = None) -> None:
        for p in self.pages:
            self.pool.release(p, fence)
        self.pages, self.length = [], 0
