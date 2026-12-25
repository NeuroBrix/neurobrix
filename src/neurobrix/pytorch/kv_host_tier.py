"""PyTorch-branch KV cache host tier and mid-decode spill (red line R34).

Provides the compiled/PyTorch side of `core/state/kv_tier.py`: page bookkeeping (`HostPagePool`, `PrefixIndex`,
`host_tier_pages`, `sequence_pages`), host page storage (`HostPages`, using torch pinned tensors when `pinned=True`
and pageable numpy buffers otherwise), and mid-decode host spill (`HostSpill`, `spill_bytes_per_position`).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import logging

import numpy as np
import torch

from neurobrix.pytorch.torch_dtypes import itemsize
from neurobrix.pytorch.kv_pages import KV_STAGE_BYTES, kv_stage_bytes   # the staging rule, re-exported for the tier

_log = logging.getLogger(__name__)
DEVICE, HOST = "device", "host"


class HostPagePool:
    """`capacity` host pages: tracks which page indices are free."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError(f"HostPagePool: {capacity} pages")
        self.capacity = int(capacity)
        self._free: List[int] = list(range(self.capacity - 1, -1, -1))

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def take(self) -> int:
        if not self._free:
            raise RuntimeError(f"ZERO FALLBACK: the KV host tier's {self.capacity} pages are all held")
        return self._free.pop()

    def grow(self, n: int) -> None:
        """Add `n` free pages (ids capacity .. capacity+n-1)."""
        first = self.capacity
        self.capacity += int(n)
        self._free[:0] = list(range(self.capacity - 1, first - 1, -1))

    def give(self, page: int) -> None:
        if not 0 <= page < self.capacity or page in self._free:
            raise RuntimeError(f"HostPagePool.give: host page {page} is not held")
        self._free.append(page)


def sequence_pages(tables, batch: int) -> List[int]:
    """The device pages of a serving cache's one sequence, in position order."""
    if batch != 1:
        raise RuntimeError(f"ZERO FALLBACK: the KV host tier serves one sequence; the cache holds {batch}")
    return list(tables[0].pages)


def host_tier_pages(budget_bytes: int, num_layers: int, k_page_bytes: int, v_page_bytes: int) -> int:
    """How many host pages `budget_bytes` holds; 0 below one page."""
    page_bytes = int(num_layers) * (int(k_page_bytes) + int(v_page_bytes))
    if page_bytes <= 0:
        raise ValueError(f"host_tier_pages: a page of {num_layers} layers x ({k_page_bytes} + {v_page_bytes}) bytes")
    return max(0, int(budget_bytes) // page_bytes)


class _Node:
    __slots__ = ("parent", "ids", "where", "page", "stamp", "children")

    def __init__(self, parent: Optional["_Node"], ids: Tuple[int, ...], where: str, page: int, stamp: int):
        self.parent, self.ids, self.where, self.page, self.stamp = parent, ids, where, page, stamp
        self.children: Dict[Tuple[int, ...], "_Node"] = {}


class PrefixIndex:
    """Radix tree of page-aligned token-id blocks across device and host pages."""

    def __init__(self, tokens_per_page: int):
        if tokens_per_page <= 0:
            raise ValueError(f"PrefixIndex: pages of {tokens_per_page} positions")
        self.tokens_per_page = int(tokens_per_page)
        self._root = _Node(None, (), DEVICE, -1, 0)
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _blocks(self, ids: Sequence[int]) -> Iterator[Tuple[int, ...]]:
        tpp = self.tokens_per_page
        for i in range(len(ids) // tpp):
            yield tuple(int(t) for t in ids[i * tpp:(i + 1) * tpp])

    def _nodes(self) -> Iterator[_Node]:
        stack = list(self._root.children.values())
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children.values())

    def match(self, ids: Sequence[int]) -> List[_Node]:
        """Longest chain of whole pages of `ids` held on device or host, stamped used."""
        out, node = [], self._root
        for block in self._blocks(ids):
            node = node.children.get(block)
            if node is None:
                break
            node.stamp = self._tick()
            out.append(node)
        return out

    def insert(self, ids: Sequence[int], device_pages: Sequence[int]) -> List[_Node]:
        """Register whole pages of `ids` held in `device_pages` and return the node chain."""
        blocks = list(self._blocks(ids))
        if len(device_pages) < len(blocks):
            raise ValueError(f"PrefixIndex.insert: {len(blocks)} whole pages of ids, {len(device_pages)} device pages")
        out, node = [], self._root
        for block, page in zip(blocks, device_pages):
            child = node.children.get(block)
            if child is None:
                child = node.children[block] = _Node(node, block, DEVICE, int(page), self._tick())
            else:
                child.stamp = self._tick()
            out.append(child)
            node = child
        return out

    def offloaded(self, node: _Node, host_page: int) -> int:
        """Mark `node` as living in `host_page`; return the vacated device page."""
        if node.where != DEVICE:
            raise RuntimeError(f"PrefixIndex.offloaded: the node is on {node.where}")
        left, node.where, node.page = node.page, HOST, int(host_page)
        return left

    def host_victims(self, n: int) -> List[_Node]:
        """Up to `n` LRU host leaves eligible to drop."""
        leaves = (
            nd for nd in self._nodes()
            if nd.where == HOST and not nd.children
        )
        return sorted(leaves, key=lambda nd: nd.stamp)[:n]

    def drop(self, node: _Node) -> int:
        """Forget a host leaf; return its host page."""
        if node.where != HOST or node.children:
            raise RuntimeError("PrefixIndex.drop: only a host leaf is dropped")
        del node.parent.children[node.ids]
        return node.page


class HostPages:
    """Host page storage allocated in slices, using torch pinned memory when `pinned=True`."""

    def __init__(self, slice_pages: int, max_pages: int, num_layers: int, k_page_bytes: int, v_page_bytes: int,
                 pinned: bool):
        if slice_pages <= 0 or max_pages <= 0 or num_layers <= 0 or k_page_bytes <= 0 or v_page_bytes <= 0:
            raise ValueError(
                f"HostPages: slices of {slice_pages} of at most {max_pages} pages of {num_layers} layers "
                f"x ({k_page_bytes} + {v_page_bytes}) B"
            )
        self.slice_pages, self.max_pages, self.num_layers = int(slice_pages), int(max_pages), int(num_layers)
        self.k_page_bytes, self.v_page_bytes = int(k_page_bytes), int(v_page_bytes)
        self.page_bytes = self.num_layers * (self.k_page_bytes + self.v_page_bytes)
        self.pinned = bool(pinned)
        self._slices = []  # [(numpy uint8 buffer, backing torch tensor or None, pages)]

    @property
    def capacity(self) -> int:
        return sum(n for _, _, n in self._slices)

    def nbytes(self) -> int:
        return self.capacity * self.page_bytes

    def grow(self) -> int:
        """Allocate one slice up to `max_pages`; return pages added (0 at ceiling)."""
        n = min(self.slice_pages, self.max_pages - self.capacity)
        if n <= 0:
            return 0
        nb = n * self.page_bytes
        if self.pinned:
            backing = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
            buf = backing.numpy()
        else:
            backing = None
            buf = np.empty(nb, np.uint8)
        self._slices.append((buf, backing, n))
        return n

    def _locate(self, host_page: int):
        if not 0 <= host_page < self.capacity:
            raise IndexError(f"HostPages: host page {host_page} outside 0..{self.capacity - 1}")
        for i, (buf, _, n) in enumerate(self._slices):
            if host_page < n:
                return i, buf, host_page
            host_page -= n

    def page_view(self, host_page: int) -> np.ndarray:
        """Contiguous uint8 numpy view of `host_page`."""
        _, buf, i = self._locate(host_page)
        return buf[i * self.page_bytes:(i + 1) * self.page_bytes]


def spill_bytes_per_position(num_layers: int, kv_heads: int, k_dim: int, v_dim: int) -> int:
    """Host bytes one spilled position costs across all layers (float32 K and V)."""
    return 4 * int(kv_heads) * (int(k_dim) + int(v_dim)) * int(num_layers)


def _host_decode_partial(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_tokens: int,
    groups: int,
    scale: float,
    scores_bytes: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute split-KV attention partial (acc, m, l) over host-spilled float32 K/V."""
    heads, d = q.shape
    kv_heads, cap, d_k = k.shape
    d_v = v.shape[2]
    if heads != kv_heads * groups:
        raise ValueError(f"host_decode_partial: {heads} query heads are not {kv_heads} KV heads x {groups}")
    if d_k != d or v.shape[:2] != k.shape[:2] or k.dtype != np.float32 or v.dtype != np.float32:
        raise ValueError(
            f"host_decode_partial: q {q.shape} against k {k.shape} {k.dtype} / v {v.shape} {v.dtype} "
            f"(float32, [H_kv, positions, D])"
        )
    if not 0 <= n_tokens <= cap:
        raise ValueError(f"host_decode_partial: {n_tokens} positions but the host pages hold {cap}")
    if n_tokens == 0:
        return (
            np.zeros((heads, d_v), np.float32),
            np.full(heads, -np.inf, np.float32),
            np.zeros(heads, np.float32),
        )
    qg = q.astype(np.float32, copy=False).reshape(kv_heads, groups, d)
    sc = np.float32(scale)
    n_threads = max(1, int(torch.get_num_threads()))
    block: Optional[int] = None
    if scores_bytes is not None:
        block = int(scores_bytes) // (4 * heads * n_threads)
        if block < 1:
            raise RuntimeError(
                f"ZERO FALLBACK: the host partial's scores for {heads} query rows need "
                f"{4 * heads * n_threads} bytes a position across {n_threads} threads; "
                f"{scores_bytes} bytes are left in the host budget"
            )

    def _one(a: int, b: int):
        s = np.matmul(qg, k[:, a:b].transpose(0, 2, 1)) * sc
        m_part = s.max(axis=2)
        p = np.exp(s - m_part[..., None])
        return np.matmul(p, v[:, a:b]), m_part, p.sum(axis=2)

    if block is None or n_tokens <= block:
        acc, m, l_acc = _one(0, n_tokens)
    else:
        acc, m, l_acc = _one(0, block)
        for pos in range(block, n_tokens, block):
            a2, m2, l2 = _one(pos, min(pos + block, n_tokens))
            mn = np.maximum(m, m2)
            c1, c2 = np.exp(m - mn), np.exp(m2 - mn)
            acc = acc * c1[..., None] + a2 * c2[..., None]
            l_acc = l_acc * c1 + l2 * c2
            m = mn
    return acc.reshape(heads, d_v), m.reshape(heads), l_acc.reshape(heads)


class HostSpill:
    """Host-memory storage for KV cache pages spilled mid-decode on the PyTorch branch."""

    def __init__(self, num_layers: int, kv_heads: int, k_dim: int, v_dim: int, budget_bytes):
        self.num_layers, self.kv_heads = int(num_layers), int(kv_heads)
        self.k_dim, self.v_dim = int(k_dim), int(v_dim)
        self._budget = budget_bytes if callable(budget_bytes) else (lambda b=int(budget_bytes): b)
        self.k: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.v: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.held = [0] * self.num_layers

    def position_bytes(self) -> int:
        return spill_bytes_per_position(self.num_layers, self.kv_heads, self.k_dim, self.v_dim)

    @property
    def budget_bytes(self) -> int:
        return int(self._budget())

    def reach(self) -> int:
        return self.budget_bytes // self.position_bytes()

    @property
    def length(self) -> int:
        return self.held[0]

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.k + self.v if a is not None)

    def append(self, layer: int, k_pages: np.ndarray, v_pages: np.ndarray) -> None:
        """Append spilled pages `[pages, H_kv, page_tokens, D]` for `layer` as float32 `[H_kv, pos, D]`."""
        n = int(k_pages.shape[0]) * int(k_pages.shape[2])
        end = self.held[layer] + n
        if end > self.reach():
            raise RuntimeError(
                f"ZERO FALLBACK: spilling to {end} positions in host memory; the host budget "
                f"({self.budget_bytes / 2 ** 20:.0f} MB, {self.position_bytes()} bytes a position across "
                f"{self.num_layers} layers) holds {self.reach()} - the request is past the cache's reach"
            )
        cap = 0 if self.k[layer] is None else self.k[layer].shape[1]
        if end > cap:
            new_cap = min(max(end, 2 * cap), self.reach())
            for arrs, d in ((self.k, self.k_dim), (self.v, self.v_dim)):
                grown = np.zeros((self.kv_heads, new_cap, d), np.float32)
                if arrs[layer] is not None:
                    grown[:, :self.held[layer]] = arrs[layer][:, :self.held[layer]]
                arrs[layer] = grown
        for arrs, pages in ((self.k, k_pages), (self.v, v_pages)):
            flat = np.asarray(pages).transpose(1, 0, 2, 3).reshape(self.kv_heads, n, pages.shape[3])
            arrs[layer][:, self.held[layer]:end] = flat
        self.held[layer] = end

    def partial(self, layer: int, q: np.ndarray, groups: int, scale: float, first: int = 0):
        """Return `(acc, m, l)` attention partial over `layer`'s spilled positions from `first` on (none at or past it:
        the merge's neutral partial)."""
        if self.k[layer] is None:
            return _host_decode_partial(
                q,
                np.zeros((self.kv_heads, 0, self.k_dim), np.float32),
                np.zeros((self.kv_heads, 0, self.v_dim), np.float32),
                0,
                groups,
                scale,
            )
        a = min(max(int(first), 0), self.held[layer])
        return _host_decode_partial(
            q,
            self.k[layer][:, a:],
            self.v[layer][:, a:],
            self.held[layer] - a,
            groups,
            scale,
            max(0, self.budget_bytes - self.nbytes()),
        )

    def blocks(self, layer: int, positions: int):
        """Yield `(k, v)` float32 views `[H_kv, n, D]` of at most `positions` positions."""
        if int(positions) <= 0:
            raise ValueError(f"HostSpill.blocks: blocks of {positions} positions")
        for a in range(0, self.held[layer], int(positions)):
            b = min(a + int(positions), self.held[layer])
            yield self.k[layer][:, a:b], self.v[layer][:, a:b]

    def truncate(self, length: int) -> None:
        if length > self.length:
            raise RuntimeError(f"ZERO FALLBACK: truncating the host spill to {length} positions; it holds {self.length}")
        self.held = [min(h, int(length)) for h in self.held]

    def clear(self) -> None:
        self.k = [None] * self.num_layers
        self.v = [None] * self.num_layers
        self.held = [0] * self.num_layers


class L3PageStore:
    """Disk-backed L3 KV page store for evicted `KVTier` pages (`evict_path_pages` keeps OS cache clean)."""

    def __init__(self, root_dir: str):
        import os
        self.root_dir = str(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)
        self._files: dict = {}

    @staticmethod
    def _key(prefix_ids: Sequence[int], rope_regime: Any = ("native",)) -> str:
        import hashlib
        import json
        regime_tag = json.dumps(rope_regime, separators=(",", ":"))
        tokens_tag = ",".join(str(int(x)) for x in prefix_ids)
        return hashlib.sha256(f"{regime_tag}|{tokens_tag}".encode("utf-8")).hexdigest()

    def put(self, prefix_ids: Sequence[int], page_bytes: np.ndarray, rope_regime: Any = ("native",)) -> None:
        import os
        from neurobrix.pytorch.mapped_pages import evict_path_pages
        key = self._key(prefix_ids, rope_regime=rope_regime)
        path = os.path.join(self.root_dir, f"{key}.kvpage")
        tmp = f"{path}.{os.getpid()}.tmp"
        raw = np.ascontiguousarray(page_bytes, dtype=np.uint8).tobytes()
        with open(tmp, "wb") as fh:
            fh.write(raw)
        os.replace(tmp, path)
        evict_path_pages(path)
        self._files[key] = path

    def has(self, prefix_ids: Sequence[int], rope_regime: Any = ("native",)) -> bool:
        import os
        key = self._key(prefix_ids, rope_regime=rope_regime)
        path = self._files.get(key)
        return bool(path and os.path.isfile(path))

    def get(self, prefix_ids: Sequence[int], expected_bytes: int,
            rope_regime: Any = ("native",)) -> Optional[np.ndarray]:
        import mmap
        import os
        from neurobrix.pytorch.mapped_pages import evict_path_pages
        key = self._key(prefix_ids, rope_regime=rope_regime)
        path = self._files.get(key)
        if not path or not os.path.isfile(path):
            return None
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size != int(expected_bytes):
                _log.warning("[L3PageStore] size mismatch for %s: got=%d expected=%d", path, size, int(expected_bytes))
                return None
            if size == 0:
                return np.empty((0,), dtype=np.uint8)
            with mmap.mmap(fh.fileno(), size, access=mmap.ACCESS_READ) as mm:
                arr = np.frombuffer(mm, dtype=np.uint8).copy()
        evict_path_pages(path)
        return arr

    def close(self) -> None:
        import os
        for path in list(self._files.values()):
            try:
                if os.path.isfile(path):
                    os.unlink(path)
            except OSError as exc:
                _log.warning("[L3PageStore] failed to unlink %s: %s", path, exc)
        self._files.clear()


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
