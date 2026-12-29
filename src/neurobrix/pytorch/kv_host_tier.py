"""PyTorch-branch KV cache host tier and mid-decode spill (red line R34).

Provides the compiled/PyTorch side of `core/state/kv_tier.py`: page bookkeeping (`HostPagePool`, `PrefixIndex`,
`host_tier_pages`, `sequence_pages`), host page storage (`HostPages`, using torch pinned tensors when `pinned=True`
and pageable numpy buffers otherwise), and mid-decode host spill (`HostSpill`, `spill_bytes_per_position`).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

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


_FLOATS = {"float32": np.float32, "float16": np.float16, "bfloat16": np.uint16}      # bfloat16: its bits
_CODES = {"int8": np.int8, "fp8": np.uint8, "int4_asymmetric": np.uint8}


class _SpillFormat:
    """How a spill keeps a row of K or V: float values of `dtype`, or the codes of `kv_quant` with one float32 scale a
    row and, for `int4_asymmetric`, one float32 zero point - what the card's pools hold, byte for byte."""

    def __init__(self, dtype: str = "float32", kv_quant: str = "none"):
        from neurobrix.core.state.price import ALLOWED_KV_QUANT_MODES
        self.dtype, self.quant = str(dtype).removeprefix("torch."), str(kv_quant)
        if self.dtype not in _FLOATS:
            raise ValueError(f"ZERO FALLBACK: a host spill in {dtype!r}; it keeps float32, float16 or bfloat16")
        if self.quant not in ALLOWED_KV_QUANT_MODES:
            raise ValueError(f"ZERO FALLBACK: unsupported kv_quant={kv_quant!r}; expected one of {ALLOWED_KV_QUANT_MODES}")
        self.name = self.dtype if self.quant == "none" else self.quant
        self.kept = _FLOATS[self.dtype] if self.quant == "none" else _CODES[self.quant]
        self.has_zp = self.quant == "int4_asymmetric"

    def width(self, stored_dim: int) -> int:
        """Logical head width of a stored last-axis size (`int4_asymmetric` packs two values per uint8)."""
        return int(stored_dim) * 2 if self.quant == "int4_asymmetric" else int(stored_dim)

    def row_bytes(self, dim: int) -> int:
        """Bytes of one row of `dim` values: one position of one KV head, K or V."""
        from neurobrix.core.state.price import kv_row_bytes
        return kv_row_bytes(int(dim), self.dtype, self.quant, itemsize)

    def parts(self, pages, scales=None, zps=None) -> Tuple[Optional[np.ndarray], ...]:
        """(rows as kept, scales or None, zero points or None) of pages already in this format or of float pages."""
        pages = np.asarray(pages)
        if scales is not None:
            if self.quant == "none" or pages.dtype != self.kept or (zps is not None) != self.has_zp:
                raise ValueError(f"ZERO FALLBACK: {pages.dtype} codes with scales {'and' if zps is not None else 'without'}"
                                 f" zero points handed to a host spill that keeps {self.name}")
            for a in (scales, zps):
                if a is not None and a.shape != pages.shape[:-1]:
                    raise ValueError(f"HostSpill: scales {a.shape} for codes {pages.shape}; one a row")
            return pages, scales.astype(np.float32, copy=False), None if zps is None else zps.astype(np.float32, copy=False)
        if zps is not None:
            raise ValueError("HostSpill: zero points without scales")
        if self.name == "bfloat16" and pages.dtype == np.uint16:
            return pages, None, None
        if pages.dtype.kind != "f":
            raise ValueError(f"ZERO FALLBACK: {pages.dtype} pages without scales handed to a host spill that keeps "
                             f"{self.name}; it takes float pages, or its own format")
        if self.quant == "none" and self.dtype != "bfloat16":
            return pages.astype(self.kept, copy=False), None, None
        return host_rows(*self._encode(torch.from_numpy(np.ascontiguousarray(pages))))

    def _encode(self, rows: torch.Tensor):
        if self.quant == "none":
            return rows.to(torch.bfloat16), None, None
        from neurobrix.pytorch.core.flow.kv_quant import quantize_kv_slot
        return quantize_kv_slot(rows, self.quant)

    def decode(self, rows: np.ndarray, scales=None, zps=None) -> np.ndarray:
        """Rows as kept, widened to float32 `[..., D]`: the array itself when it is float32."""
        if self.quant == "none" and self.dtype != "bfloat16":
            return rows.astype(np.float32, copy=False)
        t = torch.from_numpy(np.ascontiguousarray(rows))
        if self.quant == "none":
            return t.view(torch.bfloat16).float().numpy()
        from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
        scales, zps = (None if a is None else torch.from_numpy(np.ascontiguousarray(a)) for a in (scales, zps))
        return dequantize_kv_slot(t, scales, zps, self.quant, torch.float32).numpy()


def host_rows(*rows: Optional[torch.Tensor]) -> Tuple[Optional[np.ndarray], ...]:
    """Tensors of a KV pool as host arrays of the same bits: numpy has no bfloat16 and no float8, so the first crosses
    as uint16 and the second as uint8. None stays None."""
    bits = {torch.bfloat16: torch.uint16, torch.float8_e4m3fn: torch.uint8}
    return tuple(None if t is None else (t.view(bits[t.dtype]) if t.dtype in bits else t).cpu().numpy() for t in rows)


def _per_layer(num_layers: int, dim: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    n = int(num_layers)
    if n <= 0:
        raise ValueError(f"spill_bytes_per_position: num_layers={num_layers}")
    if isinstance(dim, int) and not isinstance(dim, bool):
        if dim <= 0:
            raise ValueError(f"spill_bytes_per_position: dim={dim}")
        return (int(dim),) * n
    dims = tuple(int(w) for w in dim)
    if len(dims) != n or any(w <= 0 for w in dims):
        raise ValueError(f"spill_bytes_per_position: expected {n} positive layer dims, got {dims}")
    return dims


def spill_bytes_per_position(num_layers: int, kv_heads: int, k_dim: Union[int, Sequence[int]],
                             v_dim: Union[int, Sequence[int]], *, dtype: str = "float32",
                             kv_quant: str = "none") -> int:
    """Host bytes one spilled position costs across all layers, K and V in the format the spill keeps: `dtype`
    (float32, float16, bfloat16), or the codes, scales and zero points of `kv_quant` in place of it. `k_dim` and
    `v_dim`: one head width for every layer, or one width per layer where layers differ."""
    fmt = _SpillFormat(dtype, kv_quant)
    return int(kv_heads) * sum(fmt.row_bytes(w) for d in (k_dim, v_dim) for w in _per_layer(num_layers, d))


def _host_decode_partial(q: np.ndarray, read, kv_heads: int, d_v: int, n_tokens: int, groups: int, scale: float,
                         scores_bytes: Optional[int] = None, slice_positions: Optional[int] = None):
    """Compute split-KV attention partial (acc, m, l) over `n_tokens` host-spilled positions, read as float32 K / V
    `[H_kv, n, D]` by `read(a, b)`. `slice_positions`: the most one read may widen at once."""
    heads, d = q.shape
    if heads != kv_heads * groups:
        raise ValueError(f"host_decode_partial: {heads} query heads are not {kv_heads} KV heads x {groups}")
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

    if slice_positions is not None:
        block = slice_positions if block is None else min(block, slice_positions)

    def _one(a: int, b: int):
        k, v = read(a, b)
        s = np.matmul(qg, k.transpose(0, 2, 1)) * sc
        m_part = s.max(axis=2)
        p = np.exp(s - m_part[..., None])
        return np.matmul(p, v), m_part, p.sum(axis=2)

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
    """Host-memory storage for KV cache pages spilled mid-decode on the PyTorch branch, kept in the cache's own format:
    float `dtype`, or the codes, scales and zero points of `kv_quant`. A reader widens one bounded slice at a time."""

    def __init__(self, num_layers: int, kv_heads: int, k_dim: Union[int, Sequence[int]],
                 v_dim: Union[int, Sequence[int]], budget_bytes, *, dtype: str = "float32",
                 kv_quant: str = "none"):
        self.format = _SpillFormat(dtype, kv_quant)
        self.dtype, self.kv_quant = self.format.dtype, self.format.quant
        self.num_layers, self.kv_heads = int(num_layers), int(kv_heads)
        self._k_dims = list(_per_layer(self.num_layers, k_dim))
        self._v_dims = list(_per_layer(self.num_layers, v_dim))
        self.k_dim, self.v_dim = max(self._k_dims), max(self._v_dims)
        self._budget = budget_bytes if callable(budget_bytes) else (lambda b=int(budget_bytes): b)
        self.clear()
        self._k_dims = [self.k_dim] * self.num_layers
        self._v_dims = [self.v_dim] * self.num_layers

    def fit(self, layer: int, k_dim: int, v_dim: int) -> None:
        """Layer `layer`'s keys and values are `k_dim` and `v_dim` wide: `position_bytes`, `reach` and `partial`
        track it per layer (matching `nbxtensor.memory.host_spill.HostSpill.fit`)."""
        now, new = (self._k_dims[layer], self._v_dims[layer]), (int(k_dim), int(v_dim))
        if new == now:
            return
        if new[0] > self.k_dim or new[1] > self.v_dim:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the host spill was made for "
                f"{(self.k_dim, self.v_dim)}"
            )
        if self.held[layer]:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the {self.held[layer]} positions "
                f"it holds are {now}"
            )
        self._k_dims[layer], self._v_dims[layer] = new
        for arrs in self._arrays():
            arrs[layer] = None

    def fit(self, layer: int, k_dim: int, v_dim: int) -> None:
        """Layer `layer`'s keys and values are `k_dim` and `v_dim` wide: `position_bytes` and `reach` count it so.
        Refused by name: wider than the spill was made for, or another width than the positions the layer holds."""
        now, new = (self._k_dims[layer], self._v_dims[layer]), (int(k_dim), int(v_dim))
        if new == now:
            return
        if new[0] > self.k_dim or new[1] > self.v_dim:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the host spill was made for "
                f"{(self.k_dim, self.v_dim)}"
            )
        if self.held[layer]:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the {self.held[layer]} positions "
                f"it holds are {now}"
            )
        self._k_dims[layer], self._v_dims[layer] = new
        for arrs in self._arrays():
            arrs[layer] = None

    def position_bytes(self) -> int:
        return spill_bytes_per_position(self.num_layers, self.kv_heads, self._k_dims, self._v_dims, dtype=self.dtype,
                                        kv_quant=self.kv_quant)

    @property
    def budget_bytes(self) -> int:
        return int(self._budget())

    def reach(self) -> int:
        return self.budget_bytes // self.position_bytes()

    @property
    def length(self) -> int:
        return self.held[0]

    def _arrays(self) -> Tuple[List[Optional[np.ndarray]], ...]:
        """Every per-layer list of host arrays, positions on axis 1."""
        return self.k, self.v, self.k_scales, self.v_scales, self.k_zps, self.v_zps

    def nbytes(self) -> int:
        """Host bytes of every array the spill holds: K, V, scales and zero points, grown room included."""
        return sum(a.nbytes for arrs in self._arrays() for a in arrs if a is not None)

    def holds(self, dtype: str, kv_quant: str = "none") -> bool:
        """Whether a cache of `dtype` and `kv_quant` hands its pages over as they are (True), or widened to float32
        because that is what this spill keeps (False). Any other pair of formats is refused by name."""
        theirs = _SpillFormat(dtype, kv_quant)
        if theirs.name == self.format.name:
            return True
        if self.format.name == "float32":
            return False
        raise RuntimeError(f"ZERO FALLBACK: a cache in {theirs.name} spills to a host spill that keeps "
                           f"{self.format.name}; make the spill in the cache's format, or in float32")

    def append(self, layer: int, k_pages: np.ndarray, v_pages: np.ndarray, *, k_scales: Optional[np.ndarray] = None,
               v_scales: Optional[np.ndarray] = None, k_zps: Optional[np.ndarray] = None,
               v_zps: Optional[np.ndarray] = None) -> None:
        """Append spilled pages `[pages, H_kv, page_tokens, D]` for `layer` as `[H_kv, pos, D]` in the kept format: float
        pages are converted to it, pages already in it (`uint16` bits in bfloat16, codes with their scales and zero
        points `[pages, H_kv, page_tokens]`) are kept bit for bit, anything else is refused by name."""
        k_new = self.format.parts(k_pages, k_scales, k_zps)
        v_new = self.format.parts(v_pages, v_scales, v_zps)
        self.fit(layer, self.format.width(k_new[0].shape[3]), self.format.width(v_new[0].shape[3]))
        n = int(k_pages.shape[0]) * int(k_pages.shape[2])
        end = self.held[layer] + n
        if end > self.reach():
            raise RuntimeError(
                f"ZERO FALLBACK: spilling to {end} positions in host memory; the host budget "
                f"({self.budget_bytes / 2 ** 20:.0f} MB, {self.position_bytes()} bytes a position across "
                f"{self.num_layers} layers) holds {self.reach()} - the request is past the cache's reach"
            )
        cap = 0 if self.k[layer] is None else self.k[layer].shape[1]
        new_cap = min(max(end, 2 * cap), self.reach()) if end > cap else cap
        for arrs, pages in zip(self._arrays(), (k_new[0], v_new[0], k_new[1], v_new[1], k_new[2], v_new[2])):
            if pages is None:
                continue
            if end > cap:
                grown = np.zeros((self.kv_heads, new_cap, *pages.shape[3:]), pages.dtype)
                if arrs[layer] is not None:
                    grown[:, :self.held[layer]] = arrs[layer][:, :self.held[layer]]
                arrs[layer] = grown
            arrs[layer][:, self.held[layer]:end] = pages.swapaxes(0, 1).reshape(self.kv_heads, n, *pages.shape[3:])
        self.held[layer] = end

    def partial(self, layer: int, q: np.ndarray, groups: int, scale: float, first: int = 0):
        """Return `(acc, m, l)` attention partial over `layer`'s spilled positions from `first` on (none at or past it:
        the merge's neutral partial)."""
        k_dim, v_dim = self._k_dims[layer], self._v_dims[layer]
        a = min(max(int(first), 0), self.held[layer])
        left = max(0, self.budget_bytes - self.nbytes()) if self.held[layer] else None
        if q.shape[1] != k_dim:
            raise ValueError(f"HostSpill: q {q.shape} against keys {k_dim} wide")
        # one widened slice stays within a staging buffer's bytes; a float32 spill is read in place, uncut
        at_once = None if self.format.name == "float32" else max(
            1, KV_STAGE_BYTES // (4 * self.kv_heads * (k_dim + v_dim)))
        return _host_decode_partial(q, lambda x, y: self._read(layer, a + x, a + y), self.kv_heads, v_dim,
                                    self.held[layer] - a, groups, scale, left, at_once)

    def _slice(self, layer: int, a: int, b: int) -> Tuple[Optional[np.ndarray], ...]:
        """Positions `[a, b)` of each of the layer's arrays as they are kept, in the order of `_arrays`."""
        return tuple(None if arrs[layer] is None else arrs[layer][:, a:b] for arrs in self._arrays())

    def _read(self, layer: int, a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
        """Positions `[a, b)` as float32 (k, v): views of a float32 spill, else widened copies."""
        k, v, ks, vs, kz, vz = self._slice(layer, a, b)
        return self.format.decode(k, ks, kz), self.format.decode(v, vs, vz)

    def blocks(self, layer: int, positions: int, *, stored: bool = False):
        """Yield `(k, v)` float32 `[H_kv, n, D]` of at most `positions` positions each. `stored`: the block as it is
        kept instead, `(k, v, k_scales, v_scales, k_zps, v_zps)`, None where the format has none; `append` takes them
        back bit for bit."""
        if int(positions) <= 0:
            raise ValueError(f"HostSpill.blocks: blocks of {positions} positions")
        for a in range(0, self.held[layer], int(positions)):
            b = min(a + int(positions), self.held[layer])
            yield self._slice(layer, a, b) if stored else self._read(layer, a, b)

    def turn_keys(self, layer: int, start: int, end: int, turn, shift: int, round_dtype: str) -> None:
        """Layer `layer`'s keys `[start, end)` turned by `shift` positions where they are: widened, turned
        (`turn.turn(keys, shift)`), rounded to `round_dtype` and written back in the spill's format."""
        if not 0 <= start <= end <= self.held[layer]:
            raise RuntimeError(
                f"ZERO FALLBACK: turning positions {start} to {end} of the host spill; it holds {self.held[layer]}"
            )
        if start == end:
            return
        from neurobrix.pytorch.core.dtype.config import get_torch_dtype
        k, _, ks, _, kz, _ = self._slice(layer, start, end)
        turned = turn.turn(self.format.decode(k, ks, kz), shift)
        target_dt = get_torch_dtype(round_dtype)
        if target_dt != torch.float32:
            turned = torch.from_numpy(np.ascontiguousarray(turned)).to(target_dt).float().numpy()
        for kept, new in zip((k, ks, kz), self.format.parts(turned)):
            if new is not None:
                kept[...] = new

    def truncate(self, length: int) -> None:
        if length > self.length:
            raise RuntimeError(f"ZERO FALLBACK: truncating the host spill to {length} positions; it holds {self.length}")
        self.held = [min(h, int(length)) for h in self.held]

    def evict(self, start: int, count: int) -> None:
        """Drop the spilled positions `[start, start + count)` of every layer; the later ones move down bit for bit."""
        start, count = int(start), int(count)
        if start < 0 or count <= 0 or start + count > self.length:
            raise RuntimeError(
                f"ZERO FALLBACK: evicting positions {start} to {start + count} of the host spill; it holds {self.length}"
            )
        for i, held in enumerate(self.held):
            for arrs in self._arrays():
                if arrs[i] is not None:
                    arrs[i][:, start:held - count] = arrs[i][:, start + count:held]
            self.held[i] = held - count

    def clear(self) -> None:
        self.k, self.v, self.k_scales, self.v_scales, self.k_zps, self.v_zps = (
            [None] * self.num_layers for _ in range(6))
        self.held = [0] * self.num_layers


class L3PageStore:
    """Disk-backed L3 KV page store for evicted `KVTier` pages (`evict_path_pages` keeps OS cache clean)."""

    def __init__(self, root_dir: str, kept: str = ""):
        import os
        self.kept = str(kept)                       # the format its pages hold, part of each page's key
        self.root_dir = str(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)
        self._files: dict = {}

    def _key(self, prefix_ids: Sequence[int], rope_regime: Any = ("native",)) -> str:
        import hashlib
        import json
        regime_tag = json.dumps(rope_regime, separators=(",", ":"))
        tokens_tag = ",".join(str(int(x)) for x in prefix_ids)
        return hashlib.sha256(f"{self.kept}|{regime_tag}|{tokens_tag}".encode("utf-8")).hexdigest()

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
    "host_rows",
    "host_tier_pages",
    "itemsize",
    "kv_stage_bytes",
    "sequence_pages",
    "spill_bytes_per_position",
]
