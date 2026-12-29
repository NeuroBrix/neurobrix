"""The compiled engine's paged KV cache (state engine step 2, docs/design/state-engine.md §4.3.1).

Mirror of the Triton engine's paged cache with the compiled engine's raw allocation: per layer a K pool and a V pool
`[num_pages, kv_heads, page_tokens, D]` (torch tensors on the device that layer's attention runs on - a model split
across cards keeps each layer's state on its card), one PagePool and one PageTable per sequence (the PyTorch branch's
own page bookkeeping, neurobrix/pytorch/kv_pages.py: the library's rules, never the library, red line R34).
The append writes the step's positions into their slots. A read takes every sequence's slots of the positions it needs
in ONE indexed read straight into the attention's `[B, H_kv, L, D]` order (a strided view of the read: no stack, no
reshape copy, the key-value heads never repeated for the query heads - the attention groups them, `enable_gqa`), the
torch-native read of SGLang's `TorchNativeAttnBackend` (python/sglang/srt/layers/attention/torch_native_backend.py:
token-index read of the cache, then `scaled_dot_product_attention(..., enable_gqa=True)`). A decode step appends and
attends in the cache (`decode`, `decode_rows`), the Triton twin's library protocol (nbxtensor memory/paged_kv.py). The pool starts at the plan's size and grows by pages toward the ceiling (the model's window when the
factory raised it): never allocated at max_len up front.

The interface the wrapper (kv_cache_wrapper.py) and both compiled flows call: update, decode, decode_rows, get_seq_len,
get_cache, clear.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from neurobrix.pytorch.core.dtype.config import get_torch_dtype
from neurobrix.pytorch.core.runtime.graph.attention_mask import readable_keys
from neurobrix.pytorch.kv_host_tier import host_rows
from neurobrix.pytorch.kv_pages import PagePool, PageTable

#: the most new positions one `decode_rows` step may bring when the config names none: the Triton twin's library bound
#: (nbxtensor `PAGED_DECODE_MAX_ROWS`, its paged decode kernel's row block), so a verify pass is one step on both branches
PAGED_DECODE_MAX_ROWS = 8


class PagedKVCache:
    paged = True

    def __init__(self, config, page_tokens: int, async_release: bool):
        if page_tokens <= 0:
            raise ValueError(f"PagedKVCache: page_tokens {page_tokens}")
        self.config = config
        self.page_tokens = int(page_tokens)
        self.async_release = bool(async_release)
        self.max_decode_rows = int(getattr(config, "max_decode_rows", 0) or PAGED_DECODE_MAX_ROWS)
        self.batch = 0
        self.pool: Optional[PagePool] = None
        self.tables: List[PageTable] = []
        from neurobrix.core.state.price import validate_kv_runtime_options
        self.kv_quant: str = validate_kv_runtime_options(kv_quant=getattr(config, "kv_quant", "none"))["kv_quant"]
        self._kv_quant_logged = False
        self.k_pools: Dict[int, torch.Tensor] = {}
        self.v_pools: Dict[int, torch.Tensor] = {}
        self.k_scales: Dict[int, torch.Tensor] = {}
        self.v_scales: Dict[int, torch.Tensor] = {}
        self.k_zps: Dict[int, torch.Tensor] = {}
        self.v_zps: Dict[int, torch.Tensor] = {}
        self.lens: Dict[int, int] = {}
        self._seq_len = 0
        # the mid-decode spill (R30 mirror of the Triton engine's): at most `card_pages` pages per sequence on the
        # card, the oldest written pages moved to `host_spill` (pytorch/kv_host_tier.HostSpill) past them; the
        # first `spilled` positions live there and the page tables count the card's positions from it
        self.card_pages = 0
        self.host_spill = None
        self.spilled = 0
        self.holder = None      # the serving session whose positions the cache holds (core/state/kv_session), or None
        # each sequence's page ids on each device, as last uploaded (`_device_pages`): {(sequence, device): (ids, tensor)}
        self._pages_on_device: Dict[Tuple[int, torch.device], Tuple[tuple, torch.Tensor]] = {}
        self.default_device: Optional[torch.device] = None
        self._layer_devices: Optional[Dict[int, torch.device]] = None
        # every sequence's pages and slots of positions 0..end-1 on each device (`_slots`), for the read of one step:
        # {device: ((page ids of every sequence, end), page index [B, end], slot index [B, end])}
        self._slots_on_device: Dict[torch.device, Tuple[tuple, torch.Tensor, torch.Tensor]] = {}

    # -- capacity --------------------------------------------------------------------------------------------------
    def _pages_for(self, positions: int) -> int:
        return -(-int(positions) // self.page_tokens)

    def _paginate(self, batch: int) -> None:
        """The library's page bookkeeping for `batch` sequences at the plan's starting length: one pool of page
        indices, one table per sequence (the pages themselves are this cache's torch tensors, `_layer_pools`)."""
        start = self.config.initial_cache_len or self.config.max_cache_len
        self.pool = PagePool(batch * self._pages_for(start), self.page_tokens, self.async_release)
        self.tables = [PageTable(self.pool) for _ in range(batch)]

    def _ensure(self, k: torch.Tensor) -> None:
        batch = int(k.shape[0])
        if self.pool is None:
            self.batch = batch
            self._paginate(batch)
        elif batch != self.batch:
            if self._seq_len != 0:
                raise RuntimeError(f"ZERO FALLBACK: the paged KV cache holds {self.batch} sequences mid-request "
                                   f"({self._seq_len} positions), and a step brought {batch}")
            # A new request of another batch (`neurobrix serve`): the cache is empty, so it re-pages for the new batch
            # - pool, tables and per-layer pools rebuilt as at a first prefill (maintainer 2026-10-21 12:15)
            self._drop_pools()
            self.batch = batch
            self._paginate(batch)

    def _drop_pools(self) -> None:
        """The pages and every layer's pools let go: the next prefill pages again (`_ensure`) as a first one does."""
        for t in self.tables:
            t.free()
        self.pool, self.tables = None, []
        self.k_pools.clear(); self.v_pools.clear()
        self.k_scales.clear(); self.v_scales.clear()
        self.k_zps.clear(); self.v_zps.clear()
        self.lens.clear()
        self._pages_on_device.clear()

    def release(self) -> int:
        """The device memory of a cache no request holds, given back: its positions cleared and its pools dropped, the
        cache kept usable (its next prefill allocates them again, `_ensure`). Returns the bytes the pools held. An
        executor's kept cache (pytorch/core/runtime/executor.py `release_kept_kv_caches`) is released this way first
        when the device has no room left, before any re-plan."""
        held = sum(int(t.numel()) * int(t.element_size())
                   for d in (self.k_pools, self.v_pools, self.k_scales, self.v_scales, self.k_zps, self.v_zps)
                   for t in d.values())
        self.clear()
        self._drop_pools()
        self.batch = 0
        return held

    def _device_pages(self, b: int, table, device) -> torch.Tensor:
        """Sequence `b`'s page ids on `device`, uploaded again only when its page list changed: a decode step reads them
        at every layer, and an upload per layer per token held the host until the device caught up."""
        ids = tuple(table.pages)
        held = self._pages_on_device.get((b, device))
        if held is None or held[0] != ids:
            held = (ids, torch.tensor(ids, device=device, dtype=torch.long))
            self._pages_on_device[(b, device)] = held
        return held[1]

    def _storage_dtype_and_dim(self, dim: int, device):
        if self.kv_quant == "none":
            return get_torch_dtype(self.config.dtype), dim
        if self.kv_quant == "int8":
            return torch.int8, dim
        if self.kv_quant == "fp8":
            from neurobrix.pytorch.core.flow.kv_quant import fp8_storage_dtype
            return fp8_storage_dtype(device), dim
        if dim % 2 != 0:
            raise ValueError(f"ZERO FALLBACK: int4_asymmetric requires even head_dim, got {dim}")
        return torch.uint8, dim // 2

    def _layer_pools(self, layer_idx: int, device, k_head_dim: Optional[int] = None,
                     v_head_dim: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """The layer's pools on its device, extended to the pool's page count (pages added by `grow`)."""
        n = self.pool.num_pages
        lk = getattr(self.config, "layer_k_dims", ()) or ()
        lv = getattr(self.config, "layer_v_dims", ()) or ()
        default_kd = int(lk[layer_idx]) if layer_idx < len(lk) else self.config.k_head_dim
        default_vd = int(lv[layer_idx]) if layer_idx < len(lv) else self.config.v_head_dim
        kd = int(k_head_dim) if k_head_dim is not None else default_kd
        vd = int(v_head_dim) if v_head_dim is not None else default_vd
        if kd > self.config.k_head_dim or vd > self.config.v_head_dim:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer_idx} head dims ({kd}, {vd}) exceed planned KV cache "
                f"({self.config.k_head_dim}, {self.config.v_head_dim})"
            )
        k_dtype, k_dim = self._storage_dtype_and_dim(kd, device)
        v_dtype, v_dim = self._storage_dtype_and_dim(vd, device)
        kp, vp = self.k_pools.get(layer_idx), self.v_pools.get(layer_idx)
        if kp is None:
            kp = torch.zeros((n, self.config.num_kv_heads, self.page_tokens, k_dim), dtype=k_dtype, device=device)
            vp = torch.zeros((n, self.config.num_kv_heads, self.page_tokens, v_dim), dtype=v_dtype, device=device)
            if self.kv_quant != "none":
                if not self._kv_quant_logged:
                    import logging
                    logging.getLogger(__name__).info(
                        f"[KVQuant] PagedKVCache active: mode={self.kv_quant} device={device}"
                    )
                    self._kv_quant_logged = True
                self.k_scales[layer_idx] = torch.ones((n, self.config.num_kv_heads, self.page_tokens), dtype=torch.float32, device=device)
                self.v_scales[layer_idx] = torch.ones((n, self.config.num_kv_heads, self.page_tokens), dtype=torch.float32, device=device)
                if self.kv_quant == "int4_asymmetric":
                    self.k_zps[layer_idx] = torch.zeros((n, self.config.num_kv_heads, self.page_tokens), dtype=torch.float32, device=device)
                    self.v_zps[layer_idx] = torch.zeros((n, self.config.num_kv_heads, self.page_tokens), dtype=torch.float32, device=device)
        elif kp.shape[0] < n:
            extra = n - kp.shape[0]
            kp = torch.cat([kp, kp.new_zeros((extra,) + tuple(kp.shape[1:]))])
            vp = torch.cat([vp, vp.new_zeros((extra,) + tuple(vp.shape[1:]))])
            if self.kv_quant != "none":
                ks, vs = self.k_scales[layer_idx], self.v_scales[layer_idx]
                self.k_scales[layer_idx] = torch.cat([ks, ks.new_ones((extra,) + tuple(ks.shape[1:]))])
                self.v_scales[layer_idx] = torch.cat([vs, vs.new_ones((extra,) + tuple(vs.shape[1:]))])
                if self.kv_quant == "int4_asymmetric":
                    kz, vz = self.k_zps[layer_idx], self.v_zps[layer_idx]
                    self.k_zps[layer_idx] = torch.cat([kz, kz.new_zeros((extra,) + tuple(kz.shape[1:]))])
                    self.v_zps[layer_idx] = torch.cat([vz, vz.new_zeros((extra,) + tuple(vz.shape[1:]))])
        self.k_pools[layer_idx], self.v_pools[layer_idx] = kp, vp
        return kp, vp

    def _slots(self, device, end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Every sequence's page and slot of positions 0..end-1 on `device`, `[B, end]` each: read once per step and
        device (every layer of the step reads the same), the page ids uploaded only when a sequence's pages changed
        (`_device_pages`), the positions computed on the device."""
        n = self._pages_for(end)
        key = (tuple(tuple(t.pages[:n]) for t in self.tables), int(end))
        held = self._slots_on_device.get(device)
        if held is None or held[0] != key:
            pages = torch.stack([self._device_pages(b, t, device)[:n] for b, t in enumerate(self.tables)])
            pos = torch.arange(int(end), device=device)
            held = (key, pages[:, pos // self.page_tokens], (pos % self.page_tokens).expand(len(self.tables), -1))
            self._slots_on_device[device] = held
        return held[1], held[2]

    def _read(self, layer_idx: int, end: int, out_dtype: torch.dtype, first: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """The layer's K / V `[B, H_kv, end - first, D]` of the card's positions `first` .. `end - 1`: one indexed read of
        every sequence's slots (`pool[page, :, slot]` is `[B, L, H_kv, D]`), handed on as its `[B, H_kv, L, D]` view."""
        kp, vp = self.k_pools[layer_idx], self.v_pools[layer_idx]
        p_idx, s_idx = (idx[:, first:] for idx in self._slots(kp.device, end))
        kq = kp[p_idx, :, s_idx].transpose(1, 2)
        vq = vp[p_idx, :, s_idx].transpose(1, 2)
        if self.kv_quant == "none":
            return kq, vq
        from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
        ks = self.k_scales[layer_idx][p_idx, :, s_idx].transpose(1, 2)
        vs = self.v_scales[layer_idx][p_idx, :, s_idx].transpose(1, 2)
        asym = self.kv_quant == "int4_asymmetric"
        kz = self.k_zps[layer_idx][p_idx, :, s_idx].transpose(1, 2) if asym else None
        vz = self.v_zps[layer_idx][p_idx, :, s_idx].transpose(1, 2) if asym else None
        return (dequantize_kv_slot(kq, ks, kz, self.kv_quant, out_dtype),
                dequantize_kv_slot(vq, vs, vz, self.kv_quant, out_dtype))

    def _reserve(self, length: int, real: Optional[int] = None) -> None:
        """Every sequence holds `length` positions; the pool grows by the pages it lacks, up to the ceiling. `real`:
        the request's own end when the last rows pad a planned chunk (the ceiling bounds the request, not the
        padding)."""
        if (length if real is None else real) > self.config.max_cache_len:
            authority = "the model's context window" if getattr(self.config, "ceiling_is_window", False) \
                else "the plan's cache"
            raise RuntimeError(f"ZERO FALLBACK: {length} positions exceed {authority} ({self.config.max_cache_len})")
        card = int(length) - self.spilled
        if self.card_pages and self._pages_for(card) > self.card_pages:
            # only whole pages already written move; the reservation is capped at the card's pages
            written = (self._seq_len - self.spilled) // self.page_tokens
            movable = min(self._pages_for(card) - self.card_pages, written)
            if movable:
                self._spill(movable)
            card = min(int(length) - self.spilled, self.card_pages * self.page_tokens)
        lacking = sum(max(0, self._pages_for(card) - len(t.pages)) for t in self.tables) - self.pool.free_pages
        if lacking > 0:
            self.pool.grow(lacking)
        for t in self.tables:
            t.reserve(card)

    @torch.inference_mode()
    def _spill(self, pages: int) -> None:
        """Move the sequence's `pages` oldest pages to the host spill (every layer, in the format the spill keeps:
        this cache's own, bit for bit, or float32); their ids are reused for the newest positions and the card's
        positions shift by the spilled count."""
        if self.host_spill is None:
            raise RuntimeError(f"ZERO FALLBACK: the sequence needs more than the card's {self.card_pages} pages of "
                               f"{self.page_tokens} positions and this cache has no host spill - past the cache's reach")
        if self.batch != 1:
            raise RuntimeError(f"ZERO FALLBACK: the mid-decode spill holds one sequence; this batch has {self.batch}")
        table = self.tables[0]
        moved = table.pages[:pages]
        for layer, kp in self.k_pools.items():
            idx = torch.tensor(moved, device=kp.device, dtype=torch.long)
            pools = (kp, self.v_pools[layer])
            if self.kv_quant != "none":
                pools += (self.k_scales[layer], self.v_scales[layer])
            if self.kv_quant == "int4_asymmetric":
                pools += (self.k_zps[layer], self.v_zps[layer])
            rows = [p[idx] for p in pools] + [None] * (6 - len(pools))
            if not self.host_spill.holds(str(self.config.dtype), self.kv_quant):
                from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
                rows = [dequantize_kv_slot(rows[i], rows[2 + i], rows[4 + i], self.kv_quant, torch.float32) for i in (0, 1)]
                rows += [None] * 4
            k, v, ks, vs, kz, vz = host_rows(*rows)
            self.host_spill.append(layer, k, v, k_scales=ks, v_scales=vs, k_zps=kz, v_zps=vz)
        table.pages = table.pages[pages:] + moved
        table.length = max(table.length - pages * self.page_tokens, 0)
        self.spilled += pages * self.page_tokens

    # -- the interface the wrapper calls -----------------------------------------------------------------------------
    def _append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, real: Optional[int] = None) -> int:
        """Write k / v `[B, H_kv, T, D]` at the layer's length into their slots; the card's end after them."""
        if layer_idx < 0 or layer_idx >= self.config.num_layers:
            raise RuntimeError(f"ZERO FALLBACK: layer_idx {layer_idx} out of range [0, {self.config.num_layers})")
        self._ensure(k)
        start = self.lens.get(layer_idx, 0)
        t = int(k.shape[2])
        end = start + t
        if end - self.spilled > len(self.tables[0].pages) * self.page_tokens:
            self._reserve(end, None if real is None else start + int(real))
            if end - self.spilled > len(self.tables[0].pages) * self.page_tokens:
                raise RuntimeError(f"ZERO FALLBACK: writing up to position {end} with {self.spilled} spilled and the "
                                   f"card's {self.card_pages} pages of {self.page_tokens} - a prompt past the card's "
                                   f"reach (its chunks would attend over spilled positions)")
        kp, vp = self._layer_pools(layer_idx, k.device, k_head_dim=int(k.shape[3]), v_head_dim=int(v.shape[3]))
        tpp = self.page_tokens
        # the card's positions of this step (the first `spilled` live on the host)
        start, end = start - self.spilled, end - self.spilled
        positions = torch.arange(start, end, device=k.device)
        for b, table in enumerate(self.tables):
            pages = self._device_pages(b, table, k.device)
            p_idx, s_idx = pages[positions // tpp], positions % tpp
            if self.kv_quant == "none":
                kp[p_idx, :, s_idx] = k[b].transpose(0, 1).to(kp.dtype)
                vp[p_idx, :, s_idx] = v[b].transpose(0, 1).to(vp.dtype)
            else:
                from neurobrix.pytorch.core.flow.kv_quant import quantize_kv_slot
                kq, ks_t, kz_t = quantize_kv_slot(k[b].transpose(0, 1), self.kv_quant)
                vq, vs_t, vz_t = quantize_kv_slot(v[b].transpose(0, 1), self.kv_quant)
                kp[p_idx, :, s_idx] = kq
                vp[p_idx, :, s_idx] = vq
                self.k_scales[layer_idx][p_idx, :, s_idx] = ks_t
                self.v_scales[layer_idx][p_idx, :, s_idx] = vs_t
                if self.kv_quant == "int4_asymmetric":
                    self.k_zps[layer_idx][p_idx, :, s_idx] = kz_t
                    self.v_zps[layer_idx][p_idx, :, s_idx] = vz_t
        self.lens[layer_idx] = end + self.spilled
        if layer_idx == 0:
            self._seq_len = end + self.spilled
        return end

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor,
               real: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append k / v `[B, H_kv, T, D]` at the layer's length; return the layer's whole K / V `[B, H_kv, L, D]`
        read through the page tables (`_read`). `real`: the rows of a planned chunk that are the request's (the rest
        pad it; `truncate` drops them after the chunk)."""
        end = self._append(layer_idx, k, v, real)
        return self._read(layer_idx, end, get_torch_dtype(self.config.dtype))

    def decode(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
               q_round: Optional[torch.dtype] = None, window: Optional[int] = None) -> torch.Tensor:
        """One decode step of one layer: append its new K / V `[B, H_kv, 1, D]` at the layer's length and attend
        `q [B, H, 1, D]` over the sequence's positions (the key-value heads grouped, never repeated); under a `window`,
        over its last `window` ones. Returns
        `[B, H, 1, D_v]` in the cache's dtype. A sequence whose oldest positions spilled to the host merges the card's
        partial and the host's (`_decode_over_spill`)."""
        if int(k.shape[2]) != 1:
            raise RuntimeError(f"PagedKVCache.decode: {int(k.shape[2])} new positions - a decode step brings one")
        end = self._append(layer_idx, k, v)
        out_dtype = get_torch_dtype(self.config.dtype)
        first = 0 if window is None else max(end + self.spilled - int(window), 0)    # the first position the step reads
        k_card, v_card = self._read(layer_idx, end, out_dtype, max(first - self.spilled, 0))
        q = q.to(q_round) if q_round is not None and q.dtype != q_round else q
        if self.spilled:
            return self._decode_over_spill(layer_idx, q, k_card, v_card, scale, first)
        return F.scaled_dot_product_attention(q, k_card, v_card, attn_mask=None, is_causal=False, scale=scale,
                                              enable_gqa=int(k_card.shape[1]) != int(q.shape[1]))

    def decode_rows(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                    q_round: Optional[torch.dtype] = None, window: Optional[int] = None) -> torch.Tensor:
        """A multi-row decode step of one layer (a speculative verify pass): append its `n` new K / V `[B, H_kv, n, D]`
        at the layer's length and attend `q [B, H, n, D]` so that row i reads the keys `[0, len0 + i]` (causal inside
        the n rows, the whole cache before them; under a `window`, its last `window` keys). Returns `[B, H, n, D_v]`. One row is `decode`, unchanged. Refused by
        name: one sequence only, no host spill, no quantized KV, `n` above `max_decode_rows`."""
        n = int(k.shape[2])
        if n == 1:
            return self.decode(layer_idx, q, k, v, scale, q_round=q_round, window=window)
        if n < 1 or n > self.max_decode_rows:
            raise RuntimeError(f"PagedKVCache.decode_rows: {n} new positions - this cache declares at most "
                               f"{self.max_decode_rows}")
        if int(q.shape[2]) != n or int(v.shape[2]) != n:
            raise RuntimeError(f"PagedKVCache.decode_rows: q has {int(q.shape[2])} rows, k {n}, v {int(v.shape[2])} - "
                               f"one query row per new position")
        if int(k.shape[0]) != 1:
            raise RuntimeError(f"PagedKVCache.decode_rows: {n} rows over a batch of {int(k.shape[0])} - one sequence only")
        if self.spilled or self.host_spill is not None:   # the append below may spill: refused before it writes
            raise RuntimeError(f"ZERO FALLBACK: PagedKVCache.decode_rows over a cache with a host spill ({self.spilled} "
                               f"positions spilled) runs host code - one row at a time (`decode`)")
        if self.kv_quant != "none":
            raise RuntimeError(f"PagedKVCache.decode_rows: kv_quant {self.kv_quant!r} - several rows need the fp cache")
        end = self._append(layer_idx, k, v)
        first = 0 if window is None else max(end - n + 1 - int(window), 0)      # the first key row 0 reads
        k_full, v_full = self._read(layer_idx, end, get_torch_dtype(self.config.dtype), first)
        q = q.to(q_round) if q_round is not None and q.dtype != q_round else q
        # row i of the n new positions keeps the keys 0 .. end - n + i (bottom-right: torch's `is_causal` aligns
        # top-left when the query is shorter than the keys)
        keep = readable_keys(torch.arange(end - n, end, device=q.device), torch.arange(first, end, device=q.device),
                             window)
        return F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=keep, is_causal=False, scale=scale,
                                              enable_gqa=int(k_full.shape[1]) != int(q.shape[1]))

    def _decode_over_spill(self, layer_idx: int, q, k_card, v_card, scale: float, first: int = 0) -> torch.Tensor:
        """A decode step of a sequence whose oldest positions spilled to host memory: the card's partial over its
        positions (unnormalised acc, max m, sum l, fp32, as the Triton split kernel's) and the host's over the spilled
        ones (pytorch/kv_host_tier's host decode partial, the same op as the Triton engine's), merged by log-sum-exp -
        exact. `first`: the first position of the sequence the step reads (a window's), spilled or not.
        q [1, H, 1, D] (as the card reads it) and k_card / v_card [1, H_kv, T_card, D] (the KV heads, never
        expanded) -> [1, H, 1, D_v]."""
        cache_dtype = k_card.dtype
        heads, d = int(q.shape[1]), int(q.shape[3])
        kv_heads = int(k_card.shape[1])
        groups = heads // kv_heads
        qr = q.float()
        qg = qr.reshape(kv_heads, groups, d)
        s = torch.matmul(qg, k_card[0].float().transpose(1, 2)) * scale    # [H_kv, groups, T_card]
        m = s.amax(dim=2)
        p = torch.exp(s - m[..., None])
        acc, card_l = torch.matmul(p, v_card[0].float()), p.sum(dim=2)
        h_acc, h_m, h_l = (torch.from_numpy(x).to(q.device) for x in self.host_spill.partial(
            layer_idx, qr.reshape(heads, d).cpu().numpy(), groups, scale, first=first))
        h_acc, h_m, h_l = h_acc.reshape(kv_heads, groups, -1), h_m.reshape(kv_heads, groups), h_l.reshape(kv_heads, groups)
        mn = torch.maximum(m, h_m)
        c1 = torch.where(torch.isneginf(m), torch.zeros_like(m), torch.exp(m - mn))
        c2 = torch.where(torch.isneginf(h_m), torch.zeros_like(h_m), torch.exp(h_m - mn))
        out = (acc * c1[..., None] + h_acc * c2[..., None]) / (card_l * c1 + h_l * c2)[..., None]
        return out.reshape(1, heads, 1, -1).to(cache_dtype)

    def get_seq_len(self) -> int:
        return self._seq_len

    def get_cache(self, layer_idx: int):
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: reading layer {layer_idx}'s whole cache of a sequence whose first "
                               f"{self.spilled} positions spilled to the host")
        if layer_idx not in self.k_pools or not self.lens.get(layer_idx):
            return None, None
        return self._read(layer_idx, self.lens[layer_idx], get_torch_dtype(self.config.dtype))

    def copy_from(self, src: "PagedKVCache") -> None:
        """Copy every populated position (host-spilled blocks and card pages) from `src` into this empty cache."""
        length = src.get_seq_len()
        if length <= 0:
            return
        spilled = int(src.spilled)
        if spilled > 0:
            if self.host_spill is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: cloning a KV branch with {spilled} spilled positions into a cache without host_spill"
                )
            for layer_idx in range(self.config.num_layers):
                for kept in src.host_spill.blocks(layer_idx, self.page_tokens, stored=True):
                    k, v, ks, vs, kz, vz = (None if a is None else a[None] for a in kept)
                    self.host_spill.append(layer_idx, k, v, k_scales=ks, v_scales=vs, k_zps=kz, v_zps=vz)
            self.spilled = spilled
            self._seq_len = spilled
            for layer_idx in range(self.config.num_layers):
                self.lens[layer_idx] = spilled
        card_len = length - spilled
        if card_len > 0:
            for layer_idx in range(self.config.num_layers):
                k, v = src.card_tensors(layer_idx, card_len)
                self.update(layer_idx, k.clone(), v.clone())

    def card_tensors(self, layer_idx: int, card_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read the card's first `card_len` positions of `layer_idx` in the cache dtype (spilled positions apart)."""
        return self._read(layer_idx, card_len, get_torch_dtype(self.config.dtype))

    def truncate(self, length: int) -> None:
        """Keep the first `length` positions of every layer (a session's matched prefix, or a padded chunk's real end):
        the pages stay granted and the dropped slots are overwritten next."""
        length = int(length)
        if length < 0 or length > self._seq_len:
            raise RuntimeError(f"ZERO FALLBACK: truncating the KV cache to {length} positions; it holds {self._seq_len}")
        if length < self.spilled:                        # the kept prefix ends inside the host's positions
            self.host_spill.truncate(length)
            self.spilled = length
            for t in self.tables:
                t.length = 0
        for layer in list(self.lens):
            self.lens[layer] = min(self.lens[layer], length)
        self._seq_len = length

    def _layer_k_dim(self, layer_idx: int) -> int:
        kp = self.k_pools.get(layer_idx)
        if kp is not None:
            return int(kp.shape[3]) * (2 if self.kv_quant == "int4_asymmetric" else 1)
        return int(self.config.k_head_dim)

    @staticmethod
    def _rotate_keys_f32(keys: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool) -> torch.Tensor:
        n = int(cos.shape[0])
        out = keys.clone()
        if interleaved:
            x, y = keys[..., 0:2 * n:2], keys[..., 1:2 * n:2]
            out[..., 0:2 * n:2] = x * cos - y * sin
            out[..., 1:2 * n:2] = y * cos + x * sin
        else:
            x, y = keys[..., :n], keys[..., n:2 * n]
            out[..., :n] = x * cos - y * sin
            out[..., n:2 * n] = y * cos + x * sin
        return out

    def _turn_spilled(self, layer_idx: int, start: int, turn, shift: int) -> None:
        """Rotate layer `layer_idx`'s spilled keys from `start` onward by `shift` positions in place."""
        cache_dt = str(self.config.dtype).removeprefix("torch.")
        plain = self.host_spill.kv_quant == "none" and (self.kv_quant == "none" or cache_dt == "float16")
        round_dtype = cache_dt if plain else "float32"
        for a in range(start, self.spilled, self.page_tokens):
            b = min(a + self.page_tokens, self.spilled)
            self.host_spill.turn_keys(layer_idx, a, b, turn, shift, round_dtype)

    def _shift_k_chunk(self, layer_idx: int, sp, ss, dp, ds, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool) -> None:
        kp = self.k_pools[layer_idx]
        raw = kp[sp, :, ss]
        if self.kv_quant == "none":
            rot = self._rotate_keys_f32(raw.float(), cos, sin, interleaved)
            kp[dp, :, ds] = rot.to(kp.dtype)
            return
        from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot, quantize_kv_slot
        ks = self.k_scales[layer_idx][sp, :, ss]
        kz = self.k_zps[layer_idx][sp, :, ss] if self.kv_quant == "int4_asymmetric" else None
        rot = self._rotate_keys_f32(dequantize_kv_slot(raw, ks, kz, self.kv_quant, torch.float32), cos, sin, interleaved)
        kq, ks_new, kz_new = quantize_kv_slot(rot, self.kv_quant)
        kp[dp, :, ds] = kq
        self.k_scales[layer_idx][dp, :, ds] = ks_new
        if self.kv_quant == "int4_asymmetric":
            self.k_zps[layer_idx][dp, :, ds] = kz_new

    def _shift_card(self, layer_idx: int, source: int, target: int, held: int, turn, shift: int) -> None:
        """Shift card positions `[source, held)` to `target` in ascending bounded chunks, turning K if `turn` is set."""
        moves = source != target
        if source >= held or not (moves or turn is not None):
            return
        kp = self.k_pools[layer_idx]
        device, tpp = kp.device, self.page_tokens
        plain = []
        if moves:
            plain.extend([self.v_pools[layer_idx], self.v_scales.get(layer_idx), self.v_zps.get(layer_idx)])
            if turn is None:
                plain.extend([kp, self.k_scales.get(layer_idx), self.k_zps.get(layer_idx)])
            plain = [buf for buf in plain if buf is not None]
        cos_t = sin_t = None
        interleaved = False
        if turn is not None:
            cos_np, sin_np = turn.angles(shift)
            cos_t = torch.from_numpy(cos_np).to(device=device, dtype=torch.float32)
            sin_t = torch.from_numpy(sin_np).to(device=device, dtype=torch.float32)
            interleaved = str(turn.layout).strip().lower() == "interleaved"
        chunk = max(tpp, min(held - source, 4096))
        for a in range(source, held, chunk):
            b = min(a + chunk, held)
            to = target + a - source
            src_pos = torch.arange(a, b, device=device)
            dst_pos = torch.arange(to, to + b - a, device=device)
            for b_idx, table in enumerate(self.tables):
                pages = self._device_pages(b_idx, table, device)
                sp, ss = pages[src_pos // tpp], src_pos % tpp
                dp, ds = pages[dst_pos // tpp], dst_pos % tpp
                for buf in plain:
                    buf[dp, :, ds] = buf[sp, :, ss]
                if turn is not None:
                    self._shift_k_chunk(layer_idx, sp, ss, dp, ds, cos_t, sin_t, interleaved)

    @torch.inference_mode()
    def evict(self, start: int, count: int, rotary=None) -> None:
        """Drop positions `[start, start + count)` of every sequence and layer, shifting later positions down by
        `count` and rotating later keys by `-count` when `rotary` is provided. Pool addresses stay fixed."""
        start, count = int(start), int(count)
        end = start + count
        if start < 0 or count <= 0 or end > self._seq_len:
            raise RuntimeError(
                f"ZERO FALLBACK: evicting {count} positions from {start} of a KV cache that holds {self._seq_len}"
            )
        turns = list(rotary) if isinstance(rotary, (list, tuple)) else [rotary] * self.config.num_layers
        if len(turns) != self.config.num_layers:
            raise ValueError(f"PagedKVCache.evict: {len(turns)} rotations for {self.config.num_layers} layers")
        for i, turn in enumerate(turns):
            if turn is not None:
                turn.check(self._layer_k_dim(i), f"PagedKVCache.evict, layer {i}")
        populated = set(self.lens) | set(self.k_pools)
        mismatched = {
            layer: self.lens.get(layer, 0)
            for layer in sorted(populated)
            if self.lens.get(layer, 0) != self._seq_len
        }
        if mismatched:
            raise ValueError(
                f"PagedKVCache.evict: inconsistent layer lengths {mismatched} vs cache length {self._seq_len}"
            )
        self.holder = None
        if self.pool is not None:
            spilled = self.spilled
            if end <= spilled:
                self.host_spill.evict(start, count)
                self.spilled = spilled - count
            elif start < spilled:
                self.host_spill.truncate(start)
                self.spilled = start
            source = max(end, spilled) - spilled
            target = max(start, self.spilled) - self.spilled
            held = self._seq_len - spilled
            for i, turn in enumerate(turns):
                if turn is not None and start < self.spilled:
                    self._turn_spilled(i, start, turn, -count)
                if i in self.k_pools:
                    self._shift_card(i, source, target, held, turn, -count)
        self._seq_len -= count
        for layer in list(self.lens):
            self.lens[layer] = max(0, self.lens[layer] - count)
        for t in self.tables:
            t.length = max(0, self._seq_len - self.spilled)
        self._slots_on_device.clear()

    def whole_pages(self, layer_idx: int, positions: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer `layer_idx`'s K / V `[B, H_kv, positions, D]` over its first `positions` positions, a whole number of
        pages, gathered through the page tables (the positions past the layer's length are whatever the slots hold:
        the caller masks them)."""
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: gathering layer {layer_idx}'s pages of a sequence whose first "
                               f"{self.spilled} positions spilled to the host (the prefill chunk reads both parts)")
        return self._whole(layer_idx, positions)

    def _whole(self, layer_idx: int, positions: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The card's first `positions` positions of the layer as whole pages (after a spill: counted from it)."""
        tpp = self.page_tokens
        if positions % tpp or positions > len(self.tables[0].pages) * tpp:
            raise RuntimeError(f"ZERO FALLBACK: gathering {positions} positions of layer {layer_idx} as whole pages of "
                               f"{tpp}; the sequence holds {len(self.tables[0].pages)} pages")
        return self._read(layer_idx, positions, get_torch_dtype(self.config.dtype))

    # -- the host tier's protocol (pytorch/kv_host_tier; one sequence: a serving session) ----------------------------
    def _pool_page_bytes(self, pool: torch.Tensor, scale: Optional[torch.Tensor], zp: Optional[torch.Tensor]) -> int:
        nb = pool[0].numel() * pool.element_size()
        if scale is not None:
            nb += scale[0].numel() * scale.element_size()
        if zp is not None:
            nb += zp[0].numel() * zp.element_size()
        return nb

    def tier_layout(self):
        """(layers, K page bytes, V page bytes) of one page index, once every layer's pools exist."""
        if len(self.k_pools) != self.config.num_layers:
            raise RuntimeError("ZERO FALLBACK: the KV host tier read the cache's layout before every layer prefilled")
        kb = max(self._pool_page_bytes(self.k_pools[i], self.k_scales.get(i), self.k_zps.get(i)) for i in range(self.config.num_layers))
        vb = max(self._pool_page_bytes(self.v_pools[i], self.v_scales.get(i), self.v_zps.get(i)) for i in range(self.config.num_layers))
        return self.config.num_layers, kb, vb

    def tier_length(self) -> int:
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: the KV host tier reads a sequence whose first {self.spilled} positions "
                               f"spilled mid-decode - a spilled conversation is not parked")
        return self._seq_len

    def _host_rows(self, host, host_pages) -> np.ndarray:
        return np.stack([host.page_view(hp) for hp in host_pages])

    @staticmethod
    def _tier_groups(host, pages, host_pages) -> List[Tuple[list, list]]:
        """The pages of one host-tier copy in groups the staging bound holds (`kv_pages.kv_stage_bytes`, the
        Triton twin's library rule): at least one page, at most the whole pages of every layer that fit in
        `KV_STAGE_BYTES`. The card gathers (or receives) one group of a pool at a time and the host stages one group's
        rows, so neither holds a second copy of the whole prefix."""
        from neurobrix.pytorch.kv_pages import kv_stage_bytes
        pages, host_pages = [int(p) for p in pages], list(host_pages)
        if len(pages) != len(host_pages):
            raise ValueError(f"PagedKVCache: {len(pages)} device pages, {len(host_pages)} host pages")
        if not pages:
            return []
        group = kv_stage_bytes(host.num_layers, host.k_page_bytes, host.v_page_bytes, len(pages)) // host.page_bytes
        return [(pages[a:a + group], host_pages[a:a + group]) for a in range(0, len(pages), group)]

    @torch.inference_mode()        # the pools are the compiled flow's inference tensors
    def tier_offload(self, pages, host, host_pages) -> None:
        """Each layer's K and V of `pages` gathered by one index per pool and copied to the host once per pool (a page
        at a time cost a call each: 5 500 copies for 125 TinyLlama pages), group by group (`_tier_groups`)."""
        for group, host_group in self._tier_groups(host, pages, host_pages):
            self._offload_group(group, host, host_group)

    def _offload_group(self, pages, host, host_pages) -> None:
        rows = np.empty((len(pages), host.page_bytes), dtype=np.uint8)
        for layer in range(self.config.num_layers):
            off = layer * (host.k_page_bytes + host.v_page_bytes)
            for pool, sc, zp, nb in (
                (self.k_pools[layer], self.k_scales.get(layer), self.k_zps.get(layer), host.k_page_bytes),
                (self.v_pools[layer], self.v_scales.get(layer), self.v_zps.get(layer), host.v_page_bytes),
            ):
                idx = torch.tensor(list(pages), device=pool.device, dtype=torch.long)
                parts = [pool[idx].reshape(len(pages), -1).view(torch.uint8).cpu().numpy()]
                if sc is not None:
                    parts.append(sc[idx].reshape(len(pages), -1).view(torch.uint8).cpu().numpy())
                if zp is not None:
                    parts.append(zp[idx].reshape(len(pages), -1).view(torch.uint8).cpu().numpy())
                packed = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
                rows[:, off:off + packed.shape[1]] = packed
                off += nb
        for i, hp in enumerate(host_pages):
            host.page_view(hp)[:] = rows[i]

    @torch.inference_mode()
    def tier_restore(self, host, host_pages, pages) -> None:
        """The host pages copied back into `pages`, group by group (`_tier_groups`)."""
        for group, host_group in self._tier_groups(host, pages, host_pages):
            self._restore_group(host, host_group, group)

    def _restore_group(self, host, host_pages, pages) -> None:
        rows = torch.from_numpy(self._host_rows(host, host_pages))
        for layer in range(self.config.num_layers):
            off = layer * (host.k_page_bytes + host.v_page_bytes)
            for pool, sc, zp, nb in (
                (self.k_pools[layer], self.k_scales.get(layer), self.k_zps.get(layer), host.k_page_bytes),
                (self.v_pools[layer], self.v_scales.get(layer), self.v_zps.get(layer), host.v_page_bytes),
            ):
                idx = torch.tensor(list(pages), device=pool.device, dtype=torch.long)
                p_bytes = pool[0].numel() * pool.element_size()
                chunk = rows[:, off:off + nb]
                pool[idx] = chunk[:, :p_bytes].contiguous().view(pool.dtype).reshape((len(pages),) + tuple(pool.shape[1:])).to(pool.device)
                cur = p_bytes
                if sc is not None:
                    s_bytes = sc[0].numel() * sc.element_size()
                    sc[idx] = chunk[:, cur:cur + s_bytes].contiguous().view(sc.dtype).reshape((len(pages),) + tuple(sc.shape[1:])).to(sc.device)
                    cur += s_bytes
                if zp is not None:
                    z_bytes = zp[0].numel() * zp.element_size()
                    zp[idx] = chunk[:, cur:cur + z_bytes].contiguous().view(zp.dtype).reshape((len(pages),) + tuple(zp.shape[1:])).to(zp.device)
                off += nb

    @torch.inference_mode()
    def tier_resume(self, length: int) -> None:
        """The sequence holds `length` positions restored from the host: their pages granted (every layer's pool
        extended to them), the lengths moved. Allocates the pool and per-layer pools on a fresh cache whose layers have
        not prefilled yet (batched concurrent serving)."""
        if self.pool is None:
            self.batch = 1
            self._paginate(1)
        self._reserve(int(length))
        for layer in range(self.config.num_layers):
            if layer in self.k_pools:
                dev = self.k_pools[layer].device
            elif self._layer_devices:
                dev = self._layer_devices.get(layer)
                if dev is None:
                    raise RuntimeError(f"ZERO FALLBACK: PagedKVCache.tier_resume has no recorded device for layer {layer}")
            else:
                dev = self.default_device
            if dev is None:
                raise RuntimeError(f"ZERO FALLBACK: PagedKVCache.tier_resume has no device for layer {layer}")
            self._layer_pools(layer, dev)
            self.lens[layer] = int(length)
        self._seq_len = int(length)

    def clear(self) -> None:
        for t in self.tables:
            t.free()
        self._pages_on_device.clear()
        self.lens.clear()
        self._seq_len = 0
        self.spilled = 0
        if self.host_spill is not None:
            self.host_spill.clear()

    def place(
        self,
        default_device: Optional[torch.device] = None,
        layer_devices: Optional[Dict[int, torch.device]] = None,
    ) -> None:
        """Record the placement device(s) for a cache whose layer pools have not been materialized yet."""
        self.default_device = default_device
        self._layer_devices = dict(layer_devices) if layer_devices else None

    def placement_known(self, *, split: bool = False) -> bool:
        """Return True when every layer has a known device (from live pools, a full layer map, or a
        non-split default device); False when a split plan lacks a complete layer map."""
        n = self.config.num_layers
        if len(self.k_pools) >= n:
            return True
        if self._layer_devices is not None:
            return len(self._layer_devices) >= n
        if split or self.default_device is None:
            return False
        return True

    def get_layer_devices(self) -> Dict[int, torch.device]:
        return {i: p.device for i, p in self.k_pools.items()}

    def held_bytes(self) -> int:
        """Bytes the granted pages hold across layers, each layer at its own widths."""
        if self.pool is None or not self.k_pools:
            return 0
        granted = self.pool.num_pages - self.pool.free_pages
        per_page = sum(
            self._pool_page_bytes(kp, self.k_scales.get(i), self.k_zps.get(i))
            + self._pool_page_bytes(self.v_pools[i], self.v_scales.get(i), self.v_zps.get(i))
            for i, kp in self.k_pools.items()
        )
        return granted * per_page
