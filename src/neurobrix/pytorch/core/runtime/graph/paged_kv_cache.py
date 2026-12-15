"""The compiled engine's paged KV cache (state engine step 2, docs/design/state-engine.md §4.3.1).

Mirror of the Triton engine's paged cache with the compiled engine's raw allocation: per layer a K pool and a V pool
`[num_pages, kv_heads, page_tokens, D]` (torch tensors on the device that layer's attention runs on - a model split
across cards keeps each layer's state on its card), one PagePool and one PageTable per sequence (the PyTorch branch's
own page bookkeeping, neurobrix/pytorch/kv_pages.py: the library's rules, never the library, red line R34).
The append writes the step's positions into their slots; the attention reads the sequence's pages GATHERED through the
table into the K / V it already takes (the design's compiled branch: one gather per layer per step, the attention code
unchanged). The pool starts at the plan's size and grows by pages toward the ceiling (the model's window when the
factory raised it): never allocated at max_len up front.

The interface the wrapper (kv_cache_wrapper.py) and both compiled flows call: update, get_seq_len, get_cache, clear.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from neurobrix.pytorch.core.dtype.config import get_torch_dtype
from neurobrix.pytorch.kv_pages import PagePool, PageTable


class PagedKVCache:
    paged = True

    def __init__(self, config, page_tokens: int, async_release: bool):
        if page_tokens <= 0:
            raise ValueError(f"PagedKVCache: page_tokens {page_tokens}")
        self.config = config
        self.page_tokens = int(page_tokens)
        self.async_release = bool(async_release)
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

    def _storage_dtype_and_dim(self, dim: int):
        if self.kv_quant == "none":
            return get_torch_dtype(self.config.dtype), dim
        if self.kv_quant == "int8":
            return torch.int8, dim
        if self.kv_quant == "fp8":
            return torch.float8_e4m3fn, dim
        if dim % 2 != 0:
            raise ValueError(f"ZERO FALLBACK: int4_asymmetric requires even head_dim, got {dim}")
        return torch.uint8, dim // 2

    def _layer_pools(self, layer_idx: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """The layer's pools on its device, extended to the pool's page count (pages added by `grow`)."""
        n = self.pool.num_pages
        k_dtype, k_dim = self._storage_dtype_and_dim(self.config.k_head_dim)
        v_dtype, v_dim = self._storage_dtype_and_dim(self.config.v_head_dim)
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

    def _gather_dequant(self, layer_idx: int, pages: torch.Tensor, end: int, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        kp, vp = self.k_pools[layer_idx], self.v_pools[layer_idx]
        tpp = self.page_tokens
        n = len(pages)
        if self.kv_quant == "none":
            return (
                kp[pages].permute(1, 0, 2, 3).reshape(kp.shape[1], n * tpp, kp.shape[3])[:, :end],
                vp[pages].permute(1, 0, 2, 3).reshape(vp.shape[1], n * tpp, vp.shape[3])[:, :end],
            )
        from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
        ks = self.k_scales[layer_idx][pages].permute(1, 0, 2).reshape(kp.shape[1], n * tpp)[:, :end]
        vs = self.v_scales[layer_idx][pages].permute(1, 0, 2).reshape(vp.shape[1], n * tpp)[:, :end]
        kz = self.k_zps[layer_idx][pages].permute(1, 0, 2).reshape(kp.shape[1], n * tpp)[:, :end] if self.kv_quant == "int4_asymmetric" else None
        vz = self.v_zps[layer_idx][pages].permute(1, 0, 2).reshape(vp.shape[1], n * tpp)[:, :end] if self.kv_quant == "int4_asymmetric" else None
        kq = kp[pages].permute(1, 0, 2, 3).reshape(kp.shape[1], n * tpp, kp.shape[3])[:, :end]
        vq = vp[pages].permute(1, 0, 2, 3).reshape(vp.shape[1], n * tpp, vp.shape[3])[:, :end]
        return (
            dequantize_kv_slot(kq, ks, kz, self.kv_quant, out_dtype),
            dequantize_kv_slot(vq, vs, vz, self.kv_quant, out_dtype),
        )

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
        """Move the sequence's `pages` oldest pages to the host spill (every layer, float32 there); their ids are reused
        for the newest positions and the card's positions shift by the spilled count."""
        if self.host_spill is None:
            raise RuntimeError(f"ZERO FALLBACK: the sequence needs more than the card's {self.card_pages} pages of "
                               f"{self.page_tokens} positions and this cache has no host spill - past the cache's reach")
        if self.batch != 1:
            raise RuntimeError(f"ZERO FALLBACK: the mid-decode spill holds one sequence; this batch has {self.batch}")
        table = self.tables[0]
        moved = table.pages[:pages]
        for layer, kp in self.k_pools.items():
            idx = torch.tensor(moved, device=kp.device, dtype=torch.long)
            if self.kv_quant == "none":
                k_sp, v_sp = kp[idx], self.v_pools[layer][idx]
            else:
                from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
                kz = self.k_zps[layer][idx] if self.kv_quant == "int4_asymmetric" else None
                vz = self.v_zps[layer][idx] if self.kv_quant == "int4_asymmetric" else None
                k_sp = dequantize_kv_slot(kp[idx], self.k_scales[layer][idx], kz, self.kv_quant, torch.float32)
                v_sp = dequantize_kv_slot(self.v_pools[layer][idx], self.v_scales[layer][idx], vz, self.kv_quant, torch.float32)
            self.host_spill.append(layer, k_sp.float().cpu().numpy(), v_sp.float().cpu().numpy())
        table.pages = table.pages[pages:] + moved
        table.length = max(table.length - pages * self.page_tokens, 0)
        self.spilled += pages * self.page_tokens

    # -- the interface the wrapper calls -----------------------------------------------------------------------------
    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor,
               real: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append k / v `[B, H_kv, T, D]` at the layer's length; return the layer's whole K / V `[B, H_kv, L, D]`
        gathered through the page tables. `real`: the rows of a planned chunk that are the request's (the rest pad
        it; `truncate` drops them after the chunk)."""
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
        kp, vp = self._layer_pools(layer_idx, k.device)
        tpp = self.page_tokens
        # the card's positions of this step (the first `spilled` live on the host)
        start, end = start - self.spilled, end - self.spilled
        positions = torch.arange(start, end, device=k.device)
        ks, vs = [], []
        out_dtype = get_torch_dtype(self.config.dtype)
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
            n = self._pages_for(end)
            k_out, v_out = self._gather_dequant(layer_idx, pages[:n], end, out_dtype)
            ks.append(k_out)
            vs.append(v_out)
        self.lens[layer_idx] = end + self.spilled
        if layer_idx == 0:
            self._seq_len = end + self.spilled
        return torch.stack(ks), torch.stack(vs)

    def get_seq_len(self) -> int:
        return self._seq_len

    def get_cache(self, layer_idx: int):
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: reading layer {layer_idx}'s whole cache of a sequence whose first "
                               f"{self.spilled} positions spilled to the host")
        if layer_idx not in self.k_pools or not self.lens.get(layer_idx):
            return None, None
        end = self.lens[layer_idx]
        kp = self.k_pools[layer_idx]
        n = self._pages_for(end)
        out_dtype = get_torch_dtype(self.config.dtype)
        ks, vs = [], []
        for b, table in enumerate(self.tables):
            pages = self._device_pages(b, table, kp.device)[:n]
            k_out, v_out = self._gather_dequant(layer_idx, pages, end, out_dtype)
            ks.append(k_out)
            vs.append(v_out)
        return torch.stack(ks), torch.stack(vs)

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
        kp = self.k_pools[layer_idx]
        n = positions // tpp
        out_dtype = get_torch_dtype(self.config.dtype)
        ks, vs = [], []
        for b, table in enumerate(self.tables):
            pages = self._device_pages(b, table, kp.device)[:n]
            k_out, v_out = self._gather_dequant(layer_idx, pages, positions, out_dtype)
            ks.append(k_out)
            vs.append(v_out)
        return torch.stack(ks), torch.stack(vs)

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
        kb = self._pool_page_bytes(self.k_pools[0], self.k_scales.get(0), self.k_zps.get(0))
        vb = self._pool_page_bytes(self.v_pools[0], self.v_scales.get(0), self.v_zps.get(0))
        return self.config.num_layers, kb, vb

    def tier_length(self) -> int:
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: the KV host tier reads a sequence whose first {self.spilled} positions "
                               f"spilled mid-decode - a spilled conversation is not parked")
        return self._seq_len

    def _host_rows(self, host, host_pages) -> np.ndarray:
        return np.stack([host.page_view(hp) for hp in host_pages])

    @torch.inference_mode()        # the pools are the compiled flow's inference tensors
    def tier_offload(self, pages, host, host_pages) -> None:
        """Each layer's K and V of `pages` gathered by one index per pool and copied to the host once per pool (a page
        at a time cost a call each: 5 500 copies for 125 TinyLlama pages)."""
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
                rows[:, off:off + nb] = packed
                off += nb
        for i, hp in enumerate(host_pages):
            host.page_view(hp)[:] = rows[i]

    @torch.inference_mode()
    def tier_restore(self, host, host_pages, pages) -> None:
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
        extended to them), the lengths moved."""
        self._reserve(int(length))
        for layer in range(self.config.num_layers):
            self._layer_pools(layer, self.k_pools[layer].device)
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

    def get_layer_devices(self) -> Dict[int, torch.device]:
        return {i: p.device for i, p in self.k_pools.items()}

    def held_bytes(self) -> int:
        """Bytes the granted pages hold across layers."""
        if self.pool is None or not self.k_pools:
            return 0
        granted = self.pool.num_pages - self.pool.free_pages
        per_page = (self._pool_page_bytes(self.k_pools[0], self.k_scales.get(0), self.k_zps.get(0))
                    + self._pool_page_bytes(self.v_pools[0], self.v_scales.get(0), self.v_zps.get(0)))
        return granted * per_page * len(self.k_pools)
