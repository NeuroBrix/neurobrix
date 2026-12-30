"""The Triton engine's KV attention interceptor and decode branches.

The cache it drives is the state engine's paged cache (nbxtensor/memory/paged_kv.py, step 2): prefill appends into the
pages and attends over its own K / V, decode appends at the device length and reads through the block table. The
interceptor asks the cache for its state through one protocol (get_cache_len, skip_positions, replay_key,
replay_advance, replay_restore, replay_position_diag). Zero torch dependency.
"""

from neurobrix.core.runtime.decode_rows import DecodeRows
from neurobrix.core.runtime.kv_mask_facts import DecoderMasks, reads_every_key, refuse_a_missing_mask


def _to_key_rotation(rotary):
    """Convert a `RotarySpec` (or per-layer sequence) to `nbxtensor.memory.paged_kv.KeyRotation`."""
    if rotary is None:
        return None
    from nbxtensor.memory.paged_kv import KeyRotation
    if isinstance(rotary, (list, tuple)):
        return [None if r is None else _to_key_rotation(r) for r in rotary]
    if isinstance(rotary, KeyRotation):
        return rotary
    layout = rotary.nbxtensor_layout() if hasattr(rotary, "nbxtensor_layout") else (
        "halves" if rotary.layout == "half" else rotary.layout
    )
    return KeyRotation(rotary.inv_freq, layout, leading=bool(getattr(rotary, "leading", False)))


class KVBranch:
    """One decode context's state on an attention interceptor: its cache and
    the prefill / call / position bookkeeping (see use_branch)."""
    __slots__ = ("cache", "is_prefill", "call_count", "position_offset")

    def __init__(self, cache, is_prefill: bool, call_count: int, position_offset: int):
        self.cache = cache
        self.is_prefill = is_prefill
        self.call_count = call_count
        self.position_offset = position_offset


class TritonAttentionInterceptor(DecodeRows, DecoderMasks):
    """Intercepts SDPA for KV cache + calls Triton Flash Attention."""

    # no prefill chunk under way until `begin_chunk` (an instance built without __init__ reads these)
    _chunk_start = 0
    _chunk_real = None
    _whole_pages = False

    def __init__(self, cache, num_heads: int = 0, masks=()):
        """`masks`: each layer's read pattern (`kv_mask_facts.layer_masks`); none: every layer causal over every key."""
        self.cache = cache
        self.masks = tuple(masks)
        # the (layer, rows, mask shape) of the decode steps whose own graph mask was read (`_require_step_mask`)
        self._step_masks = set()
        self._is_prefill = True
        self._call_count = 0
        self._num_heads = num_heads
        self._num_kv_heads = cache.num_kv_heads
        self._gqa_group_size = 0
        # Absolute decode position for RoPE arange shifting (see intercept_arange).
        self._position_offset = 0
        # The prefill chunk under way (`begin_chunk`): its first position, its real rows, and whether it attends over
        # the cache's keys gathered as whole pages (a session's continuation, or a planned chunk size).
        self._chunk_start = 0
        self._chunk_real = None
        self._whole_pages = False
        self._chunk_masks = {}

    def begin_chunk(self, start: int, real: int, whole_pages: bool) -> None:
        """The next prefill run is one chunk: positions start .. start+rows-1 of which `real` are the request's, the
        rest pad a planned chunk. `whole_pages`: its attention reads every cached key as whole pages
        (docs/design/prism_kv.md §5bis). The cache must hold exactly `start` positions."""
        if self.cache.get_cache_len() != int(start):
            raise RuntimeError(f"ZERO FALLBACK: a prefill chunk at position {start} over a cache of "
                               f"{self.cache.get_cache_len()} positions")
        self._is_prefill = True
        self._call_count = 0
        self._chunk_start = int(start)
        self._chunk_real = int(real)
        self._whole_pages = bool(whole_pages)
        self._chunk_masks = {}

    def _require_prefill_mask(self, attn_mask, rows: int, where: str, window, spans, start: int = 0) -> bool:
        """Validate `attn_mask` against `(window, spans)`, or `(window, ())` when `spans` is non-empty and the graph's
        language model emitted a causal+window mask without two-way image spans. Returns True when `attn_mask` already
        carries `spans` (or `spans` is empty), False when `spans` is non-empty and `attn_mask` matched `(window, ())`."""
        from nbxtensor.memory import paged_kv as PK
        try:
            PK.require_causal_mask(attn_mask, rows, where, window=window, spans=spans, start=start)
            return True
        except RuntimeError as err:
            if not spans or any(lo < start < hi or lo < start + rows < hi for lo, hi in spans):
                raise
            try:
                PK.require_causal_mask(attn_mask, rows, where, window=window, spans=(), start=start)
            except RuntimeError:
                raise err from None
            return False

    def _prefill_over_pages(self, q, k, v, k_for_cache, v_for_cache, expanded: bool, layer_idx: int,
                            dropout_p, scale, attn_mask=None, contract_half: bool = False):
        """A prefill chunk's attention over the session's keys gathered as WHOLE PAGES (`nbxtensor.memory.paged_kv`:
        the graph's mask checked to be the layer's declared pattern, the chunk's K/V appended, the masked attention over
        the cached keys that pattern reads)."""
        from nbxtensor.memory import paged_kv as PK
        start = self.cache.get_cache_len()          # the host length moves at the chunk's last layer
        rows = int(q.shape[2])
        window, spans = self.mask_of(layer_idx)
        self._require_prefill_mask(attn_mask, rows, f"layer {layer_idx}", window, spans, start)
        self.cache.prefill(layer_idx, k_for_cache, v_for_cache, real=self._chunk_real)
        heads = int(q.shape[1]) if expanded else self._num_kv_heads
        return PK.chunk_attention(self.cache, layer_idx, q, start, heads, scale, dropout_p, self._chunk_masks,
                                  contract_half=contract_half, window=window, spans=spans)

    def _whole_prefill_mask(self, attn_mask, rows: int, layer_idx: int, device_idx: int = 0):
        """The mask a whole prefill's attention applies: None when the layer reads every key before the row (the causal
        flag alone), the cached additive `readable_keys` mask with `spans` when two-way image spans apply and the graph
        mask carried `(window, ())` without them, else the graph's own - in every case once its content is proved. A
        mask of another content is refused by name, never dropped."""
        window, spans = self.mask_of(layer_idx)
        where = f"KV interceptor (layer {layer_idx}, prefill)"
        every_key = reads_every_key(window, spans, rows)
        if attn_mask is None:
            return None if every_key else refuse_a_missing_mask(where, window, spans, rows)
        has_spans = self._require_prefill_mask(attn_mask, rows, where, window, spans, 0)
        if every_key:
            return None
        if spans and not has_spans:
            from nbxtensor.memory import paged_kv as PK
            return PK.chunk_mask(int(device_idx), 0, rows, rows, self._chunk_masks, window, spans)
        return attn_mask

    def _require_step_mask(self, attn_mask, rows: int, layer_idx: int) -> None:
        """A decode step's own graph mask covers the step's keys only, and is causal over them: what each row reads of
        the cached ones is the layer's window, applied by the cache. Its content is read at the first step of each
        shape (the graph computes it from the shape; a host read at every step would keep the step from replaying)."""
        from nbxtensor.memory import paged_kv as PK
        key = (layer_idx, rows, tuple(attn_mask.shape))
        if key not in self._step_masks:
            PK.require_causal_mask(attn_mask, rows, f"KV interceptor (layer {layer_idx}, decode)")
            self._step_masks.add(key)

    # ── decode branches ─────────────────────────────────────────────────
    # The interceptor is registered once per executor; a flow that keeps
    # two contexts alive on the same LM (VibeVoice: the positive prompt+audio
    # context and the CFG negative audio-only context) swaps the per-sequence
    # state - the cache and the prefill/position bookkeeping - between them.
    # `branch_state()` is the live state; `new_branch()` an empty one with
    # the same geometry; `use_branch()` makes one live, saving the other.
    def branch_state(self) -> "KVBranch":
        self._sync_branch()
        if getattr(self, "_branch", None) is None:
            self._branch = KVBranch(self.cache, self._is_prefill, self._call_count, self._position_offset)
        return self._branch

    def new_branch(self) -> "KVBranch":
        cache = self.cache.clone_empty()
        from neurobrix.core.state.kv_tier import clone_spill_policy
        clone_spill_policy(self.cache, cache)
        return KVBranch(cache, True, 0, 0)

    def clone_branch(self, src: "KVBranch") -> "KVBranch":
        """Clone a live KV branch and its populated pages (card and host spill) for beam search (`rearrange_kv_cache`), using nbxtensor public API."""
        self._sync_branch()
        dst = self.new_branch()
        length = src.cache.get_cache_len()
        if length > 0:
            spilled = int(getattr(src.cache, "spilled", 0) or 0)
            if spilled > 0:
                if dst.cache.host_spill is None:
                    raise RuntimeError(
                        f"ZERO FALLBACK: cloning a KV branch with {spilled} spilled positions into a cache without host_spill"
                    )
                pt = src.cache.page_tokens
                for layer_idx in range(src.cache.num_layers):
                    for kept in src.cache.host_spill.blocks(layer_idx, pt, stored=True):
                        k, v, ks, vs, kz, vz = (None if a is None else a[None] for a in kept)
                        dst.cache.host_spill.append(layer_idx, k, v, k_scales=ks, v_scales=vs, k_zps=kz, v_zps=vz)
                dst.cache.spilled = spilled
                dst.cache.length = spilled
            card_len = length - spilled
            if card_len > 0:
                pt = src.cache.page_tokens
                padded = ((card_len + pt - 1) // pt) * pt
                gather = src.cache.gather_card_pages if spilled > 0 else src.cache.gather_pages
                for layer_idx in range(src.cache.num_layers):
                    k = gather(layer_idx, "k", padded, src.cache.num_kv_heads, src.cache.dtype)
                    v = gather(layer_idx, "v", padded, src.cache.num_kv_heads, src.cache.dtype)
                    if padded > card_len:
                        k = k[:, :, :card_len, :].contiguous()
                        v = v[:, :, :card_len, :].contiguous()
                    dst.cache.prefill(layer_idx, k, v)
        dst.is_prefill = src.is_prefill
        dst.call_count = src.call_count
        dst.position_offset = src.position_offset
        return dst

    def use_branch(self, st: "KVBranch") -> None:
        self._sync_branch()
        self._branch = st
        self.cache = st.cache
        self._is_prefill = st.is_prefill
        self._call_count = st.call_count
        self._position_offset = st.position_offset

    def _sync_branch(self) -> None:
        b = getattr(self, "_branch", None)
        if b is not None:
            b.cache, b.is_prefill, b.call_count, b.position_offset = (
                self.cache, self._is_prefill, self._call_count, self._position_offset)

    def begin_forward_step(self, seq_len: int) -> bool:
        """Configure prefill / single-token decode / chunked prefill state; return True if decode step."""
        cur_len = int(self.cache.get_cache_len())
        if cur_len == 0:
            self._is_prefill = True
            self._whole_pages = False
            self._call_count = 0
            return False
        if seq_len == 1:
            self.set_decode_mode()
            self.update_position_offset()
            return True
        self.begin_chunk(cur_len, seq_len, whole_pages=True)
        return False

    def end_forward_step(self) -> None:
        """Clear transient chunked-prefill state after a forward pass."""
        self._whole_pages = False
        self._chunk_real = None
        self._chunk_start = 0
        self._chunk_masks = {}

    def evict_span(self, start: int, count: int, rotary=None) -> None:
        """Drop positions `[start, start + count)` from the paged KV cache, rotating later keys by `-count`."""
        self.cache.evict(start, count, rotary=_to_key_rotation(rotary))
        self._position_offset = self.cache.get_cache_len()
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}
        spans = getattr(self, "image_spans", ())
        if spans:
            s0, end = int(start), int(start) + int(count)
            self.image_spans = tuple(
                (a, b) if b <= s0 else (a - int(count), b - int(count))
                for a, b in spans
                if b <= s0 or a >= end
            )
        self._sync_branch()

    def _expanded_heads(self, q, k) -> bool:
        """Whether k carries the query heads (its KV heads repeated, GQA). The group size is learnt on the first
        call: query heads over KV heads when k arrives with the query heads, else 1."""
        if self._gqa_group_size == 0:
            if self._num_heads == 0:
                self._num_heads = q.shape[1]
            incoming = k.shape[1]
            expanded = incoming > self._num_kv_heads and incoming == self._num_heads
            self._gqa_group_size = self._num_heads // self._num_kv_heads if expanded else 1
        return self._gqa_group_size > 1 and k.shape[1] == self._num_heads

    def intercept(self, q, k, v, attn_mask=None, dropout_p=0.0,
                  is_causal=True, scale=None, layer_idx=-1,
                  k_pre_transposed=None, enable_gqa=None, contract_half=False):
        # `enable_gqa`: the graph's own SDPA kwarg (grouped keys); the interceptor groups keys by its
        # own ratio (`_gqa_group_size`), so the kwarg is accepted and carries nothing more here. `contract_half`: the
        # store width the DtypeEngine decided for this attention op (bound at compile), handed on to the library.
        """Intercept SDPA: update KV cache for decode, passthrough for prefill.

        Self-managed dtype (Phase 1 opt-in cleanup): Flash Attention works
        in fp16/bf16 not fp32, and the interceptor casts q/k/v internally
        to the cache dtype. The DtypeEngine wrap would either no-op
        (correct dtypes already) or create unwanted upcasts. Marked
        explicit on the bound method below.
        """
        from nbxtensor.memory import keys_seq_major, one_head_per_group
        from nbxtensor.nn.functional import scaled_dot_product_attention

        if layer_idx < 0:
            layer_idx = self._call_count % self.cache.num_layers
            self._call_count += 1

        # K in Q's [B, H, S, D] order: the graph's recorded layout decides (GraphExecutor._mark_sdpa_k_layout); the
        # shape decides only without a record, and the square case is refused rather than guessed.
        k = keys_seq_major(q, k, k_pre_transposed)

        # PREFILL: the whole prompt's attention, its K/V stored so the decode steps have their context.
        if self._is_prefill:
            # GQA: un-expand to KV heads for cache storage
            k_for_cache, v_for_cache = k, v
            if self._expanded_heads(q, k):
                k_for_cache = one_head_per_group(k, self._num_kv_heads, self._gqa_group_size)
                v_for_cache = one_head_per_group(v, self._num_kv_heads, self._gqa_group_size)

            if self._whole_pages:
                return self._prefill_over_pages(q, k, v, k_for_cache, v_for_cache,
                                                k_for_cache is not k, layer_idx, dropout_p, scale, attn_mask,
                                                contract_half=contract_half)

            mask = self._whole_prefill_mask(attn_mask, int(q.shape[2]), layer_idx, getattr(q, "_device_idx", 0))
            # Store in cache for decode: into the paged cache's pages, granted for the request
            self.cache.prefill(layer_idx, k_for_cache, v_for_cache)

            # Run SDPA with full Q/K/V (graph-expanded, not cache), aligned to cache dtype
            # (mirrors pytorch/core/runtime/graph/kv_cache_wrapper.py:375-379 and the
            # docstring above: Flash Attention works in fp16/bf16, not fp32).
            target_dtype = self.cache.dtype
            if q.nbx_dtype != target_dtype:
                q = q.to(target_dtype)
            if k.nbx_dtype != target_dtype:
                k = k.to(target_dtype)
            if v.nbx_dtype != target_dtype:
                v = v.to(target_dtype)
            return scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=dropout_p,
                is_causal=mask is None, scale=scale, k_pre_transposed=False, contract_half=contract_half)

        # GQA: un-expand K/V if needed
        if self._expanded_heads(q, k):
            k = one_head_per_group(k, self._num_kv_heads, self._gqa_group_size)
            v = one_head_per_group(v, self._num_kv_heads, self._gqa_group_size)

        # The paged cache: append at the device length, read through the block table (state engine step 2).
        # Each sequence reads its own length, so no pad mask exists. The graph's own decode mask covers only the
        # step's keys ([.., 1, 1] for one token) and is causal over them; what a row reads of the cached keys is the
        # layer's window, given to the paged read. Any other mask would constrain the cache and cannot be honoured:
        # refused by name, never dropped.
        if attn_mask is not None:
            self._require_step_mask(attn_mask, int(k.shape[2]), layer_idx)
        import math
        s = float(scale) if scale is not None else 1.0 / math.sqrt(int(q.shape[-1]))
        step = self.cache.decode_rows if self._rows > 1 else self.cache.decode
        return step(layer_idx, q, k, v, s, q_round=self.cache.dtype, window=self.mask_of(layer_idx)[0])

    def intercept_efficient(self, q, k, v, attn_bias=None, compute_log_sumexp=False,
                            dropout_p=0.0, is_causal=False, scale=None,
                            layer_idx=-1, k_pre_transposed=None, contract_half=False, **kwargs):
        """aten::_scaled_dot_product_efficient_attention / _cudnn_attention.

        Same KV-cache logic as intercept(), but these ATen variants insert a
        ``compute_log_sumexp`` bool at arg[4], shifting ``is_causal`` to arg[6]
        and making ``scale`` kwarg-only. Binding intercept()'s plain-SDPA
        signature directly to those args mis-reads scale (the positional
        is_causal lands in the scale slot AND a scale kwarg arrives ->
        "multiple values for 'scale'") and drops the causal flag. Remap
        explicitly. Mirrors the per-variant interceptors on the compiled side
        (pytorch/core/runtime/graph/kv_cache_wrapper.py).
        """
        return self.intercept(q, k, v, attn_mask=attn_bias, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, layer_idx=layer_idx,
                              k_pre_transposed=k_pre_transposed, contract_half=contract_half)

    def intercept_flash(self, q, k, v, dropout_p=0.0, is_causal=False,
                        return_debug_mask=False, scale=None, layer_idx=-1,
                        k_pre_transposed=None, contract_half=False, **kwargs):
        """aten::_scaled_dot_product_flash_attention - is_causal at arg[4], no
        attn_bias, ``scale`` kwarg-only. Remap to intercept()."""
        return self.intercept(q, k, v, attn_mask=None, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, layer_idx=layer_idx,
                              k_pre_transposed=k_pre_transposed, contract_half=contract_half)

    def reset(self):
        self.cache.clear()
        self.image_spans = ()
        self._is_prefill = True
        self._call_count = 0
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    def end_request(self) -> None:
        """The request ends and its positions stay in the cache (a serving session's, core/state/kv_session.py): the
        per-request state resets, the cache is kept."""
        self.image_spans = ()
        self._is_prefill = True
        self._call_count = 0
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    def set_decode_mode(self):
        """Mirror of core kv_cache_wrapper.set_decode_mode: the first decode step's positional offset is the
        cache's length after the prefill (it stayed 0 here: openaudio's first cached token on the Triton engine
        was rotated at position 0, 2026-10-19)."""
        self._is_prefill = False
        self._call_count = 0
        self._position_offset = self.get_cache_len()
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    def update_position_offset(self):
        """Called before each decode step. Resets per-step call counter and
        captures the current cache length as the absolute RoPE position offset
        (mirror of core kv_cache_wrapper.update_position_offset)."""
        self._call_count = 0
        if not self._is_prefill:
            self._position_offset = self.get_cache_len()

    def intercept_position_slice(self, table, dim=0, start=0, end=None, step=1):
        """Mirror of core kv_cache_wrapper.intercept_position_slice: the rows
        [0, seq_len) of a positional table, shifted by the cache length at
        decode. R33-pure: an NBXTensor narrow (a view)."""
        if self._is_prefill and self._chunk_start > 0 and end is not None:
            # a prefill chunk at a cached length: its rows' positions, read on the host (a prefill is never replayed)
            return table.narrow(int(dim), self._chunk_start + int(start), int(end - start))
        if self._is_prefill or end is None:
            return table.narrow(int(dim), int(start), int(end - start) if end is not None else table.shape[int(dim)] - int(start))
        if self._position_offset >= 0:
            pos = self._device_positions(int(start), int(end))
            if pos is not None:         # the rows gathered at the device's own length: a replayed step reads the live one
                import nbxtensor as nt
                return nt.index_select(table, int(dim), pos)
        if self._position_offset <= 0:
            return table.narrow(int(dim), int(start), int(end - start))
        cache_len = self._position_offset
        return table.narrow(int(dim), cache_len + int(start), int(end - start))

    def _device_len(self) -> bool:
        lens = getattr(self.cache, "lens", None)
        return bool(lens) and lens[0] is not None and getattr(self.cache, "batch", 1) == 1

    def _device_positions(self, start: int, end: int):
        """[len + start, len + end) on the device, `len` the cache's device length of its first layer (before this step
        appends), or None without one: a launch reads the position instead of baking it, so a replayed step is exact."""
        if not self._device_len():
            return None
        lens = self.cache.lens
        import nbxtensor as nt
        from nbxtensor import DType
        ar = nt.arange(start, end, dtype=DType.int64)
        return nt.add(ar, lens[0].to(DType.int64))

    def intercept_position_cumsum(self, x, dim=0, dtype=None):
        """Mirror of core kv_cache_wrapper.intercept_position_cumsum: the positions a decoder counts
        over its own sequence, the cache's length added at decode. R33-pure: the cumsum and add
        doors of the tensor library."""
        import nbxtensor as nt
        out = nt.cumsum(x, int(dim), dtype=dtype)
        if self._is_prefill and self._chunk_start > 0:
            return nt.add(out, self._chunk_start)   # a prefill chunk at a cached length
        if self._is_prefill:
            return out
        if self._position_offset >= 0 and self._device_len():
            return nt.add(out, self.cache.lens[0].to(out.dtype))   # the device length, read by the launch
        if self._position_offset <= 0:
            return out
        return nt.add(out, self._position_offset)

    def intercept_arange(self, *args, **kwargs):
        """Intercept aten::arange to fix RoPE positions during decode.

        For RoPE models with NO position_ids input (orpheus), positions come
        from an internal aten::arange(0, seq_len). At decode seq_len=1 so the
        graph emits arange(0, 1) = [0] - every decoded token is RoPE-encoded at
        position 0, the KV cache fills with mis-rotated keys, and generation
        degrades into a non-terminating ramble. Shift the window START to
        cache_len so it yields [cache_len, ..., cache_len+seq_len-1], i.e. the
        token's true absolute position, while keeping the output SIZE (symbolic
        shape) unchanged. Exact mirror of
        pytorch/core/runtime/graph/kv_cache_wrapper.py:intercept_arange - the missing
        R30 half that left triton-compiled decode broken while the op-by-op
        triton-sequential oracle (full-context recompute, correct arange) passed.
        R33-pure: returns NBXTensor through the library's public aten::arange handler.
        """
        from neurobrix.triton.kernels.classification import kernel_for
        _create_arange = kernel_for("aten::arange")
        if self._is_prefill and self._chunk_start > 0 and args and all(isinstance(a, (int, float)) for a in args[:2]) \
                and len(args) <= 2:
            # a prefill chunk at a cached length: the window shifted by it on the host (a prefill is never replayed)
            c = self._chunk_start
            return (_create_arange(c, c + args[0], **kwargs) if len(args) == 1
                    else _create_arange(c + args[0], c + args[1], **kwargs))
        if self._is_prefill:
            return _create_arange(*args, **kwargs)
        cache_len = self._position_offset
        if (cache_len >= 0 and args and all(isinstance(a, int) for a in args[:2])
                and len(args) <= 2 and not kwargs.get("step")):
            pos = self._device_positions(0, args[0]) if len(args) == 1 else self._device_positions(args[0], args[1])
            if pos is not None:
                dt = kwargs.get("dtype")
                return pos if dt is None or dt == pos.nbx_dtype else pos.to(dt)
        if cache_len > 0 and args and isinstance(args[0], (int, float)):
            # arange(end)        → [cache_len, cache_len+end)
            # arange(start, end) → [cache_len+start, cache_len+end)
            if len(args) == 1:
                return _create_arange(cache_len, cache_len + args[0], **kwargs)
            if isinstance(args[1], (int, float)):
                start, end = args[0], args[1]
                return _create_arange(cache_len + start, cache_len + end,
                                      *args[2:], **kwargs)
        return _create_arange(*args, **kwargs)

    def get_cache_len(self) -> int:
        """The cache's current length (the cache answers; every cache implements the protocol)."""
        return self.cache.get_cache_len()

    # ------------------------------------------------------------------
    # Replay registration contract (P-REPLAY-KV-DECODE) - the refined
    # interceptor guard: a sequence whose interceptors ALL implement
    # this contract becomes replay-eligible, with the interceptor state
    # entering the bucket signature. Three methods:
    #   replay_signature(funcs) -> hashable | None (None = not eligible
    #       under the CURRENT state; refused for this run only)
    #   replay_advance()  - after each replayed run: mirror the state
    #       the replayed launches advanced device-side onto the host
    #       authority (current_len drives position_ids and bucket math)
    #   replay_restore()  - before the verify pass's normal re-run:
    #       undo the replayed pass's non-idempotent device writes (the
    #       position-counter increments; k/v/mask writes are idempotent
    #       - same bytes at the same positions on identical inputs)
    # ------------------------------------------------------------------

    def replay_signature(self, registered_funcs):
        """Signature contribution, or None while ineligible.

        Eligible = decode mode, B3 bucketed path active, every layer on
        the constant-tuple append kernel (batch 1, device counter and
        mask live). The position interceptors (arange, table slice, count) read the cache's device length
        (`_device_positions`), so a replayed step is at its true position; a cache without a device length bakes the
        host scalar and refuses (whisper-large's decoder: its table slice baked one step's rows, the plan was rejected at
        verify; read on the device it replays, 216 -> 57 ms a token on a V100, the same transcript, 2026-11-06)."""
        import os
        position_funcs = (TritonAttentionInterceptor.intercept_arange, TritonAttentionInterceptor.intercept_position_slice,
                          TritonAttentionInterceptor.intercept_position_cumsum)
        if self._is_prefill:
            return None
        if any(getattr(f, "__func__", None) in position_funcs for f in registered_funcs) and not self._device_len():
            return None       # positions only on the host: a recorded step would bake one
        bucket = int(os.environ.get("NBX_KV_BUCKET", "256"))
        return self.cache.replay_key(bucket, self._rows) if self._rows > 1 else self.cache.replay_key(bucket)

    def skip_positions(self, n: int) -> None:
        """A census shadow skips `n` positions of the decode at once (triton/census.py::pace):
        every layer's counter moves as if `n` tokens had been written. Never on a live run -
        the caller asks the shadow first; here the counters simply move."""
        self.cache.skip_positions(n)

    def replay_advance(self, before, after):
        """Mirror on the host what the recorded run moved between its marks (`replay_host_mark`): the cache's positions
        (one when the run held the last layer's decode, none for a piece before it) and the attention calls counted
        for the layer numbers (a piece's own)."""
        for _ in range(after[0] - before[0]):
            self.cache.replay_advance()
        self._call_count += after[1] - before[1]

    def replay_host_mark(self):
        """The host state a replayed run must mirror (`replay._advance_what_the_recording_moved`): the cache's host
        length and the attention calls counted this step (they number the layers)."""
        return (self.cache.replay_host_mark(), self._call_count)

    def replay_restore(self):
        """Rewind the device counters to the host authority so the
        verify pass's normal re-run appends at the same position the
        replayed pass wrote (identical inputs -> idempotent k/v/mask
        writes; only the counter increment needs undoing)."""
        self.cache.replay_restore()

    def replay_lens_snapshot(self):
        """The cache's own per-layer device lengths, for a tail replay's exact rewind (`replay.maybe_run`); the
        cache must provide it - a cache without one makes the tail decline."""
        return self.cache.replay_lens_snapshot()

    def replay_lens_restore(self, snap):
        self.cache.replay_lens_restore(snap)


# Phase 1 opt-in cleanup: mark the interceptor's underlying function
# as self-managing dtype. TritonSequence._compile_op walks
# func.__func__ for bound methods to pick up this flag.
TritonAttentionInterceptor.intercept.self_manages_dtype = True  # type: ignore[attr-defined]
TritonAttentionInterceptor.intercept_efficient.self_manages_dtype = True  # type: ignore[attr-defined]
TritonAttentionInterceptor.intercept_flash.self_manages_dtype = True  # type: ignore[attr-defined]
