"""
The compiled engine's KV attention interceptor over the state engine's paged cache (step 2).

The cache is core/runtime/graph/paged_kv_cache.PagedKVCache: per-layer pools of fixed pages on the device that layer's
attention runs on (LOCALITY: a model split across cards keeps each layer's state on its card), granted as sequences
grow, the sequence's K / V gathered through the page tables into what the attention reads.

STRATEGY COMPATIBILITY:
- Single GPU: All cache on cuda:0
- FGP (Fine-Grained Pipeline): Cache follows layer weights
- TP (Tensor Parallel): Each GPU stores its portion of KV heads
- PP (Pipeline Parallel): Each stage has its own cache
- Zero3: Similar to FGP, follows weight placement

ZERO HARDCODE: All config values from defaults.json lm_config.
ZERO FALLBACK: Missing layer_idx annotation = explicit error.
"""

from dataclasses import dataclass
import math
import weakref
from typing import Callable, Dict, Optional, Tuple
import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.dtype.config import get_torch_dtype
from neurobrix.core.runtime.decode_rows import DecodeRows
from neurobrix.core.runtime.kv_mask_facts import DecoderMasks, reads_every_key, refuse_a_missing_mask
from neurobrix.pytorch.core.runtime.graph.attention_mask import (
    causal_at_end, readable_keys, require_causal_frozen_mask, require_declared_mask, whole_spans)

#: the op types the wrapper runs itself, each by its method (`KVCacheAttentionWrapper.get_interceptors`): the attention
#: that reads and grows the cache, and the positions. The planner reads the same table for the ops a captured decode
#: step runs eagerly (pytorch/prism/sequence_graph_reserve.py).
INTERCEPTED_OPS = {
    "aten::scaled_dot_product_attention": "intercept_attention",
    "aten::_scaled_dot_product_efficient_attention": "intercept_efficient_attention",
    "aten::_scaled_dot_product_flash_attention": "intercept_attention",
    "aten::_scaled_dot_product_flash_attention_for_cpu": "intercept_flash_attention_for_cpu",
    "aten::_scaled_dot_product_cudnn_attention": "intercept_attention",
    "aten::arange": "intercept_arange",
}


@dataclass
class KVCacheConfig:
    """
    KV Cache configuration from defaults.json lm_config section.

    NOTE: No device parameter - device is determined per-layer at runtime
    based on the incoming q tensor's device (lazy allocation).

    All values MUST be present - ZERO FALLBACK.
    Supports asymmetric K/V dimensions (MLA: k=192, v=128).
    """
    num_layers: int
    num_kv_heads: int
    k_head_dim: int
    v_head_dim: int
    max_cache_len: int
    dtype: str                  # Dtype string - converted to torch.dtype at allocation boundaries
    initial_cache_len: int = 0  # Initial buffer size (0 = allocate at max, on-demand growth)
    ceiling_is_window: bool = False  # True when max_cache_len is the MODEL's context window (prompt-aware sizing) - the overflow message names the right authority
    page_tokens: int = 0             # positions per state page (core/state/price.paged_cache_params); the paged cache
    async_release: bool = False      # the vendor file's memory.async_release (read with page_tokens, never assumed)
    kv_quant: str = "none"           # KV cache quantization mode (none|int8|fp8|int4_asymmetric)
    layer_k_dims: Tuple[int, ...] = ()  # per-layer K head widths declared in topology.json (empty = uniform k_head_dim)
    layer_v_dims: Tuple[int, ...] = ()  # per-layer V head widths declared in topology.json (empty = uniform v_head_dim)

    @property
    def head_dim(self) -> int:
        """Backward compat for code that reads .head_dim"""
        return self.k_head_dim


class KVBranch:
    """One decode context's state on the attention wrapper (R30 mirror of
    triton/kv_cache.KVBranch): its cache and the prefill / call / position
    bookkeeping, swapped by KVCacheAttentionWrapper.use_branch."""
    __slots__ = ("cache", "is_prefill", "call_count", "position_offset", "decode_actual_seq_len")

    def __init__(self, cache, is_prefill: bool, call_count: int, position_offset: int, decode_actual_seq_len=None):
        self.cache = cache
        self.is_prefill = is_prefill
        self.call_count = call_count
        self.position_offset = position_offset
        self.decode_actual_seq_len = decode_actual_seq_len


def _partial(qg, k, v, sc: float, allowed):
    """(acc, m, l) of query rows qg [H_kv, n, D] over keys k / v [H_kv, P, D] (fp32): the unnormalised attention, each
    row's maximum score (-inf: no key) and the sum of its exponentials. ONE score matrix alive: scaled, masked
    (`allowed` [n, P] bool, None: every key) and exponentiated in place."""
    s = torch.matmul(qg, k.transpose(1, 2))
    s.mul_(sc)
    if allowed is not None:
        s.masked_fill_(~allowed, float("-inf"))
    m = s.amax(dim=2)
    s.sub_(m.masked_fill(torch.isneginf(m), 0.0)[..., None]).exp_()
    return torch.matmul(s, v), m, s.sum(dim=2)


def _merge_partials(a, b):
    """Two partials of the same rows over disjoint keys as one (log-sum-exp); `a` None: `b`. A row with no key in
    a part (its sum 0) weighs nothing."""
    if a is None:
        return b
    (acc, m, s1), (acc2, m2, s2) = a, b
    mn = torch.maximum(m, m2)
    c1 = torch.where(s1 > 0, torch.exp(m - mn), torch.zeros_like(s1))
    c2 = torch.where(s2 > 0, torch.exp(m2 - mn), torch.zeros_like(s2))
    return acc * c1[..., None] + acc2 * c2[..., None], mn, s1 * c1 + s2 * c2


class KVCacheAttentionWrapper(DecodeRows, DecoderMasks):
    """
    Intercepts scaled_dot_product_attention for KV cache injection.

    DISTRIBUTED ARCHITECTURE:
    - Uses the paged cache (per-layer pools on each layer's device) for multi-GPU support
    - Device determined from incoming q tensor (lazy allocation)
    - Works automatically with FGP, TP, PP, Single GPU

    The built graph contains attention(Q, K, V) WITHOUT cache context.
    This wrapper:
    1. Reads layer_idx from op annotation (preferred) OR uses call counter (fallback)
    2. Concatenates incoming K/V with cached values
    3. Updates cache
    4. Calls attention with full context
    """

    # no prefill chunk under way until `begin_chunk` (an instance built without __init__ reads these)
    _chunk_start = 0
    _chunk_real = None
    _whole_pages = False

    def __init__(self, config: KVCacheConfig, num_heads: int = 0, masks=()):
        """
        Initialize wrapper with distributed cache.

        Args:
            config: KVCacheConfig (no device - determined lazily per-layer)
            num_heads: Total number of query heads (for GQA un-expand/re-expand).
                       If 0, auto-detected from first Q tensor.
            masks: each layer's read pattern (`kv_mask_facts.layer_masks`); none: every layer causal over every key.
        """
        self.config = config
        self.masks = tuple(masks)
        self.cache = self._new_cache()
        self._is_prefill = True
        self._call_count = 0
        self._num_layers = config.num_layers
        self._num_kv_heads = config.num_kv_heads
        self._num_heads = num_heads  # 0 = auto-detect from Q
        self.spill_scores_bytes: Optional[int] = None   # the plan's fp32 scores a spilled prefill chunk may write at once
        self._gqa_group_size = 0  # 0 = not yet computed
        self._position_offset = 0
        # During decode, K/V may be padded (e.g., [B, heads, 64, dim] instead of [B, heads, 1, dim])
        # This tracks the ACTUAL number of tokens to cache (not the padded length)
        self._decode_actual_seq_len: Optional[int] = None
        # The prefill chunk under way (`begin_chunk`, R30 mirror of triton/kv_cache.py): its first position, its real
        # rows, and whether it attends over the cache's keys gathered as whole pages.
        self._chunk_start = 0
        self._chunk_real: Optional[int] = None
        self._whole_pages = False
        self._chunk_masks: Dict = {}

    def begin_chunk(self, start: int, real: int, whole_pages: bool) -> None:
        """The next prefill run is one chunk: positions start .. start+rows-1 of which `real` are the request's, the
        rest pad a planned chunk. `whole_pages`: its attention reads every cached key as whole pages
        (docs/design/prism_kv.md §5bis). The cache must hold exactly `start` positions."""
        if self.cache.get_seq_len() != int(start):
            raise RuntimeError(f"ZERO FALLBACK: a prefill chunk at position {start} over a cache of "
                               f"{self.cache.get_seq_len()} positions")
        self._is_prefill = True
        self._call_count = 0
        self._position_offset = int(start)
        self._chunk_start = int(start)
        self._chunk_real = int(real)
        self._whole_pages = bool(whole_pages)
        self._chunk_masks = {}
        self._decode_actual_seq_len = None

    def end_request(self) -> None:
        """The request ends and its positions stay in the cache (a serving session's, core/state/kv_session.py): the
        per-request state resets, the cache is kept."""
        self.image_spans = ()
        self._is_prefill = True
        self._call_count = 0
        self._position_offset = 0
        self._decode_actual_seq_len = None
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    # ── decode branches (R30 mirror of triton/kv_cache.KVBranch) ─────────
    def branch_state(self) -> "KVBranch":
        self._sync_branch()
        if getattr(self, "_branch", None) is None:
            self._branch = KVBranch(self.cache, self._is_prefill, self._call_count, self._position_offset,
                                    getattr(self, "_decode_actual_seq_len", None))
        return self._branch

    def _new_cache(self):
        """The state engine's paged cache (step 2) over the plan's cache: its page size is derived by the factory from
        the vendor file and carried by the config. A config without one is refused by name."""
        if not self.config.page_tokens:
            raise RuntimeError("ZERO FALLBACK: the KV cache config carries no page size - the factory derives it "
                               "(core/state/price.paged_cache_params) from the executing card's vendor file")
        from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
        return PagedKVCache(self.config, self.config.page_tokens, self.config.async_release)

    def new_branch(self) -> "KVBranch":
        cache = self._new_cache()
        from neurobrix.core.state.kv_tier import clone_spill_policy
        clone_spill_policy(self.cache, cache)
        return KVBranch(cache, True, 0, 0, None)

    def clone_branch(self, src: "KVBranch") -> "KVBranch":
        """Clone a live KV branch and its populated pages (card and host spill) for beam search (`rearrange_kv_cache`)."""
        self._sync_branch()
        dst = self.new_branch()
        if hasattr(dst.cache, "copy_from"):
            dst.cache.copy_from(src.cache)
        else:
            length = src.cache.get_seq_len()
            if length > 0:
                for layer_idx in range(self.config.num_layers):
                    k, v = src.cache.get_cache(layer_idx)
                    dst.cache.update(layer_idx, k.clone(), v.clone())
        dst.is_prefill = src.is_prefill
        dst.call_count = src.call_count
        dst.position_offset = src.position_offset
        dst.decode_actual_seq_len = src.decode_actual_seq_len
        return dst

    def use_branch(self, st: "KVBranch") -> None:
        self._sync_branch()
        self._branch = st
        self.cache = st.cache
        self._is_prefill = st.is_prefill
        self._call_count = st.call_count
        self._position_offset = st.position_offset
        self._decode_actual_seq_len = st.decode_actual_seq_len

    def _sync_branch(self) -> None:
        b = getattr(self, "_branch", None)
        if b is not None:
            b.cache, b.is_prefill, b.call_count, b.position_offset = (
                self.cache, self._is_prefill, self._call_count, self._position_offset)
            b.decode_actual_seq_len = getattr(self, "_decode_actual_seq_len", None)

    def begin_forward_step(self, seq_len: int) -> bool:
        """Configure prefill / single-token decode / chunked prefill state; return True if decode step."""
        cur_len = int(self.cache.get_seq_len())
        if cur_len == 0:
            self._is_prefill = True
            self._whole_pages = False
            self._call_count = 0
            self._position_offset = 0
            return False
        if seq_len == 1:
            self.set_decode_mode(actual_seq_len=1)
            self.update_position_offset()
            return True
        self.begin_chunk(cur_len, seq_len, whole_pages=True)
        return False

    def end_forward_step(self) -> None:
        """Clear transient chunked-prefill and decode-step state after a forward pass."""
        self._whole_pages = False
        self._chunk_real = None
        self._chunk_start = 0
        self._chunk_masks = {}
        self._decode_actual_seq_len = None

    def evict_span(self, start: int, count: int, rotary=None) -> None:
        """Drop positions `[start, start + count)` from the KV cache, rotating later keys by `-count`."""
        self.cache.evict(start, count, rotary=rotary)
        self._position_offset = self.cache.get_seq_len()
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

    def intercept_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = True,
        scale: Optional[float] = None,
        layer_idx: int = -1,
        k_pre_transposed: Optional[bool] = None,
        v_pre_transposed: Optional[bool] = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        """
        Intercept SDPA for KV cache injection.
        `enable_gqa` is the graph's own SDPA kwarg (a decoder built with grouped keys, chatterbox's
        t3 backbone, 2026-10-18): the cache keeps the key-value heads unexpanded and re-expands them
        for the call, so the final SDPA names it only when its keys still carry fewer heads than q.

        DEVICE LOCALITY: Cache is allocated on k.device automatically.
        This ensures FGP/TP compatibility without explicit device management.

        Args:
            q: Query [batch, heads, seq_q, head_dim]
            k: Key [batch, kv_heads, seq_k, head_dim]
            v: Value [batch, kv_heads, seq_v, head_dim]
            attn_mask: Optional attention mask
            dropout_p: Dropout probability (0 for inference)
            is_causal: Whether to use causal masking
            scale: Optional attention scale
            layer_idx: Layer index from graph.json annotation (-1 = use call counter)

        Returns:
            attention output [batch, heads, seq_q, head_dim]
        """
        # K/V may arrive transposed [B,H,D,S] from pattern-reassembled SDPA;
        # SDPA and KV cache expect [B,H,S,D].
        #
        # The graph is the authority (GraphExecutor._mark_sdpa_k_layout,
        # bound onto this interceptor by CompiledSequence._compile_op). The
        # shape test kept below for callers that carry no recorded layout
        # cannot decide the square case - at seq_len == head_dim both layouts
        # have the same shape - and deciding it wrongly ran attention with
        # K's axes crossed (measured 2026-09-07: TinyLlama at a 64-token
        # prompt, argmax 29892 at 6.41 against the float64 oracle's 3864 at
        # 22.36). It refuses there rather than guess.
        if k.ndim == 4 and q.ndim == 4:
            if k_pre_transposed is not None:
                if k_pre_transposed:
                    k = k.transpose(-2, -1)
            elif (k.shape[-1] == q.shape[-1]
                    and k.shape[-2] == q.shape[-2] == q.shape[-1]):
                raise RuntimeError(
                    f"KV interceptor: K is square {tuple(k.shape)} with "
                    f"seq_len == head_dim and no layout was recorded for this "
                    f"op. Refusing to guess.")
            elif (k.shape[-1] != q.shape[-1] and k.shape[-2] == q.shape[-1]):
                k = k.transpose(-2, -1)
        if v.ndim == 4 and q.ndim == 4:
            if v_pre_transposed is not None:
                if v_pre_transposed:
                    v = v.transpose(-2, -1)
            elif (v.shape[-1] == q.shape[-1]
                    and v.shape[-2] == q.shape[-2] == q.shape[-1]):
                raise RuntimeError(
                    f"KV interceptor: V is square {tuple(v.shape)} with "
                    f"seq_len == head_dim and no layout was recorded for this "
                    f"op. Refusing to guess.")
            elif (v.shape[-1] != q.shape[-1] and v.shape[-2] == q.shape[-1]):
                v = v.transpose(-2, -1)

        # Slice attention mask to match runtime sequence length
        if attn_mask is not None:
            seq_q, seq_k = q.shape[2], k.shape[2]
            if attn_mask.shape[-2] > seq_q or attn_mask.shape[-1] > seq_k:
                attn_mask = attn_mask[..., :seq_q, :seq_k].contiguous()

        # Resolve layer_idx: explicit annotation OR call counter fallback
        if layer_idx < 0:
            layer_idx = self._call_count % self._num_layers
            self._call_count += 1

        # During decode with padding, slice K/V to only cache real tokens
        # E.g., if K is [B, heads, 64, dim] but actual_seq_len=1, slice to [B, heads, 1, dim]
        if not self._is_prefill and self._decode_actual_seq_len is not None:
            actual_len = self._decode_actual_seq_len
            k = k[:, :, :actual_len, :]
            v = v[:, :, :actual_len, :]

        # GQA: The built graph may expand K/V from num_kv_heads to num_heads
        # via aten::expand before SDPA. Cache stores at num_kv_heads to save memory.
        # Un-expand before caching, re-expand after retrieval.
        incoming_heads = k.shape[1]
        if self._gqa_group_size == 0:
            # Auto-detect GQA on first call
            if self._num_heads == 0:
                self._num_heads = q.shape[1]
            if incoming_heads > self._num_kv_heads and incoming_heads == self._num_heads:
                self._gqa_group_size = self._num_heads // self._num_kv_heads
            else:
                self._gqa_group_size = 1  # MHA or no expansion in graph

        if self._gqa_group_size > 1 and incoming_heads == self._num_heads:
            # Un-expand: [B, num_heads, S, D] → [B, num_kv_heads, group, S, D] → take [:, :, 0]
            batch, _, seq_len, head_dim = k.shape
            k = k.view(batch, self._num_kv_heads, self._gqa_group_size, seq_len, head_dim)[:, :, 0]
            v = v.view(batch, self._num_kv_heads, self._gqa_group_size, seq_len, v.shape[-1])[:, :, 0]

        if self._is_prefill and self._whole_pages:
            return self._prefill_over_pages(q, k, v, attn_mask, dropout_p, scale, layer_idx)

        if not self._is_prefill:
            # The paged cache: append at the layer's length, attend over the sequence's positions (the Triton
            # twin's decode branch, triton/kv_cache.py). The graph's own decode mask, cut above to the step's keys,
            # covers only the new positions: what each row reads of the cached ones is the layer's declared window,
            # which the cache's decode applies - so the mask is read by its content and only the causal pattern passes
            # (a padding row, a shorter window, a bias would constrain the cache and cannot be honoured: refused by
            # name, never dropped). An image read both ways is all before the step, so it opens nothing here.
            if attn_mask is not None:
                require_causal_frozen_mask(attn_mask, int(q.shape[2]), self.cache.lens.get(layer_idx, 0) + int(k.shape[2]),
                                           f"KV interceptor (layer {layer_idx}, decode)", align_lengths=False)
            sc = float(scale) if scale is not None else 1.0 / math.sqrt(int(q.shape[-1]))
            step = self.cache.decode_rows if self._rows > 1 else self.cache.decode
            return step(layer_idx, q, k, v, sc, q_round=get_torch_dtype(self.config.dtype),
                        window=self.mask_of(layer_idx)[0])

        # Update cache (lazy allocation on k's device)
        k_full, v_full = self.cache.update(layer_idx, k, v)

        # A stale mask gives way to causal masking; a mask over the whole prompt is handed on.
        attn_mask, mask_dropped = self._prefill_mask(attn_mask, int(q.shape[2]), int(k_full.shape[2]), layer_idx, k_full.dtype)

        # Determine causal masking (prefill: a decode step attends in the cache above)
        # Prefill with a dropped mask: causal masking replaces it. Pattern-reassembled
        # SDPA may have is_causal=False (it expected an explicit mask), but with the
        # mask dropped causal masking is what prevents future-token leakage.
        use_causal = mask_dropped or is_causal
        # A causal prefill whose queries follow cached keys reads them bottom-right
        # (attention_mask.causal_at_end); torch's flag alone aligns top-left.
        if use_causal and attn_mask is None:
            attn_mask, use_causal = causal_at_end(int(q.shape[2]), int(k_full.shape[2]), q.device)

        # Align SDPA inputs to the KV cache dtype (set by Prism plan at allocation).
        # When bf16→fp16 on V100, query may arrive fp32 from graph intermediates
        # while KV cache stores fp16. Cast q DOWN so SDPA runs entirely in the
        # Prism-resolved dtype and its output propagates fp16 downstream.
        cache_dtype = k_full.dtype  # KV cache dtype = Prism plan dtype
        if q.dtype != cache_dtype:
            q = q.to(cache_dtype)
        if attn_mask is not None and attn_mask.dtype != cache_dtype and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(cache_dtype)

        # Fix broadcast-scalar masks for SDPA efficient attention kernel.
        # MLA models (DeepSeek-V2) produce masks shaped [B, heads, q_len, 1].
        # The efficient attention kernel requires the last dim to be contiguous,
        # but broadcast (stride=0) violates this. Expand + contiguous fixes it.
        # Image-family masks (Janus) already have correct kv_len → unchanged.
        kv_len = k_full.shape[2]
        if attn_mask is not None and attn_mask.dim() == 4 and attn_mask.shape[-1] < kv_len:
            attn_mask = attn_mask.expand(-1, -1, -1, kv_len).contiguous()

        # Call SDPA with full cached context.
        # Triton mode: Dao-AILab Flash Attention kernel. Native: PyTorch F.sdpa.
        return F.scaled_dot_product_attention(
            q, k_full, v_full,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=use_causal,
            scale=scale,
            **({"enable_gqa": True} if k_full.shape[1] != q.shape[1] else {}),
        )

    def _prefill_mask(self, attn_mask, rows: int, kv_seq: int, layer_idx: int, dtype=None):
        """(the mask the prefill's attention reads, whether the graph's own was dropped for the causal flag). The
        cached keys grow past the graph's static mask dimensions: such a mask is dropped, and only the exact causal
        pattern may be. When two-way image `spans` apply and the graph carries the causal+window mask without `spans`,
        the cached additive `readable_keys` mask with `spans` replaces it for SDPA."""
        window, spans = self.mask_of(layer_idx)
        covers = attn_mask is not None and int(attn_mask.shape[-1]) == kv_seq
        if covers:
            active_spans = whole_spans(spans, 0, rows)
            has_spans = self._require_declared(attn_mask, rows, layer_idx, "prefill", window, active_spans, 0)
            if active_spans and not has_spans:
                mask_dtype = dtype if dtype is not None else (
                    attn_mask.dtype if attn_mask.dtype != torch.bool else torch.float32)
                return self._chunk_mask(attn_mask.device, mask_dtype, 0, rows, kv_seq, window, active_spans), False
            return attn_mask, False
        if not reads_every_key(window, spans, kv_seq):
            refuse_a_missing_mask(f"KV interceptor (layer {layer_idx}, prefill)", window, spans, kv_seq)
        if attn_mask is None:
            return None, False
        # The mask's content decides, never its shape alone: only the exact causal pattern has a defined extension
        # (the causal flag with equal query and key lengths). Anything else - padding, a window, a bias - is refused
        # by name (attention_mask.require_causal_frozen_mask).
        require_causal_frozen_mask(attn_mask, rows, kv_seq, f"KV interceptor (layer {layer_idx}, prefill)",
                                   align_lengths=True)
        return None, True

    def _require_declared(self, mask, rows: int, layer_idx: int, phase: str, window, spans, start: int) -> bool:
        """`require_declared_mask`, read once for a mask object several layers share in one prefill.
        Returns True when `mask` already matches `(window, spans)` (or `spans` is empty), False when `spans` is
        non-empty and `mask` matches the graph's causal+window pattern `(window, ())` without two-way image spans."""
        held = self._chunk_masks.get(("graph_mask", id(mask), window, spans))
        if held is not None and held() is mask:
            return True
        if spans:
            held_base = self._chunk_masks.get(("graph_mask", id(mask), window, ()))
            if held_base is not None and held_base() is mask:
                return False
        where = f"KV interceptor (layer {layer_idx}, {phase})"
        try:
            require_declared_mask(mask, rows, where, window, spans, start)
        except RuntimeError as err:
            if not spans:
                raise
            try:
                require_declared_mask(mask, rows, where, window, (), start)
            except RuntimeError:
                raise err from None
            self._chunk_masks[("graph_mask", id(mask), window, ())] = weakref.ref(mask)
            return False
        self._chunk_masks[("graph_mask", id(mask), window, spans)] = weakref.ref(mask)
        return True

    def _prefill_over_pages(self, q, k, v, attn_mask, dropout_p, scale, layer_idx: int) -> torch.Tensor:
        """A prefill chunk's attention over the session's keys gathered as WHOLE PAGES (R30 mirror of the Triton
        interceptor's): the chunk's K/V (its KV heads) appended to the pages, every cached key read back from them in
        the cache's dtype, the key length rounded up to whole pages, an explicit 0/-inf mask (causal at the cached
        length, the keys past the true end masked). A graph mask is replaced only when it is the causal pattern."""
        start = self.cache.lens.get(layer_idx, 0)    # the positions this layer holds before the chunk appends
        rows = int(q.shape[2])
        window, spans = self.mask_of(layer_idx)
        spans = whole_spans(spans, start, rows)
        if attn_mask is not None:
            self._require_declared(attn_mask, rows, layer_idx, "prefill chunk", window, spans, start)
        self.cache.update(layer_idx, k, v, real=self._chunk_real)
        if self.cache.spilled:
            return self._prefill_over_spill(q, layer_idx, start, rows, scale, window, spans)
        tpp = self.cache.page_tokens
        k_full, v_full = self.cache.whole_pages(layer_idx, -(-(start + rows) // tpp) * tpp)
        return self._attend_per_query_group(q.to(k_full.dtype), k_full, v_full, start, dropout_p, scale, window, spans)

    def _attend_per_query_group(self, q, k_full, v_full, start: int, dropout_p, scale, window=None,
                                spans=()) -> torch.Tensor:
        """q [1, H, rows, D] at cached position `start` over k_full / v_full [1, H_kv, keys, D], causal (under the
        layer's `window` and two-way `spans` when it declares them): ONE attention
        per query group of a KV head over the chunk's whole rows, K / V as the KV heads - never repeated for every
        query head (groups x the cached keys, about 1 GB at a V100's reach, was copied at every layer of every pass).
        Its dense [rows, keys] mask is the session chunk's priced reserve (`price.session_chunk_attention_bytes`).
        Measured against cutting the rows too (one page at a time, 256 calls a layer): 141.9 s against 44.2 s for a
        19 931-token turn of Qwen3-Coder-30B-A3B on two V100-32GB (2026-11-10) - the calls cost, the rows stay whole."""
        rows, heads, kv_heads = int(q.shape[2]), int(q.shape[1]), int(k_full.shape[1])
        groups = heads // kv_heads
        mask = self._chunk_mask(q.device, q.dtype, start, rows, int(k_full.shape[2]), window, spans)
        qg = q.reshape(1, kv_heads, groups, rows, int(q.shape[3]))          # query head h = kv head * groups + g
        got = [F.scaled_dot_product_attention(qg[:, :, g], k_full, v_full, attn_mask=mask, dropout_p=dropout_p,
                                              is_causal=False, scale=scale) for g in range(groups)]
        return torch.stack(got, dim=2).reshape(1, heads, rows, -1)

    def _chunk_mask(self, device, dtype, start: int, rows: int, keys: int, window=None, spans=()) -> torch.Tensor:
        """The chunk's additive mask [rows, keys]: 0 where key j <= start + i (causal, bottom-right at the cached
        length - torch's `is_causal` aligns top-left when the query is shorter than the keys), -inf elsewhere, which
        also masks the whole pages' keys past the true end. One per device, pattern and chunk, written in place: zeros,
        the triangle over the chunk's own columns, -inf past them (no boolean rows x keys beside it). A `window` or a
        two-way span is written by bands of rows whose boolean never exceeds the mask's own row bytes."""
        key = (str(device), dtype, window, tuple(spans))
        m = self._chunk_masks.get(key)
        if m is None:
            m = self._chunk_masks[key] = torch.zeros((rows, keys), dtype=dtype, device=device)
            m[:, start:].fill_(float("-inf"))
            m[:, start:start + rows].triu_(1)                                # row i keeps -inf strictly after its own key
            if window is not None or spans:
                at, held = torch.arange(keys, device=device), self.cache.page_tokens
                for r in range(0, rows, held):
                    band = m[r:r + held]
                    read = readable_keys(torch.arange(start + r, start + r + len(band), device=device), at, window, spans)
                    band.zero_().masked_fill_(~read, float("-inf"))
        return m

    def _prefill_over_spill(self, q, layer_idx: int, start: int, rows: int, scale, window=None, spans=()) -> torch.Tensor:
        """A prefill chunk of a sequence whose first positions spilled to host memory (R30 mirror of the Triton
        engine's spilled chunk attention): the card's keys and the spilled ones (the host spill's blocks), read in
        key blocks by spans of query rows, each (span, block) one fp32 partial, merged by log-sum-exp in a fixed
        order - exact. (The host partial is the decode step's, one row.) What it holds at once is cut to the session
        chunk's reserve (`spill_scores_bytes`, `_spill_cut`): ONE score matrix and one fp32 key block. A key block no
        row of the span reads under the layer's `window` is not read; a two-way span's rows read its later keys too."""
        cache = self.cache
        card_start = start - cache.spilled
        keys = card_start + rows                                             # the card's keys the chunk may read
        k_card, v_card = cache._whole(layer_idx, -(-keys // cache.page_tokens) * cache.page_tokens)
        heads, d, kv_heads = int(q.shape[1]), int(q.shape[3]), int(k_card.shape[1])
        groups, cache_dtype = heads // kv_heads, k_card.dtype
        sc = float(scale) if scale is not None else d ** -0.5
        block, span = self._spill_cut(heads, kv_heads, d + int(v_card.shape[3]), keys)
        qr = q.to(cache_dtype).float()[0].reshape(kv_heads, groups, rows, d)  # q as the card reads it
        out = []
        for a in range(0, rows, span):
            b = min(a + span, rows)
            qg, got = qr[:, :, a:b].reshape(kv_heads, groups * (b - a), d), None
            at = torch.arange(start + a, start + b, device=q.device)         # the rows' positions in the sequence
            last = max([start + b, *(hi for lo, hi in spans if lo < start + b and hi > start + a)]) - cache.spilled
            for c in range(0, last, block):                                  # the card's keys, block by block
                e = min(c + block, last)
                read = self._block_reads(at, start + a, start + b, cache.spilled + c, cache.spilled + e, window, spans)
                if read is not False:
                    got = _merge_partials(got, _partial(qg, k_card[0, :, c:e].float(), v_card[0, :, c:e].float(), sc,
                                                        None if read is None else read.repeat(groups, 1)))
            c = 0
            for kb, vb in cache.host_spill.blocks(layer_idx, block):          # every spilled position precedes the chunk
                read = self._block_reads(at, start + a, start + b, c, c + int(kb.shape[1]), window, ())
                c += int(kb.shape[1])
                if read is not False:
                    got = _merge_partials(got, _partial(qg, torch.from_numpy(kb).to(q.device),
                                                        torch.from_numpy(vb).to(q.device), sc,
                                                        None if read is None else read.repeat(groups, 1)))
            acc, _m, total = got
            out.append((acc / torch.where(total > 0, total, torch.ones_like(total))[..., None]).reshape(heads, b - a, -1))
        return torch.cat(out, dim=1)[None].to(cache_dtype)

    @staticmethod
    def _block_reads(at, first: int, past: int, c: int, e: int, window, spans):
        """What the query rows at positions `at` (`first` .. `past - 1`) read of the keys at positions `c` .. `e - 1`: None
        for every key, False for none, else the boolean [rows, keys] (`readable_keys`)."""
        two_way = any(lo < past and hi > first and lo < e and hi > c for lo, hi in spans)    # an image both hold a part of
        if window is not None and e <= first - window + 1 and not two_way:
            return False
        if e <= first + 1 and (window is None or c > past - 1 - window):
            return None
        return readable_keys(at, torch.arange(c, e, device=at.device), window, spans)

    def _spill_cut(self, heads: int, kv_heads: int, kv_dims: int, keys: int) -> Tuple[int, int]:
        """(key positions a block, query rows a span) of a spilled chunk under `spill_scores_bytes`: a quarter of it at
        most for one fp32 key block (whole pages when a page fits that quarter, else as many keys as fit - a plan's
        reserve priced over a card of one page is smaller than one page of fp32 keys: 16384 bytes against 262144 for
        Qwen2.5-Coder-7B on a V100-16GB, gate 1393), the rest for the one score matrix a (span, block) writes
        (4 bytes x heads x rows x positions); when the quarter holds no key, the block that leaves one row its scores.
        Unstated (a plan with no session chunk): one page of rows over `keys`. Refused by name when one row over one
        key does not fit."""
        tpp, key_bytes = self.cache.page_tokens, 4 * kv_heads * kv_dims
        budget = self.spill_scores_bytes
        if budget is None:
            budget = 4 * heads * tpp * keys + key_bytes * tpp
        fit = (int(budget) // 4) // key_bytes                          # the keys a quarter of the reserve holds
        if fit >= tpp:
            block = max(tpp, min(-(-keys // tpp) * tpp, fit // tpp * tpp))
        else:
            block = max(1, min(keys, fit or int(budget) // (key_bytes + 4 * heads)))
        span = (int(budget) - key_bytes * block) // (4 * heads * block)
        if span < 1:
            raise RuntimeError(f"ZERO FALLBACK: one row of a spilled prefill chunk over one block of {block} keys "
                               f"writes {4 * heads * block} bytes of scores beside {key_bytes * block} "
                               f"bytes of keys; the plan leaves {budget}")
        return block, span

    def reset_for_new_sequence(self) -> None:
        """Reset cache for a new generation sequence."""
        self.cache.clear()
        self.image_spans = ()
        self._is_prefill = True
        self._call_count = 0
        self._position_offset = 0
        self._decode_actual_seq_len = None
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    def set_decode_mode(self, actual_seq_len: Optional[int] = None) -> None:
        """
        Switch to decode mode after prefill.

        Args:
            actual_seq_len: Number of actual tokens per decode step (not padded length).
                           For VQ image generation, this is typically 1.
                           If None, no padding adjustment is applied.
        """
        self._is_prefill = False
        self._position_offset = self.cache.get_seq_len()
        self._decode_actual_seq_len = actual_seq_len
        self._chunk_start, self._chunk_real, self._whole_pages, self._chunk_masks = 0, None, False, {}

    def get_cache_len(self) -> int:
        """Get current cache sequence length."""
        return self.cache.get_seq_len()

    def update_position_offset(self) -> None:
        """Update position offset for next decode step."""
        if not self._is_prefill:
            self._position_offset = self.cache.get_seq_len()

    @staticmethod
    def _sanitize_device_kwarg(kwargs: dict) -> dict:
        """Remap a baked graph device that is invalid in this process.

        The builder freezes the physical build device (e.g. cuda:2) into
        aten::arange kwargs. The normal dispatch path rewrites it via the
        Prism runtime device (sequential_dispatcher._resolve_attr_value),
        but this KV-cache interceptor sits on a separate path and receives
        the raw kwarg. Under a CUDA_VISIBLE_DEVICES mask the frozen index
        can exceed the visible device count → `invalid device ordinal`
        (Janus-Pro under --hardware v100-32g pinned to one GPU). Remap ONLY
        when the index is out of range (the masked case); a valid index is
        left untouched, so LLMs whose arange already resolves to cuda:0 are
        a strict no-op. Placement-agnostic (R19) - no compute change.
        """
        dev = kwargs.get("device")
        if (isinstance(dev, torch.device) and dev.type == "cuda"
                and dev.index is not None
                and dev.index >= torch.cuda.device_count()):
            return {**kwargs,
                    "device": torch.device("cuda", torch.cuda.current_device())}
        return kwargs

    def intercept_arange(self, *args, **kwargs) -> torch.Tensor:
        """
        Intercept aten::arange to fix RoPE positions during decode.

        Problem: During decode, arange(seq_len=1) produces [0.0], building
        a 1-row RoPE cos/sin table. But position_ids=[[cache_len]] indexes
        row cache_len → OOB.

        Fix: Shift arange START to cache_len so it produces [cache_len, ...,
        cache_len+seq_len-1]. The output SIZE stays the same (seq_len elements),
        preserving symbolic shapes. Combined with relative position_ids=[[0]],
        the index correctly selects row 0 of a table containing RoPE values
        for the absolute position.

        Float aranges (RoPE) AND integer aranges (position_ids for encoder-decoder
        models like Whisper V3 Turbo) are shifted. This is safe because MoE routing
        aranges live in the model component, not the decoder - the KV cache wrapper
        only intercepts ops in the decoder component where aranges are positional.
        """
        kwargs = self._sanitize_device_kwarg(kwargs)
        if self._is_prefill and not self._chunk_start:
            return torch.arange(*args, **kwargs)

        cache_len = self._position_offset
        if cache_len > 0 and args and isinstance(args[0], (int, float)):
            # Shift the positional window to absolute decode positions by cache_len.
            # Two graph forms occur:
            #   arange(end)        - relative [0, end)      → [cache_len, cache_len+end)
            #   arange(start, end) - relative [start, end)  → [cache_len+start, cache_len+end)
            # The single-arg path is byte-identical to the prior behaviour (start=0).
            # The two-arg form is what Llama-class graphs emit for cache_position
            # (arange(0, seq_len) with start frozen at 0 from build); treating its
            # args[0]=0 as `end` previously produced arange(cache_len, cache_len) =
            # an EMPTY range, collapsing the RoPE cos/sin and the q/k seq dims at decode.
            if len(args) == 1:
                return torch.arange(cache_len, cache_len + args[0], **kwargs)
            if isinstance(args[1], (int, float)):
                start, end = args[0], args[1]
                return torch.arange(cache_len + start, cache_len + end, *args[2:], **kwargs)

        return torch.arange(*args, **kwargs)

    def intercept_position_slice(self, table, dim=0, start=0, end=None, step=1):
        """Intercept `aten::slice(table, dim, 0, seq_len)` - the rows of a
        positional table a whisper-class decoder reads for its tokens. At
        decode the graph asks for rows [0, 1): the token would sit at
        position 0 every step (whisper-large, 2026-09-05: the language token
        re-predicted 448 times). Shift the window by the cache length, same
        size, same semantics as intercept_arange."""
        if (self._is_prefill and not self._chunk_start) or self._position_offset <= 0 or end is None:
            return torch.ops.aten.slice(table, dim, start, end, step)
        cache_len = self._position_offset
        return torch.ops.aten.slice(table, dim, cache_len + start, cache_len + end, step)

    def intercept_position_cumsum(self, x, dim=0, dtype=None):
        """The positions a decoder counts over its own sequence (`cumsum(ones_like(tokens))`, the
        dual-AR decoder's rotary index): at decode the count restarts at 1 for the one token handed
        in, so the cache's length is added - the token's absolute position, the output size kept."""
        out = torch.ops.aten.cumsum(x, dim, dtype=dtype)
        if (self._is_prefill and not self._chunk_start) or self._position_offset <= 0:
            return out
        return out + self._position_offset

    def get_cache_info(self) -> Dict:
        """Get cache statistics."""
        return {
            "seq_len": self.cache.get_seq_len(),
            "num_layers": self.cache.config.num_layers,
            "is_prefill": self._is_prefill,
            "position_offset": self._position_offset,
            "layer_devices": self.cache.get_layer_devices(),
        }

    # ==========================================================================
    # Variant-specific interceptors for different SDPA op signatures
    # ==========================================================================

    def intercept_efficient_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        compute_log_sumexp: bool = False,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        *,
        scale: Optional[float] = None,
        k_pre_transposed: Optional[bool] = None,
        v_pre_transposed: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Intercept aten::_scaled_dot_product_efficient_attention.

        Signature: (q, k, v, attn_bias, compute_log_sumexp, dropout_p, is_causal, *, scale)
        Returns: (output, log_sumexp, philox_seed, philox_offset)
        """
        if isinstance(is_causal, (float, int)) and not isinstance(is_causal, bool):
            is_causal = bool(is_causal)

        output = self.intercept_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=float(dropout_p) if dropout_p is not None else 0.0,
            is_causal=is_causal,
            scale=scale,
            layer_idx=-1,
            k_pre_transposed=k_pre_transposed,
            v_pre_transposed=v_pre_transposed,
        )

        return (output, None, None, None)


    def intercept_flash_attention_for_cpu(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float = 0.0,
        is_causal: bool = True,
        *,
        scale: Optional[float] = None,
        k_pre_transposed: Optional[bool] = None,
        v_pre_transposed: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Intercept aten::_scaled_dot_product_flash_attention_for_cpu.

        This variant has a DIFFERENT signature than standard SDPA:
        (q, k, v, dropout_p, is_causal, *, scale=None)

        NO attn_mask parameter!

        CRITICAL: Returns a TUPLE (attention_output, logsumexp) to match
        the original op's output format. The graph unpacks both outputs.

        Used by Janus and other models on V100 (no native bf16 flash attention).
        """
        output = self.intercept_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            layer_idx=-1,
            k_pre_transposed=k_pre_transposed,
            v_pre_transposed=v_pre_transposed,
        )

        # Create logsumexp output (not used in inference but graph expects it)
        # Shape: [batch, heads, seq_len]
        batch, heads, seq_len, _ = output.shape
        logsumexp = torch.zeros(batch, heads, seq_len, dtype=output.dtype, device=output.device)

        return (output, logsumexp)

    def get_interceptors(self) -> Dict[str, Callable]:
        """
        Get dictionary mapping op_type to appropriate interceptor method.

        Returns:
            Dict mapping op_types to appropriate interceptor methods (`INTERCEPTED_OPS`)
        """
        return {op_type: getattr(self, method) for op_type, method in INTERCEPTED_OPS.items()}

