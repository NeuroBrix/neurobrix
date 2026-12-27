"""The KV cache a decoding flow opens on its decoder - ONE opener for every flow of the Triton engine.

Mirror of `core/flow/decoder_cache.py` (R30): the same graph reader (`core/flow/decoder_kv`, pure
dict walking), the same plan check (`lm_facts.decoder_cache_from_plan`), the Tensor paged cache
and interceptor of `triton/kv_cache.py`. No torch (R33). `NBX_KV_RECOMPUTE=1` keeps the recompute
oracle.
"""
from __future__ import annotations

import os
import weakref
from typing import Any, Optional

import logging
_log = logging.getLogger(__name__)


def _interceptor_of_each_op(interceptor, plan: dict, dag: dict) -> dict:
    """{op uid: the interceptor's method that serves it}: the decoder's self-attentions by the attention op the graph
    names, and its positional ops by how each one places a token."""
    variant = {
        "aten::_scaled_dot_product_efficient_attention": interceptor.intercept_efficient,
        "aten::_scaled_dot_product_cudnn_attention": interceptor.intercept_efficient,
        "aten::_scaled_dot_product_flash_attention": interceptor.intercept_flash,
    }
    per_uid = {uid: variant.get(dag["ops"][uid]["op_type"], interceptor.intercept) for uid in plan["self_attn_uids"]}
    per_uid.update(dict.fromkeys(plan["arange_uids"], interceptor.intercept_arange))
    per_uid.update(dict.fromkeys(plan["position_slice_uids"], interceptor.intercept_position_slice))
    per_uid.update(dict.fromkeys(plan["position_cumsum_uids"], interceptor.intercept_position_cumsum))
    return per_uid


def _triton_cache_bounds(kv, reach: Optional[int], window: int) -> tuple:
    """Return `(eff_window, cache_max, initial_cache_len)` for a Triton decoder KV cache."""
    from neurobrix.core.state.price import effective_kv_window
    eff_window = effective_kv_window(window, getattr(kv, "max_context", None))
    base_max = int(kv.max_cache_len)
    cache_max = max(base_max, int(reach)) if reach is not None else base_max
    initial = int(getattr(kv, "initial_cache_len", 0) or (base_max if cache_max > base_max else 0))
    return eff_window, cache_max, initial


def _make_triton_interceptor(ctx, executor, plan: dict, dec_name: str, kv, kv_plan,
                             eff_window: int, cache_max: int, initial: int, max_tokens: int,
                             kv_tier, window: int, spill_binding: tuple):
    """Build a TritonAttentionInterceptor with paged_kv_cache and attached host spill."""
    from neurobrix.core.runtime.lm_facts import decoder_masks
    from neurobrix.core.state.kv_tier import attach_spill
    from neurobrix.triton.flow.autoregressive import paged_kv_cache
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor
    hw = (executor.vendor, executor.arch) if getattr(executor, "vendor", None) and getattr(executor, "arch", None) else None
    cache = paged_kv_cache(dict(num_layers=kv.num_layers, num_kv_heads=kv.num_kv_heads,
                                k_head_dim=kv.k_head_dim, v_head_dim=kv.v_head_dim,
                                max_cache_len=cache_max, dtype=ctx.compute_dtype(dec_name),
                                window_ceiling=eff_window, decode_budget=(int(max_tokens) if eff_window else 0),
                                initial_cache_len=initial,
                                kv_quant=getattr(ctx, "kv_quant", "none") or "none"),
                           kv_plan, hardware=hw)
    _log.info(attach_spill(cache, kv_tier, kv, window))
    interceptor = TritonAttentionInterceptor(cache=cache, num_heads=plan["num_heads"],
                                             masks=decoder_masks(ctx.pkg, dec_name, kv.num_layers))
    interceptor.spill_binding = spill_binding
    interceptor.planned_chunk = kv.prefill_chunk
    return interceptor


def _refresh_triton_interceptor(interceptor, kv, kv_tier, window: int, max_tokens: int,
                                eff_window: int, cache_max: int, spill_binding: tuple) -> None:
    """Refresh budget, ceiling, and host spill on a warm Triton decoder interceptor."""
    from neurobrix.core.state.kv_tier import attach_spill
    interceptor.cache.decode_budget = int(max_tokens) if eff_window else 0
    interceptor.cache.window_ceiling = eff_window
    if cache_max > int(interceptor.cache.max_cache_len):
        interceptor.cache.max_cache_len = cache_max
    if getattr(interceptor, "spill_binding", None) != spill_binding:
        if getattr(interceptor.cache, "host_spill", None) is not None:
            interceptor.cache.host_spill.clear()
        interceptor.cache.card_pages = 0
        interceptor.cache.host_spill = None
        _log.info(attach_spill(interceptor.cache, kv_tier, kv, window))
        interceptor.spill_binding = spill_binding
        interceptor.planned_chunk = kv.prefill_chunk


def _handoff_ar_cache(ctx, executor) -> None:
    from neurobrix.triton.core.runtime.executor import release_autoregressive_kv_on_executor
    release_autoregressive_kv_on_executor(executor, kv_tier=getattr(ctx, "kv_tier", None))


def _ensure_triton_uid_hooks(executor, interceptor, plan: dict, dag: dict) -> None:
    if hasattr(interceptor, "intercept"):
        expected = _interceptor_of_each_op(interceptor, plan, dag)
        pending = getattr(executor, "_pending_triton_uid_interceptors", None) or {}
        uid_map = getattr(executor, "_op_uid_interceptors", None) or {}
        if any(pending.get(u) != fn or uid_map.get(u) != fn for u, fn in expected.items()):
            executor.register_op_uid_interceptors(expected)


def open_decoder_cache(ctx, dec_name: str, max_tokens: int, image_spans=()):
    """Build (once per executor) and reset the decoder's Tensor KV cache, interceptors registered
    on its self-attentions and positional ops; None when the recompute oracle is requested, when the
    graph has no self-attention, or when nothing could place a decoded token at its position. `image_spans`: the
    request's images as position ranges (first, past_last), for a decoder whose layers read an image both ways."""
    if os.environ.get("NBX_KV_RECOMPUTE") == "1":
        return None
    executor = ctx.executors.get(dec_name)
    if executor is not None:
        executor.decode_step = False
    dag = getattr(executor, "_dag", None) if executor is not None else None
    if not dag:
        return None
    from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan, positions_are_offset_by
    plan = decoder_self_attention_plan(dag)
    if plan is None:
        return None
    if not positions_are_offset_by(plan):
        _log.warning(f"[{dec_name}] KV cache REFUSED: the decoder graph takes no position_ids and carries no "
                     f"positional arange, table slice or count the cache could offset - recompute path "
                     f"(D-STT-KV-WHISPER-LARGE)")
        return None
    _claim_for_uid_hooks(ctx)                # on every open: the hooks of an earlier decode stay registered on the executor
    _handoff_ar_cache(ctx, executor)
    from neurobrix.core.runtime.lm_facts import decoder_cache_facts, decoder_cache_from_plan, decoder_cache_reach
    kv_plan = getattr(getattr(ctx, "plan", None), "kv_cache_plan", None)
    interceptor = getattr(executor, "_decoder_kv_interceptor", None)
    if interceptor is None or kv_plan is not None:
        window, reach = decoder_cache_reach(ctx)
        kv = (decoder_cache_from_plan(kv_plan, decoder_cache_facts(dag), max_tokens, dec_name)
              if reach is None else
              decoder_cache_from_plan(kv_plan, decoder_cache_facts(dag), max_tokens, dec_name, reach=reach))
        eff_window, cache_max, initial = _triton_cache_bounds(kv, reach, window)
        from neurobrix.core.state.kv_tier import spill_binding_key
        kv_tier = getattr(ctx, "kv_tier", None)
        spill_binding = spill_binding_key(kv, kv_tier, window)
    if interceptor is None:
        interceptor = _make_triton_interceptor(ctx, executor, plan, dec_name, kv, kv_plan, eff_window, cache_max,
                                               initial, max_tokens, kv_tier, window, spill_binding)
        executor.register_op_uid_interceptors(_interceptor_of_each_op(interceptor, plan, dag))
        executor._decoder_kv_interceptor = interceptor
        _log.debug(f"   [{dec_name}] KV cache (triton): {plan['num_layers']} self-attention layers cached, max={cache_max}")
    else:
        if kv_plan is not None:
            _refresh_triton_interceptor(interceptor, kv, kv_tier, window, max_tokens, eff_window, cache_max, spill_binding)
        _ensure_triton_uid_hooks(executor, interceptor, plan, dag)
    rec = getattr(executor, "_decoder_recurrent_state", None)
    if rec is None:
        from neurobrix.triton.recurrent_state import attach_triton_recurrent_state
        rec = attach_triton_recurrent_state(executor, dag)
        if rec is not None:
            executor._decoder_recurrent_state = rec
    if rec is not None:
        rec.reset()
    interceptor.reset()
    interceptor.image_spans = tuple(image_spans)
    interceptor.decode_executor_ref = weakref.ref(executor)
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    executor.__dict__[KV_TAKEN] = interceptor
    return interceptor


from neurobrix.core.runtime.kv_mask_facts import CAUSAL
from neurobrix.core.flow.decoder_cache import claim_for_uid_hooks as _claim_for_uid_hooks, DecodeSteps as _SharedDecodeSteps   # the steps both branches share (torch-free)

class DecodeSteps(_SharedDecodeSteps):
    """The step protocol of a cached decode loop, for one sequence of the cache (a branch) - mirror of
    `core/flow/decoder_cache.DecodeSteps`: the whole context at the first run (the prefill), the one
    new token afterwards, placed at its absolute position by the cache; without a cache every run
    sees the whole context (the recompute oracle)."""

    def __init__(self, interceptor: Optional[Any], branch: Optional[Any] = None):
        super().__init__(interceptor, branch)

    def _mask_windows(self):
        return [mask.window for mask in set(self.wrapper.masks) or {CAUSAL}]      # one mask a read pattern

    def _enter_decode(self) -> None:
        self.wrapper.set_decode_mode()
