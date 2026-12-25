"""The KV cache a decoding flow opens on its decoder - ONE opener for every flow of the Triton engine.

Mirror of `core/flow/decoder_cache.py` (R30): the same graph reader (`core/flow/decoder_kv`, pure
dict walking), the same plan check (`lm_facts.decoder_cache_from_plan`), the Tensor paged cache
and interceptor of `triton/kv_cache.py`. No torch (R33). `NBX_KV_RECOMPUTE=1` keeps the recompute
oracle.
"""
from __future__ import annotations

import os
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


def _build_or_refresh_triton_interceptor(ctx, executor, dag: dict, plan: dict, dec_name: str, max_tokens: int, interceptor):
    """Validate `max_tokens` against the served reach, build the Triton interceptor on cold open, or refresh on warm hit."""
    from neurobrix.core.runtime.lm_facts import (
        decoder_cache_facts, decoder_cache_from_plan, decoder_cache_reach, decoder_masks,
    )
    from neurobrix.core.state.kv_tier import attach_spill
    from neurobrix.core.state.price import effective_kv_window
    kv_plan = getattr(getattr(ctx, "plan", None), "kv_cache_plan", None)
    if interceptor is not None and kv_plan is None:
        return interceptor
    window, reach = decoder_cache_reach(ctx)
    kv = decoder_cache_from_plan(kv_plan, decoder_cache_facts(dag), max_tokens, dec_name, reach=reach)
    eff_window = effective_kv_window(window, getattr(kv, "max_context", None))
    base_max = int(kv.max_cache_len)
    cache_max = max(base_max, int(reach)) if reach is not None else base_max
    initial = int(getattr(kv, "initial_cache_len", 0) or (base_max if cache_max > base_max else 0))
    kv_tier = getattr(ctx, "kv_tier", None)
    spill_binding = (id(kv), kv_tier, int(window))
    if interceptor is None:
        from neurobrix.triton.kv_cache import TritonAttentionInterceptor
        from neurobrix.triton.flow.autoregressive import paged_kv_cache
        dtype = ctx.compute_dtype(dec_name)
        hw = (executor.vendor, executor.arch) if getattr(executor, "vendor", None) and getattr(executor, "arch", None) else None
        cache = paged_kv_cache(dict(num_layers=kv.num_layers, num_kv_heads=kv.num_kv_heads,
                                    k_head_dim=kv.k_head_dim, v_head_dim=kv.v_head_dim,
                                    max_cache_len=cache_max, dtype=dtype,
                                    window_ceiling=eff_window, decode_budget=int(max_tokens),
                                    initial_cache_len=initial,
                                    kv_quant=getattr(ctx, "kv_quant", "none") or "none"),
                               kv_plan, hardware=hw)
        _log.info(attach_spill(cache, kv_tier, kv, window))
        interceptor = TritonAttentionInterceptor(cache=cache, num_heads=plan["num_heads"],
                                                 masks=decoder_masks(ctx.pkg, dec_name, kv.num_layers))
        interceptor.spill_binding = spill_binding
        executor.register_op_uid_interceptors(_interceptor_of_each_op(interceptor, plan, dag))
        executor._decoder_kv_interceptor = interceptor
        how = ("positions from the caller" if plan["positions_input"] else
               f"{len(plan['arange_uids'])} arange, {len(plan['position_slice_uids'])} table slice, "
               f"{len(plan['position_cumsum_uids'])} count offset")
        _log.debug(f"   [{dec_name}] KV cache (triton): {plan['num_layers']} self-attention layers cached, "
                   f"{len(plan['cross_attn_uids'])} cross-attentions native, max={cache_max}, {how}")
        return interceptor
    interceptor.cache.decode_budget = int(max_tokens)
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
    return interceptor


def open_decoder_cache(ctx, dec_name: str, max_tokens: int, image_spans=()):
    """Build (once per executor) and reset the decoder's Tensor KV cache, interceptors registered
    on its self-attentions and positional ops; None when the recompute oracle is requested, when the
    graph has no self-attention, or when nothing could place a decoded token at its position. `image_spans`: the
    request's images as position ranges (first, past_last), for a decoder whose layers read an image both ways."""
    if os.environ.get("NBX_KV_RECOMPUTE") == "1":
        return None
    executor = ctx.executors.get(dec_name)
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
    interceptor = _build_or_refresh_triton_interceptor(
        ctx, executor, dag, plan, dec_name, max_tokens, getattr(executor, "_decoder_kv_interceptor", None)
    )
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
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    executor.__dict__[KV_TAKEN] = interceptor
    return interceptor


from neurobrix.core.flow.decoder_cache import claim_for_uid_hooks as _claim_for_uid_hooks, DecodeSteps as _SharedDecodeSteps   # the steps both branches share (torch-free)

class DecodeSteps(_SharedDecodeSteps):
    """The step protocol of a cached decode loop, for one sequence of the cache (a branch) - mirror of
    `core/flow/decoder_cache.DecodeSteps`: the whole context at the first run (the prefill), the one
    new token afterwards, placed at its absolute position by the cache; without a cache every run
    sees the whole context (the recompute oracle)."""

    def __init__(self, interceptor: Optional[Any], branch: Optional[Any] = None):
        self.wrapper = interceptor
        self.branch = branch
        self.runs = 0


    def after_run(self) -> None:
        self.runs += 1
        if self.wrapper is not None and self.runs == 1:
            self.wrapper.set_decode_mode()
