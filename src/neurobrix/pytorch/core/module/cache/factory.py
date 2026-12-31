"""
StateCacheFactory - Declarative KV Cache Creation

ZERO HARDCODE: the cache's geometry and budget come from the Prism plan's KVCachePlan, and only
from it - a decoding flow's plan always carries one (core/runtime/lm_facts); a plan without one is
refused by name. The LM facts (lm_config) only raise the growth ceiling to the model's window.
ZERO SEMANTIC: Pure cache allocation - no model-specific knowledge.

Usage:
    wrapper = StateCacheFactory.create(ctx, lm_name, device, dtype)
"""
import torch
from typing import Any, Dict, TYPE_CHECKING
if TYPE_CHECKING:
    from neurobrix.core.flow.base import FlowContext
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig


def paged_params(num_kv_heads, k_head_dim, v_head_dim, dtype, hardware, kv_plan, kv_quant="none"):
    """(page_tokens, async_release) of the compiled paged KV cache on the executing card `hardware` = (vendor,
    architecture): core/state/price.paged_cache_params with that card's vendor file, the plan's cache bytes and the
    format its rows are stored in. A cache
    placed on no hardware is refused by name."""
    if not hardware or not all(hardware):
        raise RuntimeError("ZERO FALLBACK: the KV cache's executor names no hardware (vendor, architecture) - its page "
                           "size and release rule are read from that card's vendor file")
    from neurobrix.core.config.loader import get_vendor_config
    from neurobrix.core.state.price import paged_cache_params
    from neurobrix.pytorch.torch_dtypes import itemsize
    from neurobrix.pytorch.tiling_sizes import page_tile_candidates
    dtype_name = str(dtype).replace("torch.", "")
    return paged_cache_params(num_kv_heads, k_head_dim, v_head_dim, dtype_name,
                              get_vendor_config(*hardware).get("memory"),
                              int(getattr(kv_plan, "memory_bytes", 0) or 0), page_tile_candidates(), itemsize, kv_quant)


class StateCacheFactory:
    """
    Factory for creating KV cache wrappers from runtime data.

    From the Prism plan's KVCachePlan, and nothing else: a decoding flow's plan always carries
    one (core/runtime/lm_facts), and a plan without it is refused by name.
    """

    @staticmethod
    def create(
        ctx: 'FlowContext',
        lm_config: Dict[str, Any],
        device: str,
        dtype: torch.dtype,
        hardware=None,
    ) -> 'KVCacheAttentionWrapper':
        """A KV cache wrapper over `config` (device ignored: the wrapper allocates on the first q's device)."""
        from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper
        from neurobrix.core.runtime.kv_mask_facts import layer_masks
        config = StateCacheFactory.config(ctx, lm_config, hardware)
        return KVCacheAttentionWrapper(config, masks=layer_masks(lm_config, config.num_layers,
                                                                 "runtime/defaults.json 'lm_config'"))

    @staticmethod
    def config(ctx: 'FlowContext', lm_config: Dict[str, Any], hardware=None) -> 'KVCacheConfig':
        """
        The KV cache config of the plan's cache (the key an executor keeps its cache under, and what create wraps).

        From the Prism KVCachePlan (precomputed budget trade-offs); refused without one.

        Args:
            ctx: FlowContext with plan and package data
            lm_config: LM configuration from defaults.json

        Returns:
            KVCacheConfig

        ZERO FALLBACK: Missing critical data raises explicit error.
        """
        from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig

        # Validate required keys
        for key in ["num_layers", "num_heads", "hidden_size"]:
            if not lm_config.get(key):
                raise RuntimeError(
                    f"ZERO FALLBACK: '{key}' not found in lm_config.\n"
                    "Model data incomplete. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
                )

        # Path 1: Prism KVCachePlan (PREFERRED)
        kv_plan = getattr(ctx.plan, 'kv_cache_plan', None)
        if kv_plan is not None:
            # Prompt-aware ceiling (S1 finding TINYLLAMA-KVCAP, fixed
            # 2026-09-01): the run-mode plan sizes for
            # max_tokens + prompt_margin and is blind to the actual
            # prompt. The wrapper's on-demand growth machinery already
            # grows buffers toward max_cache_len - so the CEILING is
            # raised to the model's own context window (data-driven
            # from lm_config) while the INITIAL allocation stays at
            # the plan size: short prompts allocate exactly as before,
            # and a long prompt grows to what it needs, bounded by the
            # window (beyond it the loud overflow is the model's own
            # limit, not a budget).
            max_len = kv_plan.max_cache_len
            initial = getattr(kv_plan, 'initial_cache_len', 0)
            from neurobrix.core.runtime.long_context import effective_long_context_window
            window = effective_long_context_window({"lm_config": lm_config}, serve_mode=True,
                                                   max_context=getattr(kv_plan, "max_context", None)) or 0
            ceiling_is_window = False
            if window > max_len:
                initial = initial or max_len
                max_len = window
                ceiling_is_window = True
            kv_quant = str(getattr(ctx, "kv_quant", "none") or "none")
            page_tokens, async_release = paged_params(kv_plan.num_kv_heads, kv_plan.k_head_dim, kv_plan.v_head_dim,
                                                      kv_plan.dtype, hardware, kv_plan, kv_quant)
            config = KVCacheConfig(
                num_layers=kv_plan.num_layers,
                num_kv_heads=kv_plan.num_kv_heads,
                k_head_dim=kv_plan.k_head_dim,
                v_head_dim=kv_plan.v_head_dim,
                max_cache_len=max_len,
                dtype=kv_plan.dtype,
                initial_cache_len=initial,
                ceiling_is_window=ceiling_is_window,
                page_tokens=page_tokens,
                async_release=async_release,
                kv_quant=kv_quant,
                layer_k_dims=tuple(getattr(kv_plan, "layer_k_dims", ()) or ()),
                layer_v_dims=tuple(getattr(kv_plan, "layer_v_dims", ()) or ()),
            )
            return config

        # No Prism KV plan: refused by name. Prism prices the cache of every flow that decodes
        # (core/runtime/lm_facts.decode_lm_component); the request-sized cache that stood here ran
        # VibeVoice's next-token diffusion unplanned (2026-09-29). R30: the Triton session refuses
        # the same way (triton/flow/autoregressive.session_kv_params).
        raise RuntimeError(
            "ZERO FALLBACK: the plan carries no KV cache for this decode session. Prism plans the "
            "cache of every flow that decodes (core/runtime/lm_facts.decode_lm_component); a plan "
            "without one did not see this flow - re-plan, never size the cache from the request.")
