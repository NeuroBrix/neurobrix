"""
StateCacheFactory — Declarative KV Cache Creation

ZERO HARDCODE: the cache's geometry and budget come from the Prism plan's KVCachePlan, and only
from it — a decoding flow's plan always carries one (core/runtime/lm_facts); a plan without one is
refused by name. The LM facts (lm_config) only raise the growth ceiling to the model's window.
ZERO SEMANTIC: Pure cache allocation — no model-specific knowledge.

Usage:
    wrapper = StateCacheFactory.create(ctx, lm_name, device, dtype)
"""

from typing import TYPE_CHECKING

# The rule and its history live in core.runtime_values.


if TYPE_CHECKING:
    from neurobrix.core.flow.base import FlowContext
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.core.module.cache.factory, neurobrix.triton.core.module.cache.factory),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
