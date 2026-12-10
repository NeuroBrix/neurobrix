"""
StateCacheFactory — Declarative KV Cache Creation

ZERO HARDCODE: the cache's geometry and budget come from the Prism plan's KVCachePlan, and only
from it — a decoding flow's plan always carries one (core/runtime/lm_facts); a plan without one is
refused by name. The LM facts (lm_config) only raise the growth ceiling to the model's window.
ZERO SEMANTIC: Pure cache allocation — no model-specific knowledge.

Usage:
    wrapper = StateCacheFactory.create(ctx, lm_name, device, dtype)
"""

# The rule and its history live in core.runtime_values.
