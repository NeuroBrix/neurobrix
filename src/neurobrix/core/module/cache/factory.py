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


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.module.cache.factory; the Triton branch's own is neurobrix.triton.flow.decoder_cache),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
