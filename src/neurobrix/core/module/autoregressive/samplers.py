# core/module/autoregressive/samplers.py
"""
LLM Sampling Strategies.

Implements various token sampling methods for autoregressive language models:
- Greedy: Always pick highest probability token
- Top-K: Sample from top k tokens
- Top-P (Nucleus): Sample from smallest set with cumulative prob >= p
- Temperature: Scale logits before sampling

ZERO FALLBACK: Uses safe defaults for LLM sampling since they're user preferences.
"""

from typing import Dict, Any, Set


class SamplerConfig:
    """Config validation for LLM samplers."""

    # Samplers can have more flexible defaults since they're user preferences
    REQUIRED_KEYS: Set[str] = set()  # All optional for samplers

    DEFAULTS: Dict[str, Any] = {
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "min_tokens_to_keep": 1,
    }

    @classmethod
    def validate(cls, config: Dict[str, Any], scheduler_type: str = "unknown") -> Dict[str, Any]:
        """Validate sampler config with flexible defaults."""
        clean_config = {k: v for k, v in config.items() if not k.startswith("_")}

        for key, default in cls.DEFAULTS.items():
            if key not in clean_config:
                clean_config[key] = default

        return clean_config


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.module.autoregressive.samplers; the Triton branch's own is neurobrix.triton.samplers),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
