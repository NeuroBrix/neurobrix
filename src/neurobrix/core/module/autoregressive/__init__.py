# core/module/autoregressive/__init__.py
"""
Autoregressive Generation Module.

Token-by-token generation for LLMs and VQ image generation.
NOT a scheduler - fundamentally different execution paradigm.

Classes:
- AutoregressiveGenerator: Generic autoregressive token generation
- VQImageGenerator: VQ codebook token generation for images
- GenerationState: State container for autoregressive generation

Samplers:
- CombinedSampler: Full-featured sampler with all strategies
- TopPSampler: Nucleus sampling
- TopKSampler: Top-K sampling
- TemperatureSampler: Temperature-scaled sampling
- GreedySampler: Deterministic greedy decoding
"""

from neurobrix.core.module.autoregressive.factory import AutoregressiveFactory
from neurobrix.core.module.autoregressive.samplers import SamplerConfig

__all__ = [
    # Generators
    "AutoregressiveGenerator",
    "VQImageGenerator",
    "GenerationState",
    # Factory
    "AutoregressiveFactory",
    # Samplers
    "SamplerBase",
    "SamplerConfig",
    "CombinedSampler",
    "TopPSampler",
    "TopKSampler",
    "TemperatureSampler",
    "GreedySampler",
    "RepetitionPenaltySampler",
    "sample_top_k",
    "sample_top_p",
]


# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"AutoregressiveGenerator": "generator", "VQImageGenerator": "generator", "GenerationState": "generator"})


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"SamplerBase": "samplers", "CombinedSampler": "samplers", "TopPSampler": "samplers", "TopKSampler": "samplers", "TemperatureSampler": "samplers", "GreedySampler": "samplers", "RepetitionPenaltySampler": "samplers", "sample_top_k": "samplers", "sample_top_p": "samplers"}, fallback=__getattr__)
