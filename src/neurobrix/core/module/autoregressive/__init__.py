# core/module/autoregressive/__init__.py
"""Autoregressive Generation Module — shared config (`SamplerConfig`).

PyTorch implementations live in `neurobrix.pytorch.core.module.autoregressive`.
"""

from neurobrix.core.module.autoregressive.samplers import SamplerConfig

__all__ = [
    "SamplerConfig",
]
