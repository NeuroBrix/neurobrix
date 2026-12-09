# core/module/scheduler/__init__.py
"""
Diffusion Scheduler Module.

Iterative denoising schedulers for diffusion models ONLY.
NOT for autoregressive generation.

Branch Implementations:
- PyTorch branch (`neurobrix.pytorch.core.module.scheduler`): `diffusion/`, `consistency/`, `flow/`, `utils/`
- Triton branch: `neurobrix.triton.scheduler`
- Shared base/config in `core`: `base.py`, `config.py`
"""

from neurobrix.core.module.scheduler.base import Scheduler, DiffusionSchedulerBase, FlowSchedulerBase
from neurobrix.core.module.scheduler.config import SchedulerConfig

__all__ = [
    "Scheduler",
    "DiffusionSchedulerBase",
    "FlowSchedulerBase",
    "SchedulerConfig",
    # Backward compatibility
]
