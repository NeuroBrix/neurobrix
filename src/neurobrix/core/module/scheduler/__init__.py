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
    "SchedulerFactory",
    "Scheduler",
    "DiffusionSchedulerBase",
    "FlowSchedulerBase",
    "SchedulerConfig",
    # Backward compatibility
]

# the factory lives in the PyTorch branch: read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402
__getattr__ = forward(__name__, "pytorch", members={"SchedulerFactory": "factory"})
