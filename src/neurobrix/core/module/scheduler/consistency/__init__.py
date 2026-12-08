# core/scheduler/consistency/__init__.py
"""
Consistency Model Schedulers.

For: LCM (Latent Consistency Model), TCD, etc.
Enables few-step (1-8) generation.
"""

__all__ = ["LCMScheduler"]

# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"LCMScheduler": "lcm"})
