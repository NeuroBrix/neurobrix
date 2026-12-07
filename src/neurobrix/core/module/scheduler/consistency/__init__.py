# core/scheduler/consistency/__init__.py
"""
Consistency Model Schedulers.

For: LCM (Latent Consistency Model), TCD, etc.
Enables few-step (1-8) generation.
"""


__all__ = ["LCMScheduler"]


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"LCMScheduler": "lcm"})
