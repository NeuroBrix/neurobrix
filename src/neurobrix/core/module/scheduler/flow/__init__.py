# core/scheduler/flow/__init__.py
"""
Flow Matching Schedulers.

For: Flux, Stable Diffusion 3, Rectified Flow models.
"""


__all__ = ["FlowEulerScheduler"]


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"FlowEulerScheduler": "flow_euler"})
