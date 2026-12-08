# core/scheduler/flow/__init__.py
"""
Flow Matching Schedulers.

For: Flux, Stable Diffusion 3, Rectified Flow models.
"""

__all__ = ["FlowEulerScheduler"]

# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"FlowEulerScheduler": "flow_euler"})
