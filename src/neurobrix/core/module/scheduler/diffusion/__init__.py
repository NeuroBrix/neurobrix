# core/scheduler/diffusion/__init__.py
"""
Diffusion Schedulers.

For: Image diffusion, Video diffusion, Audio diffusion models.
Models: SD, SDXL, PixArt, Kandinsky, SVD, AnimateDiff, AudioLDM, etc.
"""

__all__ = [
    "DPMSolverPPScheduler",
    "UniPCMultistepScheduler",
    "DDIMScheduler",
    "EulerDiscreteScheduler",
    "EulerAncestralDiscreteScheduler",
]

# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"DPMSolverPPScheduler": "dpm_solver_pp", "UniPCMultistepScheduler": "unipc_multistep",
                                                   "DDIMScheduler": "ddim", "EulerDiscreteScheduler": "euler",
                                                   "EulerAncestralDiscreteScheduler": "euler"})
