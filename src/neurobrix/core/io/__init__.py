"""
NeuroBrix I/O Module.

weight_loader.py: the NBX weight loading (from the NBX container/cache).
"""

# Memory management and config
# NBX weight loader (moved from core/runtime/)

__all__ = [
    "WeightLoader",
    "safe_dtype_convert",
]


# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"WeightLoader": "weight_loader", "safe_dtype_convert": "weight_loader"})
