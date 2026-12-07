# core/cfg/__init__.py
"""
CFG Module for Classifier-Free Guidance

Components:
- CFGEngine: Unified CFG engine (replaces CFGExecutor + CFGStrategy)
- CFGMode: Execution mode (disabled/batched/sequential)
"""


__all__ = [
    "CFGEngine",
    "CFGMode",
]


# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"CFGEngine": "engine", "CFGMode": "engine"})
