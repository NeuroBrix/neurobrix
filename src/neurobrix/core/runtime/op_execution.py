"""How an ATen op is executed — the classification both engines read.

Engine-neutral (stdlib only): the PyTorch sequential executor counts its ops by it and the Triton kernels' table
(`kernels/classification.py`) classifies every op by it; a PyTorch run imports no Triton package to read it (R34).
"""
from enum import Enum, auto


class OpExecution(Enum):
    """Classification of how an ATen op is executed."""

    TRITON = auto()     # Pure Triton kernel
    METADATA = auto()   # PyTorch native (shape/view ops) or --triton metadata ops
