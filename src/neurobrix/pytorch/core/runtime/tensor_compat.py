"""The PyTorch branch's tensor-type checks for `core/runtime/tensor_compat.py`."""
from __future__ import annotations

from typing import Any

import torch


def module():
    return torch


def matches(x: Any) -> bool:
    return isinstance(x, torch.Tensor)
