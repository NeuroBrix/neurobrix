"""The PyTorch branch's tensor check for `core/runtime/resolution/output_extractor.py`."""
from __future__ import annotations

from typing import Any

import torch


def is_output_tensor(x: Any) -> bool:
    """True for a `torch.Tensor`."""
    return isinstance(x, torch.Tensor)
