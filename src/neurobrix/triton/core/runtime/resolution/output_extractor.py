"""The Triton branch's tensor check for `core/runtime/resolution/output_extractor.py`."""
from __future__ import annotations

from typing import Any

from nbxtensor import Tensor


def is_output_tensor(x: Any) -> bool:
    """True for an `nbxtensor.Tensor`."""
    return isinstance(x, Tensor)
