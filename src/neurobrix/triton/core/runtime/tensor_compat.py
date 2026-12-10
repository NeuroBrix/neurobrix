"""The Triton branch's tensor-type checks for `core/runtime/tensor_compat.py`."""
from __future__ import annotations

from typing import Any

from nbxtensor import Tensor


def matches(x: Any) -> bool:
    return isinstance(x, Tensor)
