"""Triton-branch allocation helper for TemporalStreamRunner (no torch)."""
from __future__ import annotations

from typing import Any

import nbxtensor


def empty_like_shape(ref: Any, shape: list[int]) -> Any:
    """Allocate an uninitialized NBX tensor matching `ref` dtype/device with `shape`."""
    return nbxtensor.empty(shape, dtype=ref.nbx_dtype, device=ref.device)
