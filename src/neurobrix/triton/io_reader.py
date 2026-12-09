"""Triton-branch weight reader factory (no torch, R33)."""
from __future__ import annotations

from nbxtensor.io import Reader


def reader_class():
    """Return the `nbxtensor.io.Reader` class."""
    return Reader
