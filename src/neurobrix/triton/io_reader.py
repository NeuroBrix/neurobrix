"""Triton-branch weight reader factory (no torch, R33)."""
from __future__ import annotations


def reader_class():
    """Return the `nbxtensor.io.Reader` class."""
    import nbxtensor.io as _io

    return _io.Reader
