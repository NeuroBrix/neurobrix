# core/dtype/__init__.py
"""
NeuroBrix Dtype Module - Single Source of Truth

Consolidates all dtype-related code:
1. config.py - DTYPE_MAP, HARDWARE_SUPPORT (widths: each branch's own reader)
2. converter.py - safe_dtype_convert()
3. engine.py - DtypeEngine (single dtype decision engine)

Previously duplicated across:
- pytorch/prism/common/dtype_resolver.py
- pytorch/prism/common/allocation.py
- core/runtime/weight_loader.py

ZERO HARDCODE: Import from here for all dtype operations.
"""

# Config - constants and mappings
from neurobrix.core.dtype.config import (
    HARDWARE_DTYPE_SUPPORT,
    get_torch_dtype,
    architecture_supports_dtype,
    parse_dtype,
    strip_aten_prefix,
)

# Converter - safe conversion functions

# DtypeEngine (the ATen branch's engine) and the torch dtype maps resolve
# on request: a --triton process imports this package for the string
# helpers and must not load torch (R33).
_LAZY = {"DtypeEngine": "neurobrix.core.dtype.engine",
         "DTYPE_MAP": "neurobrix.core.dtype.config",
         "DTYPE_TO_STR": "neurobrix.core.dtype.config"}


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(module), name)

__all__ = [
    # Config
    "DTYPE_MAP",
    "DTYPE_TO_STR",
    "HARDWARE_DTYPE_SUPPORT",
    "get_torch_dtype",
    "architecture_supports_dtype",
    "parse_dtype",
    "strip_aten_prefix",
    # Converter
    "safe_dtype_convert",
    # DtypeEngine
    "DtypeEngine",
]


# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"safe_dtype_convert": "converter"}, fallback=__getattr__)
