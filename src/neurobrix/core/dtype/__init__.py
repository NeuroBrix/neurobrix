# core/dtype/__init__.py
"""
NeuroBrix Dtype Module - Single Source of Truth

Consolidates all dtype-related code:
1. config.py - HARDWARE_SUPPORT and the names-only rules (the torch dtypes: pytorch/core/dtype/config.py)
2. converter.py - safe_dtype_convert()
3. engine.py - DtypeEngine (single dtype decision engine; the PyTorch branch's, pytorch/core/dtype/engine.py)

Previously duplicated across:
- pytorch/prism/common/dtype_resolver.py
- pytorch/prism/common/allocation.py
- core/runtime/weight_loader.py

ZERO HARDCODE: Import from here for all dtype operations.
"""

# Config - constants and mappings
from neurobrix.core.dtype.config import (
    HARDWARE_DTYPE_SUPPORT,
    architecture_supports_dtype,
    strip_aten_prefix,
)

# Converter - safe conversion functions


__all__ = [
    # Config
    "HARDWARE_DTYPE_SUPPORT",
    "architecture_supports_dtype",
    "strip_aten_prefix",
]
