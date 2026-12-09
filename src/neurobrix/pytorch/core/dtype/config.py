"""The PyTorch branch's dtype names as torch dtypes: the map from a dtype name to its `torch.dtype` and back, and the
one parse of a graph's dtype string with Prism's half-precision remap. The names-only rules (widths, support,
prefixes) stay in the common `core/dtype/config.py`; the Triton branch reads its library's dtypes."""
from __future__ import annotations

from typing import Any, Optional

import torch

DTYPE_MAP = {name: getattr(torch, name) for name in (
    "bfloat16", "float16", "float32", "float64", "complex64", "complex128",
    "int8", "int16", "int32", "int64", "uint8", "bool")}
DTYPE_TO_STR = {v: k for k, v in DTYPE_MAP.items()}


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """The torch dtype named `dtype_str` ("float16", "bfloat16", ...); raises ValueError if unknown."""
    if dtype_str not in DTYPE_MAP:
        raise ValueError(
            f"Unknown torch dtype: {dtype_str!r} (expected one of {', '.join(sorted(DTYPE_MAP))})"
        )
    return DTYPE_MAP[dtype_str]


def parse_dtype(dtype_str: str, compute_dtype: Optional[Any] = None) -> torch.dtype:
    """A graph's dtype string ("float16" or "torch.float16") as a torch dtype; raises ValueError if unknown. With
    Prism's `compute_dtype`, a half dtype follows the compute half: bfloat16 -> float16 when the plan computes in
    float16, and the reverse. The one parse of the branch: its runtime never keeps an inline map."""
    clean = dtype_str[6:] if isinstance(dtype_str, str) and dtype_str.startswith("torch.") else dtype_str
    if clean not in DTYPE_MAP:
        raise ValueError(
            f"Unknown torch dtype: {dtype_str!r} (expected one of {', '.join(sorted(DTYPE_MAP))})"
        )
    parsed = DTYPE_MAP[clean]
    if compute_dtype is not None:
        if parsed == torch.bfloat16 and compute_dtype == torch.float16:
            return torch.float16
        if parsed == torch.float16 and compute_dtype == torch.bfloat16:
            return torch.bfloat16
    return parsed
