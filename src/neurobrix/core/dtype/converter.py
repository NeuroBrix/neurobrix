# core/dtype/converter.py
"""
Dtype Converter - Safe Dtype Conversion

Consolidates dtype conversion logic previously duplicated across:
- core/runtime/weight_loader.py
- core/io/loader.py

Prism is the master for dtype decisions. bf16→fp16 is allowed when Prism
has verified all weight values fit within ±65504 (fp16 range).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # R33: the ATen branch imports it; shared code only annotates
    import torch


def safe_dtype_convert(
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Convert tensor dtype with safety clamping for bf16→fp16.

    Prism validates bf16→fp16 safety upstream via _container_fits_float16().
    This function adds clamping as a defense-in-depth measure to prevent
    inf/NaN from overflow in case any values exceed fp16 range (±65504).

    Args:
        tensor: Source tensor
        target_dtype: Target dtype (decided by Prism)

    Returns:
        Converted tensor
    """
    if tensor.dtype == target_dtype:
        return tensor

    if not tensor.is_floating_point():
        return tensor.to(target_dtype)

    # bf16→fp16: clamp to fp16 range to prevent overflow → inf → NaN
    import torch
    if tensor.dtype == torch.bfloat16 and target_dtype == torch.float16:
        return tensor.clamp(-65504.0, 65504.0).to(torch.float16)

    return tensor.to(target_dtype)
