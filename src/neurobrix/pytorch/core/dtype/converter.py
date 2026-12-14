# pytorch/core/dtype/converter.py
"""
Dtype Converter - Safe Dtype Conversion

The PyTorch branch's one dtype conversion of loaded weights.

Prism is the master for dtype decisions. bf16→fp16 is allowed when Prism
has verified all weight values fit within ±65504 (fp16 range).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # R33: the ATen branch imports it; shared code only annotates
    import torch


def safe_dtype_convert(
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Convert tensor dtype with safety clamping for bf16→fp16.

    Prism validates bf16→fp16 safety upstream via _container_fits_float16().
    This function adds clamping as a defense-in-depth measure to prevent
    inf/NaN from overflow in case any values exceed fp16 range (±65504).

    Args:
        tensor: Source tensor
        target_dtype: Target dtype (decided by Prism)
        out: where the result is written, a tensor of `target_dtype` and `tensor`'s element count, with no
            temporary of the tensor's size: `tensor` is then the caller's scratch, clamped IN PLACE where the
            conversion clamps, and `out` may be its very bytes when both dtypes have one width (each element read
            before it is written: the compiled loader converts a card's weight where it landed,
            core/io/direct_safetensors.py)

    Returns:
        Converted tensor (`out` when given)
    """
    import torch
    # bf16→fp16: clamp to fp16 range to prevent overflow → inf → NaN
    clamps = tensor.dtype == torch.bfloat16 and target_dtype == torch.float16
    if out is not None:
        if clamps:
            tensor.clamp_(-65504.0, 65504.0)
        return out.copy_(tensor.reshape(out.shape))

    if tensor.dtype == target_dtype:
        return tensor

    if not tensor.is_floating_point():
        return tensor.to(target_dtype)

    if clamps:
        return tensor.clamp(-65504.0, 65504.0).to(torch.float16)

    return tensor.to(target_dtype)
