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

    Prism validates bf16→fp16 safety upstream, component by component (`_component_beyond_float16`).
    This function adds clamping as a defense-in-depth measure to prevent
    inf/NaN from overflow in case any values exceed fp16 range (±65504).

    Args:
        tensor: Source tensor
        target_dtype: Target dtype (decided by Prism)
        out: where the result is written, a tensor of `target_dtype` and `tensor`'s element count, with no
            temporary of the tensor's size: `out` may be `tensor`'s very bytes when both dtypes have one width (each
            element read before it is written: the compiled loader converts a card's weight where it landed,
            core/io/direct_safetensors.py), clamped there once converted

    Returns:
        Converted tensor (`out` when given)
    """
    import torch
    # bf16→fp16: a value past the fp16 range is held at ±65504, never an infinity. Clamped once converted, in fp16,
    # where 65504 is exact: in bf16 the bound itself rounds to 65536, which converts to an infinity. A NaN stays one.
    clamps = tensor.dtype == torch.bfloat16 and target_dtype == torch.float16
    if out is not None:
        out.copy_(tensor.reshape(out.shape))
        return out.clamp_(-65504.0, 65504.0) if clamps else out

    if tensor.dtype == target_dtype:
        return tensor

    if not tensor.is_floating_point():
        return tensor.to(target_dtype)

    if clamps:
        return tensor.to(torch.float16).clamp_(-65504.0, 65504.0)

    return tensor.to(target_dtype)
