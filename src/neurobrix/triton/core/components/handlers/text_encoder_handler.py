"""The Triton branch's part of the text encoder handler (`core/components/handlers/text_encoder_handler.py`)."""
from __future__ import annotations

from typing import Sequence


def cat(tensors: Sequence, dim: int):
    """Concatenate `tensors` along `dim` using `nbxtensor.cat`."""
    import nbxtensor as nt
    return nt.cat(tensors, dim=dim)
