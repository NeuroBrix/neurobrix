"""The PyTorch branch's part of the text encoder handler (`core/components/handlers/text_encoder_handler.py`): the
concatenation of torch tensors, which have no class-level `cat` (NBXTensor has its own)."""
from __future__ import annotations

from typing import Sequence

import torch


def cat(tensors: Sequence[torch.Tensor], dim: int) -> torch.Tensor:
    """`tensors` joined along `dim`."""
    return torch.cat(tensors, dim=dim)
