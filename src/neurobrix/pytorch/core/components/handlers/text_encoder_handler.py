"""The PyTorch branch's part of the text encoder handler (`core/components/handlers/text_encoder_handler.py`): the
concatenation of torch tensors, which have no class-level `cat` (NBXTensor has its own); torch's own `cat` is the
name the common handler reads through the branch door."""
from __future__ import annotations

from torch import cat

__all__ = ["cat"]
