"""The audio flow on torch tensors: `core/flow/spoken_text.SpokenText` with this branch's placement. Mirror:
`triton/flow/audio.py`."""
from __future__ import annotations

import numpy as np
import torch

from neurobrix.core.flow.base import register_flow
from neurobrix.core.flow.spoken_text import SpokenText
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler
from neurobrix.pytorch.core.io.constants_file import read_pickled_tensors, read_stored_constants


@register_flow("audio")
class AudioEngine(SpokenText, TorchComponentFlowHandler):
    """The PyTorch branch's audio flow."""

    _stored_constants = staticmethod(read_stored_constants)
    _pickled_tensors = staticmethod(read_pickled_tensors)

    def _place(self, values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(values).to(self.ctx.primary_device)

    def _host(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().float().cpu().numpy()
