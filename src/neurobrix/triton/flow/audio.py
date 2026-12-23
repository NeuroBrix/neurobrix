"""The audio flow on the library's tensors: `core/flow/spoken_text.SpokenText` with this branch's placement. No torch.
Mirror: `pytorch/core/flow/audio.py`."""
from __future__ import annotations

import numpy as np
from nbxtensor import Tensor
from nbxtensor import device as _nbx_device
from nbxtensor.io import read_pickled_tensors, read_stored_constants
from nbxtensor.memory import parse_device_idx

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.spoken_text import SpokenText
from neurobrix.triton.core.flow.shared_steps import float32_host


class TritonAudioEngine(SpokenText, ComponentFlowHandler):
    """The Triton branch's audio flow."""

    _stored_constants = staticmethod(read_stored_constants)
    _pickled_tensors = staticmethod(read_pickled_tensors)
    _host = staticmethod(float32_host)

    def _place(self, values: np.ndarray) -> Tensor:
        _nbx_device.select(parse_device_idx(self.ctx.primary_device))
        return Tensor.from_numpy(values)
