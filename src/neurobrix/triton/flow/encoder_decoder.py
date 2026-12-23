"""The encoder-decoder flow on the library's tensors: `core/flow/encoder_decoder.WindowedTranscription` with this
branch's placement, decoder cache, head and draw. No torch. Mirror: `pytorch/core/flow/encoder_decoder.py`."""
from __future__ import annotations

from typing import Optional

import numpy as np
from nbxtensor import DType, Tensor
from nbxtensor import device as _nbx_device
from nbxtensor.memory import parse_device_idx, release_flow_memory
from nbxtensor.random import draw_from_probabilities

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.encoder_decoder import WindowedTranscription
from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
from neurobrix.triton.flow.logits_head import LogitsHead


class TritonEncoderDecoderEngine(WindowedTranscription, ComponentFlowHandler):
    """The Triton branch's encoder-decoder flow."""

    SIDE = "triton"
    _steps = DecodeSteps

    def _place(self, values: np.ndarray) -> Tensor:
        _nbx_device.select(parse_device_idx(self.ctx.primary_device))
        return Tensor.from_numpy(values)

    _place_window = _place_ids = _place

    def _open_cache(self, decoder: str, positions: int):
        return open_decoder_cache(self.ctx, decoder, positions)

    def _head(self, component):
        return LogitsHead(self.ctx, self._ensure_weights_loaded, component)

    def _row(self, logits: Tensor) -> np.ndarray:
        if logits.nbx_dtype != DType.float32:
            logits = logits.to(DType.float32)       # a bfloat16 row has no numpy type: widened on its card
        return np.asarray(logits.numpy(), dtype=np.float32).reshape(-1)

    def _rows(self, logits: Tensor) -> np.ndarray:
        if logits.nbx_dtype != DType.float32:
            logits = logits.to(DType.float32)
        arr = np.asarray(logits.numpy(), dtype=np.float32)
        return arr[0] if arr.ndim == 3 else arr

    def _to_numpy_f32(self, tensor: Tensor) -> np.ndarray:
        if tensor.nbx_dtype != DType.float32:
            tensor = tensor.to(DType.float32)
        return np.asarray(tensor.numpy(), dtype=np.float32)

    draw = staticmethod(draw_from_probabilities)

    def _release(self) -> None:
        release_flow_memory(self.ctx.primary_device)

    def _get_component_output(self, component: str) -> Optional[Tensor]:
        """A component's primary output tensor (`<component>.output_0`); None when it made none."""
        return self.ctx.variable_resolver.resolved.get(f"{component}.output_0")
