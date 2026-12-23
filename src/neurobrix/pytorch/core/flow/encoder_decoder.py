"""The encoder-decoder flow on torch tensors: `core/flow/encoder_decoder.WindowedTranscription` with this branch's
placement, decoder cache, head and draw. Mirror: `triton/flow/encoder_decoder.py`."""
from __future__ import annotations

import numpy as np
import torch

from neurobrix.core.flow.base import register_flow
from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
from neurobrix.core.flow.encoder_decoder import WindowedTranscription
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.pytorch.core.device_utils import device_multinomial
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler
from neurobrix.pytorch.core.flow.logits_head import LogitsHead


@register_flow("encoder_decoder")
class EncoderDecoderEngine(WindowedTranscription, TorchComponentFlowHandler):
    """The PyTorch branch's encoder-decoder flow."""

    SIDE = "torch"
    _steps = DecodeSteps

    def _place_window(self, window: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(window).to(device=self.ctx.primary_device, dtype=self.ctx.compute_dtype(self._encoder))

    def _place_ids(self, ids: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(ids).to(self.ctx.primary_device)

    def _open_cache(self, decoder: str, positions: int):
        return open_decoder_cache(self.ctx, decoder, positions)

    def _head(self, component):
        return LogitsHead(self.ctx, self._ensure_weights_loaded, component)

    def _row(self, logits: torch.Tensor) -> np.ndarray:
        return logits[0, -1].detach().float().cpu().numpy()

    def _rows(self, logits: torch.Tensor) -> np.ndarray:
        return logits[0].detach().float().cpu().numpy()

    def _to_numpy_f32(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().float().cpu().numpy()

    def draw(self, row: np.ndarray, temperature: float) -> int:
        scores = torch.from_numpy(row).to(self.ctx.primary_device)
        return int(device_multinomial(torch.softmax(scores / temperature, dim=-1), 1).item())

    def _release(self) -> None:
        release_flow_memory(self.ctx.primary_device)
