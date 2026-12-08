"""The PyTorch branch's component flow handler: the common `ComponentFlowHandler` (core/flow/base.py) with the
compiled handlers' reading of a component's primary output, a `torch.Tensor`. The Triton handlers that read outputs
(audio_llm, vlm, rnnt, encoder_decoder, tts_llm) define their own, on NBXTensor."""
from __future__ import annotations

from typing import Optional

import torch

from neurobrix.core.flow.base import ComponentFlowHandler


class TorchComponentFlowHandler(ComponentFlowHandler):
    """A `ComponentFlowHandler` of the PyTorch branch whose flow reads its components' outputs (the audio, audio-LLM,
    encoder-decoder and VLM handlers, and the legs the VLM handler runs)."""

    def _get_component_output(self, comp_name: str) -> Optional[torch.Tensor]:
        """A component's primary output tensor: the first of its `output_0`, `last_hidden_state`, `output` variables
        that holds a torch tensor; None when none does."""
        resolved = self.ctx.variable_resolver.resolved
        for key in [f"{comp_name}.output_0", f"{comp_name}.last_hidden_state", f"{comp_name}.output"]:
            if key in resolved and isinstance(resolved[key], torch.Tensor):
                return resolved[key]
        return None
