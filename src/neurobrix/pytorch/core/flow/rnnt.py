"""The transducer flow of the PyTorch engine (`core/flow/transducer.py`): the decoder's step graph and the joint
network's graph run by their executors, which place what they are fed."""
from typing import Any, Dict, List, Tuple

import torch

from neurobrix.core.flow.base import register_flow
from neurobrix.core.flow.transducer import TransducerSteps
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output, preprocess_audio_input
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler


@register_flow("rnnt")
class RNNTEngine(TransducerSteps, TorchComponentFlowHandler):
    """Sound -> encoder -> greedy search over the decoder's step and the joint network -> text."""

    def _read_sound(self, audio: Dict[str, Any], stages: List[Dict[str, Any]]) -> None:
        preprocess_audio_input(self.ctx, audio, stages)

    def _write_text(self) -> None:
        postprocess_text_output(self.ctx)

    def _release(self) -> None:
        release_flow_memory(self.ctx.primary_device)

    def _tokens(self, component: str, token: int) -> torch.Tensor:
        return torch.tensor([[token]], dtype=torch.int64, device=self.ctx.executors[component].device)

    def _zeros(self, component: str, shape: Tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=self.ctx.compute_dtype(component), device=self.ctx.executors[component].device)

    def _fed(self, component: str, vectors: torch.Tensor) -> torch.Tensor:
        return vectors.to(device=self.ctx.executors[component].device, dtype=self.ctx.compute_dtype(component))

    def _scores(self, scores: torch.Tensor):
        return scores.float().cpu().numpy().reshape(-1)
