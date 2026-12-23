"""The transducer flow of the Triton engine (`core/flow/transducer.py`): the decoder's step graph and the joint
network's graph run by their executors, on the library's tensors. No Torch."""
from typing import Any, Dict, List, Tuple

import numpy as np

from nbxtensor import DType, Tensor
from nbxtensor.memory import release_flow_memory

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.transducer import TransducerSteps
from neurobrix.triton.audio_frontend import postprocess_text_output_np, preprocess_audio_input_np
from neurobrix.triton.flow.logits_head import beside


class TritonRNNTEngine(TransducerSteps, ComponentFlowHandler):
    """Sound -> encoder -> greedy search over the decoder's step and the joint network -> text."""

    def _read_sound(self, audio: Dict[str, Any], stages: List[Dict[str, Any]]) -> None:
        preprocess_audio_input_np(self.ctx, audio, stages)

    def _write_text(self) -> None:
        postprocess_text_output_np(self.ctx)

    def _release(self) -> None:
        release_flow_memory(self.ctx.primary_device)

    def _get_component_output(self, component: str) -> Any:
        return self.ctx.variable_resolver.resolved.get(f"{component}.output_0")

    def _tokens(self, component: str, token: int) -> Tensor:
        return beside(self.ctx.executors[component], Tensor.from_numpy(np.array([[token]], np.int64)))

    def _zeros(self, component: str, shape: Tuple[int, ...]) -> Tensor:
        zeros = Tensor.from_numpy(np.zeros(shape, np.float32)).to(self.ctx.compute_dtype(component))
        return beside(self.ctx.executors[component], zeros)

    def _fed(self, component: str, vectors: Tensor) -> Tensor:
        return beside(self.ctx.executors[component], vectors.to(self.ctx.compute_dtype(component)).contiguous())

    def _scores(self, scores: Tensor) -> np.ndarray:
        return scores.to(DType.float32).numpy().reshape(-1)
