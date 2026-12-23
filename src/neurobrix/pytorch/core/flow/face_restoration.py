"""PyTorch Flow Handler for `flow.type: face_restoration` (Amendment 69)."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.pytorch.core.flow.picture_preparation import PyTorchVisionFlowIO


@register_flow("face_restoration")
class FaceRestorationHandler(PyTorchVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """PyTorch-branch face restoration flow handler."""

    def _make_noise_drawer(
        self,
        seed: Optional[int],
        noise_inputs: Sequence[Tuple[str, Tuple[int, ...]]],
        *,
        keep_stream: bool = False,
    ) -> Callable[[], List[np.ndarray]]:
        if not noise_inputs:
            return lambda: []
        import torch
        from neurobrix.pytorch import run_stream
        if seed is not None and not keep_stream:
            run_stream.set_run_seed(int(seed))
        shapes = [sh for _, sh in noise_inputs]
        return lambda: [run_stream.next_normal(sh, torch.float32).numpy() for sh in shapes]
