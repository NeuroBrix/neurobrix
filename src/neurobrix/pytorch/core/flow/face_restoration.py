"""PyTorch Flow Handler for `flow.type: face_restoration` (Amendment 69)."""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.core.module.vision.face_restoration import FACE_NOISE_SIZES
from neurobrix.pytorch.core.flow.picture_preparation import PyTorchVisionFlowIO


@register_flow("face_restoration")
class FaceRestorationHandler(PyTorchVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """PyTorch-branch face restoration flow handler."""

    def _make_noise_drawer(self, seed: Optional[int]) -> Callable[[], List[np.ndarray]]:
        import torch
        from neurobrix.pytorch import run_stream
        if seed is not None:
            run_stream.set_run_seed(int(seed))
        return lambda: [run_stream.next_normal((1, 1, s, s), torch.float32).numpy() for s in FACE_NOISE_SIZES]
