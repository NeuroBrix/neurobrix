"""Triton Flow Handler for `flow.type: face_restoration` (Amendment 69) - zero torch."""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from nbxtensor import DType

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.core.module.vision.face_restoration import FACE_NOISE_SIZES
from neurobrix.triton import run_stream
from neurobrix.triton.flow.picture_preparation import TritonVisionFlowIO


class TritonFaceRestorationHandler(TritonVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """Triton-branch face restoration flow handler (zero torch dependency)."""

    def _make_noise_drawer(self, seed: Optional[int]) -> Callable[[], List[np.ndarray]]:
        if seed is not None:
            run_stream.set_run_seed(int(seed))
        return lambda: [np.asarray(run_stream.next_normal((1, 1, s, s), dtype=DType.float32), dtype=np.float32) for s in FACE_NOISE_SIZES]
