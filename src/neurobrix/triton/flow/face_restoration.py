"""Triton Flow Handler for `flow.type: face_restoration` (Amendment 69) - zero torch."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from nbxtensor import DType

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.triton import run_stream
from neurobrix.triton.flow.picture_preparation import TritonVisionFlowIO


class TritonFaceRestorationHandler(TritonVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """Triton-branch face restoration flow handler (zero torch dependency)."""

    def _make_noise_drawer(
        self,
        seed: Optional[int],
        noise_inputs: Sequence[Tuple[str, Tuple[int, ...]]],
        *,
        keep_stream: bool = False,
    ) -> Callable[[], List[np.ndarray]]:
        if not noise_inputs:
            return lambda: []
        if seed is not None and not keep_stream:
            run_stream.set_run_seed(int(seed))
        shapes = [sh for _, sh in noise_inputs]
        return lambda: [np.asarray(run_stream.next_normal(sh, dtype=DType.float32), dtype=np.float32) for sh in shapes]
