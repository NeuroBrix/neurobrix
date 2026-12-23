"""Triton Flow Handler for `flow.type: face_restoration` (Amendment 69) - zero torch."""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from nbxtensor import DType
from nbxtensor.random import Generator as NBXGenerator

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.triton import run_stream
from neurobrix.triton.flow.picture_preparation import TritonVisionFlowIO


def make_face_session_generator(seed: int) -> Any:
    """Create a dedicated nbxtensor.random.Generator for multi-frame `FaceEnhancementSession`."""
    return NBXGenerator(int(seed))


class TritonFaceRestorationHandler(TritonVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """Triton-branch face restoration flow handler (zero torch dependency)."""

    def _make_noise_drawer(
        self,
        seed: Optional[int],
        noise_inputs: Sequence[Tuple[str, Tuple[int, ...]]],
        *,
        session_gen: Any = None,
    ) -> Callable[[], List[np.ndarray]]:
        if not noise_inputs:
            return lambda: []
        shapes = [tuple(int(d) for d in sh) for _, sh in noise_inputs]
        if session_gen is not None:
            return lambda: [np.asarray(session_gen.normal(sh, dtype="float32"), dtype=np.float32) for sh in shapes]
        if seed is not None:
            run_stream.set_run_seed(int(seed))
        return lambda: [np.asarray(run_stream.next_normal(sh, dtype=DType.float32), dtype=np.float32) for sh in shapes]
