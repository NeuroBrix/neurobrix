"""PyTorch Flow Handler for `flow.type: face_restoration` (Amendment 69)."""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps
from neurobrix.pytorch.core.flow.picture_preparation import PyTorchVisionFlowIO


def make_face_session_generator(seed: int) -> Any:
    """Create a dedicated CPU torch.Generator for multi-frame `FaceEnhancementSession`."""
    import torch
    return torch.Generator(device="cpu").manual_seed(int(seed))


@register_flow("face_restoration")
class FaceRestorationHandler(PyTorchVisionFlowIO, FaceRestorationSteps, ComponentFlowHandler):
    """PyTorch-branch face restoration flow handler."""

    def _make_noise_drawer(
        self,
        seed: Optional[int],
        noise_inputs: Sequence[Tuple[str, Tuple[int, ...]]],
        *,
        session_gen: Any = None,
    ) -> Callable[[], List[np.ndarray]]:
        if not noise_inputs:
            return lambda: []
        import torch
        shapes = [tuple(int(d) for d in sh) for _, sh in noise_inputs]
        if session_gen is not None:
            return lambda: [torch.randn(sh, generator=session_gen, dtype=torch.float32).numpy() for sh in shapes]
        from neurobrix.pytorch import run_stream
        if seed is not None:
            run_stream.set_run_seed(int(seed))
        return lambda: [run_stream.next_normal(sh, torch.float32).numpy() for sh in shapes]
