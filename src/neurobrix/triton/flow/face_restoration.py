"""Triton Flow Handler for `flow.type: face_restoration` (Amendment 69) - zero torch."""
from __future__ import annotations

import numpy as np
from nbxtensor import DType, from_numpy
from nbxtensor.memory import release_flow_memory

from neurobrix.core.flow.base import ComponentFlowHandler
from neurobrix.core.flow.face_restoration_steps import FaceRestorationSteps


class TritonFaceRestorationHandler(FaceRestorationSteps, ComponentFlowHandler):
    """Triton-branch face restoration flow handler (zero torch dependency)."""

    def _to_device_tensor(self, arr: np.ndarray, comp_name: str):
        dt = self.ctx.compute_dtype(comp_name)
        t = from_numpy(np.ascontiguousarray(arr, dtype=np.float32), device=self.ctx.primary_device)
        return t if t.nbx_dtype == dt else t.to(dt)

    def _to_host_numpy(self, tensor) -> np.ndarray:
        if isinstance(tensor, np.ndarray):
            return np.asarray(tensor, dtype=np.float32)
        return (tensor if tensor.nbx_dtype == DType.float32 else tensor.to(DType.float32)).numpy()

    def _release_memory(self) -> None:
        release_flow_memory(self.ctx.primary_device)
