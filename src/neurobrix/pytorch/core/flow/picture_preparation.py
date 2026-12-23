"""PyTorch Flow Handler for `flow.type: picture_preparation` (Amendment 69)."""
from __future__ import annotations

import numpy as np

from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.picture_preparation_steps import PicturePreparationSteps
from neurobrix.core.memory.manager import release_flow_memory


class PyTorchVisionFlowIO:
    """Shared PyTorch host/device tensor bridge for vision preparation and face restoration flows."""

    def _to_device_tensor(self, arr: np.ndarray, comp_name: str):
        import torch
        dt = self.ctx.compute_dtype(comp_name)
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        return t.to(device=self.ctx.primary_device, dtype=dt)

    def _to_host_numpy(self, tensor) -> np.ndarray:
        if isinstance(tensor, np.ndarray):
            return np.asarray(tensor, dtype=np.float32)
        return tensor.detach().float().cpu().numpy()

    def _release_memory(self) -> None:
        release_flow_memory(self.ctx.primary_device)


@register_flow("picture_preparation")
class PicturePreparationHandler(PyTorchVisionFlowIO, PicturePreparationSteps, ComponentFlowHandler):
    """PyTorch-branch picture preparation flow handler."""
