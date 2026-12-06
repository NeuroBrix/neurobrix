"""PyTorch-branch device selection helpers (zero `nbxtensor`)."""
from __future__ import annotations

import torch


def set_torch_device(device) -> None:
    """Make `device` current for PyTorch when CUDA/HIP device selection is available."""
    if not torch.cuda.is_available():
        return
    if isinstance(device, torch.device) and device.type != "cuda":
        return
    torch.cuda.set_device(device)
