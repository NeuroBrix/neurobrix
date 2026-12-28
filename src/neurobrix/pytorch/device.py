"""PyTorch-branch device selection helpers."""
from __future__ import annotations

import os

import torch

#: Whether PyTorch offers a device-selection call for this backend. CUDA and
#: ROCm number their devices and require one to be current before a launch.
#: Metal and CPU are single-device backends with no `set_device` selection.
#:
#: This is a capability, not a vendor test - adding a backend is adding a row.
_TORCH_HAS_DEVICE_SELECTION = {"cuda": True, "hip": True, "metal": False, "cpu": False}


def _torch_backend() -> str:
    """Detect the active PyTorch backend."""
    env_backend = os.environ.get("NBX_GPU_BACKEND")
    if env_backend:
        return env_backend.strip().lower()
    if getattr(torch.version, "hip", None):
        return "hip"
    if getattr(torch.version, "cuda", None):
        return "cuda"
    if getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
        return "metal"
    return "cpu"


def _selects(backend: str) -> bool:
    """Whether PyTorch selects a device on `backend`; a backend with no row is refused by name."""
    selects = _TORCH_HAS_DEVICE_SELECTION.get(backend)
    if selects is None:
        raise RuntimeError(
            f"ZERO FALLBACK: backend {backend!r} does not say whether torch "
            f"selects a device on it "
            f"({sorted(_TORCH_HAS_DEVICE_SELECTION)}). Adding a backend is "
            f"adding a row, not guessing."
        )
    return selects


def current_torch_card() -> torch.device:
    """The device this process computes on, as torch names it: the current card where torch numbers them ("cuda", CUDA
    and ROCm alike), "mps" on Metal, the processor on a machine without a card."""
    backend = _torch_backend()
    if _selects(backend):
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("mps" if backend == "metal" else "cpu")


def set_torch_device(device) -> None:
    """Make `device` current for PyTorch, where the backend declares device selection."""
    if not _selects(_torch_backend()):
        return
    if isinstance(device, torch.device) and device.type == "cpu":
        return
    torch.cuda.set_device(device)
