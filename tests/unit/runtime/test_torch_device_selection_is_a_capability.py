"""Tests for declared backend capability routing in `neurobrix.pytorch.device.set_torch_device`."""
from __future__ import annotations

import pytest
import torch

from neurobrix.pytorch.device import _TORCH_HAS_DEVICE_SELECTION, set_torch_device


def test_torch_device_selection_is_a_capability(monkeypatch):
    assert _TORCH_HAS_DEVICE_SELECTION == {
        "cuda": True,
        "hip": True,
        "metal": False,
        "cpu": False,
    }

    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: calls.append(dev))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    for backend in ("metal", "cpu"):
        monkeypatch.setenv("NBX_GPU_BACKEND", backend)
        set_torch_device(0)
        assert calls == []

    for backend in ("cuda", "hip"):
        calls.clear()
        monkeypatch.setenv("NBX_GPU_BACKEND", backend)
        set_torch_device(2)
        assert calls == [2]

    monkeypatch.setenv("NBX_GPU_BACKEND", "xpu")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        set_torch_device(0)
