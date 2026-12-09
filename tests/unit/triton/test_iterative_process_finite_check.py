"""Diffusion loop finite-state guard checks Tensor.nbx_dtype against DType."""
from __future__ import annotations

import numpy as np
import pytest
import nbxtensor
from nbxtensor import DType

from neurobrix.triton.flow.iterative_process import _gate_loop_state_finite


def test_non_finite_cpu_tensor_checked_via_nbx_dtype_raises_runtime_error(monkeypatch):
    arr = np.array([[1.0, float("nan")]], dtype=np.float32)
    t = nbxtensor.from_numpy(arr, device="cpu")
    monkeypatch.setattr(nbxtensor, "all", lambda cond: type("_S", (), {"item": lambda self: False})())
    monkeypatch.setattr(nbxtensor, "isfinite", lambda x: x)
    with pytest.raises(RuntimeError, match="non-finite diffusion loop state"):
        _gate_loop_state_finite(t, step_idx=0, timestep=10.0, comp_name="unet")
