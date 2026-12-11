"""Unit tests for Triton input_synthesizer and variable_resolver _np_dtype handling (zero torch)."""
from __future__ import annotations

import types

import numpy as np
import pytest

import nbxtensor
import neurobrix.triton.core.runtime.resolution.input_synthesizer as isyn
import neurobrix.triton.core.runtime.resolution.variable_resolver as vr


class _FakeTensor:
    def __init__(self, arr: np.ndarray, dtype=None) -> None:
        self.arr = arr
        self.shape = arr.shape
        self.dtype = dtype if dtype is not None else arr.dtype
        self.device = types.SimpleNamespace(kind="cpu", index=0)

    def to(self, dt):
        return _FakeTensor(self.arr, dtype=dt)

    def to_device(self, _dev):
        return self


@pytest.mark.parametrize(
    "dtype_spec,expected_nbx,expected_np",
    [
        ("fp32", nbxtensor.DType.float32, np.float32),
        ("fp16", nbxtensor.DType.float16, np.float16),
        ("bf16", nbxtensor.DType.bfloat16, np.float32),
        ("float32", nbxtensor.DType.float32, np.float32),
        ("bfloat16", nbxtensor.DType.bfloat16, np.float32),
        ("torch.float16", nbxtensor.DType.float16, np.float16),
        ("bool", nbxtensor.DType.bool_, np.bool_),
    ],
)
def test_synthesis_constructors_all_dtype_aliases(monkeypatch, dtype_spec, expected_nbx, expected_np):
    monkeypatch.setattr(isyn, "Tensor", types.SimpleNamespace(from_numpy=lambda arr: _FakeTensor(arr)))
    full2, filled, latent_ids = isyn.synthesis_constructors(None, dtype_spec, "float32")

    t_full2 = full2([1, 0] if expected_nbx == nbxtensor.DType.bool_ else [1.0, 2.0], 3)
    assert t_full2.shape == (3, 2)
    assert t_full2.dtype == expected_nbx
    assert t_full2.arr.dtype == expected_np

    t_filled = filled((2, 2), True if expected_nbx == nbxtensor.DType.bool_ else 1.5)
    assert t_filled.shape == (2, 2)
    assert t_filled.dtype == expected_nbx
    assert t_filled.arr.dtype == expected_np

    t_lat = latent_ids(2, 4, dtype_spec)
    assert t_lat.shape == (8, 3) and t_lat.dtype == expected_nbx


@pytest.mark.parametrize(
    "dtype_spec,expected_nbx,expected_np,fill_val",
    [
        ("fp32", nbxtensor.DType.float32, np.float32, 1.5),
        ("fp16", nbxtensor.DType.float16, np.float16, 2.0),
        ("bf16", nbxtensor.DType.bfloat16, np.float32, -1.0),
        ("bool", nbxtensor.DType.bool_, np.bool_, True),
    ],
)
def test_allocate_nbx_full_init_all_dtype_aliases(monkeypatch, dtype_spec, expected_nbx, expected_np, fill_val):
    monkeypatch.setattr(vr.nbxtensor, "Tensor", types.SimpleNamespace(from_numpy=lambda arr: _FakeTensor(arr)))
    t = vr.allocate_nbx(
        name="x",
        init_type="full",
        shape=(2, 3),
        dtype_str=dtype_spec,
        device="cpu",
        defaults={},
        dump_fn=lambda _n, _fn: None,
        resolver_node={"fill_value": fill_val},
    )
    assert t.shape == (2, 3)
    assert t.dtype == expected_nbx
    assert t.arr.dtype == expected_np
