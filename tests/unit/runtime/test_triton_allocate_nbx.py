"""Card-less unit tests for Triton-branch variable allocation (`full`, unknown; the draws are in
`test_the_two_engines_draw_the_same_initial_noise`)."""
from __future__ import annotations

import types

import nbxtensor
import numpy as np
import pytest

from neurobrix.triton.core.runtime.resolution import variable_resolver as vr


def _noop_dump(_name: str, _fn) -> None:
    return None


def test_triton_allocate_nbx_full_with_fill_value(monkeypatch):
    captured = {}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.to_dtype = None

        def to(self, dt):
            self.to_dtype = dt
            return self

    def fake_from_numpy(arr: np.ndarray):
        captured["arr"] = arr
        return _FakeTensor(arr)

    monkeypatch.setattr(vr.nbxtensor, "Tensor", types.SimpleNamespace(from_numpy=fake_from_numpy))
    out = vr.allocate_nbx("f", "full", (2, 2), "float32", "cuda", _noop_dump, {"fill_value": 3.5})
    assert captured["arr"].shape == (2, 2)
    assert captured["arr"].dtype == np.float32
    assert np.allclose(captured["arr"], 3.5)
    assert out.to_dtype is nbxtensor.DType.float32   # the member, not its str() (an IntEnum's str() is its integer)


def test_triton_allocate_nbx_full_without_fill_value_raises():
    with pytest.raises(RuntimeError, match="fill_value"):
        vr.allocate_nbx("f", "full", (2, 2), "float32", "cuda", _noop_dump, {})


def test_triton_allocate_nbx_unknown_init_type_lists_supported():
    with pytest.raises(RuntimeError, match="Supported: empty, zeros, ones, randn, uniform, full"):
        vr.allocate_nbx("x", "bogus", (1,), "float32", "cuda", _noop_dump, {})
