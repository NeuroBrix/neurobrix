"""Card-less unit tests for scheduler _timesteps_host cache and RectifiedFlowScheduler mapping."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor import DType
from neurobrix import branch_door
from neurobrix.triton.scheduler import (
    ddim as ddim_mod,
    dpm_solver_pp as dpm_mod,
    euler as euler_mod,
    flow_euler as flow_euler_mod,
    unipc_multistep as unipc_mod,
)
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from neurobrix.triton.scheduler.flow_euler import TritonFlowEulerScheduler


class _FakeTensor:
    """Minimal Tensor stub for card-less scheduler tests that counts .item() calls."""

    item_calls = 0

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @classmethod
    def from_numpy(cls, arr: np.ndarray, device=None) -> "_FakeTensor":
        return cls(np.array(arr, copy=True))

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def nbx_dtype(self):
        return DType.float32

    @property
    def dtype(self):
        return DType.float32

    def to(self, dtype):
        return self

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def narrow(self, dim: int, start: int, length: int) -> "_FakeTensor":
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _FakeTensor(self._arr[tuple(sl)])

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def item(self):
        _FakeTensor.item_calls += 1
        return self._arr.item()

    def __add__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + val)

    def __radd__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(val + self._arr)

    def __sub__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - val)

    def __rsub__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(val - self._arr)

    def __mul__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * val)

    def __rmul__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(val * self._arr)

    def __truediv__(self, other):
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr / val)


def _patch_fake_tensor(monkeypatch) -> None:
    _FakeTensor.item_calls = 0
    for mod in (ddim_mod, dpm_mod, euler_mod, flow_euler_mod, unipc_mod):
        monkeypatch.setattr(mod, "Tensor", _FakeTensor)
    import nbxtensor
    monkeypatch.setattr(nbxtensor, "randn_like", lambda t: _FakeTensor(np.ones_like(t._arr)))
    monkeypatch.setattr(ddim_mod.nt, "clamp", lambda x, lo, hi: _FakeTensor(np.clip(x._arr, lo, hi)))


@pytest.mark.parametrize(
    "sched_factory,expected_type",
    [
        (lambda: ddim_mod.TritonDDIMScheduler({}), int),
        (lambda: dpm_mod.TritonDPMSolverPPScheduler({}), int),
        (lambda: euler_mod.TritonEulerDiscreteScheduler({}), float),
        (lambda: euler_mod.TritonEulerAncestralDiscreteScheduler({}), float),
        (lambda: flow_euler_mod.TritonFlowEulerScheduler({}), float),
        (lambda: unipc_mod.TritonUniPCMultistepScheduler({}), int),
    ],
)
def test_schedulers_cache_host_timesteps_and_zero_item_calls_in_step(
    monkeypatch, sched_factory, expected_type
) -> None:
    """After set_timesteps(), stepping with scheduler.timesteps[i] makes zero .item() calls."""
    _patch_fake_tensor(monkeypatch)
    sched = sched_factory()
    sched.set_timesteps(5)

    assert isinstance(sched._timesteps_host, list)
    assert len(sched._timesteps_host) == 5
    assert all(isinstance(v, expected_type) for v in sched._timesteps_host)
    assert _FakeTensor.item_calls == 0

    sample = _FakeTensor(np.ones((1, 4, 4, 4), dtype=np.float32))
    model_output = _FakeTensor(np.full((1, 4, 4, 4), 0.1, dtype=np.float32))

    for t in sched.timesteps:
        scaled = sched.scale_model_input(sample, t)
        sample = sched.step(model_output, t, scaled, return_dict=False)

    assert _FakeTensor.item_calls == 0


def test_uncached_tensor_falls_back_to_item(monkeypatch) -> None:
    """Passing an uncached Tensor on step 0 falls back to .item()."""
    _patch_fake_tensor(monkeypatch)
    sched = flow_euler_mod.TritonFlowEulerScheduler({})
    sched.set_timesteps(4)
    sched._timesteps_host = None

    sample = _FakeTensor(np.ones((1, 4, 4, 4), dtype=np.float32))
    model_output = _FakeTensor(np.full((1, 4, 4, 4), 0.1, dtype=np.float32))
    uncached_t = _FakeTensor(np.array([0.75], dtype=np.float32))

    sched.step(model_output, uncached_t, sample, return_dict=False)
    assert _FakeTensor.item_calls == 1


@pytest.mark.parametrize("name", ["RectifiedFlowScheduler", "rectified_flow"])
def test_factory_maps_rectified_flow_to_flow_euler(monkeypatch, name: str) -> None:
    """TritonSchedulerFactory maps RectifiedFlowScheduler / rectified_flow to TritonFlowEulerScheduler."""
    monkeypatch.setattr(branch_door, "chosen", lambda: "triton")
    sched = TritonSchedulerFactory.create({"_class_name": name})
    assert isinstance(sched, TritonFlowEulerScheduler)


def test_flow_host_timestep_helpers_avoid_item() -> None:
    """_host_timestep in image_gen and iterative_process reads _timesteps_host without .item()."""
    from types import SimpleNamespace
    from neurobrix.triton.flow.image_gen import _host_timestep as ig_host_timestep
    from neurobrix.triton.flow.iterative_process import _host_timestep as ip_host_timestep

    _FakeTensor.item_calls = 0
    sched = SimpleNamespace(_timesteps_host=[1000, 500])
    t = _FakeTensor(np.array([500.0], dtype=np.float32))

    assert ig_host_timestep(sched, 1, t) == 500.0
    assert ip_host_timestep(sched, 1, t) == 500
    assert _FakeTensor.item_calls == 0
