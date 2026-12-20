"""Busy re-plan with measured runtime_growth caps stale free readings (#3647).

On unified memory (Apple Silicon mps:0 / metal:0), consecutive vm_stat probes
can drift by a few hundred MB between the initial solve, `_busy_readings()`,
and the busy re-plan's `_prepare_devices()`. Previously, `_prepare_devices()`
sized the busy rung from the stale `_busy_caps` reading while storing the new
(lower) `reading.free_mb` for `execution_door`, causing the busy re-plan to
shut its own execution door when `live_free_mb >= declared_budget` yet
`live_free_mb - runtime_growth_mb < declared_budget` (Qwen3.8-27B Mac).

Both PyTorch and Triton Prism solvers must cap `_busy_caps` by the door's
`free_mb` and by the current `reading.free_mb` so the busy budget is always
`<= live_free_mb - runtime_growth_mb` and `execution_door` passes cleanly.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism.structure import DeviceBrand as PTBrand, DeviceSpec as PTDeviceSpec, PrismProfile as PTPrismProfile
from neurobrix.triton.prism.structure import DeviceBrand as TRBrand, DeviceSpec as TRDeviceSpec, PrismProfile as TRPrismProfile
from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver


def _unified_profile(solver_cls, device_type: str, arch: str):
    _DS = PTDeviceSpec if solver_cls is PyTorchPrismSolver else TRDeviceSpec
    _PP = PTPrismProfile if solver_cls is PyTorchPrismSolver else TRPrismProfile
    _BR = PTBrand if solver_cls is PyTorchPrismSolver else TRBrand
    dev = _DS(
        index=0,
        name="Apple M4 Pro",
        memory_mb=18186,
        compute_capability="metal",
        supports_dtypes=["float32", "float16", "bfloat16"],
        architecture=arch,
        brand=_BR.APPLE,
        unified_memory=True,
    )
    return _PP(
        id="apple-m4-pro-test",
        vendor="apple",
        devices=[dev],
        cpu=SimpleNamespace(ram_mb=24576, cores=12),
    )


@pytest.mark.parametrize(
    "solver_cls,device_type,arch,mode",
    [
        (PyTorchPrismSolver, "mps", "apple_m4_pro", "compiled"),
        (TritonPrismSolver, "metal", "apple_m4_pro", "triton"),
    ],
)
def test_prepare_devices_caps_busy_budget_against_live_reading_and_runtime_growth(
    monkeypatch, solver_cls, device_type, arch, mode
):
    """When live_free drops between _busy_readings() and _prepare_devices(),
    the busy budget must use min(_busy, live_free) minus runtime_growth_mb so
    planned_mb <= budget always passes execution_door."""
    solver = solver_cls()
    solver._mode = mode
    solver._growth_model = "test-model"
    profile = _unified_profile(solver_cls, device_type, arch)
    dev_str = profile.devices[0].get_device_string()

    # Simulate Qwen3.8-27B Mac numbers:
    # declared pool = 17420 MB, runtime_growth = 3146 MB -> declared budget = 14274 MB.
    # _busy_caps sampled 17134 MB (stale higher), while current live_free dropped to 16830 MB.
    # Notice live_free (16830) >= declared_budget (14274), while live_free - growth (13684) < 14274.
    solver._busy_caps = {dev_str: 17134.0}
    monkeypatch.setattr(solver, "_runtime_growth_fact", lambda _spec: (3146.0, "measured"))

    if solver_cls is PyTorchPrismSolver:
        from neurobrix.pytorch.prism import memory_budget as MB
        from neurobrix.pytorch.prism import solver as SMOD
    else:
        from neurobrix.triton.prism import memory_budget as MB
        from neurobrix.triton.prism import solver as SMOD

    monkeypatch.setattr(SMOD, "_census_shadow_active", lambda: False)
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.setattr(
        SMOD,
        "memory_state",
        lambda: SimpleNamespace(total_mb=24576.0, available_mb=16830.0, measured=True, source="vm_stat"),
    )
    monkeypatch.setattr(
        solver,
        "_device_reading",
        lambda _dev, _cap, _host, _prof: MB.DeviceReading(
            kind="device",
            capacity_mb=17420.0,
            free_mb=16830.0,
            unified=True,
            held_by_others_mb=0.0,
            measured=True,
            source="vm_stat",
        ),
    )

    devs = solver._prepare_devices(profile)
    assert len(devs) == 1
    d = devs[0]
    assert d.live_free_mb == pytest.approx(16830.0)
    # Budget must be capped at 16830 - 3146 = 13684 MB (NOT stale 17134 - 3146 = 13988 MB).
    assert d.budget_mb == pytest.approx(13684.0)
    assert d.capacity_mb == pytest.approx(13684.0)

    # A plan filling the entire busy budget (13684 MB) must pass execution_door cleanly.
    plan = SimpleNamespace(execution_door=None, execution_door_mb=None)
    assert solver._shut_door(plan, d, d.budget_mb, dev_str) is False
    assert plan.execution_door is None


@pytest.mark.parametrize(
    "solver_cls,device_type,arch,mode",
    [
        (PyTorchPrismSolver, "mps", "apple_m4_pro", "compiled"),
        (TritonPrismSolver, "metal", "apple_m4_pro", "triton"),
    ],
)
def test_prepare_devices_keeps_lower_busy_cap_when_live_reading_recovers(
    monkeypatch, solver_cls, device_type, arch, mode
):
    """When live_free recovers above _busy_caps between _busy_readings() and
    _prepare_devices(), the busy budget still honors _busy_caps (never widens
    beyond the busy re-plan target) and passes execution_door cleanly."""
    solver = solver_cls()
    solver._mode = mode
    solver._growth_model = "test-model"
    profile = _unified_profile(solver_cls, device_type, arch)
    dev_str = profile.devices[0].get_device_string()

    solver._busy_caps = {dev_str: 16830.0}
    monkeypatch.setattr(solver, "_runtime_growth_fact", lambda _spec: (3146.0, "measured"))

    if solver_cls is PyTorchPrismSolver:
        from neurobrix.pytorch.prism import memory_budget as MB
        from neurobrix.pytorch.prism import solver as SMOD
    else:
        from neurobrix.triton.prism import memory_budget as MB
        from neurobrix.triton.prism import solver as SMOD

    monkeypatch.setattr(SMOD, "_census_shadow_active", lambda: False)
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.setattr(
        SMOD,
        "memory_state",
        lambda: SimpleNamespace(total_mb=24576.0, available_mb=17134.0, measured=True, source="vm_stat"),
    )
    monkeypatch.setattr(
        solver,
        "_device_reading",
        lambda _dev, _cap, _host, _prof: MB.DeviceReading(
            kind="device",
            capacity_mb=17420.0,
            free_mb=17134.0,
            unified=True,
            held_by_others_mb=0.0,
            measured=True,
            source="vm_stat",
        ),
    )

    devs = solver._prepare_devices(profile)
    assert len(devs) == 1
    d = devs[0]
    assert d.live_free_mb == pytest.approx(17134.0)
    assert d.budget_mb == pytest.approx(13684.0)

    plan = SimpleNamespace(execution_door=None, execution_door_mb=None)
    assert solver._shut_door(plan, d, d.budget_mb, dev_str) is False
    assert plan.execution_door is None
