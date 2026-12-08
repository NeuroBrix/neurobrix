"""Tests for Prism slow-plan detection and honest duration/rate estimates (both twins)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from neurobrix.pytorch.prism import slow_plan as pt_slow
from neurobrix.triton.prism import slow_plan as tr_slow


def _plan(strategy: str, *, estimated_s=None, total_memory_mb: float = 0.0, components=None):
    return SimpleNamespace(
        strategy=strategy,
        estimated_s=estimated_s,
        total_memory_mb=total_memory_mb,
        components=components or {},
        component_memory={},
    )


def _gpu_profile(*, memory_gbps=None, h2d_gbps=None, host_memory_gbps=None):
    dev_measured = {}
    if memory_gbps is not None:
        dev_measured["memory_gbps"] = memory_gbps
    if h2d_gbps is not None:
        dev_measured["h2d_gbps"] = h2d_gbps
    host_measured = {}
    if host_memory_gbps is not None:
        host_measured["host_memory_gbps"] = host_memory_gbps
    return SimpleNamespace(
        devices=[SimpleNamespace(measured=dev_measured)],
        host_measured=host_measured or None,
    )


def _cpu_only_profile(*, host_memory_gbps=None):
    host_measured = {"host_memory_gbps": host_memory_gbps} if host_memory_gbps is not None else None
    return SimpleNamespace(devices=[], host_measured=host_measured)


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_fast_gpu_plan_under_one_hour_requires_no_consent(mod):
    res = mod.assess_slow_plan(_plan("single_gpu", estimated_s=45.0), hw_profile=_gpu_profile(), tokens=100)
    assert res.requires_slow_consent is False
    assert res.strategy == "single_gpu"
    assert res.estimate_s == pytest.approx(45.0)
    assert res.estimate_rate is not None
    assert res.estimate_rate["unit"] == "tok/s"
    assert res.estimate_display


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["cpu_offload", "zero3", "layer_streaming"])
def test_offload_strategies_always_require_consent(mod, strategy):
    res = mod.assess_slow_plan(_plan(strategy, estimated_s=120.0), hw_profile=_gpu_profile(), tokens=100)
    assert res.requires_slow_consent is True
    assert res.strategy_label
    assert res.estimate_s == pytest.approx(120.0)


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["full_cpu", "cpu_only", "cpu_execution", "cpu_streaming"])
def test_gpu_machine_falling_back_to_cpu_requires_consent(mod, strategy):
    res = mod.assess_slow_plan(_plan(strategy, estimated_s=120.0), hw_profile=_gpu_profile(), tokens=100)
    assert res.requires_slow_consent is True
    assert res.strategy_label
    assert res.estimate_s == pytest.approx(120.0)


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["cpu_execution", "full_cpu", "cpu_only"])
def test_cpu_only_machine_under_one_hour_requires_no_consent(mod, strategy):
    res = mod.assess_slow_plan(_plan(strategy, estimated_s=120.0), hw_profile=_cpu_only_profile(), tokens=100)
    assert res.requires_slow_consent is False
    assert res.estimate_s == pytest.approx(120.0)


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_cpu_only_machine_component_on_cpu_under_one_hour_requires_no_consent(mod):
    comp = {"model": SimpleNamespace(strategy="cpu_execution", device="cpu")}
    res = mod.assess_slow_plan(_plan("component_placement", estimated_s=60.0, components=comp), hw_profile=_cpu_only_profile())
    assert res.requires_slow_consent is False


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_cpu_only_machine_at_or_above_one_hour_requires_no_consent(mod):
    """On a CPU-only machine CPU execution is the plan, not a fall to the host: no consent, whatever the estimate."""
    res = mod.assess_slow_plan(_plan("cpu_execution", estimated_s=3600.0), hw_profile=_cpu_only_profile(), tokens=100)
    assert res.requires_slow_consent is False
    assert res.estimate_s == pytest.approx(3600.0)
    assert "1h 00m" in res.estimate_display


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_gpu_plan_at_or_above_one_hour_requires_no_consent(mod):
    """A plan that computes on the card never asks, however long its estimate: the estimate is said, not gated on."""
    res = mod.assess_slow_plan(_plan("single_gpu", estimated_s=3600.0), hw_profile=_gpu_profile(), steps=200)
    assert res.requires_slow_consent is False
    assert res.estimate_s == pytest.approx(3600.0)
    assert res.estimate_rate == {"value": 18.0, "unit": "s/step"}
    assert "1h 00m" in res.estimate_display
    assert "s/step" in res.estimate_display


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_missing_prism_estimate_is_absent_without_fallback_estimator(mod):
    res = mod.assess_slow_plan(
        _plan("cpu_offload", estimated_s=None, total_memory_mb=20000.0),
        hw_profile=_gpu_profile(h2d_gbps=10.0, host_memory_gbps=50.0),
        tokens=100,
    )
    assert res.requires_slow_consent is True
    assert res.estimate_s is None
    assert res.estimate_rate is None
    assert res.estimate_display is None


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_a_zero3_plan_is_said_as_gpu_compute_never_as_cpu_offload(mod):
    """zero3 keeps the weights in system RAM and computes on the GPU: its label never reads "CPU offload" (a reader
    takes that for a run on the processor), whether the plan or one of its components (`zero3:<device>`) carries it."""
    whole = mod.assess_slow_plan(_plan("zero3"), hw_profile=_gpu_profile())
    part = mod.assess_slow_plan(_plan("single_gpu", components={"lm": SimpleNamespace(strategy="", device="zero3:cuda:0")}),
                                hw_profile=_gpu_profile())
    for res in (whole, part):
        assert res.requires_slow_consent is True and res.strategy == "zero3"
        assert "CPU offload" not in res.strategy_label and "GPU" in res.strategy_label, res.strategy_label
        assert "system RAM" in res.strategy_label
