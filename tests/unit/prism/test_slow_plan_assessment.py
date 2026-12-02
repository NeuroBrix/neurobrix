"""Red-first tests for Prism slow-plan detection and honest duration/rate estimates (both twins)."""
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


def _profile(*, memory_gbps=None, h2d_gbps=None, host_memory_gbps=None):
    dev_measured = {}
    if memory_gbps is not None:
        dev_measured["memory_gbps"] = memory_gbps
    if h2d_gbps is not None:
        dev_measured["h2d_gbps"] = h2d_gbps
    host_measured = {}
    if host_memory_gbps is not None:
        host_measured["host_memory_gbps"] = host_memory_gbps
    return SimpleNamespace(
        devices=[SimpleNamespace(measured=dev_measured)] if dev_measured else [],
        host_measured=host_measured or None,
    )


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_fast_gpu_plan_under_one_hour_requires_no_consent(mod):
    res = mod.assess_slow_plan(_plan("single_gpu", estimated_s=45.0), tokens=100)
    assert res.requires_slow_consent is False
    assert res.strategy == "single_gpu"
    assert res.estimate_s == pytest.approx(45.0)
    assert res.estimate_rate is not None
    assert res.estimate_rate["unit"] == "tok/s"
    assert res.estimate_display != "unknown"


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["cpu_offload", "zero3", "layer_streaming", "full_cpu", "cpu_only", "cpu_execution"])
def test_last_resort_slow_strategies_always_require_consent(mod, strategy):
    res = mod.assess_slow_plan(_plan(strategy, estimated_s=120.0))
    assert res.requires_slow_consent is True
    assert res.strategy_label
    assert res.estimate_s == pytest.approx(120.0)


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_gpu_plan_at_or_above_one_hour_requires_consent(mod):
    res = mod.assess_slow_plan(_plan("single_gpu", estimated_s=3600.0), steps=200)
    assert res.requires_slow_consent is True
    assert res.estimate_s == pytest.approx(3600.0)
    assert res.estimate_rate == {"value": 18.0, "unit": "s/step"}
    assert "1h 00m" in res.estimate_display
    assert "s/step" in res.estimate_display


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_missing_hardware_facts_never_fabricates_estimate(mod):
    res = mod.assess_slow_plan(_plan("cpu_offload", estimated_s=None, total_memory_mb=32000.0), hw_profile=_profile())
    assert res.requires_slow_consent is True
    assert res.estimate_s is None
    assert res.estimate_rate is None
    assert res.estimate_display == "unknown"


@pytest.mark.parametrize("mod", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_hardware_facts_compute_honest_offload_estimate(mod):
    # 20 GB weights streamed at 10 GB/s h2d across 100 tokens -> 200 s (0.5 tok/s)
    res = mod.assess_slow_plan(
        _plan("cpu_offload", estimated_s=None, total_memory_mb=20000.0),
        hw_profile=_profile(h2d_gbps=10.0),
        tokens=100,
    )
    assert res.requires_slow_consent is True
    assert res.estimate_s == pytest.approx(200.0)
    assert res.estimate_rate == {"value": 0.5, "unit": "tok/s"}
    assert "tok/s" in res.estimate_display
