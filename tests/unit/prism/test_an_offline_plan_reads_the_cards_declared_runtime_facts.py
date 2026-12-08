"""A plan for a target profile on a host with no GPU runtime reads the card as the profile declares a run reads it:
its `runtime_total_mb` as the card's capacity and its `runtime_context_mb` as the runtime's own context, when the
profile states them. A profile that states neither keeps the card's `memory_mb`, unmeasured, and says so.

Before: both Prisms' readings for a host without a GPU runtime (the PyTorch one's `NoTorchDevice`, the Triton one's
`NoGpuRuntime`) returned the profile's `memory_mb` whatever the profile stated, so an offline plan for a V100-16GB
profile that declares 16151 MB usable and 306 MB of context was budgeted against 16384 MB: more room than the card
gives a run (the code review of #188 met it; ruled 2026-12-08 21:2x: a stated fact is the source).

What this test does if the code is wrong: the declared total or context is ignored (red), a profile that states
neither is read as anything but its capacity unmeasured (red), or the two Prisms disagree (red). No card: the
reader that would ask the card is replaced by one raising each branch's own "no GPU runtime" error.
"""
from __future__ import annotations

import pytest

DECLARING = "c4140-4xv100-16GB-nvlink"     # states runtime_total_mb 16151 and runtime_context_mb 306 per card
SILENT = "a100-40g"                         # states neither


def _pytorch(monkeypatch, profile):
    from neurobrix.pytorch.prism import solver as S
    from neurobrix.pytorch.prism.loader import load_profile
    from neurobrix.pytorch.prism.memory_budget import budget_mb
    from neurobrix.pytorch.torch_device_memory import NoTorchDevice

    def absent(_i):
        raise NoTorchDevice("torch has no accelerator on this host")
    monkeypatch.setattr(S, "read_device_sharing", absent)
    prof = load_profile(profile)
    dev = prof.devices[-1]
    return dev, S.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof), budget_mb


def _triton(monkeypatch, profile):
    from nbxtensor.device import NoGpuRuntime
    from neurobrix.triton.prism import solver as S
    from neurobrix.triton.prism.loader import load_profile
    from neurobrix.triton.prism.memory_budget import budget_mb

    def absent(_i):
        raise NoGpuRuntime("no GPU runtime on this host")
    monkeypatch.setattr(S, "read_device_sharing", absent)
    prof = load_profile(profile)
    dev = prof.devices[-1]
    return dev, S.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof), budget_mb


BRANCHES = pytest.mark.parametrize("read", [_pytorch, _triton], ids=["pytorch", "triton"])


@pytest.mark.cardless
@BRANCHES
def test_a_profile_that_states_the_runtime_facts_is_planned_by_them(monkeypatch, read):
    dev, r, budget_mb = read(monkeypatch, DECLARING)
    total, ctx = float(dev.runtime_total_mb), float(dev.runtime_context_mb)
    assert (total, ctx) == (16151.0, 306.0)
    assert (r.capacity_mb, r.own_context_mb, r.free_mb) == (total, ctx, total - ctx)
    assert budget_mb(r) == int(total - ctx)                         # was the 16384 MB of memory_mb
    assert r.source == "no GPU runtime on this host: the profile's declared runtime total and runtime context"


@pytest.mark.cardless
@BRANCHES
def test_a_profile_that_states_neither_is_its_capacity_unmeasured(monkeypatch, read):
    dev, r, _ = read(monkeypatch, SILENT)
    assert dev.runtime_total_mb is None and dev.runtime_context_mb is None
    assert (r.capacity_mb, r.free_mb, r.own_context_mb, r.measured) == (float(dev.memory_mb), float(dev.memory_mb),
                                                                        0.0, False)
    assert r.source == "no GPU runtime on this host: the profile's capacity, unmeasured"


@pytest.mark.cardless
def test_both_prisms_read_one_brick():
    """The reading is built in one place both solvers call (`engine_facts.declared_card_reading`)."""
    import inspect
    from neurobrix.pytorch.prism import solver as P
    from neurobrix.triton.prism import solver as T
    for S in (P, T):
        assert "declared_card_reading(" in inspect.getsource(S.PrismSolver._device_reading)
