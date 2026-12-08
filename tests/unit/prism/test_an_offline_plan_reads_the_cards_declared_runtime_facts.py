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


def _pytorch(monkeypatch):
    """The PyTorch Prism on a host where torch has no device: its solver module, its loader, its budget law."""
    from neurobrix.pytorch.prism import loader, memory_budget, solver
    from neurobrix.pytorch.torch_device_memory import NoTorchDevice

    def absent(_index):
        raise NoTorchDevice("torch has no accelerator on this host")
    monkeypatch.setattr(solver, "read_device_sharing", absent)
    return solver, loader.load_profile, memory_budget.budget_mb


def _triton(monkeypatch):
    """The Triton Prism on a host with no GPU runtime: its solver module, its loader, its budget law."""
    from nbxtensor.device import NoGpuRuntime
    from neurobrix.triton.prism import loader, memory_budget, solver

    def absent(_index):
        raise NoGpuRuntime("no GPU runtime on this host")
    monkeypatch.setattr(solver, "read_device_sharing", absent)
    return solver, loader.load_profile, memory_budget.budget_mb


def _reading(solver, load_profile, profile, **dropped):
    """The last card of `profile` (its facts as the loader read them, less `dropped`) and its offline reading."""
    import dataclasses
    prof = load_profile(profile)
    dev = dataclasses.replace(prof.devices[-1], **dropped)
    return dev, solver.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof)


BRANCHES = pytest.mark.parametrize("read", [_pytorch, _triton], ids=["pytorch", "triton"])


@pytest.mark.cardless
@BRANCHES
def test_a_profile_that_states_the_runtime_facts_is_planned_by_them(monkeypatch, read):
    solver, load_profile, budget_mb = read(monkeypatch)
    dev, r = _reading(solver, load_profile, DECLARING)
    total, ctx = float(dev.runtime_total_mb), float(dev.runtime_context_mb)
    assert (total, ctx) == (16151.0, 306.0)
    assert (r.capacity_mb, r.own_context_mb, r.free_mb) == (total, ctx, total - ctx)
    assert budget_mb(r) == int(total - ctx)                         # was the 16384 MB of memory_mb
    assert r.source == "no GPU runtime on this host: the profile's declared runtime total and runtime context"


@pytest.mark.cardless
@BRANCHES
def test_a_profile_that_states_neither_is_its_capacity_unmeasured(monkeypatch, read):
    solver, load_profile, _ = read(monkeypatch)
    dev, r = _reading(solver, load_profile, SILENT)
    assert dev.runtime_total_mb is None and dev.runtime_context_mb is None
    assert (r.capacity_mb, r.free_mb, r.own_context_mb, r.measured) == (float(dev.memory_mb), float(dev.memory_mb),
                                                                        0.0, False)
    assert r.source == "no GPU runtime on this host: the profile's capacity, unmeasured"


@pytest.mark.cardless
@BRANCHES
@pytest.mark.parametrize("dropped", ["runtime_context_mb", "runtime_total_mb"])
def test_a_profile_that_states_one_fact_without_the_other_is_refused_by_name(monkeypatch, read, dropped):
    """One fact without the other (a generated profile whose context named no engine reads total-only until its next
    launch): the total alone would leave this engine's context unreserved, the context alone would sit on memory_mb.
    Refused by name with the launch that writes both, as a card that is read refuses a missing context."""
    solver, load_profile, _ = read(monkeypatch)
    with pytest.raises(solver.ProfileFactMissing, match=f"no {dropped}.*neurobrix run --model"):
        _reading(solver, load_profile, DECLARING, **{dropped: None})


@pytest.mark.cardless
def test_both_prisms_read_one_brick():
    """The reading is built in one place both solvers call (`engine_facts.declared_card_reading`)."""
    import inspect
    from neurobrix.pytorch.prism import solver as P
    from neurobrix.triton.prism import solver as T
    for S in (P, T):
        assert "declared_card_reading(" in inspect.getsource(S.PrismSolver._device_reading)
