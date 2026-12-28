"""An expert store's cache takes a card's room to the last slot, so its room is priced with what the request still holds
when the store's component runs: the outputs of the earlier phases (a vision tower's, waiting for the splice).

Ming-Lite-Omni-1.5 on a 32 GB card (2026-12-28): the store was granted 30 985 of 32 195 MB beside a phase priced without
the tower's outputs, and the language model ran out of device memory by a few tens of MB. Both branches, no card.

What each test would do if the code were wrong: the outputs left out, counted in a phase the store does not run in, or
the KV cache dropped or counted twice (red); a plain zero3 component, or a plan holding every component, priced
otherwise than before (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

MIB = 1024 * 1024
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
#: the flow: the tower, the language model, a decode dearer than both
PHASES = [{"vision"}, {"lm"}, {"decode"}]
OUT_MB = {"vision": 300, "lm": 70, "decode": 0}
COSTS = {"vision": 1300 * MIB, "lm": 2000 * MIB, "decode": 9000 * MIB}
KV_MB = 40


def _solver(branch, monkeypatch, phases=PHASES, unloaded=()):
    s = importlib.import_module(f"neurobrix.{branch}.prism").PrismSolver()
    monkeypatch.setattr(s, "_flow_phases", lambda c: phases, raising=False)
    monkeypatch.setattr(s, "_unloaded_by_request", lambda c: set(unloaded), raising=False)
    monkeypatch.setattr(s, "_component_output_bytes", lambda n: OUT_MB[n] * MIB, raising=False)
    return s


def _peak(branch, s, *, store, strategy="lazy_sequential", name="lm"):
    ledger = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    ops = {**s._zero3_ops(), "comp_dtype": lambda c, n: "bfloat16",
           "floor": lambda n, w, mult: (500.0, 10.0) if store and n == name else None}
    dev = SimpleNamespace(device_string="cuda:0", get_cost_multiplier=lambda d: 1.0)
    plan = SimpleNamespace(
        strategy=strategy,
        components={n: SimpleNamespace(strategy="zero3" if n == name else "single_gpu", device="cuda:0") for n in COSTS},
        component_memory={n: SimpleNamespace(weight_mb=c / MIB) for n, c in COSTS.items()})
    return ledger.zero3_device_peak_mb(ops, plan, object(), dev, COSTS, "lm", KV_MB * MIB, name)


@BRANCHES
def test_a_store_is_priced_beside_the_outputs_of_the_earlier_phases(branch, monkeypatch):
    # the language model's own phase: its cost (its cache priced in it), and the tower's outputs
    assert _peak(branch, _solver(branch, monkeypatch), store=True) == 2000 + 300


@BRANCHES
def test_a_tower_the_request_does_not_run_takes_nothing_from_the_store(branch, monkeypatch):
    assert _peak(branch, _solver(branch, monkeypatch, unloaded=("vision",)), store=True) == 2000


@BRANCHES
def test_a_store_of_a_later_phase_leaves_the_cache_that_outlives_the_decoder(branch, monkeypatch):
    s = _solver(branch, monkeypatch)
    assert _peak(branch, s, store=True, name="decode") == 9000 + KV_MB + 300 + 70


@BRANCHES
def test_a_component_without_a_store_is_priced_as_before(branch, monkeypatch):
    assert _peak(branch, _solver(branch, monkeypatch), store=False) == 2000


@BRANCHES
def test_a_plan_that_keeps_every_component_loaded_is_priced_as_their_sum(branch, monkeypatch):
    s = _solver(branch, monkeypatch)
    monkeypatch.setattr(s, "_loads_on_demand", lambda strategy: False, raising=False)
    assert _peak(branch, s, store=True) == 2000 + 1300 + 9000


@BRANCHES
def test_the_phase_check_of_a_whole_plan_reads_every_phase_as_before(branch, monkeypatch):
    s = _solver(branch, monkeypatch)
    assert s._phase_peak_carried_mb(object(), dict(COSTS)) == 9000 + 300 + 70
    # a component no phase names is held through all of them: every phase counts
    assert s._phase_peak_carried_mb(object(), {**COSTS, "loose": 5 * MIB}, holding="loose") == 9005 + 300 + 70


@BRANCHES
def test_a_component_run_in_two_phases_hands_its_outputs_on_once(branch, monkeypatch):
    s = _solver(branch, monkeypatch, phases=[{"vision"}, {"vision", "lm"}, {"decode"}])
    assert s._phase_peak_carried_mb(object(), dict(COSTS)) == 9000 + 300 + 70
