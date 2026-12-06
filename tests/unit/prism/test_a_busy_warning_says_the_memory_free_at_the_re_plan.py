"""The busy warning says the memory free at the re-plan, never the door's earlier reading. The fast plan's door read
the card first; the re-plan reads it again (`_busy_readings`) and is solved on that second figure. Another process
that released memory in between left the warning saying the first figure beside the re-plan's own held figure: an
8 000 MB fast plan refused with 3 000 MB free, re-planned with 6 000 MB free, said "3,000 MB are free now: it lacks
5,000 MB" where the re-plan lacked 2 000.

No card, no container: `solve_smart` over a stubbed `solve` and readings, in both Prism twins. What the test would do
if the code were wrong: the warning names the door's 3 000 MB and a 5 000 MB shortfall (red); with an unchanged
reading the figures are not the door's (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace as NS

import pytest

TWINS = ("pytorch", "triton")


def _warning(twin, monkeypatch, free_at_replan):
    S = importlib.import_module(f"neurobrix.{twin}.prism.solver")
    solver = S.PrismSolver.__new__(S.PrismSolver)
    fast = NS(strategy="single_gpu", total_memory_mb=8000.0, host_footprint={}, estimated_s=None,
              execution_door="the door: 8 000 MB on cuda:0, 3 000 MB free",
              execution_door_mb={"device": "cuda:0", "planned_mb": 8000.0, "free_mb": 3000.0})
    busy = NS(strategy="zero3", execution_door=None, estimated_s=None, selection_reason="fits")
    plans = iter([fast, busy])
    monkeypatch.setattr(solver, "solve", lambda *a, **k: next(plans), raising=False)
    monkeypatch.setattr(solver, "_busy_readings", lambda profile: ({"cuda:0": free_at_replan}, None, 16000.0 - free_at_replan),
                        raising=False)
    return solver.solve_smart(None, NS(devices=[]), None, mode="compiled" if twin == "pytorch" else "triton")


@pytest.mark.parametrize("twin", TWINS)
def test_the_warning_says_what_the_re_plan_read(twin, monkeypatch):
    got = _warning(twin, monkeypatch, 6000.0)
    assert got.strategy == "zero3" and got.busy_replan["free_now_mb"] == 6000.0
    assert "needs 8,000 MB on cuda:0 and 6,000 MB are free now: it lacks 2,000 MB" in got.selection_reason, \
        got.selection_reason


@pytest.mark.parametrize("twin", TWINS)
def test_an_unchanged_reading_says_what_it_said(twin, monkeypatch):
    got = _warning(twin, monkeypatch, 3000.0)
    assert "needs 8,000 MB on cuda:0 and 3,000 MB are free now: it lacks 5,000 MB" in got.selection_reason, \
        got.selection_reason
