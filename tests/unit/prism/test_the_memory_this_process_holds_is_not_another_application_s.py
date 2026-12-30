"""On a unified pool the memory held (the pool less what is free now) contains what this process holds itself, the plan's own
resident part. That part is not "taken by other applications": a serving engine read its own weights as another
application's in its re-plan's line, its record and its refusal (Mac M4 Pro 24 GB, 2026-12-28). On a card the reading is
already the other processes' and stays as it is read. No card: the readings are given."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

MB = 1 << 20
BRANCHES = ("pytorch", "triton")
OURS = 1309
HOST = ({"mps:0": 13201.0}, 13201.0)
CARD = ({"cuda:0": 3452.0}, None)


def _plan(strategy, door):
    return SimpleNamespace(strategy=strategy, execution_door=door, estimated_s=None, total_memory_mb=9000.0, components={},
                           execution_door_mb={"device": "cuda:0", "planned_mb": 9000.0, "free_mb": 3452.0},
                           host_footprint={"resident_bytes": OURS * MB, "total_bytes": 15000 * MB}, selection_reason="fits",
                           busy_replan=None)


def _solve_smart(branch, monkeypatch, readings, held, second):
    module = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    monkeypatch.setattr(module.SP, "strategy_run", lambda plan, *_a: plan.strategy)
    s = module.PrismSolver()
    answers = iter([_plan("single_device", "the door"), second])

    def solve(*_a, **_k):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(s, "solve", solve)
    monkeypatch.setattr(s, "_busy_readings", lambda _p: (*readings, held))
    return s.solve_smart(SimpleNamespace(), SimpleNamespace(devices=[]), serve_mode=True,
                         mode="triton" if branch == "triton" else "compiled")


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("readings, held, others", [(HOST, 4985.0, 3676), (HOST, 900.0, 0), (CARD, 4985.0, 4985)],
                         ids=["unified", "unified, all of it ours", "a card"])
def test_the_figure_said_and_recorded_is_the_others(branch, readings, held, others, monkeypatch):
    plan = _solve_smart(branch, monkeypatch, readings, held, _plan("layer_streaming", None))
    assert plan.busy_replan["held_by_others_mb"] == others
    blamed = f"machine busy: {others} MB taken by other applications" in plan.selection_reason
    told_to_close = "close an application" in plan.selection_reason
    assert blamed == told_to_close == bool(others), plan.selection_reason
    assert ("no other application holds memory there" in plan.selection_reason) == (not others), plan.selection_reason


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("second", [RuntimeError("no plan"), _plan("layer_streaming", "a second door")],
                         ids=["no plan", "a plan the door refuses"])
def test_the_refusal_says_the_same_figure(branch, second, monkeypatch):
    with pytest.raises(RuntimeError, match=r"machine busy: 3676 MB taken by other applications"):
        _solve_smart(branch, monkeypatch, HOST, 4985.0, second)
