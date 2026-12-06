"""A busy card is re-planned on what is free now LESS what the run keeps aside there (the runtime's growth during a run:
measured, or where it is not, the share of the facts' rung the whole-component fraction holds back), on every rung that
computes on the card, under both engines alike (core/runtime/runtime_growth.py).

Measured 2026-12-06 (release gate 1755, g3): granite-3.1-1b-a400m-instruct on a V100-16GB with 284 MB free. The Triton
engine kept its reserves aside and found no plan on the card; the PyTorch engine re-planned zero3 against the 284 MB
whole, its rung's part read as 0.92 of the free figure, and ran out of memory streaming its first blocks. With
`--accept-slow` the run must land on the CPU plan.

What each test would do if the code were wrong: the rule is missing from core (red); the PyTorch re-plan computes on
cuda:0 with 287 MB free (red); the Triton refusal no longer says the growth it keeps aside (red); a card with room is
refused instead of re-planned on it (red)."""
from __future__ import annotations

import pytest

from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_host, pin_no_calibration,
                                              pin_shared_card, profile)

MODEL = "granite-3.1-1b-a400m-instruct"
TOTAL, CONTEXT = 16151, 306


def _busy(monkeypatch, held_mb: int) -> None:
    no_door(monkeypatch)
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 196608, "the rack host, idle")
    pin_shared_card(monkeypatch, TOTAL, held_mb, CONTEXT, f"a V100-16GB another process holds {held_mb} MB of")


def _solve(engine: str):
    if engine == "triton":
        import neurobrix.triton.prism.loader as loader
        from neurobrix.triton.prism import InputConfig, PrismSolver
        mode = "triton"
    else:
        import neurobrix.pytorch.prism.loader as loader
        from neurobrix.pytorch.prism import InputConfig, PrismSolver
        mode = "compiled"
    c = NBXContainer.load(str(container_root(MODEL)))
    return PrismSolver().solve_smart(c, profile(V100_16GB, loader), InputConfig(batch_size=1), mode=mode)


def test_the_rule_takes_what_is_kept_aside_off_what_is_free_now():
    from neurobrix.core.runtime import runtime_growth as RG
    # measured growth: kept whole, whatever the free figure
    assert RG.kept_aside_mb(911.0, 15845.0, 0.92) == 911.0
    # unmeasured: the fraction's share of the FACTS' rung, never of the free figure
    assert RG.kept_aside_mb(None, 15845.0, 0.92) == pytest.approx(1267.6)
    assert RG.rung_on_the_free_now_mb(15845.0, 287.0, 1267.6) == pytest.approx(-980.6)
    assert RG.rung_on_the_free_now_mb(14934.0, 6845.0, 911.0) == 5934.0
    assert RG.rung_on_the_free_now_mb(14934.0, 15500.0, 911.0) == 14589.0
    assert RG.rung_on_the_free_now_mb(100.0, 15500.0, 911.0) == 100.0          # never above the rung given


def test_the_pytorch_re_plan_on_a_card_with_nothing_usable_is_the_cpu_plan(monkeypatch):
    from neurobrix.pytorch.prism.slow_plan import strategy_run
    _busy(monkeypatch, 15558)
    plan = _solve("compiled")
    assert plan.busy_replan is not None and not plan.execution_door, (plan.strategy, plan.execution_door)
    on_card = {n: a.devices for n, a in plan.components.items() if any(str(d).startswith("cuda") for d in a.devices)}
    assert not on_card, (plan.strategy, on_card)
    assert strategy_run(plan, False) == "cpu_execution", plan.strategy


def test_the_triton_re_plan_keeps_its_growth_aside_too(monkeypatch):
    _busy(monkeypatch, 15558)
    with pytest.raises(CpuPlanUnderPyTorch) as refused:
        _solve("triton")
    # the busy solve's own refusal (the cause): 287 MB free; kept aside, the vendor's measured growth (911 MB) and the
    # deferred-drain cliff (1 907 MB)
    said = str(refused.value.__cause__)
    assert "287 MB are free and the run keeps 2,818 MB aside" in said, said


def test_a_card_with_room_is_still_re_planned_on_it(monkeypatch):
    _busy(monkeypatch, 13845)          # 2 000 MB free: the fast plan (2 583 MB) does not fit, a streamed one does
    plan = _solve("compiled")
    assert plan.busy_replan is not None and not plan.execution_door, (plan.strategy, plan.execution_door)
    assert any(str(d).startswith("cuda") for a in plan.components.values() for d in a.devices), plan.strategy
