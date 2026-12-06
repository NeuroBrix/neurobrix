"""The default engine on a busy card: the Triton engine finds no plan on the card, the PyTorch engine's CPU plan is
consented (`--accept-slow`), and the command starts again under `--compiled`. The started command re-plans on the same
card (no plan travels through the process restart), so it must re-plan by the same rule and run the plan consented.

Measured 2026-12-06 (release gate 1755, g3, C2): granite-3.1-1b-a400m-instruct on a V100-16GB with 284 MB free said
"running Full CPU execution under the PyTorch engine (--compiled), as consented", then the started command planned zero3
on the card and ran out of memory in its first blocks.

What this test would do if the code were wrong: the started command is not the PyTorch engine's with the consent
(red); its re-plan on the same busy card computes on cuda:0, not the CPU plan consented (red)."""
from __future__ import annotations

import pytest

from neurobrix.cli.slow_consent import offer_the_cpu_plan
from neurobrix.core.slow_consent import engine_switch_question
from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_host, pin_no_calibration,
                                              pin_shared_card, profile)

MODEL = "granite-3.1-1b-a400m-instruct"


def test_the_started_pytorch_command_runs_the_cpu_plan_consented(monkeypatch):
    import neurobrix.pytorch.prism.loader as pt_loader
    import neurobrix.triton.prism.loader as tr_loader
    from neurobrix.pytorch.prism import InputConfig as PtInput, PrismSolver as PtSolver
    from neurobrix.pytorch.prism.slow_plan import strategy_run
    from neurobrix.triton.prism import InputConfig as TrInput, PrismSolver as TrSolver
    no_door(monkeypatch)
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 196608, "the rack host, idle")
    pin_shared_card(monkeypatch, 16151, 15558, 306, "a V100-16GB a ballast holds 15 558 MB of")
    container = NBXContainer.load(str(container_root(MODEL)))

    # the default engine: no plan of the Triton engine on the card
    with pytest.raises(RuntimeError) as refused:
        TrSolver().solve_smart(container, profile(V100_16GB, tr_loader), TrInput(batch_size=1), mode="triton")
    question = engine_switch_question(refused.value, MODEL)
    assert question is not None and question.engine == "pytorch", refused.value
    consented = question.assessment.strategy

    # consented: the command starts again under the PyTorch engine, the consent with it
    started = []

    def _exec(_path, cmd):
        started.append(list(cmd))
        raise SystemExit(0)
    monkeypatch.setattr("neurobrix.process_restart.os.execv", _exec)
    monkeypatch.setattr("neurobrix.process_restart._exec_replaces_the_process", lambda: True)
    monkeypatch.setattr("neurobrix.process_restart._closed_on_exec", lambda: None)
    monkeypatch.setattr("sys.argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    with pytest.raises(SystemExit):
        offer_the_cpu_plan(refused.value, forced=False, accept_slow=True, model=MODEL)
    assert started and "--compiled" in started[0] and "--accept-slow" in started[0], started

    # the started command's plan, on the same busy card: the plan consented, nothing computed on the card
    plan = PtSolver().solve_smart(container, profile(V100_16GB, pt_loader), PtInput(batch_size=1), mode="compiled")
    on_card = {n: a.devices for n, a in plan.components.items() if any(str(d).startswith("cuda") for d in a.devices)}
    assert not on_card and strategy_run(plan, False) == consented == "cpu_execution", (plan.strategy, on_card, consented)
