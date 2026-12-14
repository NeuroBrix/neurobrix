"""`neurobrix plan` for this machine answers the strategy `neurobrix run` takes: on a busy machine both re-plan on the
memory free now (`plan_container(replan=True)`), and the record carries the re-plan (`busy_replan`). A plan for another
profile (`--hardware`) and the daemon's read-only door stay the plan of the pool's facts (`replan=False`)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import plan as plan_cmd


@pytest.fixture
def seen(monkeypatch):
    calls = {}

    def fake_plan_container(container, req_args, mode, **kw):
        calls.update(kw)
        return {"execution_plan": None}
    import neurobrix.cli.commands.run as run_cmd
    monkeypatch.setattr(run_cmd, "plan_container", fake_plan_container)
    monkeypatch.setattr(plan_cmd, "_finalize_plan_record", lambda planned, req_args, **kw: {"ok": True})
    return calls


@pytest.mark.parametrize("hardware, live", [(None, True), ("default-9f169c79", False)])
def test_a_local_plan_replans_as_run_does_and_another_profile_s_does_not(monkeypatch, seen, hardware, live):
    monkeypatch.setattr(plan_cmd, "_resolve_plan_source", lambda *a, **k: ("local", Path("/x/model.nbx"), None))
    assert plan_cmd.plan_model("m", hardware=hardware, execution_mode="compiled") == {"ok": True}
    assert seen["replan"] is live
    assert seen["check_execution_door"] is False        # the record says the door; only the re-plan's refusal raises


def test_the_daemon_s_read_only_door_keeps_the_plan_of_the_facts(monkeypatch, seen):
    monkeypatch.setattr(plan_cmd, "fetch_hub_plan_inputs", lambda *a: ({}, None))
    monkeypatch.setattr(plan_cmd, "materialize_plan_inputs", lambda pi, td: (object(), None))
    plan_cmd.plan_hub_slug("org/name", execution_mode="compiled", hw_profile=object())
    assert seen["replan"] is False


def test_the_record_carries_the_busy_replan():
    said = {"from": "single_gpu", "free_now_mb": 4747.0, "held_by_others_mb": 12673.0, "said": "machine busy: ..."}
    plan = SimpleNamespace(busy_replan=said)
    assessment = SimpleNamespace(strategy_label="Layer streaming", requires_slow_consent=True, estimate_s=3.18,
                                 estimate_display="~3s")
    rec = plan_cmd._format_plan_record(
        model_name="m", family="upscaler", source="local", hw_profile=SimpleNamespace(id="p", devices=[]),
        resolved_mode="compiled", dl_size=None, total_weights_bytes=1, plan=plan,
        prec={"planned_memory_mb": 1.0, "strategy": "layer_streaming"}, assessment=assessment,
        gpu_info=([], None, None))
    assert rec["busy_replan"] == said and rec["strategy"] == "layer_streaming"


@pytest.mark.parametrize("twin", ["pytorch", "triton"])
def test_the_plan_record_keeps_the_estimate_of_a_request_with_no_work_count(monkeypatch, twin):
    """An upscale (no tokens, no steps) planned by `neurobrix plan`: the record says the estimate its plan priced for
    this very request, through the twin's own `stamp_plan` (`request_priced`), never "no estimate"."""
    import importlib
    slow = importlib.import_module(f"neurobrix.{twin}.prism.slow_plan")
    doors = {("prism", "solver", "plan_record"): lambda plan: {"planned_memory_mb": 6109.0, "strategy": plan.strategy},
             ("prism", "slow_plan", "stamp_plan"): slow.stamp_plan}
    monkeypatch.setattr(plan_cmd._branch_door, "names", lambda *key: [doors[key]])
    monkeypatch.setattr(plan_cmd, "_gpu_records", lambda prof: ([], None, None))     # no card is read here
    plan = SimpleNamespace(strategy="layer_streaming", estimated_s=3.18, total_memory_mb=6109.0, components={},
                           component_memory={}, busy_replan=None,
                           layer_stream_plan={"model": [["a"], ["b"]]}, layer_stream_chunks={"model": [{}]})
    planned = {"execution_plan": plan, "hw_profile": SimpleNamespace(id="p", devices=[SimpleNamespace()]),
               "manifest": {"model_name": "m"}, "family": "upscaler", "container": None}
    rec = plan_cmd._finalize_plan_record(planned, SimpleNamespace(max_tokens=None, steps=None), source="local",
                                         dl_size=None, execution_mode="compiled", total_weights_hint=1)
    assert rec["needs_consent"] is True
    assert rec["estimate_s"] == pytest.approx(3.18) and rec["estimate_display"] == "~3s"
    assert rec["strategy_label"] == "Layer streaming (weights streamed from disk, 1 stretch in slices of a token axis)"
