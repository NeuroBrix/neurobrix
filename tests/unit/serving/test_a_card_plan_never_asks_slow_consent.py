"""The slow-plan consent is asked only for a plan that falls to the host: a CPU offload (`OFFLOAD_STRATEGIES`) or CPU
execution on a machine with an accelerator (`CPU_STRATEGIES`). A plan that computes on the cards never asks, however
long its estimate reads.

Before, the consent also keyed on Prism's estimate reaching one hour. A daemon's plan is priced for its session's reach
(the full context's prefill and the package's max_tokens, `served_prefill.solve_served`), never for a request, and the
serving door stamps it with no work count: Qwen3.8-27B on two idle 32 GB cards, planned `pipeline_parallel`, reached
ready and answered its first chat request with HTTP 409, "~7h 48m" and a null rate. Now the gate keys on the strategy
alone, and an estimate whose rate is unknown (no request work count) is no estimate: a null rate never reads as hours.

What each test would do if the code were wrong: the card plan asks (red: the 409); the CPU plan does not ask (red);
the served CPU plan's question shows the session's hours with a null rate (red)."""
from __future__ import annotations

import types

import pytest

from neurobrix.core.slow_consent import SlowPlanConsentRequired
from neurobrix.pytorch.prism import slow_plan as pt_slow
from neurobrix.serving import engine as engine_mod
from neurobrix.serving.engine import InferenceEngine
from neurobrix.triton.prism import slow_plan as tr_slow

#: Prism's estimate of a served plan at its session's reach, as the 409 read it (`--compiled`)
SESSION_ESTIMATE_S = 28068.217582813846
CARDS = types.SimpleNamespace(devices=[types.SimpleNamespace(index=0), types.SimpleNamespace(index=1)])


def _engine(monkeypatch, twin, strategy):
    """An InferenceEngine as far as consent goes: Prism's served plan faked, stamped by the twin's real `stamp_plan`;
    the question raised at load (`_defer_slow_consent` off) rather than deferred to the door's 409."""
    e = InferenceEngine.__new__(InferenceEngine)
    e.model_name, e.mode, e._executor, e._device, e._container = "Qwen/Qwen3.8-27B", "compiled", None, "cuda:0", None
    e._accept_slow, e._slow_consent_granted = False, False
    e._defer_slow_consent, e._prewarm_deferred, e._slow_plan_assessment, e._is_loaded = False, False, None, True
    e._prewarm = lambda: None
    e.ssd_stream_budget_mb = 0    # the daemon's disk-stream budget (7a12b7869), read by `_plan_and_gate_slow`: none asked
    plan = types.SimpleNamespace(strategy=strategy, estimated_s=SESSION_ESTIMATE_S, components={},
                                 primary_device="cuda:0")

    def names(brick, sub, *members):
        if (brick, sub) == ("prism", "served_prefill"):
            return (lambda *_a, **_k: (plan, "cfg"),)
        if (brick, sub) == ("prism", "slow_plan"):
            return (twin.stamp_plan,)
        raise AssertionError((brick, sub, members))
    monkeypatch.setattr(engine_mod._branch_door, "names", names)
    return e


@pytest.mark.parametrize("twin", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["pipeline_parallel", "weight_sharding", "single_gpu", "component_placement"])
def test_a_card_plan_on_idle_cards_never_asks_whatever_its_estimate(monkeypatch, twin, strategy):
    e = _engine(monkeypatch, twin, strategy)
    e._plan_and_gate_slow(CARDS, None)                     # raised SlowPlanConsentRequired before: the first chat's 409
    assert e.slow_plan_consent_pending() is None
    assert e.slow_plan_label() is None                     # no response is labelled a slow plan


@pytest.mark.parametrize("twin", [pt_slow, tr_slow], ids=["pytorch", "triton"])
@pytest.mark.parametrize("strategy", ["cpu_execution", "cpu_streaming", "cpu_offload", "zero3", "layer_streaming"])
def test_a_plan_that_falls_to_the_host_still_asks_with_no_estimate_for_a_null_rate(monkeypatch, twin, strategy):
    e = _engine(monkeypatch, twin, strategy)
    with pytest.raises(SlowPlanConsentRequired) as asked:
        e._plan_and_gate_slow(CARDS, None)
    body = asked.value.payload()
    assert body["strategy"] == strategy
    # the served plan's figure is its session's reach, with no request work count: no rate, so no estimate
    assert body["estimate_rate"] is None and body["estimate_s"] is None and body["estimate_display"] is None
    assert "no estimate" in body["message"] and "~7h" not in body["message"]


@pytest.mark.parametrize("twin", [pt_slow, tr_slow], ids=["pytorch", "triton"])
def test_an_estimate_without_a_rate_is_no_estimate(twin):
    plan = types.SimpleNamespace(strategy="cpu_execution", estimated_s=SESSION_ESTIMATE_S, components={})
    res = twin.assess_slow_plan(plan, CARDS)
    assert res.estimate_rate is None and res.estimate_s is None and res.estimate_display is None
    with_tokens = twin.assess_slow_plan(plan, CARDS, tokens=128)     # the request's own work count: kept, with its rate
    assert with_tokens.estimate_s == pytest.approx(SESSION_ESTIMATE_S) and with_tokens.estimate_rate["unit"] == "tok/s"
