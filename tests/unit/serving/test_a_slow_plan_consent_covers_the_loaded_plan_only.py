"""A consent given to a daemon's PENDING slow plan (the HTTP door's 409, answered: `grant_slow_consent`) covers THAT
loaded plan while it stays loaded, and nothing after it (the owner's rule 11). Before, the grant stayed session-wide:
after one consenting request, a later request that ran out of device memory descended to a slower plan unasked, and a
plan re-planned or reloaded ran unasked too. Now the grant is cleared when the plan it covers is replaced (a re-plan the
daemon adopts, `_adopt_plan`; a reload, `_plan_and_gate_slow`) or unloaded; a new descent needs the request's own
consent or a daemon started with `--accept-slow`, which consents to everything as before. Every response a slow plan
serves says so: the header `X-NeuroBrix-Slow-Plan` (`core.slow_consent.SLOW_PLAN_HEADER`) carries its label, streamed
or not.

The grant is bound to the question it answers: the door reads the pending plan's assessment with its check and hands it
to `grant_slow_consent(asked)`, which runs on the daemon's one engine thread (the one a re-plan is adopted on) and grants
only while that plan is still the loaded one; a re-plan adopted between the check and the grant is a new descent, never
covered by a consent given to the plan before it.

What each test would do if the code were wrong: the grant covers a re-plan's descent (red); the grant survives a
replaced, reloaded or unloaded plan (red); a grant asked about one plan covers the plan a re-plan adopted after the
door's check (red); a daemon started with consent asks (red); a response a slow plan serves carries no label, or a fast
plan's carries one (red)."""
from __future__ import annotations

import dataclasses
import json
import types
import urllib.request

import pytest

from neurobrix import branch_door as _branch_door
RuntimeExecutor = _branch_door.module("core.runtime", "executor").RuntimeExecutor
from neurobrix.core.runtime.replan import Replan
from neurobrix.core.slow_consent import SLOW_PLAN_HEADER, request_consent
from neurobrix.serving import engine as engine_mod
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api.door import HttpDoor
from neurobrix.triton.prism.slow_plan import SlowPlanAssessment

SLOW = SlowPlanAssessment(True, "cpu_offload", "CPU offload (weights streamed from system RAM)", 7200.0, None, "~2h")
FAST = SlowPlanAssessment(False, "single_gpu", "Single GPU", 2.0, None, "~2s")


def _engine(monkeypatch, *, accept_slow=False, assessment=SLOW):
    """An InferenceEngine as far as consent goes: Prism's served plan and its stamp faked by the branch door."""
    e = InferenceEngine.__new__(InferenceEngine)
    e.model_name, e.mode, e._hw_profile, e._executor, e._device, e._container = "fake", "triton", None, None, "cpu", None
    e._plan = types.SimpleNamespace(strategy=assessment.strategy, primary_device="cpu")
    e._accept_slow, e._slow_consent_granted = accept_slow, False
    e._defer_slow_consent, e._prewarm_deferred, e._slow_plan_assessment, e._is_loaded = True, False, None, True
    e._prewarm = lambda: None
    e.ssd_stream_budget_mb = 0    # the daemon's disk-stream budget (7a12b7869), read by `_plan_and_gate_slow`: none asked
    stamps = {"plan": assessment}

    def names(brick, sub, *members):
        if (brick, sub) == ("prism", "served_prefill"):
            return (lambda *_a, **_k: (types.SimpleNamespace(strategy=stamps["plan"].strategy,
                                                             primary_device="cpu"), "cfg"),)
        if (brick, sub) == ("prism", "slow_plan"):
            return (lambda plan, hw: stamps["plan"],)
        raise AssertionError((brick, sub, members))
    monkeypatch.setattr(engine_mod._branch_door, "names", names)
    e._plan_and_gate_slow(None, None)          # the plan the daemon loads
    return e, stamps


def _descends(e) -> bool:
    executor = types.SimpleNamespace(replan=Replan(is_device_oom=lambda x: True, record_growth=lambda: None,
                                                   solve=lambda **kw: None, consented=e._slow_consented))
    return RuntimeExecutor._slow_consented(executor)


def test_a_consent_to_the_pending_plan_does_not_cover_a_later_descent(monkeypatch):
    e, _ = _engine(monkeypatch)
    assert e.slow_plan_consent_pending() is SLOW
    e.grant_slow_consent(e.slow_plan_consent_pending())
    assert e.slow_plan_consent_pending() is None          # the loaded plan is covered while it stays loaded
    assert not _descends(e)                               # an out-of-memory re-plan's descent is not
    with request_consent(True):
        assert _descends(e)                               # the request's own consent covers its descent


@pytest.mark.parametrize("how", ["replan", "reload", "unload"])
def test_the_grant_is_gone_once_its_plan_is_replaced_or_unloaded(monkeypatch, how):
    e, _ = _engine(monkeypatch)
    e.grant_slow_consent(e.slow_plan_consent_pending())
    if how == "replan":
        e._executor = types.SimpleNamespace(_persistent_mode=False)
        e._adopt_plan(types.SimpleNamespace(strategy="cpu_offload", primary_device="cpu"))
        assert e.slow_plan_consent_pending() is SLOW      # the adopted slow plan asks again
    elif how == "reload":
        e._plan_and_gate_slow(None, None)
        assert e.slow_plan_consent_pending() is SLOW
    else:
        e.unload()
        assert e.slow_plan_consent_pending() is None and e.slow_plan_label() is None
    assert e._slow_consent_granted is False


def test_a_grant_covers_only_the_plan_it_was_asked_about(monkeypatch):
    e, stamps = _engine(monkeypatch)
    asked = e.slow_plan_consent_pending()                 # the door's check
    assert asked is SLOW
    slower = dataclasses.replace(SLOW, strategy="cpu_execution", strategy_label="Full CPU execution")
    stamps["plan"] = slower                               # a re-plan adopted between the check and the grant
    e._executor = types.SimpleNamespace(_persistent_mode=False)
    e._adopt_plan(types.SimpleNamespace(strategy="cpu_execution", primary_device="cpu"))
    assert e.grant_slow_consent(asked) is False           # asked about the plan before it: no grant
    assert e._slow_consent_granted is False and e.slow_plan_consent_pending() is slower   # the new descent asks
    assert e.grant_slow_consent(slower) is True and e.slow_plan_consent_pending() is None


class _RacedDaemon:
    """A daemon whose re-plan is adopted between the door's pending check and its grant."""

    def __init__(self):
        self.pending, self.granted = SLOW, []

    def served_name(self):
        return "m"

    def slow_plan_consent_pending(self):
        return self.pending

    def grant_slow_consent(self, asked):
        self.granted.append(asked)
        return asked is self.pending

    def slow_plan_label(self):
        return self.pending.strategy_label


def test_the_door_hands_the_grant_the_plan_it_checked(monkeypatch):
    seen = []
    monkeypatch.setattr("neurobrix.serving.openai_api.routes.chat_completions",
                        lambda door, handler, body: seen.append(handler.accept_slow) or {"ok": True})
    daemon = _RacedDaemon()
    real_pending = daemon.slow_plan_consent_pending

    def checked_then_replanned():
        got = real_pending()
        daemon.pending = dataclasses.replace(SLOW, strategy="cpu_execution", strategy_label="Full CPU execution")
        return got
    daemon.slow_plan_consent_pending = checked_then_replanned
    door = HttpDoor(daemon, host="127.0.0.1", port=0,
                    settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4})
    door.open()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{door.port}/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "m", "messages": [], "accept_slow": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            resp.read()
    finally:
        door.close()
    assert daemon.granted == [SLOW]                       # the grant was asked about the plan the door checked
    assert seen == [True]                                 # the request runs on its own consent, as for a new descent


def test_a_daemon_started_with_consent_consents_to_every_plan_and_descent(monkeypatch):
    e, _ = _engine(monkeypatch, accept_slow=True)
    assert e.slow_plan_consent_pending() is None and _descends(e)
    e._executor = types.SimpleNamespace(_persistent_mode=False)
    e._adopt_plan(types.SimpleNamespace(strategy="cpu_offload", primary_device="cpu"))
    assert e.slow_plan_consent_pending() is None and _descends(e)


def test_the_engine_names_the_slow_plan_it_serves(monkeypatch):
    e, _ = _engine(monkeypatch)
    assert e.slow_plan_label() == SLOW.strategy_label
    fast, _ = _engine(monkeypatch, assessment=FAST)
    assert fast.slow_plan_label() is None


class _Daemon:
    def __init__(self, assessment):
        self.assessment = assessment

    def served_name(self):
        return "m"

    def slow_plan_consent_pending(self):
        return None

    def grant_slow_consent(self, asked):
        return True

    def slow_plan_label(self):
        return self.assessment.strategy_label if self.assessment.requires_slow_consent else None


def _chat(_door, handler, body):
    if not body.get("stream"):
        return {"ok": True}
    sse = handler.start_sse()
    sse.send({"delta": "x"})
    sse.done()
    return None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("assessment", [SLOW, FAST])
def test_a_response_a_slow_plan_serves_carries_its_label(monkeypatch, stream, assessment):
    monkeypatch.setattr("neurobrix.serving.openai_api.routes.chat_completions", _chat)
    door = HttpDoor(_Daemon(assessment), host="127.0.0.1", port=0,
                    settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4})
    door.open()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{door.port}/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "m", "stream": stream, "messages": []}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            got = resp.headers.get(SLOW_PLAN_HEADER)
            resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{door.port}/health", timeout=5) as resp:
            assert resp.headers.get(SLOW_PLAN_HEADER) is None       # no plan served it
    finally:
        door.close()
    assert got == (SLOW.strategy_label if assessment is SLOW else None)
