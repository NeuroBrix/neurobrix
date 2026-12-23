"""A request's consent to a slow plan counts for that request's re-plan, and for no other request. Before: a warm daemon
started by a first `run` without `--accept-slow` got a second `run --accept-slow`; its request ran out of device memory
and the re-plan said "consent to a slow plan (--accept-slow) lets the run descend" - the request's consent never reached
the re-plan. Then the request's consent was made the daemon's grant (`grant_slow_consent`): after ONE consenting
request, every later request of any client that ran out of device memory stepped down to a slower plan unasked.

Now the request carries its consent (`Operation.accept_slow`, bound on the worker around that request's work by
`core.slow_consent.request_consent`, read with the daemon's own grant by `InferenceEngine._slow_consented`, armed as
`Replan.consented`). A daemon started with `--accept-slow` keeps its session-wide grant; the HTTP door grants the
daemon's consent only to a PENDING slow plan (its 409 flow), as before.

What each test would do if the code were wrong: the consented request is refused, or its consent reaches the engine's
parameters (red); a request without consent descends (red); a request after a consenting one descends (red); a daemon
started with consent refuses (red); the warm client drops the flag (red); the HTTP door grants the daemon's consent
when no plan is pending, or its request runs without its own consent (red)."""
from __future__ import annotations

import socket
import types

import pytest

from neurobrix import branch_door as _branch_door
RuntimeExecutor = _branch_door.module("core.runtime", "executor").RuntimeExecutor
from neurobrix.core.runtime.replan import Replan
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.server import ServingDaemon

REFUSAL = ("transformer ran out of device memory again after its one re-plan in this run; consent to a slow plan "
           "(--accept-slow) lets the run descend to a slower one, down to the CPU")


class _Engine:
    """The daemon's engine as far as consent goes: the grant and its pending question are InferenceEngine's own, and a
    request that runs out of device memory descends only when the executor's re-plan, armed as the daemon arms it
    (`consented=self._slow_consented`), is consented (`RuntimeExecutor._slow_consented`)."""

    family = "llm"
    tokenizer = None
    model_name = "fake"
    hardware_id = "fake-profile"
    _warm_serving = True
    _session = None
    grant_slow_consent = InferenceEngine.grant_slow_consent
    slow_plan_consent_pending = InferenceEngine.slow_plan_consent_pending
    _slow_consented = InferenceEngine._slow_consented

    def __init__(self, accept_slow=False):
        self._accept_slow, self._slow_consent_granted = accept_slow, False
        self._prewarm_deferred, self._slow_plan_assessment = False, None

    def sync_devices(self):
        pass

    def generate(self, prompt="", **params):
        assert not params, f"the consent is the request's, never an engine parameter: {params}"
        executor = types.SimpleNamespace(replan=Replan(is_device_oom=lambda e: True, record_growth=lambda: None,
                                                       solve=lambda **kw: None, consented=self._slow_consented))
        if not RuntimeExecutor._slow_consented(executor):
            raise RuntimeError(REFUSAL)
        return {"text": "descended to the next slower plan", "tokens": 1}


def _daemon(accept_slow=False):
    return ServingDaemon("fake", "fake-profile", engine=_Engine(accept_slow))


@pytest.fixture
def daemon():
    d = _daemon()
    a, b = socket.socketpair()
    yield d, a
    a.close()
    b.close()


def _generate(daemon_conn, **params):
    d, conn = daemon_conn
    return d._dispatch({"method": "generate", "params": {"prompt": "p", **params}}, conn)


def test_a_request_with_consent_descends_and_one_without_is_refused(daemon):
    d, _conn = daemon
    refused = _generate(daemon)
    assert "--accept-slow" in str(refused.get("error")), refused
    got = _generate(daemon, accept_slow=True)
    assert not got.get("error") and "descended" in str(got), got


def test_a_request_s_consent_is_never_the_next_request_s(daemon):
    d, _conn = daemon
    got = _generate(daemon, accept_slow=True)
    assert not got.get("error") and "descended" in str(got), got
    later = _generate(daemon)
    assert "--accept-slow" in str(later.get("error")), later
    assert d._engine._slow_consent_granted is False and d._engine.slow_plan_consent_pending() is None
    from neurobrix.core.slow_consent import request_consented
    assert request_consented() is False


def test_a_daemon_started_with_consent_consents_for_every_request():
    d = _daemon(accept_slow=True)
    a, b = socket.socketpair()
    try:
        for _ in range(2):
            got = d._dispatch({"method": "generate", "params": {"prompt": "p"}}, a)
            assert not got.get("error") and "descended" in str(got), got
    finally:
        a.close()
        b.close()


def test_the_warm_client_carries_the_request_s_consent(monkeypatch):
    from neurobrix.cli.commands import run as R
    from neurobrix.serving import client as C
    sent = []

    class _Client:
        @staticmethod
        def is_running():
            return True

        @staticmethod
        def get_pid():
            return 1

        def connect(self):
            pass

        def status(self):
            return {"model": "org/m", "family": "llm", "state": "ready"}

        def close(self):
            pass

        def generate(self, **kw):
            sent.append(kw)
            return {"text": "ok"}
    monkeypatch.setattr(C, "DaemonClient", _Client)
    args = types.SimpleNamespace(model="org/m", prompt="p", output=None, mode=None, speaker=None, seed=None,
                                 audio=None, steps=None, cfg=None, temperature=None, repetition_penalty=None, presence_penalty=None,
                                 top_k=None, top_p=None, max_tokens=None, chat_mode=None, height=None, width=None,
                                 accept_slow=True, chat=False, json=False)
    try:
        R._try_warm_path(args)
    except SystemExit:
        pass
    assert sent and sent[0].get("accept_slow") is True, sent
    sent.clear()
    args.accept_slow = False
    try:
        R._try_warm_path(args)
    except SystemExit:
        pass
    assert sent and "accept_slow" not in sent[0], sent


def test_the_http_door_carries_a_request_s_consent_without_granting_the_daemon_s(monkeypatch):
    from tests.unit.serving.test_http_slow_plan_consent import _FakeDaemon, _request
    from neurobrix.serving.openai_api.door import HttpDoor
    from neurobrix.triton.prism.slow_plan import SlowPlanAssessment
    fast = SlowPlanAssessment(False, "single_gpu", "Single GPU", 2.0, None, "~2s")
    daemon = _FakeDaemon(fast, granted=False)
    monkeypatch.setattr("neurobrix.serving.openai_api.routes.chat_completions",
                        lambda _door, handler, body: {"ok": True, "body_keys": sorted(body.keys()),
                                                      "accept_slow": handler.accept_slow})
    door = HttpDoor(daemon, host="127.0.0.1", port=0,
                    settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4})
    door.open()
    try:
        base = f"http://127.0.0.1:{door.port}"
        st, body = _request(f"{base}/v1/chat/completions", method="POST",
                            body={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 0 and body["accept_slow"] is False, (st, body)
        st, body = _request(f"{base}/v1/chat/completions", method="POST", headers={"X-NeuroBrix-Accept-Slow": "1"},
                            body={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 0 and body["accept_slow"] is True, (st, body)
        st, body = _request(f"{base}/v1/chat/completions", method="POST",
                            body={"model": "m", "accept_slow": True, "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 0 and "accept_slow" not in body["body_keys"], (st, body)
        assert body["accept_slow"] is True, body
        st, body = _request(f"{base}/v1/chat/completions", method="POST",
                            body={"model": "m", "messages": [{"role": "user", "content": "again"}]})
        assert st == 200 and daemon.grant_calls == 0 and body["accept_slow"] is False, (st, body)
    finally:
        door.close()


def test_the_http_request_s_consent_is_bound_around_its_own_work_only(daemon):
    """routes._run puts the handler's consent on the operation; the daemon binds it on the worker around that work."""
    from neurobrix.core.slow_consent import request_consented
    from neurobrix.serving.openai_api import routes
    d, _conn = daemon
    door = types.SimpleNamespace(daemon=d, settings={"http_max_queued": 8}, watch=lambda *_a: None)
    seen = []
    for given in (True, False):
        handler = types.SimpleNamespace(requested_op_id=lambda: None, op_id=None, accept_slow=given)
        routes._run(door, handler, "chat", lambda: seen.append(request_consented()) or {})
    assert seen == [True, False] and request_consented() is False, seen


def test_a_slower_plan_asked_mid_request_is_the_structured_409(daemon):
    """A request's re-plan gives a slower plan the daemon has no consent for (`_gate_slow` raises the named question
    from `Replan.consent`): the HTTP door answers the slow-plan 409 with its payload, never a 500 engine error; any other
    failure stays the 500."""
    from neurobrix.core.slow_consent import SlowPlanConsentRequired
    from neurobrix.serving.openai_api import errors, routes
    from neurobrix.triton.prism.slow_plan import SlowPlanAssessment
    d, _conn = daemon
    asked = SlowPlanConsentRequired("fake", SlowPlanAssessment(True, "cpu_offload", "CPU offload", 90.0, None, "~2m"))

    def _work(raised):
        def _go():
            try:
                raise raised
            except Exception as inner:
                raise RuntimeError(f"transformer re-planned: {inner}") from inner
        return _go
    door = types.SimpleNamespace(daemon=d, settings={"http_max_queued": 8}, watch=lambda *_a: None)
    handler = types.SimpleNamespace(requested_op_id=lambda: None, op_id=None, accept_slow=False)
    with pytest.raises(errors.SlowConsentApiError) as got:
        routes._run(door, handler, "chat", _work(asked))
    body = got.value.body()
    assert got.value.status == 409 and body["error"] == "slow_plan_consent_required", body
    assert body["strategy"] == "cpu_offload" and body["estimate_display"] == "~2m", body
    with pytest.raises(errors.ApiError) as other:
        routes._run(door, handler, "chat", _work(ValueError("anything else")))
    assert other.value.status == 500 and not isinstance(other.value, errors.SlowConsentApiError)
