"""A request's consent to a slow plan counts for that request's re-plan. Before: a warm daemon started by a first `run`
without `--accept-slow` got a second `run --accept-slow`; its request ran out of device memory and the re-plan said
"Prism gives the same plan (single_gpu) ... consent to a slow plan (--accept-slow) lets the run descend" — the daemon's
re-plan reads the daemon's grant (`InferenceEngine._slow_consent_granted`, armed as `Replan.consented`), set only at
its start or by `grant_slow_consent` when a planned slow plan was pending, and the request's own consent never reached it.

Now the request's consent is the daemon's grant, through the brick both doors already use (`grant_slow_consent`): the
socket door's request carries it (`run`/`chat --accept-slow` on the warm path), the HTTP door grants on its header or body
field whether or not a plan is pending. The grant is the daemon's session consent by design (the HTTP door's tests:
one consent, later requests run), so a later request of the same daemon runs with it too.

What each test would do if the code were wrong: the consented request is refused as before, or its consent reaches the
engine's parameters (red); a request without consent descends (red); the warm client drops the flag (red); the HTTP
door ignores a consent when no planned slow plan is pending (red)."""
from __future__ import annotations

import socket
import types

import pytest

from neurobrix.core.runtime.executor import RuntimeExecutor
from neurobrix.core.runtime.replan import Replan
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.server import ServingDaemon

REFUSAL = ("transformer ran out of device memory again after its one re-plan in this run; consent to a slow plan "
           "(--accept-slow) lets the run descend to a slower one, down to the CPU")


class _Engine:
    """The daemon's engine as far as consent goes: the grant and its pending question are InferenceEngine's own, and a
    request that runs out of device memory descends only when the executor's re-plan, armed as the daemon arms it
    (`consented=lambda: self._slow_consent_granted`), is consented (`RuntimeExecutor._slow_consented`)."""

    family = "llm"
    tokenizer = None
    model_name = "fake"
    hardware_id = "fake-profile"
    _warm_serving = True
    _session = None
    grant_slow_consent = InferenceEngine.grant_slow_consent
    slow_plan_consent_pending = InferenceEngine.slow_plan_consent_pending

    def __init__(self):
        self._slow_consent_granted, self._prewarm_deferred, self._slow_plan_assessment = False, False, None

    def sync_devices(self):
        pass

    def generate(self, prompt="", **params):
        assert not params, f"the consent is the daemon's grant, never an engine parameter: {params}"
        executor = types.SimpleNamespace(replan=Replan(is_device_oom=lambda e: True, record_growth=lambda: None,
                                                       solve=lambda **kw: None,
                                                       consented=lambda: self._slow_consent_granted))
        if not RuntimeExecutor._slow_consented(executor):
            raise RuntimeError(REFUSAL)
        return {"text": "descended to the next slower plan", "tokens": 1}


@pytest.fixture
def daemon():
    d = ServingDaemon("fake", "fake-profile", engine=_Engine())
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
    # the grant is the daemon's session consent, by design (the HTTP door's own): a later request runs with it
    assert d._engine._slow_consent_granted is True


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
                                 audio=None, steps=None, cfg=None, temperature=None, repetition_penalty=None,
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


def test_the_http_door_grants_a_request_s_consent_when_no_plan_is_pending(monkeypatch):
    from tests.unit.serving.test_http_slow_plan_consent import _FakeDaemon, _request
    from neurobrix.serving.openai_api.door import HttpDoor
    from neurobrix.triton.prism.slow_plan import SlowPlanAssessment
    fast = SlowPlanAssessment(False, "single_gpu", "Single GPU", 2.0, None, "~2s")
    daemon = _FakeDaemon(fast, granted=False)
    monkeypatch.setattr("neurobrix.serving.openai_api.routes.chat_completions",
                        lambda _door, _handler, body: {"ok": True, "body_keys": sorted(body.keys())})
    door = HttpDoor(daemon, host="127.0.0.1", port=0,
                    settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4})
    door.open()
    try:
        base = f"http://127.0.0.1:{door.port}"
        st, body = _request(f"{base}/v1/chat/completions", method="POST",
                            body={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 0, (st, body)
        st, body = _request(f"{base}/v1/chat/completions", method="POST", headers={"X-NeuroBrix-Accept-Slow": "1"},
                            body={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 1, (st, body)
        st, body = _request(f"{base}/v1/chat/completions", method="POST",
                            body={"model": "m", "accept_slow": True, "messages": [{"role": "user", "content": "hi"}]})
        assert st == 200 and daemon.grant_calls == 2 and "accept_slow" not in body["body_keys"], (st, body)
    finally:
        door.close()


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
    handler = types.SimpleNamespace(requested_op_id=lambda: None, op_id=None)
    with pytest.raises(errors.SlowConsentApiError) as got:
        routes._run(door, handler, "chat", _work(asked))
    body = got.value.body()
    assert got.value.status == 409 and body["error"] == "slow_plan_consent_required", body
    assert body["strategy"] == "cpu_offload" and body["estimate_display"] == "~2m", body
    with pytest.raises(errors.ApiError) as other:
        routes._run(door, handler, "chat", _work(ValueError("anything else")))
    assert other.value.status == 500 and not isinstance(other.value, errors.SlowConsentApiError)
