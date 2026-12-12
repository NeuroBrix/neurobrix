"""Red-first tests for HTTP 409 slow-plan consent gate, header/body retry, and /v1/models & /health exemption."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from neurobrix.serving.openai_api.door import HttpDoor
from neurobrix.triton.prism.slow_plan import SlowPlanAssessment


class _FakeDaemon:
    def __init__(self, assessment: SlowPlanAssessment, *, granted: bool = False):
        self._assessment = assessment
        self._granted = granted
        self.grant_calls = 0
        self.last_engine_params = None
        self._engine = SimpleNamespace(
            model_name="Qwen/Qwen2.5-32B-Instruct",
            family="llm",
            _family="llm",
            _pkg=SimpleNamespace(cache_path=None, defaults={}),
            _plan=SimpleNamespace(strategy=assessment.strategy),
            _warm_serving=False,
            _slow_plan_assessment=assessment,
            _slow_consent_granted=granted,
        )

    def served_name(self) -> str:
        return "Qwen/Qwen2.5-32B-Instruct"

    def slow_plan_consent_pending(self):
        if self._assessment.requires_slow_consent and not self._granted:
            return self._assessment
        return None

    def slow_plan_label(self):
        return self._assessment.strategy_label if self._assessment.requires_slow_consent else None

    def grant_slow_consent(self, asked) -> bool:
        assert asked is self._assessment          # the plan the door checked
        self._granted = True
        self._engine._slow_consent_granted = True
        self.grant_calls += 1
        return True

    def _call_engine(self, method: str, params: dict):
        self.last_engine_params = dict(params)
        return {"text": "hello", "tokens": 1, "prompt_tokens": 2, "finish_reason": "stop"}

    def run_operation(self, op, work, deliver=None, *, prefix_key=None):
        res = work()
        return None, res

    def _ops_submit(self, *a, **kw):
        return SimpleNamespace(op_id="op-1")

    @property
    def _ops(self):
        return SimpleNamespace(submit=lambda *a, **kw: SimpleNamespace(op_id="op-1"))


def _request(url: str, *, method: str = "GET", body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _slow_assessment():
    return SlowPlanAssessment(
        requires_slow_consent=True,
        strategy="cpu_offload",
        strategy_label="CPU offload (weights streamed from system RAM)",
        estimate_s=7200,
        estimate_rate={"value": 0.4, "unit": "tok/s"},
        estimate_display="~2h 00m (~0.4 tok/s)",
    )


def test_http_409_flat_json_and_readonly_endpoints_never_409():
    daemon = _FakeDaemon(_slow_assessment(), granted=False)
    door = HttpDoor(
        daemon,
        host="127.0.0.1",
        port=0,
        settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4},
    )
    door.open()
    try:
        base = f"http://127.0.0.1:{door.port}"
        st_health, body_health = _request(f"{base}/health")
        assert st_health == 200
        assert body_health["status"] == "ok"

        st_models, body_models = _request(f"{base}/v1/models")
        assert st_models == 200
        assert body_models["object"] == "list"

        st_chat, body_chat = _request(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"model": "Qwen/Qwen2.5-32B-Instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_chat == 409
        assert body_chat == {
            "error": "slow_plan_consent_required",
            "model": "Qwen/Qwen2.5-32B-Instruct",
            "strategy": "cpu_offload",
            "strategy_label": "CPU offload (weights streamed from system RAM)",
            "estimate_s": 7200,
            "estimate_display": "~2h 00m (~0.4 tok/s)",
            "estimate_rate": {"value": 0.4, "unit": "tok/s"},
            "message": body_chat["message"],
        }
        assert "X-NeuroBrix-Accept-Slow: 1" in body_chat["message"]
        assert "(estimated: " in body_chat["message"] and "This may take a very long time." not in body_chat["message"]
    finally:
        door.close()


def test_http_header_grants_session_consent(monkeypatch):
    daemon = _FakeDaemon(_slow_assessment(), granted=False)
    monkeypatch.setattr(
        "neurobrix.serving.openai_api.routes.chat_completions",
        lambda _door, _handler, body: {"ok": True, "body_keys": sorted(body.keys())},
    )
    door = HttpDoor(
        daemon,
        host="127.0.0.1",
        port=0,
        settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4},
    )
    door.open()
    try:
        base = f"http://127.0.0.1:{door.port}"
        st, body = _request(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"X-NeuroBrix-Accept-Slow": "1"},
            body={"model": "Qwen/Qwen2.5-32B-Instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 200
        assert body["ok"] is True
        assert daemon.grant_calls == 1

        # Subsequent request without header now succeeds: the grant covers the loaded plan while it stays loaded
        st2, body2 = _request(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"model": "Qwen/Qwen2.5-32B-Instruct", "messages": [{"role": "user", "content": "hi again"}]},
        )
        assert st2 == 200
        assert body2["ok"] is True
    finally:
        door.close()


def test_http_body_accept_slow_grants_consent_and_is_stripped(monkeypatch):
    daemon = _FakeDaemon(_slow_assessment(), granted=False)
    seen = {}

    def _fake_completions(_door, _handler, body):
        seen["body"] = dict(body)
        return {"ok": True}

    monkeypatch.setattr("neurobrix.serving.openai_api.routes.completions", _fake_completions)
    door = HttpDoor(
        daemon,
        host="127.0.0.1",
        port=0,
        settings={"http_host": "127.0.0.1", "http_port": 0, "http_max_queued": 8, "http_max_body_mb": 4},
    )
    door.open()
    try:
        base = f"http://127.0.0.1:{door.port}"
        st, body = _request(
            f"{base}/v1/completions",
            method="POST",
            body={"model": "Qwen/Qwen2.5-32B-Instruct", "prompt": "hi", "accept_slow": True},
        )
        assert st == 200
        assert body["ok"] is True
        assert daemon.grant_calls == 1
        assert "accept_slow" not in seen["body"]
    finally:
        door.close()
