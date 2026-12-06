"""Red-first unit tests for HTTP /v1/plan endpoint security, typing, mode, and read-only daemon state."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from types import SimpleNamespace

from neurobrix import branch_door
from neurobrix.nbx import component_flags
from neurobrix.nbx.plan_inputs import extract_plan_inputs
from neurobrix.serving.openai_api.door import HttpDoor
from tests.unit.nbx.test_plan_inputs import _write_synthetic_llm_nbx


class _FakeDaemon:
    def __init__(self, mode="triton", hw_profile=None):
        self._mode = mode
        self._hw_profile = hw_profile
        self._engine = SimpleNamespace(mode=mode, _hw_profile=hw_profile, hardware_id=getattr(hw_profile, "id", None))

    def served_name(self):
        return "fake-served-model"

    def slow_plan_consent_pending(self):
        return None

    def grant_slow_consent(self):
        pass

    def _watch_client(self, *a, **kw):
        pass

    @property
    def _ops(self):
        return SimpleNamespace(request_stop=lambda *a, **kw: None)


def _http_call(url: str, *, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_b1_b3_b4_m1_m2_http_v1_plan_hub_slug_only_and_read_only_daemon(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)

    def _forbid(*a, **kw):
        raise AssertionError("HTTP /v1/plan must never call launch_profile or ensure_measured_facts")

    monkeypatch.setattr("neurobrix.triton.prism.loader.launch_profile", _forbid)
    monkeypatch.setattr("neurobrix.triton.prism.autodetect.ensure_measured_facts", _forbid)
    monkeypatch.setattr("neurobrix.pytorch.prism.loader.launch_profile", _forbid)
    monkeypatch.setattr("neurobrix.pytorch.prism.autodetect.ensure_measured_facts", _forbid)

    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=2_000_000_000)
    pi = extract_plan_inputs(nbx_path)
    pi_file = tmp_path / "plan_inputs.json"
    pi_file.write_text(json.dumps(pi))

    import requests as _requests
    seen_urls = []
    payload_bytes = json.dumps({**pi, "fileSize": 2_123_456_789}).encode("utf-8")

    class _Resp:
        def __init__(self, raw, status=200):
            self._raw = raw
            self.status_code = status
            self.headers = {"Content-Length": str(len(raw))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._raw

        def close(self):
            pass

    def fake_get(url, **kw):
        seen_urls.append(url)
        return _Resp(payload_bytes)

    monkeypatch.setattr(_requests, "get", fake_get)
    monkeypatch.setattr("neurobrix.cli.utils.REGISTRY_URL", "https://hub.example")

    component_flags.clear()
    component_flags.register("Synthetic-Tiny-LLM", {"model": {"requires_fp32_compute": True}})

    branch_door._CHOSEN[0] = None
    branch_door.choose("triton")
    door = HttpDoor(_FakeDaemon("triton_sequential", hw_profile=hw), host="127.0.0.1", port=0)
    info = door.open()
    try:
        base = info["base_url"]

        st, body = _http_call(f"{base}/plan", method="POST", body={"target": "acme/tiny", "max_tokens": 32})
        assert st == 200
        assert body["schema"] == "neurobrix.plan/1"
        assert body["model"] == "Synthetic-Tiny-LLM"
        assert body["mode"] == "triton_sequential"
        assert body["strategy"] == "single_gpu"
        assert seen_urls[-1] == "https://hub.example/api/models/acme/tiny/plan-inputs"

        st2, body2 = _http_call(f"{base}/plan?target=acme/tiny&max_tokens=32&no_resolution_binning=true")
        assert st2 == 200
        assert body2["mode"] == "triton_sequential"

        assert component_flags.get("Synthetic-Tiny-LLM", "model", "requires_fp32_compute") is True

        for bad_body in (
            {"target": "http://169.254.169.254/latest/meta-data/"},
            {"target": "https://evil.example/model.nbx"},
            {"target": "acme/tiny", "registry": "http://127.0.0.1:9999"},
            {"target": "acme/tiny", "plan_inputs_url": "http://127.0.0.1:9999/x.json"},
            {"plan_inputs": pi},
        ):
            st_bad, err_bad = _http_call(f"{base}/plan", method="POST", body=bad_body)
            assert st_bad == 400, f"expected 400 for {bad_body}, got {st_bad}: {err_bad}"

        for bad_target in (str(pi_file), str(nbx_path), "/nonexistent/secret/path.nbx", "../etc/passwd", "org/a/b", "barename"):
            st_p, err_p = _http_call(f"{base}/plan?target={urllib.request.quote(bad_target)}")
            assert st_p == 400
            assert "BadZipFile" not in json.dumps(err_p)

        st_hw, _ = _http_call(f"{base}/plan", method="POST", body={"target": "acme/tiny", "hardware": "../../etc/passwd"})
        assert st_hw == 400

        st_hub, _ = _http_call(f"{base}/plan?target=acme/tiny&hub=false")
        assert st_hub == 400
        st_int, _ = _http_call(f"{base}/plan?target=acme/tiny&height=notanint")
        assert st_int == 400

        assert len(seen_urls) == 2
    finally:
        door.close()
        component_flags.clear()


def test_m3_http_v1_plan_requires_bearer_auth(monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, profile

    hw = profile(V100_16GB)
    branch_door._CHOSEN[0] = None
    branch_door.choose("triton")
    door = HttpDoor(_FakeDaemon("triton", hw_profile=hw), host="127.0.0.1", port=0, api_key="secret-token")
    info = door.open()
    try:
        st, _ = _http_call(f"{info['base_url']}/plan?target=acme/tiny")
        assert st == 401
    finally:
        door.close()


def test_m5_http_v1_plan_400_does_not_leak_temp_paths_or_exception_str(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")

    nbx_path = tmp_path / "Broken-Plan.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, model_name="Broken-Plan")
    pi = extract_plan_inputs(nbx_path)
    # Force iterative_process loop guard to read missing graph.json inside TemporaryDirectory -> /tmp/... leak
    pi["topology"]["flow"] = {
        "type": "iterative_process",
        "loop": {"state_input": "x", "components": ["model"]},
        "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"},
    }
    pi["components"]["model"].pop("graph", None)
    payload_bytes = json.dumps(pi).encode("utf-8")

    import requests as _requests

    class _Resp:
        def __init__(self, raw):
            self._raw = raw
            self.status_code = 200
            self.headers = {"Content-Length": str(len(raw))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._raw

        def close(self):
            pass

    monkeypatch.setattr(_requests, "get", lambda url, **kw: _Resp(payload_bytes))
    monkeypatch.setattr("neurobrix.cli.utils.REGISTRY_URL", "https://hub.example")

    branch_door._CHOSEN[0] = None
    branch_door.choose("triton")
    door = HttpDoor(_FakeDaemon("triton", hw_profile=profile(V100_16GB)), host="127.0.0.1", port=0)
    info = door.open()
    try:
        st, err_body = _http_call(f"{info['base_url']}/plan", method="POST", body={"target": "acme/broken"})
        assert st == 400
        dumped = json.dumps(err_body)
        assert "/tmp" not in dumped
        assert "missing required graph file" not in dumped
        assert "Cannot compute placement plan" in dumped
    finally:
        door.close()
