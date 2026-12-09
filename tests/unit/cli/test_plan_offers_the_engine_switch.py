"""`neurobrix plan` on the default engine offers the engine switch `neurobrix run` offers, through the same door
(`cli/slow_consent.offer_the_cpu_plan`): when no plan of the Triton engine fits the card while the PyTorch engine has
the CPU plan,

  * on a console: the slow-plan consent is asked for the PyTorch engine's CPU plan, naming the engine (exit 75
    without it); given it (`--accept-slow`, or yes at the prompt) the plan starts again under `--compiled`;
  * under `--json` and over HTTP `/v1/plan`: nothing is asked; the offer is the record's data (`engine_switch`: the
    engine, its flag, the plan's strategy and estimate), and `--accept-slow` switches as on a console;
  * `--triton` forced: the named refusal stands (exit 1), as for `run`.

What each test would do if the code were wrong: plan refuses the default engine as if forced (exit 1, red), the JSON
record is missing or prompts (red), `--accept-slow` is not a plan flag or no start again under `--compiled` (red), the
HTTP answer is a 400 instead of the offer (red)."""
from __future__ import annotations

import io
import json

import pytest

from neurobrix import branch_door
from neurobrix.cli.slow_consent import EXIT_SLOW_PLAN_CONSENT_REQUIRED
from tests.unit.cli.test_plan_command import _run_cli
from tests.unit.nbx.test_plan_inputs import _write_synthetic_llm_nbx


class _Stdin(io.StringIO):
    def isatty(self) -> bool:
        return False


@pytest.fixture
def huge(tmp_path, monkeypatch):
    """A 40 GB model on an idle 16 GB card: no plan of the Triton engine fits it, the PyTorch engine has the CPU plan;
    the default engine is the Triton engine; the process is never replaced (`exec` records the command)."""
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
    monkeypatch.setattr("neurobrix.core.runtime.engines.default_mode", lambda: ("triton", "engine: triton (default)"))
    monkeypatch.setattr("sys.stdin", _Stdin())
    monkeypatch.setattr("builtins.input", lambda _p: pytest.fail("must not prompt"))
    started = []

    def _exec(path, cmd):
        started.append(list(cmd))
        raise SystemExit(0)
    monkeypatch.setattr("neurobrix.process_restart.os.execv", _exec)
    monkeypatch.setattr("neurobrix.process_restart._exec_replaces_the_process", lambda: True)
    monkeypatch.setattr("neurobrix.process_restart._closed_on_exec", lambda: None)
    nbx_path = tmp_path / "Huge-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=40_000_000_000, model_name="Huge-LLM")
    branch_door._CHOSEN[0] = None
    return nbx_path, started, hw


def test_plan_on_the_default_engine_asks_the_consent_for_the_pytorch_cpu_plan(huge):
    pytest.importorskip("torch")
    nbx_path, started, _ = huge
    out, err, rc = _run_cli(["plan", str(nbx_path)])
    assert rc == EXIT_SLOW_PLAN_CONSENT_REQUIRED, f"exit {rc}; stderr={err}\nstdout={out}"
    assert "requires Full CPU execution under the PyTorch engine (--compiled)" in err, err
    assert "Re-run with --accept-slow to proceed." in err and started == [], err


def test_plan_with_the_consent_starts_again_under_the_pytorch_engine(huge):
    pytest.importorskip("torch")
    nbx_path, started, _ = huge
    out, err, rc = _run_cli(["plan", str(nbx_path), "--accept-slow"])
    cmd, = started
    assert cmd[1:] == ["-m", "neurobrix", "plan", str(nbx_path), "--accept-slow", "--compiled"], cmd
    assert "running Full CPU execution under the PyTorch engine (--compiled), as consented." in err, err


def test_plan_json_reports_the_offer_as_data_without_a_prompt(huge):
    pytest.importorskip("torch")
    nbx_path, started, _ = huge
    out, err, rc = _run_cli(["plan", str(nbx_path), "--json"])
    assert rc == 0, f"exit {rc}; stderr={err}\nstdout={out}"
    rec = json.loads(out)
    assert rec["schema"] == "neurobrix.plan/1" and rec["mode"] == "triton" and rec["needs_consent"] is True, rec
    switch = rec["engine_switch"]
    assert switch["engine"] == "pytorch" and switch["flag"] == "--compiled", switch
    assert switch["strategy"] == "cpu_execution" and switch["strategy_label"] == "Full CPU execution", switch
    assert "estimate_s" in switch and "estimate_display" in switch, switch
    assert "The CPU plan runs under the PyTorch engine (`--compiled`)" in switch["refusal"], switch
    assert started == []
    # with the consent, --json switches as the console does: the record is the PyTorch engine's plan
    out, err, rc = _run_cli(["plan", str(nbx_path), "--json", "--accept-slow"])
    cmd, = started
    assert cmd[-2:] == ["--accept-slow", "--compiled"], cmd


def test_http_plan_reports_the_offer_as_data(huge, monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.nbx.plan_inputs import extract_plan_inputs
    from neurobrix.serving.openai_api.door import HttpDoor
    from tests.unit.serving.test_plan_route import _FakeDaemon, _http_call
    nbx_path, started, hw = huge
    raw = json.dumps(extract_plan_inputs(nbx_path)).encode("utf-8")

    class _Resp:
        status_code, headers = 200, {"Content-Length": str(len(raw))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield raw

        def close(self):
            pass
    import requests
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp())
    monkeypatch.setattr("neurobrix.cli.utils.REGISTRY_URL", "https://hub.example")
    branch_door.choose("triton")
    door = HttpDoor(_FakeDaemon("triton", hw_profile=hw), host="127.0.0.1", port=0)
    info = door.open()
    try:
        st, body = _http_call(f"{info['base_url']}/plan", method="POST", body={"target": "acme/huge"})
    finally:
        door.close()
    assert st == 200, body
    assert body["schema"] == "neurobrix.plan/1" and body["needs_consent"] is True, body
    assert body["engine_switch"]["engine"] == "pytorch" and body["engine_switch"]["flag"] == "--compiled", body
    assert started == [], "a daemon never starts again under another engine"
