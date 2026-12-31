"""Tests for CLI slow-plan consent gate (`--accept-slow`, TTY prompt, daemon propagation, exit 75)."""
from __future__ import annotations

import io
import logging
from types import SimpleNamespace
import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.slow_consent import EXIT_SLOW_PLAN_CONSENT_REQUIRED, enforce_cli_slow_consent
from neurobrix.core.slow_consent import SLOW_CONSENT_ERROR_CODE, SlowPlanConsentRequired
from neurobrix.triton.prism.slow_plan import SlowPlanAssessment


@pytest.fixture(autouse=True)
def _a_gpu_machine(monkeypatch):
    """These tests describe a machine with a GPU in sight and its Triton backend installed, whatever runs them: the
    default engine and the backend gate are pinned to that (a CPU-only machine's default and refusal are
    tests/unit/runtime/test_a_cpu_only_machine_defaults_to_the_pytorch_engine.py)."""
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)


class _FakeTTY(io.StringIO):
    def __init__(self, is_tty: bool):
        super().__init__()
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


def _slow_assessment():
    return SlowPlanAssessment(
        requires_slow_consent=True,
        strategy="cpu_offload",
        strategy_label="CPU offload (weights streamed from system RAM)",
        estimate_s=7200.0,
        estimate_rate={"value": 0.4, "unit": "tok/s"},
        estimate_display="~2h 00m (~0.4 tok/s)",
    )


def _fast_assessment():
    return SlowPlanAssessment(
        requires_slow_consent=False,
        strategy="single_gpu",
        strategy_label="Single GPU",
        estimate_s=12.0,
        estimate_rate={"value": 42.0, "unit": "tok/s"},
        estimate_display="~12s (~42 tok/s)",
    )


def _must_not_prompt(_prompt: str) -> str:
    pytest.fail("must not prompt")


def _console(monkeypatch, tty: bool, answer=_must_not_prompt) -> io.StringIO:
    """The process's console as the gate reads it: stdin a TTY or not, `input` answering `answer`; returns stderr."""
    err = io.StringIO()
    monkeypatch.setattr("sys.stdin", _FakeTTY(tty))
    monkeypatch.setattr("sys.stderr", err)
    monkeypatch.setattr("builtins.input", answer)
    return err


def test_cli_parsers_accept_slow_flag_on_run_chat_and_serve(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    parser = create_parser()
    assert parser.parse_args(["run", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["run", "--model", "m"]).accept_slow is False
    assert parser.parse_args(["chat", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["chat"]).accept_slow is False
    assert parser.parse_args(["serve", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["serve", "--model", "m"]).accept_slow is False


def test_exit_code_constant_is_75():
    assert EXIT_SLOW_PLAN_CONSENT_REQUIRED == 75


def test_fast_plan_proceeds_silently(monkeypatch):
    err = _console(monkeypatch, tty=True)
    enforce_cli_slow_consent(
        "m",
        _fast_assessment(),
        accept_slow=False,
    )
    assert err.getvalue() == ""


def test_accept_slow_flag_proceeds_without_prompt(caplog, monkeypatch):
    err = _console(monkeypatch, tty=True)
    with caplog.at_level(logging.WARNING, logger="neurobrix.cli.slow_consent"):
        enforce_cli_slow_consent(
            "Qwen/Qwen2.5-32B-Instruct",
            _slow_assessment(),
            accept_slow=True,
        )
    assert err.getvalue() == ""
    assert any(
        "Qwen/Qwen2.5-32B-Instruct" in rec.message
        and "CPU offload" in rec.message
        and "~2h 00m (~0.4 tok/s)" in rec.message
        for rec in caplog.records
    )


def test_interactive_tty_yes_proceeds_and_no_or_eof_exits_75(monkeypatch):
    err_yes = _console(monkeypatch, tty=True, answer=lambda _prompt: "y")
    enforce_cli_slow_consent(
        "Qwen/Qwen2.5-32B-Instruct",
        _slow_assessment(),
        accept_slow=False,
    )
    assert "(estimated: " in err_yes.getvalue() and "This may take a very long time." not in err_yes.getvalue()

    for reply in ("", "n", "no"):
        _console(monkeypatch, tty=True, answer=lambda _prompt, r=reply: r)
        with pytest.raises(SystemExit) as exc:
            enforce_cli_slow_consent(
                "Qwen/Qwen2.5-32B-Instruct",
                _slow_assessment(),
                accept_slow=False,
            )
        assert exc.value.code == 75

    def _eof(_prompt):
        raise EOFError

    _console(monkeypatch, tty=True, answer=_eof)
    with pytest.raises(SystemExit) as exc_eof:
        enforce_cli_slow_consent(
            "Qwen/Qwen2.5-32B-Instruct",
            _slow_assessment(),
            accept_slow=False,
        )
    assert exc_eof.value.code == 75


def test_non_interactive_without_flag_prints_warning_and_exits_75(monkeypatch):
    err = _console(monkeypatch, tty=False)
    with pytest.raises(SystemExit) as exc:
        enforce_cli_slow_consent(
            "Qwen/Qwen2.5-32B-Instruct",
            _slow_assessment(),
            accept_slow=False,
        )
    assert exc.value.code == 75
    text = err.getvalue()
    assert "Qwen/Qwen2.5-32B-Instruct" in text
    assert "CPU offload" in text
    assert "~2h 00m (~0.4 tok/s)" in text
    assert "Re-run with --accept-slow to proceed." in text


def test_daemon_ready_record_propagates_slow_plan_consent_required():
    from neurobrix.serving.server import _raise_if_slow_consent

    orig = SlowPlanConsentRequired("Qwen/Qwen2.5-32B-Instruct", _slow_assessment())
    record = {
        "state": "failed",
        "pid": 1234,
        "model": orig.model,
        "error": f"SlowPlanConsentRequired: {orig}",
        "error_code": SLOW_CONSENT_ERROR_CODE,
        "slow_consent": orig.to_record(),
    }
    with pytest.raises(SlowPlanConsentRequired) as exc_info:
        _raise_if_slow_consent(record)
    err = exc_info.value
    assert err.model == "Qwen/Qwen2.5-32B-Instruct"
    assert err.assessment.strategy == "cpu_offload"
    assert err.assessment.estimate_display == "~2h 00m (~0.4 tok/s)"


def test_ensure_serving_prompts_on_tty_and_restarts_with_accept_slow(monkeypatch):
    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod
    import neurobrix.core.runtime.engines as engines_mod

    seen_accept_slow: list[bool] = []

    class _FakeDaemon:
        def __init__(self, model_name, hardware_id=None, mode="triton", idle_timeout=1800.0,
                     max_context=None, accept_slow=False):
            self.model_name = model_name
            self.accept_slow = accept_slow

        def start(self, foreground=False, exit_parent=True):
            seen_accept_slow.append(self.accept_slow)
            if not self.accept_slow:
                raise SlowPlanConsentRequired(self.model_name, _slow_assessment())

    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(engines_mod, "default_mode", lambda: ("triton", "triton"))
    monkeypatch.setattr(engines_mod, "require_engine", lambda mode: None)
    monkeypatch.setattr(server_mod, "ServingDaemon", _FakeDaemon)
    monkeypatch.setattr("sys.stdin", _FakeTTY(True))
    err = io.StringIO()
    monkeypatch.setattr("sys.stderr", err)
    monkeypatch.setattr("builtins.input", lambda _p: "y")

    action = serve_cmd.ensure_serving("Qwen/Qwen2.5-32B-Instruct", accept_slow=False)
    assert action == "started"
    assert seen_accept_slow == [False, True]
    assert "(estimated: " in err.getvalue() and "This may take a very long time." not in err.getvalue()


def test_ensure_serving_non_interactive_or_declined_exits_75(monkeypatch):
    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod
    import neurobrix.core.runtime.engines as engines_mod

    class _FakeDaemon:
        def __init__(self, model_name, hardware_id=None, mode="triton", idle_timeout=1800.0,
                     max_context=None, accept_slow=False):
            self.model_name = model_name

        def start(self, foreground=False, exit_parent=True):
            raise SlowPlanConsentRequired(self.model_name, _slow_assessment())

    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(engines_mod, "default_mode", lambda: ("triton", "triton"))
    monkeypatch.setattr(engines_mod, "require_engine", lambda mode: None)
    monkeypatch.setattr(server_mod, "ServingDaemon", _FakeDaemon)
    monkeypatch.setattr("sys.stdin", _FakeTTY(False))
    err = io.StringIO()
    monkeypatch.setattr("sys.stderr", err)

    with pytest.raises(SystemExit) as exc:
        serve_cmd.ensure_serving("Qwen/Qwen2.5-32B-Instruct", accept_slow=False)
    assert exc.value.code == EXIT_SLOW_PLAN_CONSENT_REQUIRED
    assert "Re-run with --accept-slow to proceed." in err.getvalue()


def test_cmd_serve_foreground_prompts_on_tty_and_exits_75_when_declined(monkeypatch):
    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod

    seen_accept_slow: list[bool] = []

    class _FakeDaemon:
        def __init__(self, model_name, hardware_id=None, mode="triton", idle_timeout=1800.0,
                     http=None, max_context=None, keep_alive=None, accept_slow=False):
            self.model_name = model_name
            self.accept_slow = accept_slow

        def start(self, foreground=False, ready_fd=None, ready_file=None):
            seen_accept_slow.append(self.accept_slow)
            if not self.accept_slow:
                raise SlowPlanConsentRequired(self.model_name, _slow_assessment())

        def end_process(self):
            pass

    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(serve_cmd, "_resolve_serve_mode", lambda _args: "triton")
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr(server_mod, "ServingDaemon", _FakeDaemon)
    monkeypatch.setattr("sys.stdin", _FakeTTY(True))
    err = io.StringIO()
    monkeypatch.setattr("sys.stderr", err)
    monkeypatch.setattr("builtins.input", lambda _p: "y")

    args = SimpleNamespace(
        model="Qwen/Qwen2.5-32B-Instruct",
        hardware=None,
        timeout=1800,
        foreground=True,
        http=False,
        http_host=None,
        http_port=None,
        api_key_file=None,
        max_context=None,
        keep_alive=None,
        accept_slow=False,
        ready_fd=None,
        ready_file=None,
    )
    serve_cmd.cmd_serve(args)
    assert seen_accept_slow == [False, True]

    # Declining exits 75
    seen_accept_slow.clear()
    monkeypatch.setattr("builtins.input", lambda _p: "n")
    with pytest.raises(SystemExit) as exc:
        serve_cmd.cmd_serve(args)
    assert exc.value.code == EXIT_SLOW_PLAN_CONSENT_REQUIRED
    assert seen_accept_slow == [False]
