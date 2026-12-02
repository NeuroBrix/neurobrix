"""Red-first tests for CLI slow-plan consent gate (`--accept-slow`, TTY prompt, non-interactive exit 75)."""
from __future__ import annotations

import io
import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.slow_consent import EXIT_SLOW_PLAN_CONSENT_REQUIRED, enforce_cli_slow_consent
from neurobrix.triton.prism.slow_plan import SlowPlanAssessment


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


def test_cli_parsers_accept_slow_flag_on_run_chat_and_serve(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROBRIX_HOME', str(tmp_path))
    parser = create_parser()
    assert parser.parse_args(["run", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["run", "--model", "m"]).accept_slow is False
    assert parser.parse_args(["chat", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["chat"]).accept_slow is False
    assert parser.parse_args(["serve", "--model", "m", "--accept-slow"]).accept_slow is True
    assert parser.parse_args(["serve", "--model", "m"]).accept_slow is False


def test_exit_code_constant_is_75():
    assert EXIT_SLOW_PLAN_CONSENT_REQUIRED == 75


def test_fast_plan_proceeds_silently():
    err = io.StringIO()
    enforce_cli_slow_consent("m", _fast_assessment(), accept_slow=False, stdin=_FakeTTY(False), stderr=err)
    assert err.getvalue() == ""


def test_accept_slow_flag_proceeds_without_prompt():
    err = io.StringIO()
    enforce_cli_slow_consent("m", _slow_assessment(), accept_slow=True, stdin=_FakeTTY(False), stderr=err)


def test_interactive_tty_yes_proceeds_and_no_or_eof_exits_75():
    err_yes = io.StringIO()
    enforce_cli_slow_consent(
        "Qwen/Qwen2.5-32B-Instruct",
        _slow_assessment(),
        accept_slow=False,
        stdin=_FakeTTY(True),
        stderr=err_yes,
        input_fn=lambda _prompt: "y",
    )
    assert "This may take a very long time." in err_yes.getvalue()

    for reply in ("", "n", "no"):
        err_no = io.StringIO()
        with pytest.raises(SystemExit) as exc:
            enforce_cli_slow_consent(
                "Qwen/Qwen2.5-32B-Instruct",
                _slow_assessment(),
                accept_slow=False,
                stdin=_FakeTTY(True),
                stderr=err_no,
                input_fn=lambda _prompt, r=reply: r,
            )
        assert exc.value.code == 75

    def _eof(_prompt):
        raise EOFError

    with pytest.raises(SystemExit) as exc_eof:
        enforce_cli_slow_consent(
            "Qwen/Qwen2.5-32B-Instruct",
            _slow_assessment(),
            accept_slow=False,
            stdin=_FakeTTY(True),
            stderr=io.StringIO(),
            input_fn=_eof,
        )
    assert exc_eof.value.code == 75


def test_non_interactive_without_flag_prints_warning_and_exits_75():
    err = io.StringIO()
    with pytest.raises(SystemExit) as exc:
        enforce_cli_slow_consent(
            "Qwen/Qwen2.5-32B-Instruct",
            _slow_assessment(),
            accept_slow=False,
            stdin=_FakeTTY(False),
            stderr=err,
        )
    assert exc.value.code == 75
    text = err.getvalue()
    assert "Qwen/Qwen2.5-32B-Instruct" in text
    assert "CPU offload" in text
    assert "~2h 00m (~0.4 tok/s)" in text
    assert "Re-run with --accept-slow to proceed." in text
