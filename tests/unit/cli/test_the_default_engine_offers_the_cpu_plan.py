"""Under the Triton engine every plan computes on the card; when none fits the memory free there, the CPU plan is the
PyTorch engine's. The switch is the user's, decided at the command's door, never inside a branch and never silently:

  * the engine FORCED by `--triton`: the named refusal stands — one message, never a traceback (even under -vv), exit 1;
    its text gives the card's figures (what the plan needs against what is free) and names `--compiled`, never "This
    model cannot run on this machine" (it runs, under the PyTorch engine);
  * the DEFAULT engine (no engine flag): the slow-plan consent is asked for the PyTorch engine's CPU plan, naming the
    engine and the estimate — exit 75 without it; with it (`--accept-slow`, or yes at the prompt) the command starts
    again under the PyTorch engine (`--compiled`), said in one line;
  * serve: the daemon's structured answer (its ready record, the HTTP payload) names the engine and the estimate, and
    `serve` itself switches with the consent as `run` does.

What each test would do if the code were wrong: the forced refusal prints a traceback or a false "cannot run" (red); the
default engine is refused as if forced, or switched without a yes (red); the switch keeps the Triton engine or loses the
consent (red); the daemon's answer names no engine (red)."""
from __future__ import annotations

import io
import logging
import sys
from types import SimpleNamespace

import pytest

from neurobrix.cli.slow_consent import EXIT_SLOW_PLAN_CONSENT_REQUIRED, offer_the_cpu_plan
from neurobrix.core.slow_consent import (SLOW_CONSENT_ERROR_CODE, CpuPlanUnderPyTorch, SlowPlanConsentRequired,
                                         engine_switch_question)

MODEL = "Sana_1600M_1024px_MultiLing"
REFUSAL = ("cuda:0: the plan places 5062 MB on this pool and 84 MB are free now\nRe-planned on the memory free now "
           "(machine busy: 15758 MB taken by other applications): the Triton engine computes on the card in every "
           "plan, and its plan single_gpu needs 5,153 MB on cuda:0 while 84 MB are free now. The CPU plan runs under "
           "the PyTorch engine (`--compiled`).")


def _refusal() -> CpuPlanUnderPyTorch:
    try:
        try:
            raise RuntimeError("No plan fits the card under the Triton engine.")
        except RuntimeError as inner:
            raise CpuPlanUnderPyTorch(REFUSAL, strategy="cpu_execution",
                                      strategy_label="Full CPU execution") from inner
    except CpuPlanUnderPyTorch as exc:
        return exc


class _Console(io.StringIO):
    def __init__(self, tty: bool):
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class _Said:
    def __init__(self, capsys):
        self._capsys, self._said = capsys, ""

    def getvalue(self) -> str:
        self._said += self._capsys.readouterr().err
        return self._said


@pytest.fixture
def console(monkeypatch, capsys):
    """stdin not a terminal, stderr captured, and the process never replaced: `exec` records the command instead."""
    monkeypatch.setattr("sys.stdin", _Console(False))
    monkeypatch.setattr("builtins.input", lambda _p: pytest.fail("must not prompt"))
    started = []

    def _exec(path, cmd):
        started.append(list(cmd))
        raise SystemExit(0)
    monkeypatch.setattr("neurobrix.process_restart.os.execv", _exec)
    monkeypatch.setattr("neurobrix.process_restart._exec_replaces_the_process", lambda: True)
    # the dispatch only: the descriptors' marking is test_the_engine_switch_gives_the_card_back's (and a system with
    # no exec has no descriptor listing to read)
    monkeypatch.setattr("neurobrix.process_restart._closed_on_exec", lambda: None)
    return SimpleNamespace(err=_Said(capsys), started=started)


def test_a_forced_triton_engine_is_refused_by_name_in_one_message(console, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(SystemExit) as out:
        offer_the_cpu_plan(_refusal(), forced=True, accept_slow=True, model=MODEL)
    assert out.value.code == 1
    said = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.getMessage() for r in said] == [f"Error: {REFUSAL}"], [r.getMessage() for r in said]
    assert not any(r.exc_info for r in caplog.records) and "Traceback" not in caplog.text + console.err.getvalue()
    assert console.started == [], "a forced engine is never switched"


def test_the_default_engine_without_consent_is_asked_for_the_pytorch_cpu_plan(console, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL])
    with pytest.raises(SystemExit) as out:
        offer_the_cpu_plan(_refusal(), forced=False, accept_slow=False, model=MODEL)
    assert out.value.code == EXIT_SLOW_PLAN_CONSENT_REQUIRED
    said = console.err.getvalue()
    assert (f"Loading {MODEL} requires Full CPU execution under the PyTorch engine (--compiled) (no estimate)"
            in said), said
    assert "Re-run with --accept-slow to proceed." in said and console.started == []


def test_the_default_engine_with_consent_starts_again_under_the_pytorch_engine(console, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    with pytest.raises(SystemExit):
        offer_the_cpu_plan(_refusal(), forced=False, accept_slow=True, model=MODEL)
    cmd, = console.started
    assert cmd[1:] == ["-m", "neurobrix", "run", "--model", MODEL, "--accept-slow", "--compiled"], cmd
    lines = [ln for ln in console.err.getvalue().splitlines() if ln]
    assert lines == ["No plan of the Triton engine fits the memory free on the card: running Full CPU execution "
                     "under the PyTorch engine (--compiled), as consented."], lines


def test_a_yes_at_the_prompt_is_the_consent(console, monkeypatch):
    monkeypatch.setattr("sys.stdin", _Console(True))
    monkeypatch.setattr("builtins.input", lambda _p: "y")
    monkeypatch.setattr(sys, "argv", ["neurobrix", "chat", "--model", MODEL])
    with pytest.raises(SystemExit):
        offer_the_cpu_plan(_refusal(), forced=False, accept_slow=False, model=MODEL)
    cmd, = console.started
    assert cmd[-2:] == ["--compiled", "--accept-slow"], cmd


def test_another_refusal_is_left_to_the_command(console):
    assert offer_the_cpu_plan(RuntimeError("anything else"), forced=False, accept_slow=True, model=MODEL) is None
    assert console.started == []


def test_the_run_door_answers_a_refusal_raised_mid_run(console, monkeypatch):
    """The in-process run: the refusal reaches the door carried by the run's own error (a re-plan after a device
    out-of-memory), and the forced engine is refused with the run's message, the consented default one switched."""
    import neurobrix.cli.commands.run as run_mod
    monkeypatch.setattr("neurobrix.cli.engine_choice.asked_mode", lambda _a: None)

    def _fails(_args):
        try:
            raise _refusal()
        except CpuPlanUnderPyTorch as inner:
            raise RuntimeError(f"transformer ran out of device memory; re-planned, Prism refuses:\n{inner}") from inner
    monkeypatch.setattr(run_mod, "cmd_run", _fails)
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    args = SimpleNamespace(model=MODEL, accept_slow=True, hardware=None, compiled=False, sequential=False,
                           triton=False, triton_sequential=False)
    with pytest.raises(SystemExit):
        run_mod.run_command(args)
    cmd, = console.started
    assert cmd[-1] == "--compiled", cmd
    args.triton = True
    with pytest.raises(SystemExit) as out:
        run_mod.run_command(args)
    assert out.value.code == 1 and len(console.started) == 1


def test_main_says_a_named_refusal_without_a_traceback_under_vv(monkeypatch, capsys):
    """The command line's last door: a refusal of another engine's plan no command door answered is one message, never
    the traceback -vv prints for an unexpected error."""
    import neurobrix.cli as cli
    import neurobrix.cli.commands.run as run_mod
    monkeypatch.setattr("neurobrix.cli.update_check.warn", lambda _a: None)

    def _raises(_args):
        raise _refusal()
    monkeypatch.setattr(run_mod, "run_command", _raises)
    monkeypatch.setattr(sys, "argv", ["neurobrix", "-vv", "run", "--model", MODEL, "--triton", "--ephemeral"])
    from neurobrix.cli import terminal
    was = terminal.tracebacks()
    kept = {n: (lg.handlers[:], lg.level, lg.propagate) for n in ["", *cli.LOGGERS] for lg in [logging.getLogger(n)]}
    handler = terminal._HANDLER
    stream = getattr(handler, "stream", None)
    try:
        with pytest.raises(SystemExit) as out:
            cli.main()
    finally:                           # main's terminal handler writes to this test's stderr: the loggers as they were
        terminal.set_level(logging.WARNING, (), tracebacks=was)
        terminal._HANDLER = handler
        if handler is not None:
            handler.stream = stream     # main bound the one handler to this test's stderr, closed after it
        for n, (handlers, level, propagate) in kept.items():
            lg = logging.getLogger(n)
            lg.handlers[:], lg.level, lg.propagate = handlers, level, propagate
    assert out.value.code == 1
    said = capsys.readouterr().err
    assert "Traceback" not in said and "CpuPlanUnderPyTorch" not in said, said
    assert "The CPU plan runs under the PyTorch engine (`--compiled`)." in said, said


def test_the_daemon_answers_with_the_engine_and_the_estimate():
    """serve: the daemon's ready record carries the structured answer; the launcher's door rebuilds the question."""
    from neurobrix.serving.server import ServingDaemon, _raise_if_slow_consent
    daemon = ServingDaemon.__new__(ServingDaemon)
    daemon._engine = SimpleNamespace(model_name=MODEL)
    rec = ServingDaemon._ready_record(daemon, _refusal())
    assert rec["state"] == "failed" and rec["error_code"] == SLOW_CONSENT_ERROR_CODE, rec
    answer = rec["slow_consent"]
    assert answer["engine"] == "pytorch" and answer["strategy"] == "cpu_execution", answer
    assert "estimate_s" in answer and "estimate_display" in answer and answer["refusal"] == REFUSAL, answer
    with pytest.raises(SlowPlanConsentRequired) as got:
        _raise_if_slow_consent(rec)
    assert got.value.engine == "pytorch" and got.value.refusal == REFUSAL
    payload = got.value.payload()
    assert payload["engine"] == "pytorch" and payload["error"] == SLOW_CONSENT_ERROR_CODE, payload
    assert "under the PyTorch engine (--compiled)" in payload["message"], payload
    assert engine_switch_question(got.value, MODEL) is got.value


def test_a_plan_of_the_engine_itself_keeps_its_answer():
    """The slow-plan consent of the engine's own plan is unchanged: no engine on the wire."""
    from neurobrix.triton.prism.slow_plan import SlowPlanAssessment
    own = SlowPlanConsentRequired(MODEL, SlowPlanAssessment(True, "cpu_offload", "CPU offload", 10.0, None, "~10s"))
    assert "engine" not in own.payload() and "engine" not in own.to_record()
    assert str(own) == f"Loading {MODEL} requires CPU offload (estimated: ~10s)."
    assert engine_switch_question(own, MODEL) is None


def _serve_args(**kw):
    base = dict(model=MODEL, hardware=None, timeout=1800, foreground=True, http=False, http_host=None, http_port=None,
                api_key_file=None, max_context=None, keep_alive=None, accept_slow=False, ready_fd=None,
                ready_file=None, compiled=False, sequential=False, triton=False, triton_sequential=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_serve_switches_with_the_consent_and_refuses_a_forced_engine(console, monkeypatch):
    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod

    class _Daemon:
        def __init__(self, model_name, **_kw):
            pass

        def start(self, **_kw):
            raise _refusal()

    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(serve_cmd, "_resolve_serve_mode", lambda _args: "triton")
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr(server_mod, "ServingDaemon", _Daemon)
    monkeypatch.setattr(sys, "argv", ["neurobrix", "serve", "--model", MODEL])
    with pytest.raises(SystemExit) as out:
        serve_cmd.cmd_serve(_serve_args())
    assert out.value.code == EXIT_SLOW_PLAN_CONSENT_REQUIRED and console.started == []
    with pytest.raises(SystemExit):
        serve_cmd.cmd_serve(_serve_args(accept_slow=True))
    assert console.started[-1][-2:] == ["--compiled", "--accept-slow"], console.started
    with pytest.raises(SystemExit) as out:
        serve_cmd.cmd_serve(_serve_args(accept_slow=True, triton=True))
    assert out.value.code == 1 and len(console.started) == 1


def test_a_launcher_never_retries_another_engine_s_plan_in_its_own_process(monkeypatch):
    """`_start_with_slow_consent` starts the same daemon again with the consent; a plan of another engine is never
    retried there (one process runs one branch): the door above it answers."""
    import neurobrix.cli.commands.serve as serve_cmd
    question = _refusal().question(MODEL)
    starts = []

    def _start(_daemon):
        starts.append(1)
        raise question
    with pytest.raises(SlowPlanConsentRequired):
        serve_cmd._start_with_slow_consent(lambda _ok: object(), _start, accept_slow=True)
    assert starts == [1]


def test_a_yes_at_the_run_s_prompt_is_its_consent_for_the_rest_of_the_run(monkeypatch):
    """A yes at the slow-plan prompt of a run (`gate_run_plan`) is that run's consent from then on: its re-plans after a
    device out-of-memory descend (`_replan_consent`'s `consented`); a fast plan that asked nothing grants none."""
    from neurobrix.cli.commands.run import _replan_consent
    from neurobrix.cli.slow_consent import gate_run_plan
    from neurobrix.triton.prism.slow_plan import SlowPlanAssessment
    slow = SlowPlanAssessment(True, "cpu_offload", "CPU offload", 90.0, None, "~2m")
    fast = SlowPlanAssessment(False, "single_gpu", "Single GPU", 2.0, None, "~2s")
    monkeypatch.setattr("sys.stdin", _Console(True))
    monkeypatch.setattr("builtins.input", lambda _p: "y")
    for assessment, consented in ((fast, False), (slow, True)):
        monkeypatch.setattr("neurobrix.branch_door.names", lambda *_a, _x=assessment: (lambda *a, **k: _x,))
        args = SimpleNamespace(model=MODEL, accept_slow=False, max_tokens=None, steps=None)
        gate_run_plan(args, object(), None)
        assert _replan_consent(args, None)["consented"]() is consented, assessment


def _idle_card_refusal() -> RuntimeError:
    """Prism's last refusal under the Triton engine on an IDLE card (`_fail_error`: Wan2.1-VACE at 720x1280 on a 16 GB
    card), as the run's planning raises it: nothing holds the card, yet no plan of the engine fits it."""
    from neurobrix.triton.prism.solver import ComponentMemory, PrismSolver
    solver = PrismSolver()
    solver._mode = "triton"
    solver._strategies_tried = ["single_gpu", "lazy_sequential", "layer_streaming", "cpu_streaming"]
    solver._host_device_overflow = {"cpu_streaming": ("cuda:0", 15072.0, {"transformer": 57000.0})}
    comps = [("transformer", ComponentMemory(component_name="transformer", weight_bytes=6000 << 20,
                                             activation_bytes=51000 << 20, overhead_bytes=0))]
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=15845.0, spec=SimpleNamespace(has_unified_memory=False))
    try:
        solver._fail_error(comps, [card], host_mb=120000.0)
    except RuntimeError as exc:
        return exc
    raise AssertionError("the last rung refuses")


def test_the_idle_card_last_resort_gets_the_same_door(console, caplog, monkeypatch):
    """The idle-card refusal is the busy one's door: forced, one 'Error:' line and exit 1; the default engine without
    consent, the PyTorch CPU plan asked (exit 75); with it, the command again under --compiled."""
    caplog.set_level(logging.DEBUG)
    refusal = _idle_card_refusal()
    with pytest.raises(SystemExit) as out:
        offer_the_cpu_plan(refusal, forced=True, accept_slow=True, model=MODEL)
    assert out.value.code == 1 and console.started == []
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and said[0].startswith("Error: No plan fits the card under the Triton engine"), said
    assert "cannot run on this machine" not in said[0], said
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL])
    with pytest.raises(SystemExit) as out:
        offer_the_cpu_plan(refusal, forced=False, accept_slow=False, model=MODEL)
    assert out.value.code == EXIT_SLOW_PLAN_CONSENT_REQUIRED and console.started == []
    assert "requires Full CPU execution under the PyTorch engine (--compiled)" in console.err.getvalue()
    with pytest.raises(SystemExit):
        offer_the_cpu_plan(refusal, forced=False, accept_slow=True, model=MODEL)
    cmd, = console.started
    assert cmd[-2:] == ["--compiled", "--accept-slow"], cmd
