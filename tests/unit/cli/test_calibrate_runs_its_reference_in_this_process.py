"""`neurobrix calibrate` runs its reference census and its timed arms in THIS process, never through a serving daemon.

The census (RangeCensus) lives in the CLI process. `run` without --ephemeral hands the request to a serving daemon
(auto-started when none runs): the daemon spends a whole reference run and the census in this process measures nothing; the timed arms (--time-arms) read their [Timing] line from this process, and a daemon's run prints none.

What this test does if the code is wrong:
1. the reference run is handed to `run` without --ephemeral (the guard removed): red;
2. calibrate changes the caller's own arguments instead of a copy for the run: red;
3. the timed arms are handed to `run` without --ephemeral (the old plain copy): red.
No device, no model: the run and the census are stand-ins; what `run` receives is read.
Run: python -m pytest tests/unit/cli/test_calibrate_runs_its_reference_in_this_process.py
"""
from types import SimpleNamespace

import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.commands import calibrate as C


@pytest.fixture
def reference_run(tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration as cal
    seen = []
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    monkeypatch.setattr(C, "_identity_of", lambda m: ("llm", "a-model"))
    monkeypatch.setattr(C, "_apply_family_stimulus", lambda args, family: {"prompt": "p"})
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path)
    monkeypatch.setattr("neurobrix.core.runtime.output_dispatch.resolve_output_path", lambda *a: str(tmp_path / "o"))
    monkeypatch.setattr("neurobrix.core.runtime.engines.require_engine", lambda mode: None)

    def run(args):
        seen.append(args)
        return 0
    monkeypatch.setattr("neurobrix.cli.commands.run.cmd_run", run)
    one = SimpleNamespace(dag={}, passes=1, decode_steps=0, signature="s", finalize=lambda: {}, non_finite_ops=lambda: [])
    monkeypatch.setattr(cal, "begin_calibration", lambda: {(None, "lm"): one})
    monkeypatch.setattr(cal, "end_calibration", lambda: None)
    monkeypatch.setattr(cal.CalibrationRecord, "build", staticmethod(
        lambda *a, **k: SimpleNamespace(save=lambda p: None, max_abs={}, passes=1, non_finite=[])))
    return seen


@pytest.mark.parametrize("flags", [(), ("--compiled",), ("--ephemeral",)])
def test_the_reference_run_is_asked_in_process(reference_run, flags):
    args = create_parser().parse_args(["calibrate", "--model", "m", *flags])
    assert C.cmd_calibrate(args) == 0
    assert len(reference_run) == 1 and reference_run[0].ephemeral is True


def test_the_callers_arguments_are_left_as_they_were(reference_run):
    args = create_parser().parse_args(["calibrate", "--model", "m"])
    before = bool(args.ephemeral)
    C.cmd_calibrate(args)
    assert bool(args.ephemeral) is before and reference_run[0] is not args


def test_the_timed_arms_run_in_process_too(tmp_path, monkeypatch):
    """`--time-arms` reads the [Timing] line of its runs from this process: a run handed to a daemon prints none."""
    import logging
    from neurobrix.core.dtype import calibration as cal
    seen, log = [], logging.getLogger("neurobrix.test.timed_arms_in_process")
    log.setLevel(logging.INFO)
    monkeypatch.setattr(cal, "hardware_arch_key", lambda: "sm70")
    monkeypatch.setattr(cal.CalibrationRecord, "load", staticmethod(
        lambda p: SimpleNamespace(timing={}, prefer={}, save=lambda path: None)))

    def run(args):
        seen.append(args)
        log.info("[Timing] Total execution: 0.500s")
        open(args.output, "wb").write(b"x")
        return 0
    monkeypatch.setattr("neurobrix.cli.commands.run.cmd_run", run)
    args = create_parser().parse_args(["calibrate", "--model", "m", "--output", str(tmp_path / "o.png")])
    C._time_arms(args, "m", "llm", [tmp_path / "r.json"], reps=1)
    assert len(seen) == 2 and all(a.ephemeral is True for a in seen)
    assert not args.ephemeral
