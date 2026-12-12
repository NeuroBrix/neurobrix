"""`neurobrix calibrate` runs its reference census in THIS process, never through a serving daemon.

The census (RangeCensus) lives in the CLI process. `run` without --ephemeral hands the request to a serving daemon
(auto-started when none runs): the daemon spends a whole reference run and the census in this process measures nothing.

What this test does if the code is wrong:
1. the reference run is handed to `run` without --ephemeral (the guard removed): red;
2. calibrate changes the caller's own arguments instead of a copy for the run: red.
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
    one = SimpleNamespace(dag={}, passes=1, signature="s", finalize=lambda: {}, non_finite_ops=lambda: [])
    monkeypatch.setattr(cal, "begin_calibration", lambda: {"lm": one})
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
