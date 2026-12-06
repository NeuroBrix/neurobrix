"""A run on the default engine whose re-plan after a device out-of-memory finds no plan of the Triton engine on the card,
while the PyTorch engine has the CPU plan (`CpuPlanUnderPyTorch`), is offered that plan as a refusal before the run is:
its consent asked, and given it the command starts again under the PyTorch engine. A forced engine keeps the named
refusal, said once; any other failure of the run stays one `Error:` line, exit 1.

What each test would do if the code were wrong: the run's failure handler exits before the offer is made, and the
consented switch never starts (red); a forced engine is switched (red)."""
from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import run as run_cmd
from neurobrix.core.slow_consent import CpuPlanUnderPyTorch

MODEL = "Sana_1600M_1024px_MultiLing"


def _refusal() -> RuntimeError:
    """The executor's refusal after a re-plan, carrying Prism's typed refusal in its chain."""
    try:
        raise CpuPlanUnderPyTorch("the plan needs 5,062 MB on cuda:0 while 284 MB are free now. The CPU plan runs "
                                  "under the PyTorch engine (`--compiled`).",
                                  strategy="cpu_execution", strategy_label="Full CPU execution")
    except CpuPlanUnderPyTorch as inner:
        try:
            raise RuntimeError(f"transformer ran out of device memory; re-planned, Prism refuses:\n{inner}") from inner
        except RuntimeError as outer:
            return outer


def _args(**kw):
    base = dict(model=MODEL, accept_slow=True, compiled=False, sequential=False, triton=False,
                triton_sequential=False)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def started(monkeypatch):
    seen = []

    def _exec(path, cmd):
        seen.append(list(cmd))
        raise SystemExit(0)
    monkeypatch.setattr("neurobrix.process_restart.os.execv", _exec)
    monkeypatch.setattr("neurobrix.process_restart._exec_replaces_the_process", lambda: True)
    monkeypatch.setattr("neurobrix.process_restart._closed_on_exec", lambda: None)
    monkeypatch.setattr("sys.argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    return seen


def test_the_run_s_failure_handler_is_the_one_that_offers():
    assert "_pipeline_failed(e, args, _drain_device)" in inspect.getsource(run_cmd.cmd_run)


def test_a_consented_default_run_starts_again_under_the_pytorch_engine(started):
    with pytest.raises(SystemExit) as out:
        run_cmd._pipeline_failed(_refusal(), _args(), lambda: None)
    assert out.value.code == 0
    cmd, = started
    assert cmd[-1] == "--compiled" and "--accept-slow" in cmd, cmd


def test_a_forced_engine_keeps_the_named_refusal(started, caplog):
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as out:
        run_cmd._pipeline_failed(_refusal(), _args(triton=True), lambda: None)
    assert out.value.code == 1 and started == []
    assert sum("Error:" in r.getMessage() for r in caplog.records) == 1


def test_any_other_failure_is_one_error_line(started, caplog):
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as out:
        run_cmd._pipeline_failed(RuntimeError("the vae failed"), _args(), lambda: None)
    assert out.value.code == 1 and started == []
    assert "the pipeline failed: the vae failed" in caplog.text
