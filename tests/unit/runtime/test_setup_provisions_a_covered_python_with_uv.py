"""When the running Python is not one the GPU component covers, `neurobrix setup` provisions a covered CPython with uv,
builds the engine environment on it, installs this engine there and sets it up, and says where it lives; never a
stop (owner order 2026-12-03 12:5x). Setup decides from the plan's contract (refusal_scope "python" and covered_python,
the field NeuroBrix Studio reads too). The steps are tested with a fake runner: no network, no Python download."""
import types
from pathlib import Path

import pytest

from neurobrix.core.runtime import python_provision as pp
from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, resolve_runtime_plan


class FakeRunner:
    """Records each command; `fail_at` names a step (a word of its command) that exits 1."""

    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        failed = self.fail_at is not None and self.fail_at in " ".join(cmd)
        return types.SimpleNamespace(returncode=1 if failed else 0, stdout="", stderr="boom" if failed else "")


def test_the_steps_with_uv_on_path(tmp_path):
    run = FakeRunner()
    done = pp.provision("3.13", env_dir=tmp_path / "env", engine_version="0.7.11", run=run,
                        which=lambda name: "/usr/local/bin/uv" if name == "uv" else None, say=lambda s: None)
    uv = "/usr/local/bin/uv"
    assert run.calls[0] == [uv, "python", "install", "3.13"]
    assert run.calls[1] == [uv, "venv", "--seed", "--python", "3.13", str(tmp_path / "env")]
    assert run.calls[2][1:] == ["-m", "pip", "install", "--disable-pip-version-check", "neurobrix==0.7.11"]
    assert Path(run.calls[2][0]).parent.parent == tmp_path / "env"          # the new environment's own pip
    assert run.calls[3][1:] == ["setup", "-y"] and Path(run.calls[3][0]) == done.engine
    assert done.env_dir == tmp_path / "env" and done.engine.parent.parent == tmp_path / "env"


def test_uv_missing_is_installed_with_pip_and_run_as_a_module(tmp_path):
    import sys
    run = FakeRunner()
    pp.provision("3.13", env_dir=tmp_path / "env", engine_version="0.7.11", run=run, which=lambda name: None,
                 say=lambda s: None)
    assert run.calls[0] == [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "uv"]
    assert run.calls[1] == [sys.executable, "-m", "uv", "python", "install", "3.13"]


@pytest.mark.parametrize("step", ["python install", "venv", "neurobrix==", "setup"])
def test_a_failed_step_stops_by_name_with_its_output(tmp_path, step):
    run = FakeRunner(fail_at=step)
    with pytest.raises(pp.ProvisionFailed) as failed:
        pp.provision("3.13", env_dir=tmp_path / "env", engine_version="0.7.11", run=run,
                     which=lambda name: "/usr/bin/uv", say=lambda s: None)
    assert "exit code 1" in str(failed.value) and "boom" in str(failed.value)
    assert step in " ".join(run.calls[-1])                                 # nothing ran after the failed step


def test_the_environment_lives_under_the_engines_home(tmp_path):
    assert pp.env_dir_for("3.13", home=tmp_path) == tmp_path / "engine-python-3.13"


def _setup_args(**kw):
    base = dict(force_detect=False, branch=None, json=False, plan_only=False, yes=True)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _machine(monkeypatch, probe):
    from neurobrix.cli.commands import setup as S
    monkeypatch.setattr(S, "detect_hardware_fast", lambda force=False: probe)
    return S


APPLE = DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")
CPU = DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
UNCOVERED_MAC = HardwareProbe(os_name="macos", machine="arm64", python_version="3.15", devices=(APPLE,))
UNCOVERED_WINDOWS = HardwareProbe(os_name="windows", machine="AMD64", python_version="3.99", devices=(CPU,))


def _newest(versions):
    return max(versions, key=lambda v: tuple(map(int, v.split("."))))


@pytest.mark.parametrize("probe", [UNCOVERED_MAC, UNCOVERED_WINDOWS], ids=["apple-gpu", "torch"])
def test_a_python_scope_refusal_is_provisioned_and_names_where_the_engine_lives(monkeypatch, capsys, tmp_path, probe):
    S = _machine(monkeypatch, probe)
    covered = resolve_runtime_plan(probe).covered_python
    seen = {}

    def fake_provision(target, **kw):
        seen["target"] = target
        return pp.Provisioned(env_dir=tmp_path / "env", python=tmp_path / "env/bin/python",
                              engine=tmp_path / "env/bin/neurobrix")
    monkeypatch.setattr(pp, "provision", fake_provision)
    assert S.cmd_setup(_setup_args()) == 0
    out = capsys.readouterr().out
    assert seen["target"] == _newest(covered)
    assert f"The engine now runs on CPython {seen['target']} in {tmp_path / 'env'}" in out
    assert f"{S.ENGINE_PATH_LINE} {tmp_path / 'env/bin/neurobrix'}" in out


def test_plan_only_says_what_setup_will_do_and_provisions_nothing(monkeypatch, capsys):
    S = _machine(monkeypatch, UNCOVERED_MAC)
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("provisioned under --plan-only"))
    assert S.cmd_setup(_setup_args(plan_only=True, yes=False)) == 0
    assert "provisions CPython" in capsys.readouterr().out


def test_the_json_plan_is_the_contract_and_provisions_nothing(monkeypatch, capsys):
    import json
    S = _machine(monkeypatch, UNCOVERED_MAC)
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("provisioned under --json"))
    S.cmd_setup(_setup_args(json=True, yes=False))
    plan = json.loads(capsys.readouterr().out)
    assert plan["refusal_scope"] == "python" and plan["covered_python"] and "provisions CPython" in plan["remedy"]


def test_a_machine_scope_refusal_is_never_provisioned(monkeypatch, capsys):
    S = _machine(monkeypatch, HardwareProbe(os_name="macos", machine="x86_64", python_version="3.12", devices=(CPU,)))
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("another Python would not lift this refusal"))
    assert S.cmd_setup(_setup_args()) == 1


def test_a_failed_provisioning_is_said_and_exits_non_zero(monkeypatch, capsys):
    S = _machine(monkeypatch, UNCOVERED_MAC)

    def failing(target, **kw):
        raise pp.ProvisionFailed(f"install CPython {target}", ["uv", "python", "install", target], 2, "no network")
    monkeypatch.setattr(pp, "provision", failing)
    assert S.cmd_setup(_setup_args()) == 1
    err = capsys.readouterr().err
    assert "could not provision" in err and "no network" in err
