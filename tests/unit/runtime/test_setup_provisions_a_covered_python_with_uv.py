"""When the running Python is not one the GPU component covers, `neurobrix setup` provisions a covered CPython with uv,
builds the engine environment on it, installs this engine there and sets it up, and says where it lives; never a
stop (owner order 2026-12-03 12:5x). Setup decides from the plan's contract (refusal_scope "python" and covered_python,
the field NeuroBrix Studio reads too). The steps are tested with a fake runner: no network, no Python download."""
import sys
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


def _machine_tools(monkeypatch, env_dir, run, uv_on_path="/usr/bin/uv"):
    """The provisioning's tools on a fake machine: this module's `subprocess.run` is `run`, `shutil.which` finds uv at
    `uv_on_path` (None: no uv), the engine environment is `env_dir` and the engine the release 0.7.11 from the index
    (no source tree, nothing recorded by pip)."""
    monkeypatch.setattr(pp, "subprocess", types.SimpleNamespace(run=run))
    monkeypatch.setattr(pp, "shutil", types.SimpleNamespace(which=lambda name: uv_on_path if name == "uv" else None))
    monkeypatch.setattr(pp, "env_dir_for", lambda target: env_dir)
    monkeypatch.setattr(pp, "_engine_version", lambda: "0.7.11")
    monkeypatch.setattr(pp, "_source_tree", lambda: None)
    monkeypatch.setattr("neurobrix.core.paths.direct_url", lambda package: {})


def test_the_steps_with_uv_on_path(tmp_path, monkeypatch):
    run = FakeRunner()
    _machine_tools(monkeypatch, tmp_path / "env", run, uv_on_path="/usr/local/bin/uv")
    done = pp.provision("3.13")
    uv = "/usr/local/bin/uv"
    assert run.calls[0] == [uv, "python", "install", "3.13"]
    assert run.calls[1] == [uv, "venv", "--seed", "--python-preference", "only-managed", "--python", "3.13",
                            str(tmp_path / "env")]
    assert run.calls[2][1:] == ["-m", "pip", "install", "--disable-pip-version-check", "neurobrix==0.7.11"]
    assert Path(run.calls[2][0]).parent.parent == tmp_path / "env"          # the new environment's own pip
    assert run.calls[3] == [str(done.python), "-c", pp.RELEASE_OF]           # the release uv installed, asked
    assert run.calls[4][1:] == ["setup", "-y", "--branch", "auto"] and Path(run.calls[4][0]) == done.engine
    assert done.env_dir == tmp_path / "env" and done.engine.parent.parent == tmp_path / "env"


def test_uv_missing_is_installed_with_pip_and_run_as_a_module(tmp_path, monkeypatch):
    import sys
    run = FakeRunner()
    _machine_tools(monkeypatch, tmp_path / "env", run, uv_on_path=None)
    pp.provision("3.13")
    assert run.calls[0] == [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "uv"]
    assert run.calls[1] == [sys.executable, "-m", "uv", "python", "install", "3.13"]


@pytest.mark.parametrize("step", ["python install", "venv", "neurobrix==", "setup"])
def test_a_failed_step_stops_by_name_with_its_output(tmp_path, step, monkeypatch):
    run = FakeRunner(fail_at=step)
    _machine_tools(monkeypatch, tmp_path / "env", run)
    with pytest.raises(pp.ProvisionFailed) as failed:
        pp.provision("3.13")
    assert "exit code 1" in str(failed.value) and "boom" in str(failed.value)
    assert step in " ".join(run.calls[-1])                                 # nothing ran after the failed step


def test_the_environment_lives_in_the_engines_home_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.paths.engine_home", lambda: tmp_path)
    assert pp.env_dir_for("3.13") == tmp_path / ".cache" / "engine-python-3.13"


def _setup_args(**kw):
    base = dict(force_detect=False, branch=None, json=False, plan_only=False, yes=True)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _machine(monkeypatch, probe):
    from neurobrix.cli.commands import setup as S
    monkeypatch.setattr(S, "detect_hardware_fast", lambda force=False: probe)
    return S


@pytest.fixture(autouse=True)
def _metal_wheels_as_published_today(metal_release):
    """An Apple-GPU plan reads which Metal wheels are published: here the release as it reads today, no network."""
    return metal_release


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


# Setup run again (qa 1608 B1, 2026-12-03): after a step that failed, or at every engine update (NeuroBrix Studio runs
# setup then), the engine environment is already there. uv 0.13 refuses `uv venv` on an existing directory (exit 2,
# "A virtual environment already exists ... Use the `--clear` flag or set `UV_VENV_CLEAR=1`"): the environment is
# reused when its Python is the target, recreated explicitly otherwise.
class FakeUv:
    """uv and the environment's Python as they behave: `uv venv` makes <env>/bin/python and refuses (exit 2) a
    directory that exists unless UV_VENV_CLEAR is set; the environment's Python answers its version."""

    def __init__(self, version="3.13", release="3.13.9"):
        self.calls, self.envs, self.version, self.release = [], [], version, release

    def __call__(self, cmd, env=None, **kw):
        self.calls.append(list(cmd))
        self.envs.append(dict(env or {}))
        ok = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1:3] == ["venv", "--seed"]:
            target = Path(cmd[-1])
            if target.exists() and (env or {}).get("UV_VENV_CLEAR") != "1":
                return types.SimpleNamespace(returncode=2, stdout="", stderr="error: A virtual environment already exists")
            (target / "bin").mkdir(parents=True, exist_ok=True)
            (target / "bin" / "python").write_text("")
        if cmd[1:3] == ["-c", pp.PYTHON_OF]:
            return types.SimpleNamespace(returncode=0, stdout=self.version + "\n", stderr="")
        if cmd[1:3] == ["-c", pp.RELEASE_OF]:
            return types.SimpleNamespace(returncode=0, stdout=self.release + "\n", stderr="")
        return ok


@pytest.fixture
def posix(monkeypatch):
    monkeypatch.setattr(pp.sys, "platform", "linux")
    return monkeypatch


def _provision(monkeypatch, run, env_dir, target="3.13", **kw):
    _machine_tools(monkeypatch, env_dir, run)
    return pp.provision(target, **kw)


def test_provisioning_twice_into_the_same_environment_reuses_it(tmp_path, posix):
    run = FakeUv()
    _provision(posix, run, tmp_path / "env")
    first = len(run.calls)
    _provision(posix, run, tmp_path / "env")                       # the second run: no venv step, the engine upgraded in place
    again = run.calls[first:]
    assert not any(c[1:2] == ["venv"] for c in again), again
    assert any("neurobrix==0.7.11" in c for c in again) and again[-1][1:] == ["setup", "-y", "--branch", "auto"]


@pytest.mark.parametrize("left", ["another-python", "empty-dir"])
def test_an_environment_there_that_is_not_the_target_is_recreated_explicitly(tmp_path, posix, left):
    env = tmp_path / "env"
    env.mkdir()
    if left == "another-python":
        (env / "bin").mkdir()
        (env / "bin" / "python").write_text("")
    run = FakeUv(version="3.12")
    _provision(posix, run, env)
    venv = [i for i, c in enumerate(run.calls) if c[1:2] == ["venv"]]
    assert len(venv) == 1 and run.envs[venv[0]].get("UV_VENV_CLEAR") == "1"


def test_the_provisioned_environments_setup_carries_the_marker(tmp_path, posix):
    run = FakeUv()
    _provision(posix, run, tmp_path / "env")
    assert run.calls[-1][1:] == ["setup", "-y", "--branch", "auto"] and run.envs[-1][pp.PROVISIONED_ENV] == "3.13"


def test_the_provisioned_environments_setup_never_provisions_again(monkeypatch, capsys):
    # qa 1608 m1: a plan still refused on Python inside the provisioned environment stops by name, no second round
    S = _machine(monkeypatch, UNCOVERED_MAC)
    monkeypatch.setenv(pp.PROVISIONED_ENV, "3.13")
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("provisioned from a provisioned environment"))
    assert S.cmd_setup(_setup_args()) == 1
    assert "does not provision a second time" in capsys.readouterr().err


def test_covered_python_is_what_a_build_covers_on_this_machine(monkeypatch):
    # qa 1608 m1: a build for another OS or architecture never names a Python setup would provision here
    import copy
    import neurobrix.core.runtime.setup_resolver as sr
    import neurobrix.pytorch.core.runtime.setup_resolver as pt_sr
    mat = copy.deepcopy(sr.load_runtime_matrix())
    cpu = next(b for b in mat["pytorch_builds"] if b["backend"] == "cpu" and b["release"] == pt_sr.VALIDATED_TORCH)
    mat["pytorch_builds"].append(dict(cpu, os_arches=["linux_aarch64"], python_versions=["3.98"]))
    plan = sr.resolve_runtime_plan(UNCOVERED_WINDOWS, matrix=mat)
    assert plan.refusal_scope == "python" and "3.98" not in plan.covered_python and plan.covered_python
    assert "3.98" in pt_sr._supported_pythons(mat, "cpu")       # the union over every build would have named it


def test_the_provisioned_environments_setup_is_asked_for_the_branch_being_set_up(tmp_path, posix):
    # `neurobrix setup --branch pytorch` on an uncovered Python: the provisioned setup installs the PyTorch engine,
    # never the platform's default branch
    run = FakeUv()
    _provision(posix, run, tmp_path / "env", branch="pytorch")
    assert run.calls[-1][1:] == ["setup", "-y", "--branch", "pytorch"]


def test_the_environment_is_built_on_the_cpython_uv_installed_never_another_of_that_minor(tmp_path, posix):
    run = FakeUv()
    _provision(posix, run, tmp_path / "env")
    (venv,) = [c for c in run.calls if c[1:2] == ["venv"]]
    assert venv[venv.index("--python-preference") + 1] == "only-managed", venv


def test_an_environment_on_a_pre_release_of_the_target_minor_is_recreated_not_reused(tmp_path, posix):
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").write_text("")
    run = FakeUv(version="3.13rc1")                       # what PYTHON_OF answers on a 3.13.0rc1 interpreter
    _provision(posix, run, env)
    venv = [i for i, c in enumerate(run.calls) if c[1:2] == ["venv"]]
    assert len(venv) == 1 and run.envs[venv[0]].get("UV_VENV_CLEAR") == "1"



def test_what_an_environments_python_answers_is_its_minor_and_any_pre_release_tag():
    import subprocess
    v = sys.version_info
    tag = "" if v.releaselevel == "final" else {"alpha": "a", "beta": "b", "candidate": "rc"}[v.releaselevel] + str(v.serial)
    out = subprocess.run([sys.executable, "-c", pp.PYTHON_OF], capture_output=True, text=True, check=True).stdout
    assert out.strip() == f"{v.major}.{v.minor}{tag}"


# The patch version uv installs is only known once it is there: the provisioned interpreter is asked, and setup says
# the exact release the engine now runs on.
def test_the_provisioned_release_is_read_from_the_environments_python(tmp_path, posix):
    run = FakeUv(version="3.11", release="3.11.18")
    done = _provision(posix, run, tmp_path / "env", target="3.11")
    assert done.release == "3.11.18"
    assert [str(done.python), "-c", pp.RELEASE_OF] in run.calls


def test_a_release_that_cannot_be_read_is_empty(tmp_path, monkeypatch):
    _machine_tools(monkeypatch, tmp_path / "env", FakeRunner())
    done = pp.provision("3.13")
    assert done.release == ""


def test_what_the_release_query_answers_is_the_full_version():
    import platform
    import subprocess
    out = subprocess.run([sys.executable, "-c", pp.RELEASE_OF], capture_output=True, text=True, check=True).stdout
    assert out.strip() == platform.python_version()


@pytest.mark.parametrize("release, said", [("3.11.18", "CPython 3.11.18"), ("", "CPython 3.11")])
def test_setup_says_the_exact_release_the_engine_now_runs_on(monkeypatch, capsys, tmp_path, release, said):
    probe = HardwareProbe(os_name="linux", machine="x86_64", python_version="3.11", python_release="3.11.0rc1",
                          devices=(DetectedDevice(vendor="nvidia", name="Tesla V100", arch="sm_70",
                                                  driver_version="580.65.06"),))
    S = _machine(monkeypatch, probe)
    monkeypatch.delenv(pp.PROVISIONED_ENV, raising=False)
    monkeypatch.setattr(pp, "provision", lambda target, **kw: pp.Provisioned(
        env_dir=tmp_path / "env", python=tmp_path / "env/bin/python", engine=tmp_path / "env/bin/neurobrix",
        release=release))
    assert S.cmd_setup(_setup_args(branch="triton")) == 0
    out = capsys.readouterr().out
    assert f"The engine now runs on {said} in {tmp_path / 'env'}: {tmp_path / 'env/bin/neurobrix'}\n" in out
    assert f"{S.ENGINE_PATH_LINE} {tmp_path / 'env/bin/neurobrix'}" in out
