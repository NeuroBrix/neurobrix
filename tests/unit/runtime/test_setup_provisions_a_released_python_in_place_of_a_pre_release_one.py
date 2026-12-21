"""A pre-release interpreter (an alpha, beta or release candidate, such as the 3.11.0rc1 some distributions ship as
python3.11) is not covered: Triton's compiled module crashes on it at the first kernel compile. Setup plans a
Python-scope refusal covering the same minor, for either branch, and provisions that minor's newest released patch
with uv, exactly as for an uncovered Python; never a bare refusal. A released interpreter plans as before."""
import types

import pytest

from neurobrix.core.runtime import python_provision as pp
from neurobrix.core.runtime import setup_resolver as sr
from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, provision_remedy, resolve_runtime_plan

V100 = DetectedDevice(vendor="nvidia", name="Tesla V100", arch="sm_70", driver_version="580.65.06")


def _probe(release, minor="3.11"):
    return HardwareProbe(os_name="linux", machine="x86_64", python_version=minor, devices=(V100,),
                         python_release=release)


RC = _probe("3.11.0rc1")


@pytest.mark.parametrize("branch", ["triton", "pytorch", None])
def test_a_pre_release_python_is_a_python_scope_refusal_covering_the_same_minor(branch):
    plan = resolve_runtime_plan(RC, requested_branch=branch)
    assert plan.action == "refused" and plan.refusal_scope == "python"
    assert plan.covered_python == ("3.11",)
    assert plan.refusal_reason == "Python 3.11.0rc1 is a pre-release build (rc1); Triton's compiled module crashes on it."
    assert plan.remedy == provision_remedy(["3.11"])



@pytest.mark.parametrize("covering, covered", [(["3.12", "3.13"], ("3.12", "3.13")), (["3.11", "3.12"], ("3.11",))])
def test_on_the_pytorch_branch_a_pre_release_is_replaced_by_a_minor_torch_covers_here(monkeypatch, covering, covered):
    # the running minor when a validated torch build covers it on this machine, else the minors that are covered
    from neurobrix.pytorch.core.runtime import setup_resolver as sr      # the copy of the branch this test names
    from neurobrix.pytorch.core.runtime.setup_resolver import resolve_runtime_plan
    monkeypatch.setattr(sr, "_covering_pythons", lambda probe, primary, backend, mat: list(covering))
    plan = resolve_runtime_plan(RC, requested_branch="pytorch")
    assert plan.refusal_scope == "python" and plan.covered_python == covered
    assert plan.remedy == provision_remedy(list(covered))


def test_on_the_pytorch_branch_with_no_covered_minor_the_planner_says_why_by_machine(monkeypatch):
    from neurobrix.pytorch.core.runtime import setup_resolver as sr      # the copy of the branch this test names
    from neurobrix.pytorch.core.runtime.setup_resolver import resolve_runtime_plan
    monkeypatch.setattr(sr, "_covering_pythons", lambda probe, primary, backend, mat: [])
    plan = resolve_runtime_plan(RC, requested_branch="pytorch")
    assert "pre-release" not in (plan.refusal_reason or "")        # no provisioning of a Python nothing covers

@pytest.mark.parametrize("release,tag", [("3.12.0a7", "a7"), ("3.13.0b2", "b2"), ("3.11.0rc1", "rc1")])
def test_every_pre_release_level_is_said_by_its_tag(release, tag):
    probe = _probe(release, minor=release[:4])
    assert probe.python_prerelease == tag
    assert f"({tag})" in resolve_runtime_plan(probe, requested_branch="triton").refusal_reason


def test_a_released_python_of_the_same_minor_plans_as_before():
    final = _probe("3.11.4")
    assert final.python_prerelease == ""
    assert resolve_runtime_plan(final, requested_branch="triton").action == "triton_ready"
    plan = resolve_runtime_plan(final, requested_branch="pytorch")
    assert plan.action == "install_pytorch" and plan.build_tag == "cu126"
    unread = HardwareProbe(os_name="linux", machine="x86_64", python_version="3.11", devices=(V100,))
    assert resolve_runtime_plan(unread, requested_branch="triton").action == "triton_ready"


def test_the_probe_reads_the_interpreters_release_level(monkeypatch):
    rc = types.SimpleNamespace(major=3, minor=11, micro=0, releaselevel="candidate", serial=1)
    final = types.SimpleNamespace(major=3, minor=11, micro=4, releaselevel="final", serial=0)
    monkeypatch.setattr(sr, "sys", types.SimpleNamespace(version_info=rc))
    assert sr._python_release() == "3.11.0rc1"
    monkeypatch.setattr(sr, "sys", types.SimpleNamespace(version_info=final))
    assert sr._python_release() == "3.11.4"


def test_a_cached_probe_from_another_build_of_the_same_minor_is_not_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(sr, "_normalize_os", lambda s=None: "linux")
    monkeypatch.setattr(sr, "_live_hw_stamp", lambda os_name, machine: "stamp")
    monkeypatch.setattr(sr, "_probe_nvidia_nvml", lambda: [V100])
    monkeypatch.setattr("neurobrix.core.paths.engine_home", lambda: tmp_path)
    cache = tmp_path / "config" / sr.PROBE_CACHE_NAME
    minor = "%d.%d" % sr.sys.version_info[:2]          # the minor detection records: only the release differs below
    monkeypatch.setattr(sr, "_python_release", lambda: f"{minor}.0rc1")
    assert sr.detect_hardware_fast().python_release == f"{minor}.0rc1"
    machine = sr.platform.machine() or "x86_64"
    assert sr._read_cached_probe(cache, "linux", machine, minor, "stamp", f"{minor}.0rc1") is not None   # same build
    assert sr._read_cached_probe(cache, "linux", machine, minor, "stamp", f"{minor}.4") is None          # another one
    monkeypatch.setattr(sr, "_python_release", lambda: f"{minor}.4")
    assert sr.detect_hardware_fast().python_release == f"{minor}.4"


def _setup(monkeypatch, probe):
    from neurobrix.cli.commands import setup as S
    monkeypatch.setattr(S, "detect_hardware_fast", lambda force=False: probe)
    return S


def _args(**kw):
    return types.SimpleNamespace(**{**dict(force_detect=False, branch="triton", json=False, plan_only=False,
                                           yes=True), **kw})


def test_setup_provisions_the_same_minor_for_a_pre_release_python(monkeypatch, capsys, tmp_path):
    S = _setup(monkeypatch, RC)
    monkeypatch.delenv(pp.PROVISIONED_ENV, raising=False)
    seen = []
    monkeypatch.setattr(pp, "provision", lambda target, **kw: seen.append(target) or pp.Provisioned(
        env_dir=tmp_path, python=tmp_path / "bin/python", engine=tmp_path / "bin/neurobrix"))
    assert S.cmd_setup(_args()) == 0
    assert seen == ["3.11"]
    assert "pre-release build (rc1)" in capsys.readouterr().out


def test_the_provisioned_environment_cannot_loop_on_a_pre_release_python(monkeypatch, capsys):
    """uv installs a minor's newest RELEASED patch, so the provisioned environment's own `setup -y` plans as a released
    Python does. Were it a pre-release all the same, the marker stops it by name: never a second provisioning."""
    assert resolve_runtime_plan(_probe("3.11.14"), requested_branch="triton").refusal_scope is None
    S = _setup(monkeypatch, RC)
    monkeypatch.setenv(pp.PROVISIONED_ENV, "3.11")
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("provisioned from a provisioned environment"))
    assert S.cmd_setup(_args()) == 1
    assert "does not provision a second time" in capsys.readouterr().err
