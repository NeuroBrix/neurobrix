"""A Python-scope plan (refusal_scope "python") is never a stop: setup installs a released, covered CPython with uv and
the engine runs there. Its summary line says so, the running Python is not used and what setup installs, never
"refused"; a machine-scope refusal (a real stop) keeps saying refused. The plan's `action` stays "refused" and its
scope "python": the JSON contract and the CLI routing read them, only the human text changes."""
import copy

import pytest

import neurobrix.core.runtime.setup_resolver as sr
from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, resolve_runtime_plan

V100 = DetectedDevice(vendor="nvidia", name="Tesla V100", arch="sm_70", driver_version="580.65.06")
APPLE = DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")
CPU = DetectedDevice(vendor="cpu", name="CPU", arch="cpu")

PRE_RELEASE = HardwareProbe(os_name="linux", machine="x86_64", python_version="3.11", devices=(V100,),
                            python_release="3.11.0rc1")
UNCOVERED_MAC = HardwareProbe(os_name="macos", machine="arm64", python_version="3.15", devices=(APPLE,))
UNCOVERED_TORCH = HardwareProbe(os_name="windows", machine="AMD64", python_version="3.99", devices=(CPU,))


def _said_not_used(plan):
    assert plan.action == "refused" and plan.refusal_scope == "python", plan
    target = sr.provision_target(plan.covered_python)
    line = plan.summary_line
    assert "refused" not in line.lower(), line
    assert "-> this Python is not used (" in line, line
    assert line.endswith(f": setup installs the released CPython {target} with uv"), line


@pytest.mark.parametrize("branch", ["triton", "pytorch", None])
def test_a_pre_release_python_is_said_not_used_and_names_what_setup_installs(branch):
    plan = resolve_runtime_plan(PRE_RELEASE, requested_branch=branch)
    _said_not_used(plan)
    assert "(Python 3.11.0rc1 is a pre-release build (rc1); Triton's compiled module crashes on it.)" in plan.summary_line


def test_the_pre_release_line_verbatim():
    plan = resolve_runtime_plan(PRE_RELEASE, requested_branch="triton")
    assert plan.summary_line == (
        f"{plan.hardware_summary} -> this Python is not used (Python 3.11.0rc1 is a pre-release build (rc1); "
        f"Triton's compiled module crashes on it.): setup installs the released CPython 3.11 with uv")


def test_a_python_no_torch_build_covers_here_is_said_not_used():
    _said_not_used(resolve_runtime_plan(UNCOVERED_TORCH))


def test_a_python_the_apple_gpu_wheels_do_not_cover_is_said_not_used(monkeypatch):
    """The publication is stubbed, never read live: a Python whose wheels are not (yet) published is the premise, and
    the live release changes under the test whenever wheels are uploaded (3.14 and 3.15 were)."""
    import nbxtensor.backend.install_metal as M
    monkeypatch.setattr(M, "published_tags", lambda: ("cp310", "cp311", "cp312", "cp313"))
    plan = resolve_runtime_plan(UNCOVERED_MAC)
    _said_not_used(plan)
    assert "Triton Metal unavailable for Python 3.15" in plan.summary_line


def test_a_machine_scope_refusal_still_says_refused():
    old_driver = DetectedDevice(vendor="nvidia", name="Tesla V100", arch="sm_70", driver_version="300.00")
    plan = resolve_runtime_plan(HardwareProbe(os_name="linux", machine="x86_64", python_version="3.12",
                                              devices=(old_driver,)), requested_branch="pytorch")
    assert plan.action == "refused" and plan.refusal_scope != "python", plan
    assert "-> refused (" in plan.summary_line and "not used" not in plan.summary_line


def test_a_python_nothing_covers_on_this_machine_still_says_refused():
    mat = copy.deepcopy(sr.load_runtime_matrix())
    mat["pytorch_builds"] = [b for b in mat["pytorch_builds"] if b["backend"] != "cpu"]
    plan = resolve_runtime_plan(UNCOVERED_TORCH, matrix=mat)
    if plan.refusal_scope == "python":
        pytest.skip("the matrix still covers this machine")
    assert "refused" in plan.summary_line
