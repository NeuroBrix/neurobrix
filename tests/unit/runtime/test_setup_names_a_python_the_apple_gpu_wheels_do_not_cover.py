"""On an Apple-silicon Mac, `neurobrix setup --plan-only` says what the install itself will say about the Python: a
Python the library's Metal wheels do not cover is refused in the plan, with the covered versions, read from the
library's own table (`nbxtensor.backend.install_metal.METAL_WHEELS`), never from a list in the engine.

Found by the Mac (2026-12-03, Python 3.15): `setup --plan-only --json` gave refusal_reason null while the install
stopped "nbxtensor 0.1.17 carries no Metal wheels for cp315; covered cp310..cp313"."""
import pytest
from nbxtensor.backend.install_metal import METAL_WHEELS

from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, resolve_runtime_plan

APPLE = DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")


def _mac(python):
    return HardwareProbe(os_name="macos", machine="arm64", python_version=python, devices=(APPLE,))


def _version(tag):
    return f"{tag[2]}.{tag[3:]}"


def test_an_uncovered_python_is_refused_in_the_plan_with_the_covered_versions():
    plan = resolve_runtime_plan(_mac("3.15"))
    assert plan.action == "refused", plan
    assert plan.refusal_reason is not None and "3.15" in plan.refusal_reason
    for tag in METAL_WHEELS:                       # every covered version named, from the library's table
        assert _version(tag) in plan.refusal_reason and _version(tag) in (plan.remedy or "")
    assert plan.install_command == ()


@pytest.mark.parametrize("tag", sorted(METAL_WHEELS))
def test_a_covered_python_plans_the_metal_install(tag):
    plan = resolve_runtime_plan(_mac(_version(tag)))
    assert plan.action == "install_triton_metal", plan
    assert plan.refusal_reason is None


def test_the_plan_follows_the_librarys_table_not_a_list_of_its_own(monkeypatch):
    import nbxtensor.backend.install_metal as im
    monkeypatch.setattr(im, "METAL_WHEELS", {"cp315": im.METAL_WHEELS["cp313"]})
    assert resolve_runtime_plan(_mac("3.15")).action == "install_triton_metal"
    refused = resolve_runtime_plan(_mac("3.12"))
    assert refused.action == "refused" and "3.15" in refused.refusal_reason


# The plan says WHETHER a refusal depends on the Python (contract read by NeuroBrix Studio, Orchestrator 03/12 13:0x):
# refusal_scope "python" with covered_python (the versions, "major.minor", ascending) when another Python would be
# planned; "machine" for every other refusal; null when the plan is not refused. One field, the engine its one owner.
CPU = DetectedDevice(vendor="cpu", name="CPU", arch="cpu")


def test_an_uncovered_python_on_the_apple_gpu_is_a_python_scope_refusal():
    d = resolve_runtime_plan(_mac("3.15")).to_dict()
    assert d["refusal_scope"] == "python"
    assert d["covered_python"] == sorted((_version(t) for t in METAL_WHEELS), key=lambda v: tuple(map(int, v.split("."))))


def test_a_python_no_torch_build_covers_is_a_python_scope_refusal():
    from neurobrix.core.runtime.setup_resolver import _supported_pythons, load_runtime_matrix
    d = resolve_runtime_plan(HardwareProbe(os_name="windows", machine="AMD64", python_version="3.99",
                                           devices=(CPU,))).to_dict()
    assert d["action"] == "refused" and d["refusal_scope"] == "python"
    assert d["covered_python"] == _supported_pythons(load_runtime_matrix(), "cpu") and d["covered_python"]


@pytest.mark.parametrize("probe,branch", [
    (HardwareProbe(os_name="macos", machine="x86_64", python_version="3.12", devices=(CPU,)), None),       # the machine
    (HardwareProbe(os_name="windows", machine="AMD64", python_version="3.12", devices=(CPU,)), "triton"),  # the branch
])
def test_a_refusal_another_python_would_not_lift_is_a_machine_scope_refusal(probe, branch):
    d = resolve_runtime_plan(probe, requested_branch=branch).to_dict()
    assert d["action"] == "refused" and d["refusal_scope"] == "machine" and d["covered_python"] == []


def test_a_plan_that_is_not_refused_has_no_scope():
    d = resolve_runtime_plan(_mac(_version(sorted(METAL_WHEELS)[0]))).to_dict()
    assert d["refusal_scope"] is None and d["covered_python"] == []
