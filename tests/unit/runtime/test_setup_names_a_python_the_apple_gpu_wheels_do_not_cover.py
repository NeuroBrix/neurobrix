"""On an Apple-silicon Mac, `neurobrix setup --plan-only` says what the install itself will say about the Python: a
Python whose Metal wheels are not PUBLISHED is refused in the plan, with the covered versions, read through the library
(`nbxtensor.backend.install_metal.published_tags`: the library's table AND the release's live asset list), never from a
list in the engine.

Found by the Mac (2026-12-03, Python 3.15): `setup --plan-only --json` gave refusal_reason null while the install
stopped "nbxtensor 0.1.17 carries no Metal wheels for cp315; covered cp310..cp313". Then again (2026-12-03): the table
named cp314/cp315 wheels not uploaded yet, the plan accepted 3.15 and `install-metal` stopped on HTTP 404.
No network here: the `metal_release` fixture (tests/unit/conftest.py) says what the release carries."""
import pytest
from nbxtensor.backend.install_metal import METAL_WHEELS

from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, resolve_runtime_plan

#: what the injected release carries by default (`MetalRelease.TODAY_UNPUBLISHED` held back)
PUBLISHED = ("cp310", "cp311", "cp312", "cp313")


@pytest.fixture(autouse=True)
def _release_as_today(metal_release):
    return metal_release


APPLE = DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")


def _mac(python):
    return HardwareProbe(os_name="macos", machine="arm64", python_version=python, devices=(APPLE,))


def _version(tag):
    return f"{tag[2]}.{tag[3:]}"


def test_an_uncovered_python_is_refused_in_the_plan_with_the_covered_versions():
    plan = resolve_runtime_plan(_mac("3.15"))
    assert plan.action == "refused", plan
    assert plan.refusal_reason is not None and "3.15" in plan.refusal_reason
    for tag in PUBLISHED:                          # every covered version named, read through the library
        assert _version(tag) in plan.refusal_reason and _version(tag) in (plan.remedy or "")
    assert plan.install_command == ()


@pytest.mark.parametrize("python", ["3.14", "3.15"])
def test_a_python_in_the_table_whose_wheels_are_not_published_is_a_python_scope_refusal(python):
    assert f"cp{python.replace('.', '')}" in METAL_WHEELS          # named by the table, not uploaded yet
    d = resolve_runtime_plan(_mac(python)).to_dict()
    assert d["action"] == "refused" and d["install_command"] == []
    assert d["refusal_scope"] == "python"
    assert d["covered_python"] == ["3.10", "3.11", "3.12", "3.13"]


def test_coverage_grows_with_the_upload_and_no_code_change(metal_release):
    metal_release.unpublished()                    # every wheel of the table uploaded
    assert resolve_runtime_plan(_mac("3.15")).action == "install_triton_metal"


def test_an_unreadable_release_is_a_machine_scope_refusal_naming_it(metal_release):
    metal_release.unreadable()
    d = resolve_runtime_plan(_mac("3.13")).to_dict()
    assert d["action"] == "refused" and d["install_command"] == []
    assert d["refusal_scope"] == "machine" and d["covered_python"] == []    # no Python can be judged: never provisioned
    assert "could not be read" in d["refusal_reason"] and d["remedy"]


@pytest.mark.parametrize("tag", PUBLISHED)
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
    assert d["covered_python"] == [_version(t) for t in PUBLISHED]


def test_a_python_no_torch_build_covers_is_a_python_scope_refusal():
    from neurobrix.core.runtime.setup_resolver import load_runtime_matrix
    from neurobrix.pytorch.core.runtime.setup_resolver import _supported_pythons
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
    d = resolve_runtime_plan(_mac(_version(PUBLISHED[0]))).to_dict()
    assert d["refusal_scope"] is None and d["covered_python"] == []
