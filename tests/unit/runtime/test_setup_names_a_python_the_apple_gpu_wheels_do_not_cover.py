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
