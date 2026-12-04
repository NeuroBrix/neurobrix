"""`neurobrix setup --branch pytorch` on Python 3.14 or 3.15 installs the validated torch on the user's own Python
wherever its wheels are published, on every backend and platform; it falls back to the python-scope plan (setup
provisions a covered CPython with uv) only where no wheel of that Python exists.

Found before the release: the runtime matrix listed 3.14/3.15 only for the cu126 and cu130 builds of torch 2.14.0, so
on cpu, mps, rocm7.2, xpu and cu132 a 3.14/3.15 user was given a provisioned CPython 3.13 although the wheels exist.

The wheels as published, read on the indexes (download.pytorch.org/whl/<index>/torch/ and pypi.org/pypi/torch/2.14.0,
2026-12-04), torch 2.14.0, one (python, platform) per published CPython wheel (free-threaded "t" builds left out):
- cu126, cu130, cu132: cp310..cp315 on manylinux_2_28 x86_64 and aarch64 and win_amd64;
- cpu: cp310..cp315 on manylinux_2_28 x86_64 and aarch64, win_amd64 and macosx_14_0_arm64; win_arm64 cp311..cp313;
- rocm7.2: cp310..cp315 on manylinux_2_28 x86_64;
- xpu: cp310..cp315 on manylinux_2_28 x86_64 and win_amd64;
- pypi.org: cp310..cp314 only (no cp315 wheel at all), so a macOS cp315 wheel is on the cpu index alone.
No network here: the reading is the table below."""
import pytest

from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, resolve_runtime_plan

ALL = ("3.10", "3.11", "3.12", "3.13", "3.14", "3.15")
PYTORCH_INDEX = "https://download.pytorch.org/whl/"

#: index URL -> platform -> the Pythons it carries a torch 2.14.0 wheel for (the reading above)
PUBLISHED = {
    **{PYTORCH_INDEX + cu: {"linux_x86_64": ALL, "linux_aarch64": ALL, "windows_x86_64": ALL}
       for cu in ("cu126", "cu130", "cu132")},
    PYTORCH_INDEX + "cpu": {"linux_x86_64": ALL, "linux_aarch64": ALL, "windows_x86_64": ALL, "macos_arm64": ALL,
                            "windows_arm64": ("3.11", "3.12", "3.13")},
    PYTORCH_INDEX + "rocm7.2": {"linux_x86_64": ALL},
    PYTORCH_INDEX + "xpu": {"linux_x86_64": ALL, "windows_x86_64": ALL},
    "https://pypi.org/simple": {p: ALL[:-1] for p in ("linux_x86_64", "linux_aarch64", "windows_x86_64",
                                                     "macos_arm64")},
}

CPU = DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
RX7900 = DetectedDevice(vendor="amd", name="AMD RX 7900 XTX", arch="gfx1100")
ARC = DetectedDevice(vendor="intel", name="Intel Arc B580", arch="bmg")
APPLE = DetectedDevice(vendor="apple", name="Apple M4 Pro", arch="apple_m4")
RTX5090 = DetectedDevice(vendor="nvidia", name="NVIDIA RTX 5090", arch="sm_120", driver_version="580.65.06")

#: (os, machine, device, the build the plan installs)
INSTALLS = [
    ("linux", "x86_64", CPU, "cpu"),
    ("linux", "x86_64", RX7900, "rocm7.2"),
    ("linux", "x86_64", ARC, "xpu"),
    ("macos", "arm64", APPLE, "mps"),
    ("linux", "x86_64", RTX5090, "cu132"),
    ("windows", "AMD64", CPU, "cpu"),
]


def _plan(os_name, machine, device, python):
    return resolve_runtime_plan(HardwareProbe(os_name=os_name, machine=machine, python_version=python,
                                              devices=(device,)), requested_branch="pytorch")


@pytest.mark.parametrize("python", ["3.14", "3.15"])
@pytest.mark.parametrize("os_name,machine,device,build", INSTALLS, ids=lambda v: getattr(v, "arch", v))
def test_a_new_python_installs_the_torch_its_wheels_ship_for(os_name, machine, device, build, python):
    plan = _plan(os_name, machine, device, python)
    assert plan.action == "install_pytorch", plan.summary_line
    assert plan.refusal_scope is None and plan.build_tag == build, plan
    platform = HardwareProbe(os_name=os_name, machine=machine, python_version=python).os_arch
    assert python in PUBLISHED.get(plan.index_url, {}).get(platform, ()), (
        f"{plan.index_url} publishes no torch {plan.torch_version} wheel for Python {python} on {platform}")


def test_windows_arm64_on_a_python_without_a_wheel_is_the_python_scope_plan():
    d = _plan("windows", "ARM64", CPU, "3.14").to_dict()
    assert d["action"] == "refused" and d["install_command"] == []
    assert d["refusal_scope"] == "python"
    assert tuple(d["covered_python"]) == PUBLISHED[PYTORCH_INDEX + "cpu"]["windows_arm64"]


@pytest.mark.parametrize("python", PUBLISHED[PYTORCH_INDEX + "cpu"]["windows_arm64"])
def test_windows_arm64_installs_on_every_python_its_wheels_ship_for(python):
    plan = _plan("windows", "ARM64", CPU, python)
    assert plan.action == "install_pytorch" and plan.build_tag == "cpu", plan.summary_line
