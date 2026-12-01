"""Table-driven tests for the data-driven PyTorch / Triton build resolver (`neurobrix setup`).

No GPU required: every case runs on pure HardwareProbe fixtures against `config/runtime_matrix.yml`.
"""
from __future__ import annotations

import time
import pytest

from neurobrix.core.runtime.setup_resolver import (
    DetectedDevice,
    HardwareProbe,
    load_runtime_matrix,
    resolve_runtime_plan,
)


def test_runtime_matrix_data_has_sources_and_vendor_profiles():
    mat = load_runtime_matrix()
    assert mat["schema"] == "neurobrix.runtime_matrix/1"
    assert mat["verified_date"]
    assert len(mat["pytorch_builds"]) >= 15
    for b in mat["pytorch_builds"]:
        assert b.get("source_url"), f"Missing source_url on build {b}"
        assert b.get("verified_date"), f"Missing verified_date on build {b}"
    for key in ("nvidia/volta", "nvidia/ada", "nvidia/blackwell_consumer", "amd/cdna3", "amd/rdna3", "intel/bmg", "apple/apple_m4"):
        assert key in mat["vendor_profiles"]


def test_v100_driver_535_linux_selects_214_cu126():
    probe = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA V100", arch="sm_70", driver_version="535.104.05"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan.action == "install_pytorch"
    assert plan.default_branch == "triton"
    assert plan.torch_version == "2.14.0"
    assert plan.build_tag == "cu126"
    assert plan.index_url == "https://download.pytorch.org/whl/cu126"


def test_rtx_4070_driver_560_windows_selects_newest_cuda12x():
    probe = HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA RTX 4070", arch="sm_89", driver_version="560.76"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="auto")
    assert plan.default_branch == "pytorch"
    assert plan.action == "install_pytorch"
    assert plan.torch_version == "2.14.1"
    assert plan.build_tag == "cu126"


def test_rtx_5090_driver_580_selects_cuda13():
    probe = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA RTX 5090", arch="sm_120", driver_version="580.65.06"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan.action == "install_pytorch"
    assert plan.torch_version == "2.15.0"
    assert plan.build_tag in ("cu130", "cu132")


def test_gtx_1080_sm61_selects_27_or_older():
    probe = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA GTX 1080", arch="sm_61", driver_version="535.104.05"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan.action == "install_pytorch"
    assert tuple(int(x) for x in plan.torch_version.split(".")) <= (2, 7, 1)


def test_old_nvidia_driver_refused_by_name_never_silent_cpu():
    # Driver 440 is below even CUDA 11.x floor (450.80.02); driver 520 is below CUDA 12.x floor (525.60.13)
    probe_520_rtx4070 = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA RTX 4070", arch="sm_89", driver_version="520.00"),),
    )
    # RTX 4070 (sm_89) with driver 520 cannot run CUDA 12.x (needs >= 525.60.13); if 11.8 is available, check driver 440 too:
    probe_520 = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA V100", arch="sm_70", driver_version="520"),),
    )
    plan = resolve_runtime_plan(probe_520, requested_branch="pytorch")
    assert plan.action == "refused"
    assert plan.refusal_reason and "driver" in plan.refusal_reason.lower()
    assert plan.remedy and "Update the NVIDIA driver" in plan.remedy


def test_amd_mi300x_and_rx7900_linux_vs_windows():
    mi300x = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="amd", name="AMD Instinct MI300X", arch="gfx942"),),
    )
    plan_mi = resolve_runtime_plan(mi300x, requested_branch="pytorch")
    assert plan_mi.action == "install_pytorch"
    assert plan_mi.backend == "rocm"
    assert plan_mi.build_tag.startswith("rocm")

    rx7900_linux = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="amd", name="AMD RX 7900 XTX", arch="gfx1100"),),
    )
    plan_lin = resolve_runtime_plan(rx7900_linux, requested_branch="pytorch")
    assert plan_lin.action == "install_pytorch"
    assert plan_lin.backend == "rocm"

    rx7900_win = HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="amd", name="AMD RX 7900 XTX", arch="gfx1100"),),
    )
    plan_win = resolve_runtime_plan(rx7900_win, requested_branch="pytorch")
    assert plan_win.action == "refused"
    assert "Linux-only" in (plan_win.refusal_reason or "")


def test_intel_arc_b580_selects_xpu():
    probe = HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="intel", name="Intel Arc B580", arch="bmg"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan.action == "install_pytorch"
    assert plan.backend == "xpu"
    assert plan.index_url == "https://download.pytorch.org/whl/xpu"


def test_apple_m4_default_triton_metal_and_pytorch_mps():
    probe = HardwareProbe(
        os_name="macos",
        machine="arm64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="apple", name="Apple M4 Pro", arch="apple_m4"),),
    )
    plan_default = resolve_runtime_plan(probe, requested_branch="auto")
    assert plan_default.default_branch == "triton"
    assert plan_default.action == "install_triton_metal"
    assert "install-metal" in plan_default.install_command

    plan_pt = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan_pt.action == "install_pytorch"
    assert plan_pt.backend == "mps"


def test_no_gpu_selects_cpu():
    probe = HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="cpu", name="CPU", arch="cpu"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch="pytorch")
    assert plan.action == "install_pytorch"
    assert plan.backend == "cpu"
    assert plan.build_tag == "cpu"


def test_resolution_latency_under_1ms():
    mat = load_runtime_matrix()
    probe = HardwareProbe(
        os_name="linux",
        machine="x86_64",
        python_version="3.12",
        devices=(DetectedDevice(vendor="nvidia", name="NVIDIA V100", arch="sm_70", driver_version="535.104.05"),),
    )
    # Warmup
    resolve_runtime_plan(probe, matrix=mat, requested_branch="pytorch")
    t0 = time.perf_counter()
    for _ in range(100):
        resolve_runtime_plan(probe, matrix=mat, requested_branch="pytorch")
    avg_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    assert avg_ms < 1.0, f"Expected < 1 ms resolution, got {avg_ms:.3f} ms"
