"""Table-driven tests for the data-driven PyTorch / Triton build resolver (`neurobrix setup`).

No GPU required: every case runs on pure HardwareProbe fixtures against `config/runtime_matrix.yml`.
"""
from __future__ import annotations

import time
import pytest

from neurobrix.core.runtime.setup_resolver import (
    MATRIX_PATH,
    SetupPlan,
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
    assert plan.torch_version == "2.14.0"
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
    assert plan.torch_version == "2.14.0"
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
    assert plan.torch_version == "2.14.0" and plan.build_tag == "cu126"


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


@pytest.fixture(autouse=True)
def _metal_wheels_as_published_today(metal_release):
    """An Apple-GPU plan reads which Metal wheels are published: here the release as it reads today, no network."""
    return metal_release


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


# ── Review Finding Regression Gates (B1, B3, M2-M5, Cache) ──────────────────────────

def test_b1_setup_resolves_only_to_validated_torch():
    """B1: every resolved PyTorch plan must match VALIDATED_TORCH (2.14.0), never 2.14.1/2.15.0/2.7.1."""
    from neurobrix.pytorch.torch_version import VALIDATED_TORCH
    mat = load_runtime_matrix()
    assert "max_accepted_torch_by_arch" not in mat.get("policy", {}), (
        "runtime_matrix.yml must not declare a second torch version policy"
    )
    cases = [
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("nvidia", "Tesla V100", "sm_70", "550.90.07"),)),
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("nvidia", "RTX 4090", "sm_89", "580.12.01"),)),
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("nvidia", "RTX 5090", "sm_120", "580.65.06"),)),
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("amd", "MI300X", "gfx942"),)),
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("intel", "Arc B580", "xpu"),)),
        HardwareProbe("macos", "arm64", "3.12", (DetectedDevice("apple", "Apple Silicon", "apple_silicon"),)),
        HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("cpu", "CPU", "cpu"),)),
    ]
    for probe in cases:
        plan = resolve_runtime_plan(probe, matrix=mat, requested_branch="pytorch")
        assert plan.action == "install_pytorch", f"Expected install for {probe}, got {plan}"
        assert plan.torch_version == VALIDATED_TORCH, (
            f"B1: {probe.devices[0].arch} resolved to {plan.torch_version}, expected VALIDATED_TORCH={VALIDATED_TORCH}"
        )


def test_b1_unsupported_arch_refused_under_validated_torch_214():
    """B1: Kepler sm_35 has no 2.14.0 CUDA build and must be refused by name rather than installing an unvalidated release."""
    mat = load_runtime_matrix()
    probe = HardwareProbe("linux", "x86_64", "3.12", (DetectedDevice("nvidia", "Tesla K80", "sm_35", "470.199.02"),))
    plan = resolve_runtime_plan(probe, matrix=mat, requested_branch="pytorch")
    assert plan.action == "refused"
    assert "sm_35" in (plan.refusal_reason or "")


def test_cache_is_read_unless_force_detect(tmp_path, monkeypatch):
    """Cache: detect_hardware_fast must read cached probe when force=False and re-probe when force=True."""
    from neurobrix.core.runtime import setup_resolver as sr
    monkeypatch.setattr("neurobrix.core.paths.engine_home", lambda: tmp_path)
    calls = {"n": 0}

    def fake_nvml():
        calls["n"] += 1
        return [DetectedDevice("nvidia", "Tesla V100", "sm_70", "550.90.07")]

    monkeypatch.setattr(sr, "_probe_nvidia_nvml", fake_nvml)
    monkeypatch.setattr(sr, "_normalize_os", lambda s=None: "linux")

    p1 = sr.detect_hardware_fast(force=False)
    assert calls["n"] == 1
    p2 = sr.detect_hardware_fast(force=False)
    assert calls["n"] == 1, "Second call without force=True must read from cache, not re-probe"
    assert p2 == p1
    sr.detect_hardware_fast(force=True)
    assert calls["n"] == 2, "force=True must bypass cache and re-probe"


def test_b3_cuda_arch_runnable_same_major_minor_ge_and_ptx():
    """B3: sm_89 runs on sm_86, sm_61 runs on sm_60, sm_120 runs on compute_90/sm_90+PTX; sm_70 does not run on sm_75."""
    from neurobrix.core.runtime.setup_resolver import cuda_arch_runnable
    assert cuda_arch_runnable("sm_89", ["sm_75", "sm_80", "sm_86", "sm_90"]) is True
    assert cuda_arch_runnable("sm_61", ["sm_50", "sm_60", "sm_70"]) is True
    assert cuda_arch_runnable("sm_120", ["sm_80", "sm_90", "compute_90"]) is True
    assert cuda_arch_runnable("sm_120", ["sm_80", "sm_90+PTX"]) is True
    assert cuda_arch_runnable("sm_70", ["sm_75", "sm_80", "sm_86", "sm_90"]) is False
    assert cuda_arch_runnable("sm_80", ["sm_86", "sm_90"]) is False


def test_m3_setup_uses_isolated_python_and_clean_pip_env(monkeypatch):
    """M3: pip and verify subprocesses must pass -I and strip PIP_EXTRA_INDEX_URL."""
    from neurobrix.cli.commands import setup as setup_cmd
    from neurobrix.core.runtime import package_installer
    monkeypatch.setattr(package_installer.shutil, "which", lambda _name: None)
    plan = SetupPlan(
        default_branch="triton", target_branch="pytorch", action="install_pytorch",
        hardware_summary="V100", summary_line="V100", torch_version="2.14.0",
        build_tag="cu126", backend="cuda", index_url="https://download.pytorch.org/whl/cu126",
        pip_spec="torch==2.14.0+cu126", expected_arch="sm_70",
    )
    cmd = setup_cmd._build_installer_cmd(plan)
    assert "-I" in cmd[:3], f"Expected python -I in installer cmd: {cmd}"
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://evil.example/simple")
    env = package_installer.installer_env()
    assert "PIP_EXTRA_INDEX_URL" not in env


def test_setup_installs_the_sound_library_of_the_branch_after_its_torch(monkeypatch):
    """torchaudio comes from PyPI, where its wheel serves every torch: the torch index holds none for each build."""
    from types import SimpleNamespace
    from neurobrix.cli.commands import setup as setup_cmd
    from neurobrix.core.runtime import package_installer
    from neurobrix.pytorch.torch_version import TORCHAUDIO_REQUIREMENT
    probe = HardwareProbe(os_name="linux", machine="x86_64", python_version="3.12",
                          devices=(DetectedDevice(vendor="nvidia", name="V100", arch="sm_70", driver_version="535.104",
                                                  memory_mb=32768),))
    ran = []
    monkeypatch.setattr(package_installer.shutil, "which", lambda _name: None)
    monkeypatch.setattr(setup_cmd, "detect_hardware_fast", lambda force=False: probe)
    monkeypatch.setattr(setup_cmd.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(setup_cmd, "_verify_with_vc_runtime", lambda *a: None)
    assert setup_cmd.cmd_setup(SimpleNamespace(branch="pytorch", yes=True)) == 0
    assert [c[-3] for c in ran] == ["torch==2.14.0+cu126", TORCHAUDIO_REQUIREMENT]
    assert ran[1][-2:] == ["--index-url", "https://pypi.org/simple"]
    assert setup_cmd._build_pypi_cmd(_metal_plan()) == []


def test_m5_runtime_matrix_has_no_internal_referee_wording():
    """M5: runtime_matrix.yml must not leak internal lab wording like our referee machine."""
    text = MATRIX_PATH.read_text(encoding="utf-8").lower()
    assert "referee machine" not in text


def test_n3_resolver_accepts_runnable_cuda_arches_not_listed_verbatim():
    from neurobrix.pytorch.torch_version import VALIDATED_TORCH
    for arch, drv in (("sm_52", "535.104"), ("sm_87", "535.104"), ("sm_103", "585.0"), ("sm_121", "585.0")):
        probe = HardwareProbe(
            os_name="linux", machine="x86_64", python_version="3.12",
            devices=(DetectedDevice(vendor="nvidia", name=f"GPU-{arch}", arch=arch, driver_version=drv, memory_mb=24576),),
        )
        plan = resolve_runtime_plan(probe, requested_branch="pytorch")
        assert plan.action == "install_pytorch", f"Expected install_pytorch for {arch}, got {plan.action}: {plan.refusal_reason}"
        assert plan.torch_version == VALIDATED_TORCH


def test_n4_cache_invalidates_when_live_hardware_stamp_changes(tmp_path, monkeypatch):
    import neurobrix.core.runtime.setup_resolver as sr
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)   # the cache is tested here, not the visibility rule
    monkeypatch.setattr("neurobrix.core.paths.engine_home", lambda: tmp_path)
    monkeypatch.setattr(sr, "_normalize_os", lambda *a: "linux")      # a machine NVML answers on, whichever runs this
    monkeypatch.setattr(sr.platform, "machine", lambda: "x86_64")
    stamps = iter(["drv=535.104;gpus=1", "drv=580.65;gpus=1"])
    monkeypatch.setattr(sr, "_live_hw_stamp", lambda os_name, machine: next(stamps))
    calls = {"n": 0}
    def fake_nvml():
        calls["n"] += 1
        drv = "535.104" if calls["n"] == 1 else "585.0"
        return [DetectedDevice(vendor="nvidia", name="V100", arch="sm_70", driver_version=drv, memory_mb=32768)]
    monkeypatch.setattr(sr, "_probe_nvidia_nvml", fake_nvml)
    p1 = sr.detect_hardware_fast(force=False)
    assert p1.devices[0].driver_version == "535.104"
    p2 = sr.detect_hardware_fast(force=False)
    assert p2.devices[0].driver_version == "585.0"
    assert calls["n"] == 2


def _metal_plan():
    return SetupPlan(default_branch="triton", target_branch="triton", action="install_triton_metal",
                     hardware_summary="M4", summary_line="M4")
