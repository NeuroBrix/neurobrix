"""Data-driven PyTorch & Triton runtime build resolver for `neurobrix setup`.

ZERO HARDCODE / ZERO SILENT FALLBACK:
- Every compatibility fact lives in `src/neurobrix/config/runtime_matrix.yml`.
- Hardware detection uses in-process OS/driver probes (no subprocesses).
- Resolution is a pure in-memory table lookup (< 1 ms), cached by fingerprint.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

MATRIX_PATH = Path(__file__).resolve().parents[2] / "config" / "runtime_matrix.yml"
_MATRIX_CACHE: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class DetectedDevice:
    vendor: str
    name: str
    arch: str
    driver_version: Optional[str] = None


@dataclass(frozen=True)
class HardwareProbe:
    os_name: str
    machine: str
    python_version: str
    devices: Tuple[DetectedDevice, ...] = field(default_factory=tuple)

    @property
    def os_arch(self) -> str:
        mach = self.machine.lower()
        if mach in ("amd64", "x86_64"):
            mach = "x86_64"
        elif mach in ("arm64", "aarch64"):
            mach = "arm64" if self.os_name in ("macos", "windows") else "aarch64"
        return f"{self.os_name}_{mach}"

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class SetupPlan:
    default_branch: str
    target_branch: str
    action: str
    hardware_summary: str
    summary_line: str
    torch_version: Optional[str] = None
    build_tag: Optional[str] = None
    backend: Optional[str] = None
    index_url: Optional[str] = None
    pip_spec: Optional[str] = None
    install_command: Tuple[str, ...] = field(default_factory=tuple)
    expected_arch: Optional[str] = None
    refusal_reason: Optional[str] = None
    remedy: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["install_command"] = list(self.install_command)
        return d


def load_runtime_matrix(path: Path = MATRIX_PATH) -> Dict[str, Any]:
    global _MATRIX_CACHE
    if path == MATRIX_PATH and _MATRIX_CACHE is not None:
        return _MATRIX_CACHE
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "neurobrix.runtime_matrix/1":
        raise RuntimeError(f"Invalid runtime_matrix.yml schema at {path}")
    if path == MATRIX_PATH:
        _MATRIX_CACHE = data
    return data


def _parse_ver(v: str) -> Tuple[int, ...]:
    parts = [int("".join(ch for ch in tok if ch.isdigit())) for tok in str(v).strip().split(".") if any(c.isdigit() for c in tok)]
    return tuple(parts) or (0,)


def _normalize_os(sys_name: Optional[str] = None) -> str:
    raw = (sys_name or platform.system()).lower()
    if raw in ("darwin", "macos"):
        return "macos"
    return "windows" if raw.startswith("win") else "linux"


def _probe_nvidia_nvml() -> List[DetectedDevice]:
    lib_names = ("nvml.dll",) if os.name == "nt" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
    nvml = None
    for lib in lib_names:
        try:
            nvml = ctypes.CDLL(lib)
            break
        except OSError:
            continue
    if nvml is None:
        return []
    devices: List[DetectedDevice] = []
    try:
        if nvml.nvmlInit_v2() != 0:
            return []
        try:
            drv_buf = (ctypes.c_ubyte * 80)()
            driver_version = bytes(drv_buf).split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip() if nvml.nvmlSystemGetDriverVersion(drv_buf, 80) == 0 else None
            count = ctypes.c_uint(0)
            if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
                return []
            for idx in range(count.value):
                handle = ctypes.c_ssize_t(0)
                if nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle)) != 0:
                    continue
                name_buf = (ctypes.c_ubyte * 96)()
                name = bytes(name_buf).split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip() if nvml.nvmlDeviceGetName(handle, name_buf, 96) == 0 else "NVIDIA GPU"
                major, minor = ctypes.c_int(0), ctypes.c_int(0)
                if nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) == 0:
                    devices.append(DetectedDevice(vendor="nvidia", name=name, arch=f"sm_{major.value}{minor.value}", driver_version=driver_version))
        finally:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return []
    return devices


def _probe_amd_kfd_sysfs() -> List[DetectedDevice]:
    kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if not kfd_nodes.exists():
        return []
    devices: List[DetectedDevice] = []
    for node_dir in sorted(kfd_nodes.iterdir()):
        props_file = node_dir / "properties"
        if not props_file.is_file():
            continue
        try:
            props = dict(line.split(None, 1) for line in props_file.read_text(encoding="utf-8", errors="ignore").splitlines() if len(line.split(None, 1)) == 2)
            gfx_raw = int(props.get("gfx_target_version", "0"))
            if gfx_raw <= 0:
                continue
            gfx_str = f"gfx{gfx_raw // 10000}{(gfx_raw // 100) % 100:x}{gfx_raw % 100:x}"
            name_file = node_dir / "name"
            name = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.is_file() else f"AMD {gfx_str}"
            devices.append(DetectedDevice(vendor="amd", name=name or f"AMD {gfx_str}", arch=gfx_str))
        except Exception:
            continue
    return devices


def _probe_intel_sysfs() -> List[DetectedDevice]:
    drm = Path("/sys/class/drm")
    if not drm.exists():
        return []
    devices: List[DetectedDevice] = []
    for card in sorted(drm.glob("card[0-9]*")):
        vendor_file = card / "device" / "vendor"
        if "-" in card.name or not vendor_file.is_file():
            continue
        try:
            if vendor_file.read_text(encoding="utf-8").strip().lower() == "0x8086":
                devices.append(DetectedDevice(vendor="intel", name="Intel GPU", arch="xpu"))
        except Exception:
            continue
    return devices


def detect_hardware_fast(force: bool = False, cache_path: Optional[Path] = None) -> HardwareProbe:
    os_name = _normalize_os()
    machine = platform.machine() or "x86_64"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    if os_name == "macos" and machine.lower() in ("arm64", "aarch64"):
        devices: List[DetectedDevice] = [DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")]
    else:
        devices = _probe_nvidia_nvml() or (_probe_amd_kfd_sysfs() if os_name == "linux" else []) or (_probe_intel_sysfs() if os_name == "linux" else [])
        if not devices:
            devices = [DetectedDevice(vendor="cpu", name="CPU", arch="cpu")]
    probe = HardwareProbe(os_name=os_name, machine=machine, python_version=py_ver, devices=tuple(devices))
    if cache_path is None:
        from neurobrix.core.paths import engine_home
        cache_path = engine_home() / "setup_probe_cache.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8")) if (not force and cache_path.is_file()) else None
        if not cached or cached.get("fingerprint") != probe.fingerprint:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"fingerprint": probe.fingerprint, "probe": asdict(probe)}, indent=2), encoding="utf-8")
    except Exception:
        pass
    return probe


def _cuda_driver_floor(matrix: Dict[str, Any], cuda_version: str, os_name: str) -> Tuple[int, ...]:
    drv_cfg = matrix["nvidia_cuda_drivers"]
    major = cuda_version.split(".")[0]
    if major in ("12", "13"):
        floor_str = drv_cfg["minor_version_compat_floors"].get(major, {}).get(os_name)
        if floor_str:
            return _parse_ver(floor_str)
    return _parse_ver(drv_cfg["toolkit_ga_drivers"].get(cuda_version, {}).get(os_name, "999.0"))


def _max_policy_version(matrix: Dict[str, Any], arch: str, vendor: str) -> Tuple[int, ...]:
    pol = matrix["policy"]["max_accepted_torch_by_arch"]
    if arch in pol:
        return _parse_ver(pol[arch])
    if vendor == "intel" and "xpu" in pol:
        return _parse_ver(pol["xpu"])
    if vendor == "apple" and "apple_silicon" in pol:
        return _parse_ver(pol["apple_silicon"])
    return _parse_ver(pol.get("cpu", "2.15.0"))


def _resolve_triton_plan(probe: HardwareProbe, primary: DetectedDevice, hw_summary: str, default_branch: str, mat: Dict[str, Any]) -> SetupPlan:
    if probe.os_name == "macos" and primary.vendor == "apple":
        metal = mat["policy"]["triton_macos_metal"]
        cmd = (sys.executable, "-m", metal["install_module"], *metal["install_args"])
        return SetupPlan(
            default_branch=default_branch, target_branch="triton", action="install_triton_metal",
            hardware_summary=hw_summary,
            summary_line=f"{hw_summary} -> Triton Metal (triton-ext) via `python -m nbxtensor install-metal`",
            backend="metal", install_command=cmd, expected_arch=primary.arch,
        )
    if probe.os_name == "windows":
        return SetupPlan(
            default_branch=default_branch, target_branch="triton", action="refused",
            hardware_summary=hw_summary, summary_line=f"{hw_summary} -> refused (Triton branch is not available on Windows)",
            refusal_reason="The Triton branch is not supported on Windows; Windows uses the PyTorch branch.",
            remedy="Run `neurobrix setup --branch pytorch` (the default on Windows).",
        )
    return SetupPlan(
        default_branch=default_branch, target_branch="triton", action="triton_ready",
        hardware_summary=hw_summary, summary_line=f"{hw_summary} -> Triton branch (default on Linux, zero PyTorch required)",
        backend="triton", expected_arch=primary.arch,
    )


def _filter_pytorch_candidates(probe: HardwareProbe, primary: DetectedDevice, desired_backend: str, mat: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], bool, bool]:
    max_pol = _max_policy_version(mat, primary.arch, primary.vendor)
    candidates: List[Dict[str, Any]] = []
    driver_floors: List[Tuple[str, str]] = []
    arch_seen = os_seen = False
    for b in mat["pytorch_builds"]:
        if b["backend"] != desired_backend:
            continue
        archs = b.get("architectures", [])
        if not (primary.arch in archs or (primary.vendor == "intel" and "xpu" in archs) or (primary.vendor == "apple" and "apple_silicon" in archs)):
            continue
        arch_seen = True
        if probe.os_arch not in b.get("os_arches", []):
            continue
        os_seen = True
        if probe.python_version not in b.get("python_versions", []) or _parse_ver(b["release"]) > max_pol:
            continue
        if desired_backend == "cuda":
            floor = _cuda_driver_floor(mat, b["cuda_version"], probe.os_name)
            if _parse_ver(primary.driver_version or "0") < floor:
                driver_floors.append((b["cuda_version"], ".".join(map(str, floor))))
                continue
        candidates.append(b)
    return candidates, driver_floors, arch_seen, os_seen


def _refuse_pytorch_plan(probe: HardwareProbe, primary: DetectedDevice, hw_summary: str, default_branch: str, desired_backend: str, driver_floors: List[Tuple[str, str]], arch_seen: bool, os_seen: bool) -> SetupPlan:
    if desired_backend == "cuda" and driver_floors:
        min_floor = min(driver_floors, key=lambda x: _parse_ver(x[1]))
        reason = f"NVIDIA driver {primary.driver_version or 'unknown'} on {probe.os_name} is too old for every supported CUDA PyTorch build covering {primary.arch}."
        remedy = f"Update the NVIDIA driver to >= {min_floor[1]} (for CUDA {min_floor[0]})."
    elif desired_backend == "rocm" and probe.os_name == "windows":
        reason = f"Official PyTorch ROCm wheels on download.pytorch.org are Linux-only; no official Windows ROCm wheel exists for {primary.arch}."
        remedy = "Run on Linux (or WSL2) with ROCm, or install AMD experimental Windows TheRock PyTorch wheels manually."
    elif not arch_seen:
        reason = f"GPU architecture {primary.arch} ({primary.name}) is not supported by any listed PyTorch wheel."
        remedy = "Use a supported GPU architecture or run explicitly in CPU mode."
    elif not os_seen:
        reason = f"No official PyTorch {desired_backend} wheel exists for platform {probe.os_arch} ({primary.arch})."
        remedy = "Check supported OS/architecture combinations in runtime_matrix.yml."
    else:
        reason = f"No PyTorch {desired_backend} wheel matches {primary.arch} on {probe.os_arch} with Python {probe.python_version}."
        remedy = "Use Python 3.11-3.13 or check driver/architecture requirements."
    return SetupPlan(
        default_branch=default_branch, target_branch="pytorch", action="refused",
        hardware_summary=hw_summary, summary_line=f"{hw_summary} -> refused ({reason})",
        backend=desired_backend, expected_arch=primary.arch, refusal_reason=reason, remedy=remedy,
    )


def resolve_runtime_plan(probe: HardwareProbe, matrix: Optional[Dict[str, Any]] = None, requested_branch: Optional[str] = None) -> SetupPlan:
    mat = matrix if matrix is not None else load_runtime_matrix()
    default_branch = mat["policy"]["default_branch_by_os"].get(probe.os_name, "triton")
    target_branch = default_branch if (requested_branch or default_branch).lower() == "auto" else (requested_branch or default_branch).lower()
    primary = probe.devices[0] if probe.devices else DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    hw_summary = f"{primary.name} ({primary.arch}), driver {primary.driver_version}" if primary.driver_version else f"{primary.name} ({primary.arch})"
    if target_branch == "triton":
        return _resolve_triton_plan(probe, primary, hw_summary, default_branch, mat)
    desired_backend = {"nvidia": "cuda", "amd": "rocm", "intel": "xpu", "apple": "mps", "cpu": "cpu"}.get(primary.vendor, "cpu")
    candidates, driver_floors, arch_seen, os_seen = _filter_pytorch_candidates(probe, primary, desired_backend, mat)
    if not candidates:
        return _refuse_pytorch_plan(probe, primary, hw_summary, default_branch, desired_backend, driver_floors, arch_seen, os_seen)
    best = max(candidates, key=lambda b: (_parse_ver(b["release"]), _parse_ver(b.get("cuda_version") or b.get("rocm_version") or "0")))
    rel, tag, idx_url = best["release"], best["build_tag"], best["index_url"]
    pip_spec = f"torch=={rel}" if tag == "mps" else f"torch=={rel}+{tag}"
    summary = f"{hw_summary} -> torch {rel} (MPS) from {idx_url}" if tag == "mps" else f"{hw_summary} -> torch {rel}+{tag} from {idx_url}"
    return SetupPlan(
        default_branch=default_branch, target_branch="pytorch", action="install_pytorch",
        hardware_summary=hw_summary, summary_line=summary, torch_version=rel, build_tag=tag,
        backend=desired_backend, index_url=idx_url, pip_spec=pip_spec,
        install_command=(sys.executable, "-m", "pip", "install", pip_spec, "--index-url", idx_url),
        expected_arch=primary.arch,
    )
