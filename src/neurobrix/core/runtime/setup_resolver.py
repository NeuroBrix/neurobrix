"""Data-driven PyTorch & Triton runtime build resolver for `neurobrix setup`.

ZERO HARDCODE / ZERO SILENT FALLBACK:
- Every compatibility fact lives in `src/neurobrix/config/runtime_matrix.yml`.
- The validated PyTorch release is read from one source (`pytorch/torch_version.py::VALIDATED_TORCH`).
- Hardware detection uses in-process OS/driver probes (no subprocesses) and caches by environment.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from neurobrix.core.runtime.nvidia_nvml import (  # noqa: F401  (NvidiaProbeFailed, NVML_ERROR_DRIVER_NOT_LOADED: said here)
    NVML_ERROR_DRIVER_NOT_LOADED, NvidiaProbeFailed, nvidia_identifiers, nvml_handles, with_nvml)

MATRIX_PATH = Path(__file__).resolve().parents[2] / "config" / "runtime_matrix.yml"
_MATRIX_CACHE: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class DetectedDevice:
    vendor: str
    name: str
    arch: str
    driver_version: Optional[str] = None
    memory_mb: int = 0


@dataclass(frozen=True)
class HardwareProbe:
    os_name: str
    machine: str
    python_version: str
    devices: Tuple[DetectedDevice, ...] = field(default_factory=tuple)
    #: the interpreter's full version: "3.11.4", or "3.11.0rc1" for a pre-release build; "" when not read (a probe
    #: written by hand), which reads as a released build
    python_release: str = ""

    @property
    def python_prerelease(self) -> str:
        """The pre-release tag of the interpreter ("rc1", "b2", "a1"), or "" for a released build."""
        m = re.fullmatch(r"\d+\.\d+\.\d+([a-z]+\d*)", self.python_release)
        return m.group(1) if m else ""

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
    #: what a refusal depends on: "python" when another Python (one of `covered_python`) would be planned, "machine"
    #: for everything else; None when the plan is not refused (a refusal that sets none reads "machine", to_dict)
    refusal_scope: Optional[str] = None
    #: the Python versions ("major.minor", ascending) the GPU component or torch build covers, with scope "python"
    covered_python: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["install_command"] = list(self.install_command)
        d["covered_python"] = list(self.covered_python)
        if self.action == "refused" and self.refusal_scope is None:
            d["refusal_scope"] = "machine"
        return d


def load_runtime_matrix() -> Dict[str, Any]:
    global _MATRIX_CACHE
    if _MATRIX_CACHE is not None:
        return _MATRIX_CACHE
    data = yaml.safe_load(MATRIX_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "neurobrix.runtime_matrix/1":
        raise RuntimeError(f"Invalid runtime_matrix.yml schema at {MATRIX_PATH}")
    _MATRIX_CACHE = data
    return data


def parse_ver(v: str) -> Tuple[int, ...]:
    parts = [int("".join(ch for ch in tok if ch.isdigit())) for tok in str(v).strip().split(".") if any(c.isdigit() for c in tok)]
    return tuple(parts) or (0,)


_INTEL_MAC_MACHINES = ("x86_64", "i386", "amd64")
# The local engine is not set up on an x86_64 Mac (code path since 0.7.9). What the user reads is one neutral sentence:
# no platform is named in the output (owner decision 03/12 01:5x).
INTEL_MAC_REFUSAL_REASON = "This application does not run on this machine."


def _normalize_os(sys_name: Optional[str] = None) -> str:
    raw = (sys_name or platform.system()).lower()
    if raw in ("darwin", "macos"):
        return "macos"
    return "windows" if raw.startswith("win") else "linux"


def is_intel_mac(os_name: Optional[str] = None, machine: Optional[str] = None) -> bool:
    """Return True when running on an Intel-based Mac (Darwin + x86_64/i386/amd64)."""
    sys_os = _normalize_os(os_name) if os_name is not None else _normalize_os(platform.system())
    mach = (machine if machine is not None else platform.machine()).lower()
    return sys_os == "macos" and mach in _INTEL_MAC_MACHINES


def is_windows_vcredist_error(
    detail: str,
    *,
    winerror: Optional[int] = None,
) -> bool:
    """Return True when a Windows PyTorch load failure may indicate a missing Microsoft C++ runtime."""
    plat = sys.platform.lower()
    if not plat.startswith("win"):
        return False
    if winerror is not None:
        return winerror == 126
    low = (detail or "").lower()
    m = re.search(r"winerror\s+(\d+)", low)
    if m is not None:
        return m.group(1) == "126"
    return ("c10.dll" in low) or ("dll load failed" in low)


def windows_vcredist_remedy(missing_dlls: Optional[Sequence[str]] = None) -> str:
    """Actionable Windows remediation naming missing Microsoft C++ runtime DLLs."""
    names = [str(n) for n in (missing_dlls or ()) if n]
    if names:
        joined = ", ".join(names)
        return (
            f"the Microsoft C++ runtime DLLs torch needs are missing: {joined}; "
            "neurobrix setup -y installs them for this environment"
        )
    return (
        "the Microsoft C++ runtime DLLs torch needs are missing; "
        "neurobrix setup -y installs them for this environment"
    )


#: NVML's documented status when its library is installed but no NVIDIA kernel driver runs: no NVIDIA GPU here
def _probe_nvidia_nvml() -> List[DetectedDevice]:
    """The NVIDIA GPUs NVML lists. No NVML library, or NVML's NVML_ERROR_DRIVER_NOT_LOADED: none (a machine without an
    NVIDIA driver). Any other failure to initialise, count or read a device raises NvidiaProbeFailed by name."""
    def read(nvml: Any) -> List[DetectedDevice]:
        drv_buf = (ctypes.c_ubyte * 80)()
        drv = bytes(drv_buf).split(b"\x00", 1)[0].decode("ascii", "ignore") if nvml.nvmlSystemGetDriverVersion(drv_buf, 80) == 0 else None
        devices: List[DetectedDevice] = []
        for idx, handle in enumerate(nvml_handles(nvml)):
            name_buf = (ctypes.c_ubyte * 96)()
            name = bytes(name_buf).split(b"\x00", 1)[0].decode("utf-8", "ignore") if nvml.nvmlDeviceGetName(handle, name_buf, 96) == 0 else f"NVIDIA GPU {idx}"
            maj, mn = ctypes.c_int(0), ctypes.c_int(0)
            status = nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(maj), ctypes.byref(mn))
            if status != 0:
                raise NvidiaProbeFailed(f"NVML could not read NVIDIA GPU {idx}'s compute capability (status {status})")
            devices.append(DetectedDevice(vendor="nvidia", name=name, arch=f"sm_{maj.value}{mn.value}", driver_version=drv))
        return devices
    return with_nvml(read, [])


def _numeric_node_key(p: Path) -> Tuple[int, str]:
    digits = "".join(ch for ch in p.name if ch.isdigit())
    return (int(digits) if digits else 10**9, p.name)


def _probe_amd_kfd_sysfs() -> List[DetectedDevice]:
    kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if not kfd_nodes.exists():
        return []
    devices: List[DetectedDevice] = []
    for node_dir in sorted(kfd_nodes.iterdir(), key=_numeric_node_key):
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
    for card in sorted(drm.glob("card[0-9]*"), key=_numeric_node_key):
        vendor_file = card / "device" / "vendor"
        class_file = card / "device" / "class"
        if "-" in card.name or not vendor_file.is_file():
            continue
        try:
            if vendor_file.read_text(encoding="utf-8").strip().lower() != "0x8086":
                continue
            if class_file.is_file():
                pci_cls = class_file.read_text(encoding="utf-8").strip().lower()
                if not pci_cls.startswith(("0x0300", "0x0380")):
                    continue
            devices.append(DetectedDevice(vendor="intel", name="Intel GPU", arch="xpu"))
        except Exception:
            continue
    return devices


def _live_hw_stamp(os_name: str, machine: str) -> str:
    if os_name != "linux":
        return f"{os_name}:{machine}"
    parts: List[str] = []
    nv_ver = Path("/proc/driver/nvidia/version")
    if nv_ver.is_file():
        try:
            parts.append("nv=" + nv_ver.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip())
        except OSError:
            pass
    pci_root = Path("/sys/bus/pci/devices")
    if pci_root.is_dir():
        gpus: List[str] = []
        for dev in sorted(pci_root.iterdir()):
            try:
                cls = (dev / "class").read_text(encoding="utf-8").strip().lower()
                if cls.startswith(("0x0300", "0x0302")):
                    v = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
                    d = (dev / "device").read_text(encoding="utf-8").strip().lower()
                    gpus.append(f"{v}:{d}")
            except OSError:
                continue
        if gpus:
            parts.append("pci=" + ",".join(gpus))
    return ";".join(parts) if parts else f"{os_name}:{machine}"


def _python_release() -> str:
    """The interpreter's full version: "3.11.4" for a released build (releaselevel "final"), "3.11.0rc1" otherwise."""
    v = sys.version_info
    tag = "" if v.releaselevel == "final" else {"alpha": "a", "beta": "b", "candidate": "rc"}[v.releaselevel] + str(v.serial)
    return f"{v.major}.{v.minor}.{v.micro}{tag}"


def _read_cached_probe(cache_path: Path, os_name: str, machine: str, py_ver: str, live_stamp: str = "",
                       py_release: str = "") -> Optional[HardwareProbe]:
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        pdata = raw.get("probe") if isinstance(raw, dict) else None
        if not isinstance(pdata, dict):
            return None
        if pdata.get("os_name") != os_name or pdata.get("machine") != machine or pdata.get("python_version") != py_ver:
            return None
        if pdata.get("python_release", "") != py_release:   # another build of the same minor (a pre-release one)
            return None
        if live_stamp and raw.get("live_stamp") != live_stamp:
            return None
        devs = tuple(DetectedDevice(**d) for d in pdata.get("devices", []))
        return HardwareProbe(os_name=os_name, machine=machine, python_version=py_ver, devices=devs,
                             python_release=py_release)
    except Exception:
        return None


#: the probe's cache, a file of the engine's home
PROBE_CACHE_NAME = "setup_probe_cache.json"


def detect_hardware_fast(force: bool = False) -> HardwareProbe:
    os_name = _normalize_os()
    machine = platform.machine() or "x86_64"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    py_release = _python_release()
    from neurobrix.core.paths import engine_home
    cache_path = engine_home() / PROBE_CACHE_NAME
    live_stamp = _live_hw_stamp(os_name, machine)
    if not force:
        cached = _read_cached_probe(cache_path, os_name, machine, py_ver, live_stamp, py_release)
        if cached is not None:
            return visible_probe(cached)
    if os_name == "macos" and machine.lower() in ("arm64", "aarch64"):
        devices: List[DetectedDevice] = [DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")]
    elif is_intel_mac(os_name, machine):
        devices = [DetectedDevice(vendor="cpu", name="CPU", arch="x86_64")]
    else:
        devices = _probe_nvidia_nvml() or (_probe_amd_kfd_sysfs() if os_name == "linux" else []) or (_probe_intel_sysfs() if os_name == "linux" else [])
        if not devices:
            devices = [DetectedDevice(vendor="cpu", name="CPU", arch="cpu")]
    probe = HardwareProbe(os_name=os_name, machine=machine, python_version=py_ver, devices=tuple(devices),
                          python_release=py_release)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"fingerprint": probe.fingerprint, "live_stamp": live_stamp, "probe": asdict(probe)}, indent=2), encoding="utf-8")
    except Exception:
        pass
    return visible_probe(probe)


def visible_probe(probe: HardwareProbe) -> HardwareProbe:
    """`probe` as this process sees it: its GPUs restricted by the device mask (`CUDA_VISIBLE_DEVICES`) by the engine's
    one rule (core/runtime/device_visibility.py), the rule both Prism twins apply to the list their cascade keeps, of
    whichever vendor: in the order the mask lists them, an entry being an index or a GPU-/MIG- UUID (or a unique
    prefix); an empty mask, or one whose first entry names no device, leaves none, and a machine whose GPUs are all
    hidden reads as CPU only. NVML and sysfs, which the probe asks, ignore the variable; the cache keeps the machine's
    raw probe and this is applied at each read. macOS (the Apple GPU, no such mask) is the probe as it stands."""
    from neurobrix.core.runtime.device_visibility import mask_entries, names_a_uuid, visible_devices
    entries = mask_entries()
    gpus = accelerators(probe)
    if entries is None or not gpus or probe.os_name not in ("linux", "windows"):
        return probe
    idents = nvidia_identifiers() if gpus[0].vendor == "nvidia" and names_a_uuid(entries) else {}
    picked = visible_devices(entries, {i: idents.get(i, ()) for i in range(len(gpus))})
    devices = [gpus[i] for i in picked] or [DetectedDevice(vendor="cpu", name="CPU", arch="cpu")]
    return replace(probe, devices=tuple(devices))


#: what an explicit Triton request reads on a machine with no GPU: the Triton branch computes on a device
TRITON_NEEDS_A_DEVICE = ("The Triton engine runs on a GPU, and this machine has none (CPU only). "
                         "The PyTorch engine runs on the CPU.")
TRITON_NEEDS_A_DEVICE_REMEDY = "Run `neurobrix setup --branch pytorch`, then use the PyTorch engine (--compiled)."


def accelerators(probe: HardwareProbe) -> List[DetectedDevice]:
    """The probe's devices that compute (every vendor but the CPU)."""
    return [d for d in probe.devices if d.vendor != "cpu"]


def has_accelerator() -> bool:
    """Whether this process has a GPU in sight: setup's probe as this process sees it (`detect_hardware_fast`: NVML and
    sysfs, no GPU runtime initialised, so a launcher that asks it still forks a daemon that drives the GPU)."""
    return bool(accelerators(detect_hardware_fast()))


def select_primary_device(devices: Tuple[DetectedDevice, ...]) -> DetectedDevice:
    if not devices:
        return DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    def _rank(d: DetectedDevice) -> Tuple[int, int]:
        if d.vendor == "nvidia" and d.arch.startswith("sm_") and d.arch[3:].isdigit():
            return (int(d.arch[3:]), d.memory_mb)
        return (0, d.memory_mb)
    return max(devices, key=_rank)


def cuda_driver_floor_text(matrix: Dict[str, Any], cuda_version: str, os_name: str) -> str:
    """The oldest NVIDIA driver that runs CUDA `cuda_version` on `os_name`, as NVIDIA writes it ("580.65.06"): the
    runtime matrix's minor-version compatibility floor of its major, else its toolkit's GA driver; "999.0" for a CUDA
    the matrix does not list."""
    drv_cfg = matrix["nvidia_cuda_drivers"]
    major = cuda_version.split(".")[0]
    compat_floors = drv_cfg.get("minor_version_compat_floors") or {}
    if major in compat_floors:
        floor_str = compat_floors[major].get(os_name)
        if floor_str:
            return str(floor_str)
    return str(drv_cfg["toolkit_ga_drivers"].get(cuda_version, {}).get(os_name, "999.0"))


def cuda_driver_floor(matrix: Dict[str, Any], cuda_version: str, os_name: str) -> Tuple[int, ...]:
    return parse_ver(cuda_driver_floor_text(matrix, cuda_version, os_name))


def provision_target(covered: Sequence[str]) -> str:
    """The CPython `neurobrix setup` provisions for a Python-scope refusal: the newest of the covered versions."""
    return max(covered, key=parse_ver)


def provision_remedy(covered: List[str]) -> str:
    """What `neurobrix setup` does about a Python-scope refusal (cli/commands/setup.py, core/runtime/python_provision.py):
    it provisions the newest covered CPython with uv, builds the engine environment on it and installs this engine."""
    target = provision_target(covered)
    return (f"neurobrix setup provisions CPython {target} with uv, builds the engine environment on it and installs this "
            f"engine there (covered: {', '.join(covered)}).")


def python_not_used_line(hw_summary: str, why: str, covered: Sequence[str]) -> str:
    """The summary line of every Python-scope plan: never a stop, the running Python is simply not used and setup
    installs the newest covered released CPython with uv (provision_remedy says the rest). Machine-scope refusals,
    a real stop, keep saying "refused"."""
    return (f"{hw_summary} -> this Python is not used ({why}): setup installs the released CPython "
            f"{provision_target(covered)} with uv")


def prerelease_python_refusal(probe: HardwareProbe, target_branch: str, default_branch: str, hw_summary: str,
                               covered: Sequence[str]) -> Optional[SetupPlan]:
    """The plan's refusal when the running interpreter is a pre-release build (alpha, beta, release candidate): GPU
    components are built and validated on released CPython, and Triton's compiled module crashes on a pre-release one.
    Scope "python": setup provisions the newest released patch of a minor in `covered` with uv (the running minor
    when it is covered, see `_prerelease_targets`). None when released, or when no minor is covered here (the
    branch's own planner then says why, by machine)."""
    tag = probe.python_prerelease
    if not tag or not covered:
        return None
    reason = (f"Python {probe.python_release} is a pre-release build ({tag}); "
              f"Triton's compiled module crashes on it.")
    covered = list(covered)
    return SetupPlan(
        default_branch=default_branch, target_branch=target_branch, action="refused",
        hardware_summary=hw_summary, summary_line=python_not_used_line(hw_summary, reason, covered),
        refusal_reason=reason, remedy=provision_remedy(covered),
        refusal_scope="python", covered_python=tuple(covered),
    )




def desired_backend_for(primary: DetectedDevice) -> str:
    """The torch backend of the machine's primary device."""
    return {"nvidia": "cuda", "amd": "rocm", "intel": "xpu", "apple": "mps", "cpu": "cpu"}.get(primary.vendor, "cpu")


def _parse_cuda_arch_token(entry: Any) -> Optional[Tuple[int, bool, bool]]:
    """Return `(cc, is_ptx, is_arch_specific)` for a build arch token, or None if unparsable.
    Architecture-specific tokens ending in `a` (e.g. `sm_90a`, `sm_100a`) are NOT forward-compatible
    and match only their exact target architecture."""
    tok = str(entry).strip()
    is_ptx = tok.startswith("compute_") or tok.endswith("+PTX")
    base = tok[:-4] if tok.endswith("+PTX") else tok
    is_arch_specific = base.endswith("a")
    digits = base.replace("compute_", "").replace("sm_", "").rstrip("af")
    if not digits.isdigit():
        return None
    return int(digits), is_ptx, is_arch_specific


def cuda_arch_runnable(target_arch: str, build_archs: Any) -> bool:
    if not target_arch or not build_archs:
        return False
    if target_arch in build_archs:
        return True
    if not target_arch.startswith("sm_") or not target_arch[3:].isdigit():
        return False
    t_cc = int(target_arch[3:])
    t_maj, t_min = t_cc // 10, t_cc % 10
    for entry in build_archs:
        parsed = _parse_cuda_arch_token(entry)
        if parsed is None:
            continue
        cc, is_ptx, is_arch_specific = parsed
        if is_arch_specific:
            if t_cc == cc:
                return True
            continue
        maj, mn = cc // 10, cc % 10
        if is_ptx and t_cc >= cc:
            return True
        if maj == t_maj and t_min >= mn:
            return True
    return False


def cuda_arch_compat_note(target_arch: str, build_archs: Any) -> Optional[str]:
    """When `target_arch` is not natively listed in `build_archs` but is runnable via PTX or same-major
    binary compatibility, return a short human-readable note (`runs via sm_XX+PTX` when matched by a
    `+PTX`/`compute_XX` token, or `runs via sm_XX binary` when matched by a non-PTX same-major token);
    else None."""
    if not target_arch or not build_archs or target_arch in build_archs:
        return None
    if not target_arch.startswith("sm_") or not target_arch[3:].isdigit():
        return None
    t_cc = int(target_arch[3:])
    t_maj, t_min = t_cc // 10, t_cc % 10
    best_cc: Optional[int] = None
    best_ptx: bool = False
    for entry in build_archs:
        parsed = _parse_cuda_arch_token(entry)
        if parsed is None:
            continue
        cc, is_ptx, is_arch_specific = parsed
        if is_arch_specific:
            if t_cc == cc:
                return None
            continue
        maj, mn = cc // 10, cc % 10
        matched_ptx = is_ptx and t_cc >= cc
        matched_bin = (not is_ptx) and maj == t_maj and t_min >= mn
        if matched_ptx or matched_bin:
            if best_cc is None or cc > best_cc or (cc == best_cc and matched_ptx and not best_ptx):
                best_cc = cc
                best_ptx = matched_ptx
    if best_cc is None:
        return None
    return f"runs via sm_{best_cc}+PTX" if best_ptx else f"runs via sm_{best_cc} binary"


#: A twin's answer that the plan asked of it installs the OTHER branch (`resolve_runtime_plan` then asks that twin).
#: The Triton twin gives it for a PyTorch target: the validated torch release is the PyTorch branch's, never named on
#: the Triton side.
OTHER_BRANCH = "other_branch"
_TWIN_MODE = {"triton": "triton", "pytorch": "compiled"}


def resolve_runtime_plan(probe: HardwareProbe, matrix: Optional[Dict[str, Any]] = None,
                         requested_branch: Optional[str] = None) -> SetupPlan:
    """The setup plan, by the twin of the branch it installs: the twin of the branch asked for by name answers, else
    (`auto` or none) the twin of the branch this process runs; a twin whose answer is `OTHER_BRANCH` hands the plan to
    the other twin, asked for that branch by name."""
    from neurobrix import branch_door
    requested = (requested_branch or "auto").lower()
    first = requested if requested in _TWIN_MODE else branch_door.side()
    plan = branch_door.module("core.runtime", "setup_resolver",
                              mode=_TWIN_MODE[first]).resolve_runtime_plan(probe, matrix, requested_branch)
    if plan.action != OTHER_BRANCH:
        return plan
    return branch_door.module("core.runtime", "setup_resolver",
                              mode=_TWIN_MODE[plan.target_branch]).resolve_runtime_plan(probe, matrix,
                                                                                        plan.target_branch)
