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
from neurobrix.pytorch.torch_version import VALIDATED_TORCH
from neurobrix.core.runtime.command_line import printable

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
    platform_name: Optional[str] = None,
) -> bool:
    """Return True when a Windows PyTorch load failure may indicate a missing Microsoft C++ runtime."""
    plat = (platform_name if platform_name is not None else sys.platform).lower()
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


def _python_release(info: Any = None) -> str:
    """The interpreter's full version: "3.11.4" for a released build (releaselevel "final"), "3.11.0rc1" otherwise."""
    v = info or sys.version_info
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


def detect_hardware_fast(force: bool = False, cache_path: Optional[Path] = None) -> HardwareProbe:
    os_name = _normalize_os()
    machine = platform.machine() or "x86_64"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    py_release = _python_release()
    if cache_path is None:
        from neurobrix.core.paths import engine_home
        cache_path = engine_home() / "setup_probe_cache.json"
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


def _select_primary_device(devices: Tuple[DetectedDevice, ...]) -> DetectedDevice:
    if not devices:
        return DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    def _rank(d: DetectedDevice) -> Tuple[int, int]:
        if d.vendor == "nvidia" and d.arch.startswith("sm_") and d.arch[3:].isdigit():
            return (int(d.arch[3:]), d.memory_mb)
        return (0, d.memory_mb)
    return max(devices, key=_rank)


def _cuda_driver_floor(matrix: Dict[str, Any], cuda_version: str, os_name: str) -> Tuple[int, ...]:
    drv_cfg = matrix["nvidia_cuda_drivers"]
    major = cuda_version.split(".")[0]
    compat_floors = drv_cfg.get("minor_version_compat_floors") or {}
    if major in compat_floors:
        floor_str = compat_floors[major].get(os_name)
        if floor_str:
            return _parse_ver(floor_str)
    return _parse_ver(drv_cfg["toolkit_ga_drivers"].get(cuda_version, {}).get(os_name, "999.0"))


def provision_target(covered: Sequence[str]) -> str:
    """The CPython `neurobrix setup` provisions for a Python-scope refusal: the newest of the covered versions."""
    return max(covered, key=_parse_ver)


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


def _metal_python_refusal(probe: HardwareProbe, default_branch: str, hw_summary: str) -> Optional[SetupPlan]:
    """The plan's refusal when the probe's Python has no PUBLISHED Metal wheels, the refusal `install-metal` itself
    gives; None when it is covered. The covered tags are read through the library
    (`nbxtensor.backend.install_metal.published_tags`: its table AND each wheel's download address, asked live),
    never written here. A publication the library cannot read is a machine-scope refusal: no Python can be judged,
    so none is provisioned."""
    from nbxtensor.backend.install_metal import MetalReleaseUnreadable, published_tags
    major, _, minor = probe.python_version.partition(".")
    tag = f"cp{major}{minor}"
    common = dict(default_branch=default_branch, target_branch="triton", action="refused", hardware_summary=hw_summary,
                  backend="metal", expected_arch="apple_silicon")
    try:
        published = published_tags()
    except MetalReleaseUnreadable as exc:
        return SetupPlan(**common, summary_line=f"{hw_summary} -> Triton Metal coverage unreadable",
                         refusal_reason=str(exc), refusal_scope="machine",
                         remedy="Check this machine's access to github.com and run `neurobrix setup` again.")
    if tag in published:
        return None
    covered = [f"{t[2]}.{t[3:]}" for t in published]
    said = ", ".join(covered) or "none yet"
    return SetupPlan(
        **common,
        summary_line=(python_not_used_line(hw_summary, f"Triton Metal unavailable for Python {probe.python_version}",
                                           covered) if covered
                      else f"{hw_summary} -> refused: no Apple GPU wheels of nbxtensor are published yet"),
        refusal_reason=(f"The published Apple GPU wheels of nbxtensor cover Python {said}; this Python is "
                        f"{probe.python_version} ({tag})."),
        remedy=provision_remedy(covered) if covered else None,
        refusal_scope="python" if covered else "machine", covered_python=tuple(covered),
    )


def _prerelease_python_refusal(probe: HardwareProbe, target_branch: str, default_branch: str, hw_summary: str,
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




def _desired_backend(primary: DetectedDevice) -> str:
    """The torch backend of the machine's primary device."""
    return {"nvidia": "cuda", "amd": "rocm", "intel": "xpu", "apple": "mps", "cpu": "cpu"}.get(primary.vendor, "cpu")

def _prerelease_targets(probe: HardwareProbe, primary: DetectedDevice, target_branch: str, mat: Dict[str, Any]) -> List[str]:
    """The minors a pre-release interpreter is replaced by: its own minor on the Triton branch; on the PyTorch branch
    the minors a validated torch build covers on this machine (`_covering_pythons`), narrowed to the running minor
    when it is one of them."""
    if target_branch == "triton":
        return [probe.python_version]
    covering = _covering_pythons(probe, primary, _desired_backend(primary), mat)
    return [probe.python_version] if probe.python_version in covering else covering

def _resolve_triton_plan(probe: HardwareProbe, primary: DetectedDevice, hw_summary: str, default_branch: str, mat: Dict[str, Any]) -> SetupPlan:
    if probe.os_name == "windows":
        return SetupPlan(
            default_branch=default_branch, target_branch="triton", action="refused",
            hardware_summary=hw_summary, summary_line=f"{hw_summary} -> Triton branch unavailable on Windows",
            refusal_reason="The Triton zero-Torch branch is not supported on Windows.",
            remedy="Run `neurobrix setup --branch pytorch` (the default on Windows).",
        )
    if probe.os_name == "macos" and primary.vendor == "apple":
        uncovered = _metal_python_refusal(probe, default_branch, hw_summary)
        if uncovered is not None:
            return uncovered
        metal = mat["policy"]["triton_macos_metal"]
        cmd = (sys.executable, "-I", "-m", metal["install_module"], *metal["install_args"])
        return SetupPlan(
            default_branch=default_branch, target_branch="triton", action="install_triton_metal",
            hardware_summary=hw_summary, summary_line=f"{hw_summary} -> Triton Metal (`{printable(cmd[2:])}`)",
            backend="metal", install_command=cmd, expected_arch="apple_silicon",
        )
    return SetupPlan(
        default_branch=default_branch, target_branch="triton", action="triton_ready",
        hardware_summary=hw_summary, summary_line=f"{hw_summary} -> Triton zero-Torch branch ready (no PyTorch install needed)",
        backend="triton", expected_arch=primary.arch,
    )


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


def _filter_pytorch_candidates(probe: HardwareProbe, primary: DetectedDevice, desired_backend: str, mat: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], bool, bool]:
    candidates: List[Dict[str, Any]] = []
    driver_floors: List[Tuple[str, str]] = []
    arch_seen, os_seen = False, False
    for b in mat["pytorch_builds"]:
        if b["backend"] != desired_backend or b["release"] != VALIDATED_TORCH:
            continue
        if desired_backend == "cuda" and not cuda_arch_runnable(primary.arch, b.get("architectures", [])):
            continue
        if desired_backend == "rocm" and primary.arch not in b.get("architectures", []):
            continue
        arch_seen = True
        if probe.os_arch not in b.get("os_arches", []):
            continue
        os_seen = True
        if probe.python_version not in b.get("python_versions", []):
            continue
        if desired_backend == "cuda":
            floor = _cuda_driver_floor(mat, b["cuda_version"], probe.os_name)
            if _parse_ver(primary.driver_version or "0") < floor:
                driver_floors.append((b["cuda_version"], ".".join(map(str, floor))))
                continue
        candidates.append(b)
    return candidates, driver_floors, arch_seen, os_seen


def _supported_pythons(mat: Dict[str, Any], desired_backend: str) -> List[str]:
    """The Python versions the validated torch builds of `desired_backend` cover (the runtime matrix), ascending."""
    return sorted(
        {v for b in mat["pytorch_builds"] if b["release"] == VALIDATED_TORCH and b["backend"] == desired_backend for v in b.get("python_versions", [])},
        key=_parse_ver,
    )


def _covering_pythons(probe: HardwareProbe, primary: DetectedDevice, desired_backend: str, mat: Dict[str, Any]) -> List[str]:
    """The Python versions a validated torch build covers on THIS machine (its device, OS and architecture, its
    driver): `_filter_pytorch_candidates` with every condition but the Python, ascending. What setup provisions from,
    so the provisioned Python always plans an install here."""
    return [v for v in _supported_pythons(mat, desired_backend)
            if _filter_pytorch_candidates(replace(probe, python_version=v), primary, desired_backend, mat)[0]]


def _supported_python_summary(mat: Dict[str, Any], desired_backend: str) -> str:
    vers = _supported_pythons(mat, desired_backend)
    return ", ".join(vers) if vers else "a supported Python version"


def _refuse_pytorch_plan(probe: HardwareProbe, primary: DetectedDevice, hw_summary: str, default_branch: str, desired_backend: str, driver_floors: List[Tuple[str, str]], arch_seen: bool, os_seen: bool, mat: Dict[str, Any]) -> SetupPlan:
    if desired_backend == "cuda" and driver_floors:
        min_floor = min(driver_floors, key=lambda x: _parse_ver(x[1]))
        reason = f"NVIDIA driver {primary.driver_version or 'unknown'} on {probe.os_name} is too old for every torch {VALIDATED_TORCH} CUDA build covering {primary.arch}."
        remedy = f"Update the NVIDIA driver to >= {min_floor[1]} (for CUDA {min_floor[0]})."
    elif desired_backend == "rocm" and probe.os_name == "windows":
        reason = f"Official torch {VALIDATED_TORCH} ROCm wheels are Linux-only; no Windows ROCm wheel exists for {primary.arch}."
        remedy = mat.get("policy", {}).get("rocm_windows_note") or "Run on Linux with ROCm."
    elif not arch_seen:
        reason = f"GPU architecture {primary.arch} ({primary.name}) is not supported by validated torch {VALIDATED_TORCH}."
        remedy = "Use a supported GPU architecture or run explicitly in CPU mode."
    elif not os_seen:
        reason = f"No official torch {VALIDATED_TORCH} {desired_backend} wheel exists for platform {probe.os_arch} ({primary.arch})."
        remedy = "Check supported OS/architecture combinations in runtime_matrix.yml."
    else:
        reason = f"No torch {VALIDATED_TORCH} {desired_backend} wheel matches {primary.arch} on {probe.os_arch} with Python {probe.python_version}."
        covered = _covering_pythons(probe, primary, desired_backend, mat)
        remedy = (provision_remedy(covered) if covered else
                  "No Python has a validated torch build for this machine: check runtime_matrix.yml.")
        return SetupPlan(
            default_branch=default_branch, target_branch="pytorch", action="refused", hardware_summary=hw_summary,
            summary_line=(python_not_used_line(hw_summary, reason, covered) if covered
                          else f"{hw_summary} -> refused ({reason})"),
            backend=desired_backend, expected_arch=primary.arch, refusal_reason=reason, remedy=remedy,
            refusal_scope="python" if covered else "machine", covered_python=tuple(covered),
        )
    return SetupPlan(
        default_branch=default_branch, target_branch="pytorch", action="refused",
        hardware_summary=hw_summary, summary_line=f"{hw_summary} -> refused ({reason})",
        backend=desired_backend, expected_arch=primary.arch, refusal_reason=reason, remedy=remedy,
        refusal_scope="machine",
    )


def resolve_runtime_plan(probe: HardwareProbe, matrix: Optional[Dict[str, Any]] = None, requested_branch: Optional[str] = None) -> SetupPlan:
    mat = matrix if matrix is not None else load_runtime_matrix()
    default_branch = mat["policy"]["default_branch_by_os"].get(probe.os_name, "triton")
    target_branch = default_branch if (requested_branch or default_branch).lower() == "auto" else (requested_branch or default_branch).lower()
    if is_intel_mac(probe.os_name, probe.machine):
        hw_label = f"CPU ({probe.machine})"
        return SetupPlan(
            default_branch=default_branch, target_branch=target_branch, action="refused",
            hardware_summary=hw_label, summary_line=hw_label,
            refusal_reason=INTEL_MAC_REFUSAL_REASON,
        )
    devices = accelerators(probe)
    requested = (requested_branch or "auto").lower()
    if not devices:
        # CPU only: the Triton branch computes on a device, so the default is the PyTorch branch with the matrix's CPU
        # build (setup installs it) and an explicit Triton request stops by name
        cpu_label = "CPU (cpu)"
        if requested == "triton":
            return SetupPlan(
                default_branch=default_branch, target_branch="triton", action="refused",
                hardware_summary=cpu_label, summary_line=f"{cpu_label} -> Triton engine unavailable without a GPU",
                refusal_reason=TRITON_NEEDS_A_DEVICE, remedy=TRITON_NEEDS_A_DEVICE_REMEDY,
            )
        if requested == "auto":
            target_branch = "pytorch"
    primary = _select_primary_device(tuple(devices)) if devices else DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    hw_summary = f"{primary.name} ({primary.arch}), driver {primary.driver_version}" if primary.driver_version else f"{primary.name} ({primary.arch})"
    prerelease = _prerelease_python_refusal(probe, target_branch, default_branch, hw_summary,
                                            _prerelease_targets(probe, primary, target_branch, mat))
    if prerelease is not None:
        return prerelease
    if target_branch == "triton":
        return _resolve_triton_plan(probe, primary, hw_summary, default_branch, mat)
    desired_backend = _desired_backend(primary)
    candidates, driver_floors, arch_seen, os_seen = _filter_pytorch_candidates(probe, primary, desired_backend, mat)
    if not candidates:
        return _refuse_pytorch_plan(probe, primary, hw_summary, default_branch, desired_backend, driver_floors, arch_seen, os_seen, mat)
    best = max(candidates, key=lambda b: (_parse_ver(b["release"]), _parse_ver(b.get("cuda_version") or b.get("rocm_version") or "0")))
    rel, tag, idx_url = best["release"], best["build_tag"], best["index_url"]
    pip_spec = f"torch=={rel}" if tag == "mps" else f"torch=={rel}+{tag}"
    summary = f"{hw_summary} -> torch {rel} (MPS) from {idx_url}" if tag == "mps" else f"{hw_summary} -> torch {rel}+{tag} from {idx_url}"
    return SetupPlan(
        default_branch=default_branch, target_branch="pytorch", action="install_pytorch",
        hardware_summary=hw_summary, summary_line=summary, torch_version=rel, build_tag=tag,
        backend=desired_backend, index_url=idx_url, pip_spec=pip_spec,
        install_command=(sys.executable, "-I", "-m", "pip", "install", pip_spec, "--index-url", idx_url),
        expected_arch=primary.arch,
    )
