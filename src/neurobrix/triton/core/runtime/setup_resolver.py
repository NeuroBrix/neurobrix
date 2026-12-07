"""Data-driven PyTorch & Triton runtime build resolver for `neurobrix setup`.

ZERO HARDCODE / ZERO SILENT FALLBACK:
- Every compatibility fact lives in `src/neurobrix/config/runtime_matrix.yml`.
- The validated PyTorch release is read from one source (`pytorch/torch_version.py::VALIDATED_TORCH`).
- Hardware detection uses in-process OS/driver probes (no subprocesses) and caches by environment.
"""
from __future__ import annotations
import sys
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from neurobrix.pytorch.torch_version import VALIDATED_TORCH
from neurobrix.core.runtime.command_line import printable
from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe, INTEL_MAC_REFUSAL_REASON, SetupPlan, TRITON_NEEDS_A_DEVICE, TRITON_NEEDS_A_DEVICE_REMEDY, cuda_driver_floor, desired_backend_for, parse_ver, prerelease_python_refusal, select_primary_device, accelerators, cuda_arch_runnable, is_intel_mac, load_runtime_matrix, provision_remedy, python_not_used_line  # this file's pure names: one object, shared state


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

def _prerelease_targets(probe: HardwareProbe, primary: DetectedDevice, target_branch: str, mat: Dict[str, Any]) -> List[str]:
    """The minors a pre-release interpreter is replaced by: its own minor on the Triton branch; on the PyTorch branch
    the minors a validated torch build covers on this machine (`_covering_pythons`), narrowed to the running minor
    when it is one of them."""
    if target_branch == "triton":
        return [probe.python_version]
    covering = _covering_pythons(probe, primary, desired_backend_for(primary), mat)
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
            floor = cuda_driver_floor(mat, b["cuda_version"], probe.os_name)
            if parse_ver(primary.driver_version or "0") < floor:
                driver_floors.append((b["cuda_version"], ".".join(map(str, floor))))
                continue
        candidates.append(b)
    return candidates, driver_floors, arch_seen, os_seen


def _supported_pythons(mat: Dict[str, Any], desired_backend: str) -> List[str]:
    """The Python versions the validated torch builds of `desired_backend` cover (the runtime matrix), ascending."""
    return sorted(
        {v for b in mat["pytorch_builds"] if b["release"] == VALIDATED_TORCH and b["backend"] == desired_backend for v in b.get("python_versions", [])},
        key=parse_ver,
    )


def _covering_pythons(probe: HardwareProbe, primary: DetectedDevice, desired_backend: str, mat: Dict[str, Any]) -> List[str]:
    """The Python versions a validated torch build covers on THIS machine (its device, OS and architecture, its
    driver): `_filter_pytorch_candidates` with every condition but the Python, ascending. What setup provisions from,
    so the provisioned Python always plans an install here."""
    return [v for v in _supported_pythons(mat, desired_backend)
            if _filter_pytorch_candidates(replace(probe, python_version=v), primary, desired_backend, mat)[0]]


def _refuse_pytorch_plan(probe: HardwareProbe, primary: DetectedDevice, hw_summary: str, default_branch: str, desired_backend: str, driver_floors: List[Tuple[str, str]], arch_seen: bool, os_seen: bool, mat: Dict[str, Any]) -> SetupPlan:
    if desired_backend == "cuda" and driver_floors:
        min_floor = min(driver_floors, key=lambda x: parse_ver(x[1]))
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
    primary = select_primary_device(tuple(devices)) if devices else DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    hw_summary = f"{primary.name} ({primary.arch}), driver {primary.driver_version}" if primary.driver_version else f"{primary.name} ({primary.arch})"
    prerelease = prerelease_python_refusal(probe, target_branch, default_branch, hw_summary,
                                            _prerelease_targets(probe, primary, target_branch, mat))
    if prerelease is not None:
        return prerelease
    if target_branch == "triton":
        return _resolve_triton_plan(probe, primary, hw_summary, default_branch, mat)
    desired_backend = desired_backend_for(primary)
    candidates, driver_floors, arch_seen, os_seen = _filter_pytorch_candidates(probe, primary, desired_backend, mat)
    if not candidates:
        return _refuse_pytorch_plan(probe, primary, hw_summary, default_branch, desired_backend, driver_floors, arch_seen, os_seen, mat)
    best = max(candidates, key=lambda b: (parse_ver(b["release"]), parse_ver(b.get("cuda_version") or b.get("rocm_version") or "0")))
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
