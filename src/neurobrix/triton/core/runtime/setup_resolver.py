"""Data-driven PyTorch & Triton runtime build resolver for `neurobrix setup`.

ZERO HARDCODE / ZERO SILENT FALLBACK:
- Every compatibility fact lives in `src/neurobrix/config/runtime_matrix.yml`.
- A plan for the PyTorch branch is the PyTorch twin's: this one answers `OTHER_BRANCH` and names no external tensor library release.
- Hardware detection uses in-process OS/driver probes (no subprocesses) and caches by environment.
"""
from __future__ import annotations
import sys
from typing import Any, Dict, List, Optional
from neurobrix.core.runtime.command_line import printable
from neurobrix.core.runtime.setup_resolver import accelerators, DetectedDevice, HardwareProbe, INTEL_MAC_REFUSAL_REASON, is_intel_mac, load_runtime_matrix, OTHER_BRANCH, prerelease_python_refusal, provision_remedy, python_not_used_line, select_primary_device, SetupPlan, TRITON_NEEDS_A_DEVICE, TRITON_NEEDS_A_DEVICE_REMEDY  # this file's pure names: one object, shared state


def _metal_python_refusal(probe: HardwareProbe, default_branch: str, hw_summary: str) -> Optional[SetupPlan]:
    """The plan's refusal when the probe's Python has no PUBLISHED Metal wheels, the refusal `install-metal` itself
    gives; None when it is covered. The covered tags are read through the library
    (`nbxtensor.device.install_metal().published_tags`: its table AND each wheel's download address, asked live),
    never written here. A publication the library cannot read is a machine-scope refusal: no Python can be judged,
    so none is provisioned."""
    from nbxtensor.device import install_metal as _install_metal
    _im = _install_metal()
    MetalReleaseUnreadable, published_tags = _im.MetalReleaseUnreadable, _im.published_tags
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

def _prerelease_targets(probe: HardwareProbe) -> List[str]:
    """The minors a pre-release interpreter is replaced by on the Triton branch: its own minor."""
    return [probe.python_version]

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
    if target_branch != "triton":
        # the PyTorch branch's plan is its twin's (`resolve_runtime_plan` of the common resolver asks it): the
        # validated the vendor reference release is that branch's, never named here
        return SetupPlan(default_branch=default_branch, target_branch=target_branch, action=OTHER_BRANCH,
                         hardware_summary="", summary_line="")       # never shown: the other twin's plan replaces it
    primary = select_primary_device(tuple(devices)) if devices else DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
    hw_summary = f"{primary.name} ({primary.arch}), driver {primary.driver_version}" if primary.driver_version else f"{primary.name} ({primary.arch})"
    prerelease = prerelease_python_refusal(probe, target_branch, default_branch, hw_summary,
                                            _prerelease_targets(probe))
    if prerelease is not None:
        return prerelease
    return _resolve_triton_plan(probe, primary, hw_summary, default_branch, mat)
