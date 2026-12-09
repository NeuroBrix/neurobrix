"""PyTorch-branch device helpers (torch only, zero nbxtensor, R34)."""
from __future__ import annotations

import subprocess

import torch

from neurobrix.core.device_utils import device_arch_string


def arch_fingerprint() -> str | None:
    """Return the `<backend>-<arch>` fingerprint matching `nbxtensor.tuning.arch_fingerprint`."""
    if torch.cuda.is_available():
        if getattr(torch.version, "hip", None):
            arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).split(":", 1)[0]
            return f"hip-{arch}" if arch else None
        major, minor = torch.cuda.get_device_capability(0)
        return f"cuda-{major}{minor}"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        try:
            brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return f"metal-{device_arch_string(brand)}" if brand else None
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return f"xpu-{device_arch_string(xpu.get_device_name(0))}"
    return None
