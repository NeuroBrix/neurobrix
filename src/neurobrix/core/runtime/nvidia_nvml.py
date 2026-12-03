"""NVIDIA's management library (NVML) as the engine reads it, with no GPU runtime initialised: setup's probe lists the
cards through it (setup_resolver._probe_nvidia_nvml) and, when the device mask names a card by UUID, both setup and
the Prism twins read the cards' identifiers through it (`nvidia_identifiers`), the one reader of them. It imports
nothing from either engine branch, so both import it."""
from __future__ import annotations

import ctypes
import os
from typing import Any, Callable, Dict, List, Tuple

#: NVML's status for "no NVIDIA driver loaded": a machine without an NVIDIA GPU, not a failure
NVML_ERROR_DRIVER_NOT_LOADED = 9


class NvidiaProbeFailed(RuntimeError):
    """NVML is installed and its driver loaded, but it could not say which GPUs this machine has (a status other than
    success): a failed probe, never read as "no GPU" (that would choose the CPU path in silence)."""


def with_nvml(read: Callable[[Any], Any], default: Any) -> Any:
    """`read(nvml)` with NVML started, and shut down after. No NVML library, or NVML's NVML_ERROR_DRIVER_NOT_LOADED:
    `default` (a machine without an NVIDIA driver). Any other failure to start raises NvidiaProbeFailed by name."""
    lib_names = ("nvml.dll",) if os.name == "nt" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
    nvml = None
    for lib in lib_names:
        try:
            nvml = ctypes.CDLL(lib)
            break
        except OSError:
            continue
    if nvml is None:
        return default
    status = nvml.nvmlInit_v2()
    if status == NVML_ERROR_DRIVER_NOT_LOADED:
        return default
    if status != 0:
        raise NvidiaProbeFailed(f"NVML could not start (nvmlInit_v2 status {status}): which NVIDIA GPUs this machine "
                                f"has is unknown; check the NVIDIA driver (nvidia-smi)")
    try:
        return read(nvml)
    finally:
        nvml.nvmlShutdown()


def nvml_handles(nvml: Any) -> List[Any]:
    """Every NVIDIA GPU's NVML handle, in NVML's order; a count or a device NVML cannot open raises by name."""
    count = ctypes.c_uint(0)
    status = nvml.nvmlDeviceGetCount_v2(ctypes.byref(count))
    if status != 0:
        raise NvidiaProbeFailed(f"NVML could not count the NVIDIA GPUs (nvmlDeviceGetCount_v2 status {status})")
    handles = []
    for idx in range(count.value):
        handle = ctypes.c_ssize_t(0)
        status = nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle))
        if status != 0:
            raise NvidiaProbeFailed(f"NVML could not open NVIDIA GPU {idx} (nvmlDeviceGetHandleByIndex_v2 status {status})")
        handles.append(handle)
    return handles


#: NVML statuses that mean "this GPU has no MIG instances to list" (not supported / no instance in that slot)
_NVML_ERROR_NOT_SUPPORTED, _NVML_ERROR_NOT_FOUND = 3, 6


def _nvml_uuid(nvml: Any, handle: Any, what: str) -> str:
    buf = (ctypes.c_ubyte * 96)()
    status = nvml.nvmlDeviceGetUUID(handle, buf, 96)
    if status != 0:
        raise NvidiaProbeFailed(f"NVML could not read {what}'s UUID (nvmlDeviceGetUUID status {status})")
    return bytes(buf).split(b"\x00", 1)[0].decode("ascii", "ignore")


def nvidia_identifiers() -> Dict[int, Tuple[str, ...]]:
    """Each NVIDIA GPU's identifiers, by NVML index: its `GPU-` UUID, then the `MIG-` UUIDs of its MIG instances (none
    on a GPU without MIG). Read only when the device mask names a UUID (device_visibility.names_a_uuid): by
    setup's probe and by both Prism twins, the one reader of them."""
    def read(nvml: Any) -> Dict[int, Tuple[str, ...]]:
        out: Dict[int, Tuple[str, ...]] = {}
        for idx, handle in enumerate(nvml_handles(nvml)):
            idents = [_nvml_uuid(nvml, handle, f"NVIDIA GPU {idx}")]
            slots = ctypes.c_uint(0)
            status = nvml.nvmlDeviceGetMaxMigDeviceCount(handle, ctypes.byref(slots))
            if status not in (0, _NVML_ERROR_NOT_SUPPORTED):
                raise NvidiaProbeFailed(f"NVML could not count NVIDIA GPU {idx}'s MIG instances (status {status})")
            for slot in range(slots.value if status == 0 else 0):
                mig = ctypes.c_ssize_t(0)
                status = nvml.nvmlDeviceGetMigDeviceHandleByIndex(handle, slot, ctypes.byref(mig))
                if status == _NVML_ERROR_NOT_FOUND:
                    continue
                if status != 0:
                    raise NvidiaProbeFailed(f"NVML could not open MIG instance {slot} of NVIDIA GPU {idx} (status {status})")
                idents.append(_nvml_uuid(nvml, mig, f"MIG instance {slot} of NVIDIA GPU {idx}"))
            out[idx] = tuple(idents)
        return out
    return with_nvml(read, {})
