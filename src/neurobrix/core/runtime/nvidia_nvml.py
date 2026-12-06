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


# ---------------------------------------------------------------------------------------------------------------------
# What a process holds on one card, as NVIDIA's driver attributes it — the PyTorch Prism's reading of its own runtime's
# context (`pytorch/torch_device_memory.runtime_context`); the Triton twin reads the same accounting through its
# library. The card is named by its PCI bus id ("0000:3b:00.0"): NVML numbers the physical cards, a runtime the
# visible ones, and the bus id is the one name both give.
# ---------------------------------------------------------------------------------------------------------------------
#: NVML's "not available" (all bits set): a driver that does not attribute memory to a process (Windows WDDM, a
#: container without the host's pid namespace) — no reading, never a guess
_NVML_VALUE_NOT_AVAILABLE = (1 << 64) - 1
#: NVML_ERROR_INSUFFICIENT_SIZE: the process list is longer than the buffer; the count is set
_NVML_ERROR_INSUFFICIENT_SIZE = 7


class _ProcessInfo(ctypes.Structure):
    """nvmlProcessInfo_t (the _v3 queries' row)."""
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class _MemoryInfo(ctypes.Structure):
    """nvmlMemory_t."""
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _read_by_bus(pci_bus_id: str, read: Callable[[Any, Any], Any]) -> Any:
    """`read(nvml, handle)` for the NVIDIA GPU at `pci_bus_id`; None when NVML is absent (no NVIDIA driver) or knows no
    GPU at that bus id — a measure that cannot be taken answers None, its caller refuses or skips by name. An NVML that
    is there and cannot start raises NvidiaProbeFailed with its status (`with_nvml`): a broken driver is named, never
    read as a card without a figure."""
    def on_card(nvml: Any) -> Any:
        handle = ctypes.c_ssize_t(0)
        if nvml.nvmlDeviceGetHandleByPciBusId_v2(str(pci_bus_id).encode("ascii"), ctypes.byref(handle)) != 0:
            return None
        return read(nvml, handle)
    return with_nvml(on_card, None)


def process_held_bytes(pci_bus_id: str, pid: int) -> "int | None":
    """The bytes NVML attributes to process `pid` on the NVIDIA GPU at `pci_bus_id`: 0 when the process holds no context
    there; None when NVML gives no per-process figure (absent, refused, NVML_VALUE_NOT_AVAILABLE); an NVML that cannot
    start raises NvidiaProbeFailed (`_read_by_bus`)."""
    def read(nvml: Any, handle: Any) -> "int | None":
        count = ctypes.c_uint(0)
        status = nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), None)
        if status not in (0, _NVML_ERROR_INSUFFICIENT_SIZE):
            return None
        room = count.value + 8                                  # processes starting meanwhile
        rows = (_ProcessInfo * room)()
        count = ctypes.c_uint(room)
        if nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), rows) != 0:
            return None
        for row in rows[:count.value]:
            if row.pid == int(pid):
                used = int(row.usedGpuMemory)
                return None if used >= _NVML_VALUE_NOT_AVAILABLE else used
        return 0
    return _read_by_bus(pci_bus_id, read)


def device_used_bytes(pci_bus_id: str) -> "int | None":
    """The memory in use on the NVIDIA GPU at `pci_bus_id`, every process together (nvmlDeviceGetMemoryInfo); None when
    NVML cannot say; an NVML that cannot start raises NvidiaProbeFailed (`_read_by_bus`)."""
    def read(nvml: Any, handle: Any) -> "int | None":
        info = _MemoryInfo()
        return None if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)) != 0 else int(info.used)
    return _read_by_bus(pci_bus_id, read)
