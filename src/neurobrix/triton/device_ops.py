"""The Triton branch's readings of its device, through the NBX allocator (no torch, R33).

The engine-neutral device helpers (`core/device_utils.py`) take the branch that owns the device: the ATen branch when
torch is loaded, this module otherwise. A PyTorch run never imports it, so no nbxtensor reaches it (R34).
"""
from __future__ import annotations

from typing import Any

from nbxtensor import device as _nbx_device
from nbxtensor import memory as _nbx_memory
from nbxtensor import tuning as _nbx_tuning


def drain_current() -> None:
    """Wait for the work queued on the runtime's current card, when the process sees any (the commands' timed runs)."""
    if _nbx_device.count() > 0:
        _nbx_device.drain()


def drain(idx: int) -> None:
    """Synchronize device `idx` via the NBX device runtime."""
    _nbx_device.drain(idx)


def release_cached() -> None:
    """Release cached device memory back to the NBX allocator."""
    _nbx_memory.release_cached()


def release_weights(weights_dict: dict[str, Any]) -> bool:
    """Drop NBX weight caches when the library holds `weights_dict`."""
    return bool(_nbx_memory.release_weights(weights_dict))


def selected_metal_backend_module() -> tuple[str, Any] | None:
    """Return `(backend_name, module)` for Apple Silicon Metal, or None outside Apple Silicon."""
    mb = _nbx_device.metal_backend()
    if not mb.is_apple_silicon():
        return None
    name = mb.selected_metal_backend()
    return name, mb.backend_module(name)


def arch_fingerprint() -> str | None:
    """Return the hardware architecture fingerprint from `nbxtensor.tuning`."""
    return _nbx_tuning.arch_fingerprint()


def memory_stats(idx: int) -> dict[str, float]:
    """allocated/reserved/total/free MB of card `idx`: the allocator's live bytes and the driver's free/total."""
    free_b, total_b = _nbx_device.mem_info(idx)
    allocated = _nbx_memory.bytes_in_use(idx) / (1024 * 1024)
    total = total_b / (1024 * 1024)
    free = free_b / (1024 * 1024)
    return {
        "allocated_mb": round(allocated, 1),
        "reserved_mb": round(total - free, 1),
        "total_mb": round(total, 1),
        "free_mb": round(free, 1),
    }
