"""The Triton branch's readings of its device, through the NBX allocator (no external tensor library, R33).

The engine-neutral device helpers (`core/device_utils.py`) take the branch that owns the device: the ATen branch when
the vendor reference is loaded, this module otherwise. A PyTorch run never imports it, so no nbxtensor reaches it (R34).
"""
from __future__ import annotations

from typing import Dict

from nbxtensor import device as _nbx_device, memory as _nbx_memory


def drain_current() -> None:
    """Wait for the work queued on the runtime's current card, when the process sees any (the commands' timed runs)."""
    if _nbx_device.count() > 0:
        _nbx_device.drain()


def memory_stats(idx: int) -> Dict[str, float]:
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
