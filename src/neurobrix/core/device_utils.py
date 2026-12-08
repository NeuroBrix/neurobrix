"""
Device utilities — unified abstraction for CUDA, MPS, XPU, CPU.

ZERO HARDCODE: All device operations dispatch based on device.type.
ZERO FALLBACK: If a device op fails, it crashes. No silent degradation.

Usage:
    from neurobrix.core.device_utils import device_sync, device_empty_cache, device_seed

    device_sync(device)          # Waits for async ops to complete
    device_empty_cache(device)   # Frees unused cached memory
    device_seed(device, seed)    # Sets RNG seed for GPU
    device_memory_stats(device)  # Returns allocated/reserved/total MB
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from neurobrix.core.runtime.tensor_compat import aten
from neurobrix import branch_door


# R33: this module imports no torch and calls none. The device belongs to
# whichever engine runs in this process — the ATen branch when it is loaded
# (its caching allocator holds the memory, its RNG seeds the draws), the NBX
# allocator otherwise (a --triton process never loads torch). Every entry
# asks ``aten()``: the ATen branch's path is the PyTorch branch's own
# (``pytorch/core/device_utils.py``, through the branch door); the Triton
# branch's calls import nbxtensor (and ``neurobrix.triton.device_ops``) only
# on that side (R34: a PyTorch run imports no nbxtensor).


def device_arch_string(model: Optional[str]) -> str:
    """The arch string of a device's model name: lowercased, spaces hyphenated ("Apple M4 Pro" -> "apple-m4-pro"),
    the string the vendor chip files and the census tables are keyed by."""
    return str(model or "").strip().lower().replace(" ", "-")


#: Device prefixes naming an accelerator (never "cpu" or compound placements).
ACCELERATOR_PREFIXES = frozenset({"cuda", "hip", "xpu", "mps", "tt", "musa", "npu"})


def accelerator_index(device) -> Optional[int]:
    """Ordinal of the accelerator ``device`` names, or None for host/compound placements."""
    if device is None:
        return None
    text = str(device)
    if ":" not in text:
        return 0 if text in ACCELERATOR_PREFIXES else None
    prefix, idx = text.split(":", 1)
    if prefix not in ACCELERATOR_PREFIXES:
        return None
    return int(idx) if idx.isdigit() else 0


def _parse_device(device) -> Tuple[str, int]:
    """("cuda", 2) from "cuda:2" / "cuda" / a device object with .type/.index."""
    if isinstance(device, str):
        kind, _, idx = device.partition(":")
        return kind, int(idx) if idx else 0
    kind = getattr(device, "type", str(device))
    idx = getattr(device, "index", None)
    return kind, int(idx) if idx is not None else 0


def _aten_side():
    """The PyTorch branch's device helpers (`pytorch/core/device_utils.py`): each entry below hands a device the ATen
    branch owns (torch loaded in this process, `aten()`) to its torch path there, the device's kind parsed here."""
    return branch_door.module("core", "device_utils", mode="compiled")


def device_sync(device: Optional[str] = None) -> None:
    """
    Synchronize device — wait for all async operations to complete.
    Used for timing accuracy at execution boundaries.
    NOT in the compute hot path.
    """
    if device is None:
        return
    kind, idx = _parse_device(device)
    if aten() is not None:
        _aten_side().sync(device, kind)
        return
    if kind == "cuda":
        _nbx_device = branch_door.library("nbxtensor", "device")      # the Triton branch only (R34)
        _nbx_device.drain(idx)


def plan_devices(plan) -> list:
    """The accelerator devices a plan names: each component's devices and the cards holding its experts — the only
    devices a run may touch (rule 1). A device-less synchronize lands on the runtime's CURRENT device, card 0 in a
    fresh process, and creates a context there though the plan names another card (306 MB on a V100, 2026-11-10)."""
    out = []
    for alloc in (getattr(plan, "components", None) or {}).values():
        for d in list(getattr(alloc, "devices", None) or []) + list(getattr(alloc, "expert_cards", None) or {}):
            d = str(d).split(":", 1)[1] if str(d).startswith("zero3:") else str(d)
            if not d.startswith("cpu") and d not in out:
                out.append(d)
    return out


def sync_plan(plan) -> None:
    """Wait for the work queued on every device the plan names — never on a device it does not."""
    for d in plan_devices(plan):
        device_sync(d)


def device_empty_cache(device: Optional[str] = None) -> None:
    """
    Release unused cached memory on device.
    Called at phase transitions (component unload, flow boundaries).
    """
    if device is None:
        return
    kind, idx = _parse_device(device)
    if aten() is not None:
        _aten_side().empty_cache(kind)
        return
    if kind == "cuda":
        _nbx_memory = branch_door.library("nbxtensor", "memory")      # the Triton branch only (R34)
        _nbx_memory.empty_cache_pool()


def device_seed(device: Optional[str], seed: int) -> None:
    """
    Set RNG seed on device for reproducibility (the ATen branch's RNG).
    Always sets CPU seed. Additionally sets GPU seed if device is GPU.
    The Triton branch seeds its own streams from the same data-driven
    seed (``rng_stream.set_run_seed`` in its flows); nothing to do here.
    """
    if aten() is None:
        return
    _aten_side().seed(None if device is None else _parse_device(device)[0], seed)


def device_memory_stats(device: Optional[str] = None) -> Dict[str, float]:
    """
    Get memory statistics for device in MB.
    Returns dict with: allocated_mb, reserved_mb, total_mb, free_mb.
    """
    empty = {"allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0, "free_mb": 0.0}
    if device is None:
        return empty
    kind, idx = _parse_device(device)
    if aten() is not None:
        return _aten_side().memory_stats(device)
    if kind == "cuda":
        memory_stats = branch_door.library("neurobrix.triton.device_ops", "memory_stats")
        return memory_stats(idx)
    return empty


def device_allocator_figures(device: Optional[str]) -> Dict[str, float]:
    """What the ATen branch's allocator on `device` reports, in MB, under the names it keeps: CUDA `allocated_mb`,
    `reserved_mb`, `peak_allocated_mb`; MPS `allocated_mb`, `driver_mb` (no reserved pool, no peak). Empty where the
    device has no torch allocator (the CPU, a process without torch). The diagnostic lines read only the keys present."""
    if device is None or aten() is None:
        return {}
    return _aten_side().allocator_figures(device, _parse_device(device)[0])


def device_reset_peak(device: Optional[str]) -> Optional[Tuple[int, int]]:
    """Restart the ATen allocator's peak counters on `device`: (device index, the reserved peak in bytes before the
    restart), or None where the allocator keeps no peak (MPS, the CPU, a process without torch)."""
    if device is None or aten() is None:
        return None
    return _aten_side().reset_peak(device, _parse_device(device)[0])


class SampledDevicePeak:
    """The most a device's driver held over a span, for a runtime that keeps NO peak counter: Apple's MPS answers its
    driver's current allocation (`torch.mps.driver_allocated_memory`) and nothing about the past, so the native [Peak] of
    every Metal run read "na" (rule 3: every gate cell writes its peak). A thread reads the driver every `period_s`
    between `start()` and `stop()`; the peak is the largest reading — what the driver held for this process, caches
    included, the same quantity the Triton allocator reports for its own driver (`DeviceAllocator.peak_device_bytes`).
    A runtime that keeps a counter (CUDA's max_memory_reserved) is read directly, never sampled. `cache_read` (MPS: the
    driver less the allocator's live bytes) is kept as `cache_start` and its largest, `cache_peak`."""

    def __init__(self, read, period_s: float = 0.002, cache_read=None):
        import threading
        self._read, self._period, self._cache_read = read, float(period_s), cache_read
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="nbx-device-peak", daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, int(self._read()))
            self.cache_peak = max(self.cache_peak, int(self._cache_read())) if self._cache_read else None
            self._stop.wait(self._period)

    def start(self) -> "SampledDevicePeak":
        self.peak = int(self._read())
        self.cache_start = self.cache_peak = int(self._cache_read()) if self._cache_read else None
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, int(self._read()))
        return self.peak
