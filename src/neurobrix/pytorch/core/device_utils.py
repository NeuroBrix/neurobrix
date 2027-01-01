"""The PyTorch branch's device helpers: what torch's runtime answers about a device - wait for its queue, give its
cached memory back, seed its generator, read its allocator's figures, restart its peak counter - and the helpers only
the PyTorch branch uses (`device_multinomial`, `sampled_device_peak`, and a device out-of-memory's figures:
`oom_figures`, `graph_pool_bytes`, `tensor_bytes_on`).

Contract. The engine-neutral entries of `core/device_utils.py` keep the parsing of a device and the Triton branch's
path; when the ATen branch owns the device they hand it here with the device's kind already parsed ("cuda", "mps",
...): `sync`, `empty_cache`, `seed`, `memory_stats`, `allocator_figures`, `reset_peak`. Each does what the common
entry's torch path did, byte for byte. A kind torch keeps no state for (the CPU, XPU) is a no-op or an empty answer,
never a guess.

torch is imported inside each function: the module is importable where the Triton engine's proof forbids torch
(the PyTorch strategies that import the common entries are themselves proven torch-free at import).
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, Optional, Tuple


def sync(device, kind: str) -> None:
    """Wait for the work torch queued on `device`: CUDA synchronizes that card, MPS its queue; the CPU and XPU run
    synchronously (nothing to wait for)."""
    import torch
    if kind == "cuda":
        torch.cuda.synchronize(torch.device(device))
    elif kind == "mps":
        torch.mps.synchronize()


def empty_cache(kind: str) -> None:
    """Give torch's cached, unused device memory back to the driver (CUDA, MPS); the CPU keeps no cache."""
    import torch
    if kind == "cuda":
        torch.cuda.empty_cache()
    elif kind == "mps":
        torch.mps.empty_cache()


def seed(kind: Optional[str], value: int) -> None:
    """Seed torch's generators with `value`: the CPU's always, and the device's when `kind` names CUDA or MPS
    (`kind` None: no device given, the CPU's alone)."""
    import torch
    torch.manual_seed(value)
    if kind == "cuda":
        torch.cuda.manual_seed_all(value)
    elif kind == "mps":
        torch.mps.manual_seed(value)


def memory_stats(device) -> Dict[str, float]:
    """allocated_mb / reserved_mb / total_mb / free_mb of `device` as torch's allocator reports them (MPS: the
    driver's allocation stands for reserved, the recommended ceiling for total); zeros for the CPU."""
    import torch
    d = torch.device(device)
    if d.type == "cuda":
        idx = d.index or 0
        allocated = torch.cuda.memory_allocated(idx) / (1024 * 1024)
        reserved = torch.cuda.memory_reserved(idx) / (1024 * 1024)
        total = torch.cuda.get_device_properties(idx).total_memory / (1024 * 1024)
        return {"allocated_mb": round(allocated, 1), "reserved_mb": round(reserved, 1),
                "total_mb": round(total, 1), "free_mb": round(total - reserved, 1)}
    if d.type == "mps":
        allocated = torch.mps.current_allocated_memory() / (1024 * 1024)
        driver = torch.mps.driver_allocated_memory() / (1024 * 1024)      # allocator overhead included
        recommended = torch.mps.recommended_max_memory() / (1024 * 1024)
        return {"allocated_mb": round(allocated, 1), "reserved_mb": round(driver, 1),
                "total_mb": round(recommended, 1), "free_mb": round(recommended - driver, 1)}
    return {"allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0, "free_mb": 0.0}


def allocator_figures(device, kind: str) -> Dict[str, float]:
    """What torch's allocator on `device` reports, in MB, under the names it keeps: CUDA `allocated_mb`,
    `reserved_mb`, `peak_allocated_mb`; MPS `allocated_mb`, `driver_mb` (no reserved pool, no peak); empty elsewhere."""
    import torch
    mb = 1024 * 1024
    if kind == "cuda" and torch.cuda.is_available():
        idx = torch.device(device).index
        idx = torch.cuda.current_device() if idx is None else idx
        return {"allocated_mb": torch.cuda.memory_allocated(idx) / mb,
                "reserved_mb": torch.cuda.memory_reserved(idx) / mb,
                "peak_allocated_mb": torch.cuda.max_memory_allocated(idx) / mb}
    if kind == "mps" and hasattr(torch, "mps"):
        return {"allocated_mb": torch.mps.current_allocated_memory() / mb,
                "driver_mb": torch.mps.driver_allocated_memory() / mb}
    return {}


def reset_peak(device, kind: str) -> Optional[Tuple[int, int]]:
    """Restart torch's peak counters on a CUDA `device`: (device index, the reserved peak in bytes before the
    restart); None where the allocator keeps no peak (MPS, the CPU)."""
    import torch
    if kind != "cuda" or not torch.cuda.is_available():
        return None
    idx = torch.device(device).index
    idx = torch.cuda.current_device() if idx is None else idx
    peak = int(torch.cuda.max_memory_reserved(idx))
    torch.cuda.reset_peak_memory_stats(idx)
    return idx, peak


def device_multinomial(probs, num_samples: int = 1):
    """`torch.multinomial`, drawn on the host for an MPS tensor (the MPS backend does not implement the op) and
    returned to its device. Explicit, not a silent fallback: MPS simply lacks this op."""
    import torch
    if probs.device.type == "mps":
        result = torch.multinomial(probs.cpu(), num_samples)
        return result.to(probs.device)
    return torch.multinomial(probs, num_samples)


class SampledDevicePeak:
    """The most a device's driver held over a span, for a runtime that keeps NO peak counter: Apple's MPS answers its
    driver's current allocation (`torch.mps.driver_allocated_memory`) and nothing about the past, so the native [Peak]
    of every Metal run read "na" (rule 3: every gate cell writes its peak). A thread reads the driver every `period_s`
    between `start()` and `stop()`; the peak is the largest reading - what the driver held for this process, caches
    included, the same quantity the Triton allocator reports for its own driver (`DeviceAllocator.driver_bytes_peak`).
    A runtime that keeps a counter (CUDA's max_memory_reserved) is read directly, never sampled. `cache_read` (MPS: the
    driver less the allocator's live bytes) is kept as `cache_start` and its largest, `cache_peak`.

    It is this branch's copy of the library's `nbxtensor.memory.PeakSampler`: the PyTorch branch never imports the
    library (red line R34), and a drift test holds the two equal
    (tests/unit/runtime/test_a_device_without_a_peak_counter_is_sampled.py)."""

    def __init__(self, read, period_s: float = 0.002, cache_read=None, live_read=None):
        import threading
        self._read, self._period, self._cache_read, self._live_read = read, float(period_s), cache_read, live_read
        self._lock = threading.Lock()
        self.start_peak = self.peak = 0
        self.live_start = self.live_peak = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="nbx-device-peak", daemon=True)

    @property
    def peak_excess_start(self) -> Optional[int]:
        with self._lock:
            return max(0, self.start_peak - self.live_start) if self.live_start is not None else None

    @property
    def peak_excess(self) -> Optional[int]:
        with self._lock:
            return max(0, self.peak - self.live_peak) if self.live_peak is not None else None

    def _sample_once(self) -> None:
        d = int(self._read())
        l = int(self._live_read()) if self._live_read else None
        c = int(self._cache_read()) if self._cache_read else None
        with self._lock:
            self.peak = max(self.peak, d)
            if l is not None:
                self.live_peak = max(self.live_peak, l)
            if c is not None:
                self.cache_peak = max(self.cache_peak, c)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self._period)

    def start(self) -> "SampledDevicePeak":
        d = int(self._read())
        l = int(self._live_read()) if self._live_read else None
        c = int(self._cache_read()) if self._cache_read else None
        with self._lock:
            self.start_peak = self.peak = d
            self.live_start = self.live_peak = l
            self.cache_start = self.cache_peak = c
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        self._sample_once()
        with self._lock:
            return self.peak


def sampled_device_peak() -> Optional[SampledDevicePeak]:
    """A started sampler of the PyTorch branch's device when its runtime keeps no peak (MPS), else None."""
    import torch
    if torch.cuda.is_available() or not (hasattr(torch, "mps") and torch.backends.mps.is_available()):
        return None
    return SampledDevicePeak(torch.mps.driver_allocated_memory,
                             live_read=torch.mps.current_allocated_memory).start()


#: torch's out-of-memory message: the failed ask ("Tried to allocate 4.00 GiB", MPS "... 1.00 GB on private pool") and,
#: on CUDA, the card it failed on ("GPU 0 has a total capacity ..."); the sizes are binary multiples whatever the label
_ALLOCATED = re.compile(r"Of the allocated memory ([0-9.]+)\s*([KMGT])?i?B is allocated by PyTorch")
_UNALLOCATED_RESERVED = re.compile(r"and ([0-9.]+)\s*([KMGT])?i?B is reserved by PyTorch but unallocated")
_CAPACITY = re.compile(r"has a total capacity of ([0-9.]+)\s*([KMGT])?i?B")
_ASK = re.compile(r"Tried to allocate ([0-9.]+) ?([KMGT]?)i?B")
_CARD = re.compile(r"\bGPU (\d+)\b")


def _parse_bytes(value: str, unit: Optional[str]) -> float:
    return float(value) * (1024 ** " KMGT".index(unit or " "))


def oom_figures(exc: BaseException, device=None) -> Optional[Tuple[str, int, int]]:
    """(device, bytes held on it, bytes the failed allocation asked) at a device out-of-memory: the ask, the CUDA
    card, the allocated bytes and the unallocatable reserved bytes read from torch's message in `exc`'s chain (`device`
    where the message names no card), compared homogeneously with `allocator_figures`, less the captured sequence
    graphs' private pools (`graph_pool_reserved_bytes` when reserved bytes are counted, else `graph_pool_bytes`).
    None where no message of the chain states its ask, or no device is known."""
    from neurobrix.core.runtime.replan import first_in_chain
    said = first_in_chain(exc, lambda e: _ASK.search(str(e)) is not None)
    if said is None:
        return None
    text = str(said)
    ask, card = _ASK.search(text), _CARD.search(text)
    device = f"cuda:{card.group(1)}" if card else (None if device is None else str(device))
    if device is None:
        return None
    figs = allocator_figures(device, device.split(":")[0])
    # Unwinding frames to the OOM handler frees local temporaries before allocator_figures runs;
    # torch's own OOM message records the exact allocated and unallocatable reserved bytes at the instant of failure.
    alloc_m = _ALLOCATED.search(text)
    unalloc_m = _UNALLOCATED_RESERVED.search(text)
    if alloc_m is not None and unalloc_m is not None:
        reported = _parse_bytes(alloc_m.group(1), alloc_m.group(2)) + _parse_bytes(unalloc_m.group(1), unalloc_m.group(2))
        live = max(figs.get("reserved_mb", figs.get("allocated_mb", 0.0)) * 1024 * 1024, reported)
        pool = graph_pool_reserved_bytes(device)
    else:
        live = figs.get("allocated_mb", 0.0) * 1024 * 1024
        if alloc_m is not None:
            live = max(live, _parse_bytes(alloc_m.group(1), alloc_m.group(2)))
        pool = graph_pool_bytes(device)
    return device, max(0, int(live) - pool), int(_parse_bytes(ask.group(1), ask.group(2)))




def oom_total_capacity_bytes(exc: BaseException) -> Optional[int]:
    """Total device capacity in bytes reported in torch's OOM message, or None."""
    from neurobrix.core.runtime.replan import first_in_chain
    said = first_in_chain(exc, lambda e: _CAPACITY.search(str(e)) is not None)
    if said is None:
        return None
    m = _CAPACITY.search(str(said))
    if m is None:
        return None
    return int(float(m.group(1)) * (1024 ** " KMGT".index(m.group(2) or " ")))


def _graph_pool_size(device: str, key: str) -> int:
    import torch
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return 0
    idx = torch.device(device).index
    idx = torch.cuda.current_device() if idx is None else idx
    return sum(int(s.get(key, s.get("allocated_size", 0))) for s in torch.cuda.memory_snapshot()
               if s.get("device") == idx and tuple(s.get("segment_pool_id") or (0, 0)) != (0, 0))


def graph_pool_bytes(device: str) -> int:
    """The bytes allocated on a CUDA `device` in the private pools of captured sequence graphs (torch's memory snapshot:
    a segment of a pool other than the default one, (0, 0)): Prism prices them apart, as the captured runs'
    reserve (`ComponentMemory.sequence_graph_bytes`), never as a component's demand. 0 elsewhere."""
    return _graph_pool_size(device, "allocated_size")


def graph_pool_reserved_bytes(device: str) -> int:
    """The bytes reserved (`total_size`) on a CUDA `device` in the private pools of captured sequence graphs
    (`segment_pool_id != (0, 0)`): subtracted when `oom_figures` counts reserved unallocated bytes so captured pools
    are neither double-counted nor leaked into a component's demand. 0 elsewhere."""
    return _graph_pool_size(device, "total_size")


def tensor_bytes_on(tensors: Iterable, device) -> int:
    """The bytes the storages of `tensors` hold on `device` (a device without an index: any of its kind); a storage
    several tensors view is counted once, a `--quantize-weights` weight as its payload tensors, anything else not at all."""
    import torch
    from neurobrix.pytorch.core.dtype.weight_quant import QuantizedWeight
    dev, held = torch.device(device), {}
    for t in (p for w in tensors for p in ((w.data, w.scale) if isinstance(w, QuantizedWeight) else (w,))):
        if isinstance(t, torch.Tensor) and t.device.type == dev.type and dev.index in (None, t.device.index):
            storage = t.untyped_storage()
            held[storage.data_ptr()] = storage.nbytes()
    return sum(held.values())
