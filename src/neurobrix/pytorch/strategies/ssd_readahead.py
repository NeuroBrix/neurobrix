"""Bounded SSD-to-RAM readahead ring for PyTorch streaming strategies (zero nbxtensor).

Overlaps safetensors byte-range reads for block / segment / component / slice k+1
with GPU (or CPU) compute on k, in NeuroTax first-read order (`order_keys_for_first_read`),
inside a fixed-size ring of host RAM buffers (page-locked under `pinned_cap_mb`,
pageable otherwise), with portable OS readahead (`posix_fadvise(POSIX_FADV_WILLNEED)`)
and page-cache release (`POSIX_FADV_DONTNEED`) so host memory stays bounded and zero
file descriptors leak across Linux, macOS, and Windows.

Inert (zero background threads, zero ring allocations) on unified-memory Apple
Metal/MPS targets or when `max_slots <= 0`.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
import os
import struct
import threading
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from neurobrix.pytorch.neurotax import order_keys_for_first_read

from .pinned_block import page_locks, pin_in_one_block

logger = logging.getLogger(__name__)

_UNIFIED_PREFIXES = ("mps", "metal")
_SF_DTYPE_TO_TORCH: Dict[str, Tuple[Optional[np.dtype], torch.dtype, int]] = {
    "F64": (np.dtype(np.float64), torch.float64, 8),
    "F32": (np.dtype(np.float32), torch.float32, 4),
    "F16": (np.dtype(np.float16), torch.float16, 2),
    "BF16": (None, torch.bfloat16, 2),
    "I64": (np.dtype(np.int64), torch.int64, 8),
    "I32": (np.dtype(np.int32), torch.int32, 4),
    "I16": (np.dtype(np.int16), torch.int16, 2),
    "I8": (np.dtype(np.int8), torch.int8, 1),
    "U8": (np.dtype(np.uint8), torch.uint8, 1),
    "BOOL": (np.dtype(np.bool_), torch.bool, 1),
}
_TORCH_DTYPE_NAMES: Dict[str, torch.dtype] = {
    "float64": torch.float64,
    "fp64": torch.float64,
    "f64": torch.float64,
    "float32": torch.float32,
    "fp32": torch.float32,
    "f32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "f16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


@dataclass(frozen=True)
class ShardSpan:
    """Exact byte span of one weight tensor (or slice) inside a safetensors shard."""

    key: str
    shard_path: str
    offset: int
    nbytes: int
    shape: Tuple[int, ...]
    sf_dtype: str
    target_dtype: Any = None


def _is_unified_memory(
    device: str,
    backend_name: Optional[str] = None,
    unified_memory: Optional[bool] = None,
) -> bool:
    """Return True on unified-memory targets (Apple Metal/MPS) where host-ring staging is inert."""
    if unified_memory is not None:
        return bool(unified_memory)
    low = str(device or "").strip().lower()
    if any(low == p or low.startswith(f"{p}:") for p in _UNIFIED_PREFIXES):
        return True
    if backend_name is not None:
        return str(backend_name).strip().lower() in ("metal", "mps")
    return False


def advise_willneed(shard_path: str, offset: int, nbytes: int) -> bool:
    """Portable OS readahead hint (`posix_fadvise(POSIX_FADV_WILLNEED)`); False when unsupported."""
    if nbytes <= 0 or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_WILLNEED"):
        return False
    fd = -1
    try:
        fd = os.open(shard_path, os.O_RDONLY)
        os.posix_fadvise(fd, max(0, int(offset)), int(nbytes), os.POSIX_FADV_WILLNEED)
        return True
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def advise_dontneed(shard_path: str, offset: int, nbytes: int) -> bool:
    """Portable OS page-cache release hint (`posix_fadvise(POSIX_FADV_DONTNEED)`); False when unsupported."""
    if nbytes <= 0 or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    fd = -1
    try:
        fd = os.open(shard_path, os.O_RDONLY)
        os.posix_fadvise(fd, max(0, int(offset)), int(nbytes), os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_safetensors_header(shard_path: str) -> Tuple[int, Dict[str, Any]]:
    """Read only the JSON header of `shard_path` and return `(data_base_offset, header_dict)`."""
    with open(shard_path, "rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {shard_path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = handle.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {shard_path}")
    return 8 + int(header_len), json.loads(raw_hdr.decode("utf-8"))


def _order_spans_by_neurotax(
    spans: Dict[str, ShardSpan],
) -> Dict[str, ShardSpan]:
    """Order `spans` once using NeuroTax `order_keys_for_first_read`."""
    if len(spans) <= 1:
        return spans
    bare_to_keys: Dict[str, List[str]] = {}
    bare_list: List[str] = []
    for k in spans:
        bare = k[7:] if k.startswith("param::") else (k[8:] if k.startswith("buffer::") else k)
        if bare not in bare_to_keys:
            bare_to_keys[bare] = []
            bare_list.append(bare)
        bare_to_keys[bare].append(k)
    try:
        ordered_bare = order_keys_for_first_read(bare_list)
    except ValueError:
        return spans
    ordered: Dict[str, ShardSpan] = {}
    for bare in ordered_bare:
        for orig_key in bare_to_keys[bare]:
            ordered[orig_key] = spans[orig_key]
    return ordered


def scan_shard_spans(
    shard_paths: Sequence[str],
    *,
    keys: Optional[Iterable[str]] = None,
    target_dtypes: Optional[Mapping[str, Any]] = None,
    order_by_neurotax: bool = True,
) -> Dict[str, ShardSpan]:
    """Scan safetensors headers once and return `{key: ShardSpan}` for requested `keys` only.

    When `keys` is given, weights present in the shards but absent from `keys` are
    never indexed and never loaded from disk (zero dead weights).
    """
    wanted: Optional[Dict[str, str]] = None
    if keys is not None:
        wanted = {}
        for k in keys:
            bare = k[7:] if k.startswith("param::") else (k[8:] if k.startswith("buffer::") else k)
            wanted[bare] = k
            wanted[k] = k

    spans: Dict[str, ShardSpan] = {}
    dtypes_map = target_dtypes or {}
    for shard_path in shard_paths:
        base_off, header = _read_safetensors_header(str(shard_path))
        for raw_key, meta in header.items():
            if raw_key == "__metadata__" or not isinstance(meta, dict):
                continue
            if wanted is not None:
                out_key = wanted.get(raw_key)
                if out_key is None:
                    continue
            else:
                out_key = raw_key
            if out_key in spans:
                continue
            start_off, end_off = meta["data_offsets"]
            abs_off = base_off + int(start_off)
            nbytes = int(end_off) - int(start_off)
            shape = tuple(int(d) for d in meta["shape"])
            sf_dtype = str(meta["dtype"])
            tgt = dtypes_map.get(out_key, dtypes_map.get(raw_key))
            spans[out_key] = ShardSpan(
                key=out_key,
                shard_path=str(shard_path),
                offset=abs_off,
                nbytes=nbytes,
                shape=shape,
                sf_dtype=sf_dtype,
                target_dtype=tgt,
            )
    if order_by_neurotax:
        return _order_spans_by_neurotax(spans)
    return spans


def _resolve_target_dtype(target_dtype: Any) -> Optional[torch.dtype]:
    """Normalize `target_dtype` (torch.dtype or string name) to `torch.dtype`."""
    if target_dtype is None:
        return None
    if isinstance(target_dtype, torch.dtype):
        return target_dtype
    name = str(target_dtype).replace("torch.", "").strip().lower()
    resolved = _TORCH_DTYPE_NAMES.get(name)
    if resolved is None:
        raise ValueError(f"Unsupported target dtype for SSDReadaheadRing: {target_dtype!r}")
    return resolved


def _read_span_bytes(shard_path: str, offset: int, nbytes: int, *, no_cache: bool = True) -> bytearray:
    """Read exact `nbytes` at `offset` from `shard_path` without leaking file descriptors."""
    if nbytes <= 0:
        return bytearray()
    fd = -1
    try:
        fd = os.open(shard_path, os.O_RDONLY)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
            try:
                os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_WILLNEED)
            except OSError:
                pass
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        if hasattr(os, "pread"):
            while got < nbytes:
                chunk = os.pread(fd, nbytes - got, offset + got)
                if not chunk:
                    raise EOFError(f"Short read on {shard_path} at offset {offset + got}")
                mv[got:got + len(chunk)] = chunk
                got += len(chunk)
        else:
            os.lseek(fd, offset, os.SEEK_SET)
            while got < nbytes:
                chunk = os.read(fd, nbytes - got)
                if not chunk:
                    raise EOFError(f"Short read on {shard_path} at offset {offset + got}")
                mv[got:got + len(chunk)] = chunk
                got += len(chunk)
        if no_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return buf
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _bytes_to_host_tensor(raw: bytearray, span: ShardSpan) -> torch.Tensor:
    """Convert raw safetensors bytes for `span` into an owned CPU `torch.Tensor` in target dtype."""
    info = _SF_DTYPE_TO_TORCH.get(span.sf_dtype)
    if info is None:
        raise ValueError(f"Unsupported safetensors dtype {span.sf_dtype!r} for {span.key!r}")
    _, torch_dt, itemsize = info
    elem_count = math.prod(span.shape) if span.shape else 1
    expected = elem_count * itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Byte length mismatch for {span.key!r}: got {len(raw)}, expected {expected}"
        )
    if expected == 0:
        t = torch.empty(span.shape, dtype=torch_dt)
    else:
        t = torch.frombuffer(raw, dtype=torch_dt).reshape(span.shape).clone()
    tgt = _resolve_target_dtype(span.target_dtype)
    if tgt is not None and t.dtype != tgt:
        t = t.to(dtype=tgt)
    return t


def _tensor_nbytes(tensor: Any) -> int:
    """Return host byte size of a PyTorch tensor."""
    return int(tensor.numel()) * int(tensor.element_size())


def _pin_slot_tensors(
    tensors: Dict[str, torch.Tensor],
    device: str,
) -> Tuple[Dict[str, torch.Tensor], Any, int]:
    """Page-lock `tensors` in one registered block when supported; returns `(tensors, holder, pinned_bytes)`."""
    if not tensors or not page_locks(device):
        return tensors, None, 0
    block = pin_in_one_block(tensors)
    if block is not None and block.pinned:
        return tensors, block, int(block.nbytes)
    return tensors, block, 0


class SSDReadaheadRing:
    """Fixed-size host RAM ring buffer with bounded async SSD readahead (PyTorch branch).

    - `max_slots <= 0` or unified memory (Metal/MPS): completely inert (`active == False`,
      zero worker threads, zero ring buffers).
    - Otherwise: spawns at most 1 background reader thread on first `prefetch()`,
      advises the OS (`POSIX_FADV_WILLNEED`), reads exact byte spans into CPU tensors
      (converting BF16 -> FP16 once on host when `ShardSpan.target_dtype` asks for it),
      and page-locks slots while `pinned_bytes_in_use + slot_bytes <= pinned_cap_bytes`.
    """

    def __init__(
        self,
        *,
        max_slots: int = 2,
        pinned_cap_mb: float = 0.0,
        device: str = "cuda:0",
        backend_name: Optional[str] = None,
        unified_memory: Optional[bool] = None,
        no_cache: bool = True,
    ) -> None:
        if int(max_slots) < 0:
            raise ValueError(f"max_slots must be >= 0, got {max_slots}")
        if float(pinned_cap_mb) < 0.0:
            raise ValueError(f"pinned_cap_mb must be >= 0, got {pinned_cap_mb}")
        self._max_slots: int = int(max_slots)
        self._pinned_cap_bytes: int = int(float(pinned_cap_mb) * 1024 * 1024)
        self._device: str = str(device or "cuda:0")
        self._no_cache: bool = bool(no_cache)
        self._unified: bool = _is_unified_memory(self._device, backend_name, unified_memory)
        self._active: bool = (self._max_slots > 0) and (not self._unified)
        self._lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._futures: Dict[Hashable, Future] = {}
        # slot -> (tensors_dict, pin_holder, pinned_bytes)
        self._slots: "OrderedDict[Hashable, Tuple[Dict[str, torch.Tensor], Any, int]]" = OrderedDict()
        self._in_use: set = set()
        self._pinned_bytes_in_use: int = 0
        self._closed: bool = False
        self._prefetched_count: int = 0
        self._sync_count: int = 0

    @property
    def active(self) -> bool:
        return self._active and not self._closed

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def pinned_cap_bytes(self) -> int:
        return self._pinned_cap_bytes

    @property
    def pinned_bytes_in_use(self) -> int:
        with self._lock:
            return self._pinned_bytes_in_use

    @property
    def cached_keys(self) -> Tuple[Hashable, ...]:
        with self._lock:
            return tuple(self._slots.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)

    def __contains__(self, group_key: Hashable) -> bool:
        with self._lock:
            return group_key in self._slots or group_key in self._futures

    def _load_spans_sync(self, spans: Sequence[ShardSpan]) -> Tuple[Dict[str, torch.Tensor], Any, int]:
        tensors: Dict[str, torch.Tensor] = {}
        total_bytes = 0
        for sp in spans:
            raw = _read_span_bytes(sp.shard_path, sp.offset, sp.nbytes, no_cache=self._no_cache)
            t = _bytes_to_host_tensor(raw, sp)
            tensors[sp.key] = t
            total_bytes += _tensor_nbytes(t)
        pin_holder = None
        pinned_bytes = 0
        with self._lock:
            can_pin = (
                self._pinned_cap_bytes > 0
                and total_bytes > 0
                and self._pinned_bytes_in_use + total_bytes <= self._pinned_cap_bytes
            )
            if can_pin:
                self._pinned_bytes_in_use += total_bytes
        if can_pin:
            tensors, pin_holder, pinned_bytes = _pin_slot_tensors(tensors, self._device)
            with self._lock:
                self._pinned_bytes_in_use += pinned_bytes - total_bytes
        return tensors, pin_holder, pinned_bytes

    def _evict_oldest_locked(self) -> None:
        while len(self._slots) >= max(1, self._max_slots):
            victim = next((k for k in self._slots if k not in self._in_use), None)
            if victim is None:
                break
            _, _, pbytes = self._slots.pop(victim)
            self._pinned_bytes_in_use = max(0, self._pinned_bytes_in_use - pbytes)

    def prefetch(self, group_key: Hashable, spans: Sequence[ShardSpan]) -> bool:
        """Schedule async SSD->RAM read of `spans` for `group_key`; returns True if submitted."""
        if not self.active or not spans:
            return False
        spans_tuple = tuple(spans)
        with self._lock:
            if self._closed or group_key in self._slots or group_key in self._futures:
                return False
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nbx-ssd-ra")
            self._evict_oldest_locked()
            for sp in spans_tuple:
                advise_willneed(sp.shard_path, sp.offset, sp.nbytes)
            self._futures[group_key] = self._executor.submit(self._load_spans_sync, spans_tuple)
            self._prefetched_count += 1
            return True

    def acquire(
        self,
        group_key: Hashable,
        spans: Optional[Sequence[ShardSpan]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return host CPU tensors for `group_key`, waiting on in-flight prefetch or reading synchronously."""
        with self._lock:
            if group_key in self._slots:
                self._in_use.add(group_key)
                self._slots.move_to_end(group_key)
                return self._slots[group_key][0]
            fut = self._futures.pop(group_key, None)
        if fut is not None:
            tensors, pin_holder, pinned_bytes = fut.result()
            with self._lock:
                if not self._closed:
                    self._evict_oldest_locked()
                    self._slots[group_key] = (tensors, pin_holder, pinned_bytes)
                    self._in_use.add(group_key)
                else:
                    self._pinned_bytes_in_use = max(0, self._pinned_bytes_in_use - pinned_bytes)
            return tensors
        if not spans:
            return {}
        tensors, pin_holder, pinned_bytes = self._load_spans_sync(tuple(spans))
        with self._lock:
            self._sync_count += 1
            if self._active and not self._closed:
                self._evict_oldest_locked()
                self._slots[group_key] = (tensors, pin_holder, pinned_bytes)
                self._in_use.add(group_key)
            else:
                self._pinned_bytes_in_use = max(0, self._pinned_bytes_in_use - pinned_bytes)
        return tensors

    def release(self, group_key: Hashable) -> None:
        """Release the host RAM slot for `group_key` and return its pinned budget."""
        with self._lock:
            self._in_use.discard(group_key)
            fut = self._futures.pop(group_key, None)
            entry = self._slots.pop(group_key, None)
            if entry is not None:
                self._pinned_bytes_in_use = max(0, self._pinned_bytes_in_use - entry[2])
        if fut is not None:
            fut.cancel()
            if not fut.cancelled():
                try:
                    _, _, pbytes = fut.result()
                except Exception:
                    pbytes = 0
                if pbytes:
                    with self._lock:
                        self._pinned_bytes_in_use = max(0, self._pinned_bytes_in_use - pbytes)

    def clear(self) -> None:
        """Drop all cached and pending ring slots."""
        with self._lock:
            futs = list(self._futures.values())
            self._futures.clear()
            self._slots.clear()
            self._in_use.clear()
            self._pinned_bytes_in_use = 0
        for fut in futs:
            fut.cancel()

    def stats(self) -> Dict[str, int]:
        """Return diagnostic counters for the ring."""
        with self._lock:
            return {
                "prefetched": self._prefetched_count,
                "sync_reads": self._sync_count,
                "slots_used": len(self._slots),
                "pending": len(self._futures),
                "pinned_bytes": self._pinned_bytes_in_use,
            }

    def close(self) -> None:
        """Shut down the background reader thread and release all ring buffers (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            futs = list(self._futures.values())
            self._futures.clear()
            self._slots.clear()
            self._in_use.clear()
            self._pinned_bytes_in_use = 0
            executor = self._executor
            self._executor = None
        for fut in futs:
            fut.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "SSDReadaheadRing":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "SSDReadaheadRing",
    "ShardSpan",
    "advise_dontneed",
    "advise_willneed",
    "scan_shard_spans",
]
