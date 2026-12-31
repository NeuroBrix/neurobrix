"""Container safetensors value-range checks using read-only NumPy memory maps.

Zero torch, zero nbxtensor.
"""
from __future__ import annotations

import json
import math
import struct
from typing import NamedTuple, Optional

import numpy as np

#: IEEE 754 binary16 finite maximum: (2 - 2^-10) * 2^15.
FP16_MAX = 65504.0
_STEP = 1 << 18
_SCAN_NUMPY = {"F16": np.float16, "F32": np.float32, "F64": np.float64}
_BF16_ABS_MASK = np.uint16(0x7FFF)
_BF16_INF_BITS = np.uint16(0x7F80)
_F16_ABS_MASK = np.uint16(0x7FFF)
_F16_INF_BITS = np.uint16(0x7C00)
_F32_ABS_MASK = np.uint32(0x7FFFFFFF)
_F32_INF_BITS = np.uint32(0x7F800000)


class Fp16RangeScan(NamedTuple):
    """Result of scanning safetensors floating-point weights against float16 range."""

    fits: bool
    scanned: int
    path: Optional[str] = None
    key: Optional[str] = None
    abs_max: Optional[float] = None


def _bits_abs_max(flat: np.ndarray, abs_mask, inf_bits, uint_dtype) -> int:
    """Peak unsigned magnitude bits over IEEE 754 float patterns, ignoring NaNs (> inf_bits)."""
    if flat.size == 0:
        return 0
    inf_int = int(inf_bits)
    if flat.size <= _STEP:
        mag = np.bitwise_and(flat, abs_mask)
        m = int(mag.max())
        if m > inf_int:
            mag[mag > inf_bits] = uint_dtype(0)
            m = int(mag.max())
        return m
    top_bits = 0
    buf = np.empty(_STEP, dtype=uint_dtype)
    for i in range(0, flat.size, _STEP):
        n = min(_STEP, flat.size - i)
        mag = buf[:n]
        np.bitwise_and(flat[i:i + n], abs_mask, out=mag)
        m = int(mag.max())
        if m > inf_int:
            mag[mag > inf_bits] = uint_dtype(0)
            m = int(mag.max())
        if m > top_bits:
            top_bits = m
            if top_bits == inf_int:
                return inf_int
    return top_bits


def _tensor_abs_max(body: np.ndarray, dt: str) -> Optional[float]:
    """Compute peak magnitude of a floating safetensors buffer, ignoring NaNs (infinity -> inf)."""
    if dt == "BF16":
        flat = body.view(np.uint16).reshape(-1)
        top_bits = _bits_abs_max(flat, _BF16_ABS_MASK, _BF16_INF_BITS, np.uint16)
        if top_bits == 0x7F80:
            return float("inf")
        return float(np.uint32(top_bits << 16).view(np.float32))
    if dt == "F16":
        flat = body.view(np.uint16).reshape(-1)
        top_bits = _bits_abs_max(flat, _F16_ABS_MASK, _F16_INF_BITS, np.uint16)
        if top_bits == 0x7C00:
            return float("inf")
        return float(np.uint16(top_bits).view(np.float16))
    if dt == "F32":
        flat = body.view(np.uint32).reshape(-1)
        top_bits = _bits_abs_max(flat, _F32_ABS_MASK, _F32_INF_BITS, np.uint32)
        if top_bits == 0x7F800000:
            return float("inf")
        return float(np.uint32(top_bits).view(np.float32))
    if dt == "F64":
        arr = body.view(np.float64)
        top = 0.0
        for i in range(0, arr.size, _STEP):
            vals = np.abs(arr[i:i + _STEP])
            vals = vals[~np.isnan(vals)]
            if vals.size:
                top = max(top, float(vals.max()))
        return top
    return None


def fp16_range_scan(paths) -> Fp16RangeScan:
    """Return whether all floating weights (BF16, F16, F32, F64) in ``paths`` fit ``+-FP16_MAX``.

    A tensor whose ``data_offsets`` lie outside the file's payload (a truncated shard) raises ValueError, as
    ``nbxtensor.io.safetensors.fp16_range_scan`` does: values never read are never counted as in range."""
    scanned = 0
    for path in paths:
        path = str(path)
        with open(path, "rb") as f:
            (hsize,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hsize))
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        payload = raw.size - 8 - hsize
        try:
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                begin, end = entry["data_offsets"]
                if not 0 <= begin <= end <= payload:
                    raise ValueError(f"{path}: the data_offsets {[begin, end]} of {key!r} lie outside the file's "
                                     f"{payload}-byte payload (a truncated or corrupt shard): no range is read from it")
                top = _tensor_abs_max(raw[8 + hsize + begin:8 + hsize + end], str(entry.get("dtype") or ""))
                if top is None:
                    continue
                scanned += math.prod(int(d) for d in entry["shape"])
                if top > FP16_MAX:
                    return Fp16RangeScan(False, scanned, path, key, top)
        finally:
            del raw
    return Fp16RangeScan(True, scanned)
