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


class Fp16RangeScan(NamedTuple):
    """Result of scanning safetensors floating-point weights against float16 range."""

    fits: bool
    scanned: int
    path: Optional[str] = None
    key: Optional[str] = None
    abs_max: Optional[float] = None


def _tensor_abs_max(body: np.ndarray, dt: str) -> Optional[float]:
    """Compute peak magnitude of a floating safetensors buffer, ignoring NaNs."""
    if dt == "BF16":
        flat = np.ascontiguousarray(body.view(np.uint16)).reshape(-1)
        top = 0.0
        for i in range(0, flat.size, _STEP):
            vals = (flat[i:i + _STEP].astype(np.uint32) << np.uint32(16)).view(np.float32)
            vals = np.abs(vals[~np.isnan(vals)])
            if vals.size:
                top = max(top, float(vals.max()))
        return top
    np_dt = _SCAN_NUMPY.get(dt)
    if np_dt is None:
        return None
    arr = body.view(np_dt)
    cast_dt = np.float64 if np_dt == np.float64 else np.float32
    top = 0.0
    for i in range(0, arr.size, _STEP):
        vals = np.abs(arr[i:i + _STEP].astype(cast_dt))
        vals = vals[~np.isnan(vals)]
        if vals.size:
            top = max(top, float(vals.max()))
    return top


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
