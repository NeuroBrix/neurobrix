"""The precision census on the Triton branch: an NBXTensor output measured through the library's own kernels (abs,
amax, nan_to_num - no torch, R33) and handed to the shared census record (`core/dtype/calibration.RangeCensus.
observe_host`), one scalar read per floating output.

Contract: `observe(census, op_uid, result)` - `result` an NBXTensor, a tuple / list of them, or anything else (not
recorded). Complex outputs are measured on their real view; integer, boolean and empty outputs are not recorded.
"""
from __future__ import annotations

import math
from typing import Any

import nbxtensor as nt
from nbxtensor import DType

_FLOATING = (DType.float16, DType.bfloat16, DType.float32, DType.float64)


def observe(census, op_uid: str, result: Any) -> None:
    """Record `result`'s largest finite |x| (and any non-finite value) for `op_uid` in `census`."""
    if isinstance(result, (tuple, list)):
        for r in result:
            observe(census, op_uid, r)
        return
    if not isinstance(result, nt.Tensor):
        return
    x = result
    if x.numel() == 0 or 0 in list(x.shape):
        return
    # Collapse zero-stride broadcast axes (e.g. expanded [B, H, N, N] masks) before any copy/abs.
    if getattr(x, "is_expanded", False):
        shape = list(x.shape)
        strides = list(x.stride()) if callable(getattr(x, "stride", None)) else list(getattr(x, "_strides", ()))
        if len(strides) == len(shape):
            for dim, (sz, st) in enumerate(zip(shape, strides)):
                if st == 0 and sz > 1:
                    x = x.narrow(dim, 0, 1)
    if getattr(x, "is_complex", lambda: False)():
        x = x.view_as_real()
    if x.nbx_dtype not in _FLOATING:
        return
    if getattr(x, "is_cpu", False) or str(getattr(x, "device", "")).startswith("cpu"):
        import numpy as np
        # numpy holds no bfloat16: the library widens the value, numpy reads the float32
        arr = np.abs(x.to(DType.float32).numpy())
        if arr.size == 0:
            return
        m = float(np.max(arr))
        nonfinite = not math.isfinite(m)
        if nonfinite:
            m = float(np.max(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)))
        census.observe_host(op_uid, m, nonfinite)
        return
    a = nt.abs(x)
    m = float(nt.amax(a).item())
    nonfinite = not math.isfinite(m)
    if nonfinite:
        m = float(nt.amax(
            nt.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)).item())
    census.observe_host(op_uid, m, nonfinite)
