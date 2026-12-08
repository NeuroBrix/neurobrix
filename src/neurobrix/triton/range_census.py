"""The precision census on the Triton branch: an NBXTensor output measured through the library's own kernels (abs,
amax, nan_to_num — no torch, R33) and handed to the shared census record (`core/dtype/calibration.RangeCensus.
observe_host`), one scalar read per floating output.

Contract: `observe(census, op_uid, result)` — `result` an NBXTensor, a tuple / list of them, or anything else (not
recorded). Complex outputs are measured on their real view; integer, boolean and empty outputs are not recorded.
"""
from __future__ import annotations

import math
from typing import Any

from nbxtensor.dtype.nbx_dtype import NBXDtype
from nbxtensor.ops import elementwise_wrappers, reduction_wrappers

_FLOATING = (NBXDtype.float16, NBXDtype.bfloat16, NBXDtype.float32, NBXDtype.float64)


def observe(census, op_uid: str, result: Any) -> None:
    """Record `result`'s largest finite |x| (and any non-finite value) for `op_uid` in `census`."""
    if isinstance(result, (tuple, list)):
        for r in result:
            observe(census, op_uid, r)
        return
    if not (hasattr(result, "nbx_dtype") and hasattr(result, "data_ptr")):
        return
    x = result
    if getattr(x, "_numel", None) == 0 or 0 in list(x.shape):
        return
    if getattr(x, "is_complex", lambda: False)():
        x = x.view_as_real()
    if x.nbx_dtype not in _FLOATING:
        return
    a = elementwise_wrappers.abs_wrapper(x)
    m = float(reduction_wrappers.amax_wrapper(a).item())
    nonfinite = not math.isfinite(m)
    if nonfinite:
        m = float(reduction_wrappers.amax_wrapper(
            elementwise_wrappers.nan_to_num_wrapper(a, nan=0.0, posinf=0.0, neginf=0.0)).item())
    census.observe_host(op_uid, m, nonfinite)
