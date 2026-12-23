"""Complex-valued ops for the Triton zero-Torch execution branch."""

from __future__ import annotations

import nbxtensor as nt


def polar(abs_tensor, angle_tensor):
    """aten::polar(abs, angle) -> complex64 tensor (interleaved [re, im] pairs), complex128 for float64 operands.

    Computes ``abs * cos(angle) + i * abs * sin(angle)`` via nbxtensor Triton ops,
    preserving broadcasting and matching ``aten::view_as_complex`` layout.
    """
    double = nt.DType.float64 in (getattr(t, "nbx_dtype", None) for t in (abs_tensor, angle_tensor))
    part = nt.DType.float64 if double else nt.DType.float32
    radius, angle = (t.to(part) if hasattr(t, "nbx_dtype") and t.nbx_dtype != part else t
                     for t in (abs_tensor, angle_tensor))
    if not hasattr(angle, "dtype") and hasattr(radius, "dtype"):
        angle = nt.full((), float(angle), dtype=part, device=getattr(radius, "device", "cuda"))
    real = nt.mul(radius, nt.cos(angle))
    imag = nt.mul(radius, nt.sin(angle))
    if getattr(real, "numel", lambda: 1)() == 0:
        return nt.empty(real.shape, nt.DType.complex128 if double else nt.DType.complex64,
                        device=getattr(real, "device", "cuda"))
    return nt.complex(real, imag)
