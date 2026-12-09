"""Complex-valued ops for the Triton zero-Torch execution branch."""

from __future__ import annotations

import nbxtensor as nt


def _as_fp32(tensor):
    """Ensure tensor operands are float32 (narrow float64, widen half/int)."""
    if hasattr(tensor, "nbx_dtype") and tensor.nbx_dtype != nt.DType.float32:
        return tensor.to(nt.DType.float32)
    return tensor


def polar(abs_tensor, angle_tensor):
    """aten::polar(abs, angle) -> complex64 tensor (interleaved [re, im] pairs).

    Computes ``abs * cos(angle) + i * abs * sin(angle)`` via nbxtensor Triton ops,
    preserving broadcasting and matching ``aten::view_as_complex`` layout.
    """
    abs_fp32 = _as_fp32(abs_tensor)
    angle_fp32 = _as_fp32(angle_tensor)
    if not hasattr(angle_fp32, "dtype") and hasattr(abs_fp32, "dtype"):
        angle_fp32 = nt.full(
            (),
            float(angle_fp32),
            dtype=nt.DType.float32,
            device=getattr(abs_fp32, "device", "cuda"),
        )
    real = nt.mul(abs_fp32, nt.cos(angle_fp32))
    imag = nt.mul(abs_fp32, nt.sin(angle_fp32))
    if getattr(real, "numel", lambda: 1)() == 0:
        return nt.empty(
            real.shape,
            nt.DType.complex64,
            device=getattr(real, "device", "cuda"),
        )
    return nt.complex(real, imag)
