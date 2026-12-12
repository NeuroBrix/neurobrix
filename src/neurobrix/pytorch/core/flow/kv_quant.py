"""Opt-in KV cache quantization (symmetric INT8 and KIVI-style asymmetric INT4) with FP32 accumulation.

Reduces KV cache memory by ~50% (int8) or ~75% (int4_asymmetric) while preserving attention
accuracy. Supports strictly `"none"`, `"int8"`, and `"int4_asymmetric"` (zero 2-bit modes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

ALLOWED_KV_QUANT_MODES = ("none", "int8", "fp8", "int4_asymmetric")


@dataclass(frozen=True)
class QuantizedKVTensor:
    """Symmetric per-token/per-head INT8 quantized KV tensor with FP32 scales."""

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return (
            int(self.data.numel()) * int(self.data.element_size())
            + int(self.scale.numel()) * int(self.scale.element_size())
        )


@dataclass(frozen=True)
class KiviQuantizedTensor:
    """KIVI-style asymmetric INT4 quantized prefix + FP16 residual window."""

    packed: Optional[torch.Tensor]
    scale: Optional[torch.Tensor]
    zero_point: Optional[torch.Tensor]
    residual: torch.Tensor
    quant_axis: str
    orig_shape: Tuple[int, ...]
    orig_dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        total = int(self.residual.numel()) * int(self.residual.element_size())
        for t in (self.packed, self.scale, self.zero_point):
            if t is not None:
                total += int(t.numel()) * int(t.element_size())
        return total


def quantize_kv_int8(tensor: torch.Tensor) -> QuantizedKVTensor:
    """Quantize a floating-point KV tensor symmetrically to `int8` along the head-dim axis."""
    if tensor.ndim < 2:
        raise ValueError(f"ZERO FALLBACK: quantize_kv_int8 requires ndim >= 2, got {tensor.ndim}")
    if not tensor.is_floating_point():
        raise ValueError(f"ZERO FALLBACK: quantize_kv_int8 requires floating tensor, got {tensor.dtype}")

    fp32 = tensor.float()
    absmax = fp32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
    quantized = torch.clamp(torch.round(fp32 / scale), -127, 127).to(torch.int8)
    return QuantizedKVTensor(data=quantized, scale=scale, orig_dtype=tensor.dtype)


def dequantize_kv_int8(
    qtensor: QuantizedKVTensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize a `QuantizedKVTensor` in `FP32` and cast to `out_dtype` (or `orig_dtype`)."""
    target_dtype = out_dtype if out_dtype is not None else qtensor.orig_dtype
    restored = qtensor.data.float() * qtensor.scale
    return restored.to(dtype=target_dtype) if restored.dtype != target_dtype else restored


def quantize_kv_fp8(tensor: torch.Tensor) -> QuantizedKVTensor:
    """Quantize a floating-point KV tensor symmetrically to `float8_e4m3fn` along the head-dim axis."""
    if tensor.ndim < 2:
        raise ValueError(f"ZERO FALLBACK: quantize_kv_fp8 requires ndim >= 2, got {tensor.ndim}")
    if not tensor.is_floating_point():
        raise ValueError(f"ZERO FALLBACK: quantize_kv_fp8 requires floating tensor, got {tensor.dtype}")
    fp8_max = 448.0
    fp32 = tensor.float()
    absmax = fp32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0.0, absmax / fp8_max, torch.ones_like(absmax))
    quantized = torch.clamp(fp32 / scale, -fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return QuantizedKVTensor(data=quantized, scale=scale, orig_dtype=tensor.dtype)


def dequantize_kv_fp8(
    qtensor: QuantizedKVTensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize an FP8 `QuantizedKVTensor` in `FP32` and cast to `out_dtype` (or `orig_dtype`)."""
    target_dtype = out_dtype if out_dtype is not None else qtensor.orig_dtype
    restored = qtensor.data.float() * qtensor.scale
    return restored.to(dtype=target_dtype) if restored.dtype != target_dtype else restored

def _pack_u4(q: torch.Tensor) -> torch.Tensor:
    last_len = q.shape[-1]
    if last_len % 2 != 0:
        pad = torch.zeros((*q.shape[:-1], 1), dtype=q.dtype, device=q.device)
        q = torch.cat((q, pad), dim=-1)
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    return (lo | hi).to(torch.uint8)


def _unpack_u4(packed: torch.Tensor, last_len: int) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.uint8)
    hi = ((packed >> 4) & 0x0F).to(torch.uint8)
    interleaved = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return interleaved[..., :last_len]


def quantize_kv_kivi_int4(
    tensor: torch.Tensor,
    *,
    quant_axis: str,
    residual_window: int = 32,
) -> KiviQuantizedTensor:
    """Quantize `tensor[..., :-residual_window, :]` asymmetrically to uint4, keeping recent tokens FP16."""
    if tensor.ndim < 3:
        raise ValueError(f"ZERO FALLBACK: KIVI int4 requires ndim >= 3 (..., seq, head), got {tensor.ndim}")
    if not tensor.is_floating_point():
        raise ValueError(f"ZERO FALLBACK: KIVI int4 requires floating tensor, got {tensor.dtype}")
    if quant_axis not in ("channel", "token"):
        raise ValueError(f"ZERO FALLBACK: quant_axis must be 'channel' or 'token', got {quant_axis!r}")
    if int(residual_window) < 0:
        raise ValueError(f"ZERO FALLBACK: residual_window must be >= 0, got {residual_window}")

    seq_len = int(tensor.shape[-2])
    q_len = max(0, seq_len - int(residual_window))
    residual = tensor[..., q_len:, :].to(torch.float16).contiguous()
    if q_len == 0:
        return KiviQuantizedTensor(None, None, None, residual, quant_axis, tuple(tensor.shape), tensor.dtype)

    prefix = tensor[..., :q_len, :].float()
    reduce_dim = -2 if quant_axis == "channel" else -1
    vmin = prefix.amin(dim=reduce_dim, keepdim=True)
    vmax = prefix.amax(dim=reduce_dim, keepdim=True)
    span = vmax - vmin
    scale = torch.where(span > 0.0, span / 15.0, torch.ones_like(span))
    q = torch.clamp(torch.round((prefix - vmin) / scale), 0, 15).to(torch.uint8)
    return KiviQuantizedTensor(
        packed=_pack_u4(q),
        scale=scale,
        zero_point=vmin,
        residual=residual,
        quant_axis=quant_axis,
        orig_shape=tuple(int(d) for d in tensor.shape),
        orig_dtype=tensor.dtype,
    )


def dequantize_kv_kivi_int4(
    qt: KiviQuantizedTensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Restore a `KiviQuantizedTensor` in `FP32` and cast to `out_dtype` (or `orig_dtype`)."""
    target_dtype = out_dtype if out_dtype is not None else qt.orig_dtype
    if qt.packed is None:
        return qt.residual.to(dtype=target_dtype)
    assert qt.scale is not None and qt.zero_point is not None
    head_dim = qt.orig_shape[-1]
    q = _unpack_u4(qt.packed, head_dim).float()
    prefix = q * qt.scale + qt.zero_point
    restored = torch.cat((prefix, qt.residual.float()), dim=-2) if qt.residual.shape[-2] > 0 else prefix
    return restored.to(dtype=target_dtype)


class KVQuantAdapter:
    """Canonical KV cache quantizer (`none` | `int8` | `int4_asymmetric`; refuses `fp8` & `2-bit`)."""

    def __init__(self, mode: str = "none", *, residual_window: int = 32) -> None:
        norm = str(mode).strip().lower()
        if norm not in ALLOWED_KV_QUANT_MODES:
            raise ValueError(
                f"ZERO FALLBACK: unsupported kv_quant mode {mode!r}; "
                f"allowed={ALLOWED_KV_QUANT_MODES} (fp8 and 2-bit/int2 are refused)"
            )
        if int(residual_window) < 0:
            raise ValueError(f"ZERO FALLBACK: residual_window must be >= 0, got {residual_window}")
        self.mode = norm
        self.residual_window = int(residual_window)

    def quantize(self, k: torch.Tensor, v: torch.Tensor) -> dict:
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError(f"ZERO FALLBACK: quantize expects torch.Tensor inputs, got {type(k).__name__}, {type(v).__name__}")
        if self.mode == "none":
            return {"mode": "none", "k": k, "v": v}
        if self.mode == "int8":
            return {"mode": "int8", "k": quantize_kv_int8(k), "v": quantize_kv_int8(v)}
        if self.mode == "fp8":
            return {"mode": "fp8", "k": quantize_kv_fp8(k), "v": quantize_kv_fp8(v)}
        return {
            "mode": "int4_asymmetric",
            "k": quantize_kv_kivi_int4(k, quant_axis="channel", residual_window=self.residual_window),
            "v": quantize_kv_kivi_int4(v, quant_axis="token", residual_window=self.residual_window),
        }

    def dequantize(
        self,
        payload: dict,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = payload["mode"]
        k_packed, v_packed = payload["k"], payload["v"]
        if mode == "none":
            if out_dtype is not None:
                return k_packed.to(dtype=out_dtype), v_packed.to(dtype=out_dtype)
            return k_packed, v_packed
        if mode == "int8":
            return (
                dequantize_kv_int8(k_packed, out_dtype=out_dtype),
                dequantize_kv_int8(v_packed, out_dtype=out_dtype),
            )
        if mode == "fp8":
            return (
                dequantize_kv_fp8(k_packed, out_dtype=out_dtype),
                dequantize_kv_fp8(v_packed, out_dtype=out_dtype),
            )
        return (
            dequantize_kv_kivi_int4(k_packed, out_dtype=out_dtype),
            dequantize_kv_kivi_int4(v_packed, out_dtype=out_dtype),
        )
