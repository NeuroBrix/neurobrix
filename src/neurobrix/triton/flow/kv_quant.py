"""On-device Triton KV-cache quantization (`none`, `int8`, `fp8`, `int4_asymmetric`); 2-bit refused."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.dtype import parse_dtype


VALID_KV_QUANT_MODES = ("none", "int8", "int4_asymmetric")


@dataclass(frozen=True)
class QuantizedKV:
    """On-device quantized KV payload with scale, optional zero_point, and original metadata."""

    mode: str
    data: Tensor
    scale: Tensor
    zero_point: Tensor | None
    orig_shape: Tuple[int, ...]
    orig_dtype: DType


def _to_f32(t: Tensor) -> Tensor:
    return t if parse_dtype(str(t.dtype)) == DType.float32 else t.to(DType.float32)


def _abs_max_last(t_f32: Tensor) -> Tensor:
    abs_t = nbxtensor.abs(t_f32)
    m = nbxtensor.amax(abs_t, dim=-1, keepdim=True)
    return nbxtensor.clamp(m, min=1e-8)


class KVQuantAdapter:
    """100% on-device `nbxtensor` KV-cache adapter (`none`, `int8`, `fp8`, `int4_asymmetric`)."""

    def __init__(self, mode: str = "none"):
        normalized = str(mode or "none").strip().lower()
        if normalized in ("int2", "2-bit", "2bit", "q2"):
            raise ValueError(f"Unsupported KV quant mode {mode!r}: 2-bit KV quantization is not supported")
        if normalized == "fp8":
            raise ValueError("ZERO FALLBACK: Unsupported KV quant mode 'fp8': nbxtensor does not yet provide native float8_e4m3fn")
        if normalized not in VALID_KV_QUANT_MODES:
            raise ValueError(f"Unknown KV quant mode {mode!r}; expected one of {VALID_KV_QUANT_MODES}")
        self.mode = normalized

    def quantize(self, tensor: Tensor) -> QuantizedKV:
        """Quantize `tensor` on its current device using public `nbxtensor` ops only."""
        orig_dtype = parse_dtype(str(tensor.dtype))
        orig_shape = tuple(int(d) for d in tensor.shape)
        if self.mode == "none":
            return QuantizedKV("none", tensor, tensor, None, orig_shape, orig_dtype)

        t_f32 = _to_f32(tensor)
        if self.mode == "int8":
            scale = _abs_max_last(t_f32) / 127.0
            q = nbxtensor.clamp(nbxtensor.round(t_f32 / scale), min=-127.0, max=127.0).to(DType.int8)
            return QuantizedKV(self.mode, q, scale, None, orig_shape, orig_dtype)

        # int4_asymmetric: per-channel [0, 15] packed 2-per-byte in uint8 on-device
        t_min = -nbxtensor.amax(-t_f32, dim=-1, keepdim=True)
        t_max = nbxtensor.amax(t_f32, dim=-1, keepdim=True)
        scale = nbxtensor.clamp((t_max - t_min) / 15.0, min=1e-8)
        zp = nbxtensor.clamp(nbxtensor.round((-t_min) / scale), min=0.0, max=15.0)
        q4 = nbxtensor.clamp(nbxtensor.round(t_f32 / scale + zp), min=0.0, max=15.0)
        last = orig_shape[-1]
        if last % 2 != 0:
            raise ValueError(f"int4_asymmetric requires even head_dim, got shape {orig_shape}")
        pairs = q4.reshape(*orig_shape[:-1], last // 2, 2)
        flat = pairs.reshape(-1, 2)
        lo = flat[:, 0]
        hi = flat[:, 1]
        packed = (lo + hi * 16.0).to(DType.uint8).reshape(*orig_shape[:-1], last // 2)
        return QuantizedKV("int4_asymmetric", packed, scale, zp, orig_shape, orig_dtype)

    def dequantize(self, payload: QuantizedKV) -> Tensor:
        """Dequantize `payload` back to `orig_dtype` on-device."""
        if payload.mode == "none":
            return payload.data
        if payload.mode == "int8":
            out = _to_f32(payload.data) * payload.scale
            return out if payload.orig_dtype == DType.float32 else out.to(payload.orig_dtype)

        packed_f32 = payload.data.to(DType.float32)
        packed_u8 = payload.data
        fifteen = packed_u8 * 0 + 15
        lo = nbxtensor.bitwise_and(packed_u8, fifteen).to(DType.float32)
        hi = nbxtensor.floor(packed_f32 / 16.0)
        last_half = int(payload.orig_shape[-1]) // 2
        lo_c = lo.reshape(*payload.orig_shape[:-1], last_half, 1)
        hi_c = hi.reshape(*payload.orig_shape[:-1], last_half, 1)
        unpacked = nbxtensor.cat([lo_c, hi_c], dim=-1).reshape(*payload.orig_shape)
        out = (unpacked - payload.zero_point) * payload.scale
        return out if payload.orig_dtype == DType.float32 else out.to(payload.orig_dtype)

    def roundtrip(self, tensor: Tensor) -> Tensor:
        """Quantize and immediately dequantize `tensor` on-device."""
        if self.mode == "none":
            return tensor
        return self.dequantize(self.quantize(tensor))
