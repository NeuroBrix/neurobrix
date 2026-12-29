"""GPU-native PyTorch KV cache quantization helpers (`none`, `int8`, `fp8`, `int4_asymmetric`; zero 2-bit)."""
from __future__ import annotations

from typing import Optional, Tuple
import torch

_VALID_MODES = ("none", "int8", "fp8", "int4_asymmetric")


def _norm_mode(mode: str) -> str:
    norm = str(mode or "none").strip().lower()
    if norm not in _VALID_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported kv_quant={mode!r}; expected one of {_VALID_MODES}")
    return norm


def fp8_storage_dtype(device) -> torch.dtype:
    """Element type of the fp8 codes on `device`: Metal has no float8 tensor, so it holds the same bytes as uint8."""
    return torch.uint8 if torch.device(device).type == "mps" else torch.float8_e4m3fn


def e4m3fn_bytes(x: torch.Tensor) -> torch.Tensor:
    """The E4M3FN byte (uint8) of each float32 value within +-448, the one torch's own float8 cast writes: half to even,
    subnormals and signed zeros included, NaN as 0x7F."""
    bits = x.view(torch.int32)
    exponent = (((bits >> 23) & 0xFF) - 127).clamp_min(-6)                          # -6: the subnormals' step
    steps = torch.round(x.abs() * ((130 - exponent) << 23).view(torch.float32))     # |x| * 2**(3 - exponent), exact
    code = ((exponent + 6) << 3) + torch.nan_to_num(steps).to(torch.int32) + ((bits >> 31) & 1) * 128
    return torch.where(torch.isnan(x), torch.full_like(code, 0x7F), code).to(torch.uint8)


def e4m3fn_floats(codes: torch.Tensor) -> torch.Tensor:
    """float32 values of E4M3FN bytes, held as float8 or as uint8 (`fp8_storage_dtype`, a host store)."""
    if codes.dtype != torch.uint8:
        return codes.float()
    if fp8_storage_dtype(codes.device) != torch.uint8:
        return codes.view(torch.float8_e4m3fn).float()
    table = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return table.to(codes.device)[codes.int()]


def quantize_kv_slot(
    t: torch.Tensor,
    mode: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Quantize KV tensor `[..., D]` on `t.device` (`int8` | `fp8` | `int4_asymmetric`)."""
    norm = mode if mode in _VALID_MODES else _norm_mode(mode)
    if norm == "none":
        return t, None, None
    t_f = t.float()
    if norm == "int8":
        amax = t_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / 127.0
        q = torch.clamp(torch.round(t_f / scale), -127, 127).to(torch.int8)
        return q, scale.squeeze(-1), None
    if norm == "fp8":
        amax = t_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        scale = amax / fp8_max
        q = (t_f / scale).clamp(-fp8_max, fp8_max)
        q = e4m3fn_bytes(q) if fp8_storage_dtype(t.device) == torch.uint8 else q.to(torch.float8_e4m3fn)
        return q, scale.squeeze(-1), None
    # int4_asymmetric packed 2-per-byte in uint8
    dim = int(t.shape[-1])
    if dim % 2 != 0:
        raise ValueError(f"ZERO FALLBACK: int4_asymmetric requires even head_dim, got {dim}")
    t_min = t_f.amin(dim=-1, keepdim=True).clamp_max(0)     # 0.0 stays in the range: the zero point is one of the 16 codes
    t_max = t_f.amax(dim=-1, keepdim=True).clamp_min(0)
    scale = ((t_max - t_min) / 15.0).clamp_min(1e-8)
    zp = torch.clamp(torch.round(-t_min / scale), 0, 15)
    q4 = torch.clamp(torch.round(t_f / scale + zp), 0, 15).to(torch.uint8)
    packed = (q4[..., 0::2] & 0x0F) | ((q4[..., 1::2] & 0x0F) << 4)
    return packed, scale.squeeze(-1), zp.squeeze(-1)


def dequantize_kv_slot(
    q: torch.Tensor,
    scale: Optional[torch.Tensor],
    zp: Optional[torch.Tensor],
    mode: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize KV tensor back to `out_dtype` on `q.device`."""
    norm = mode if mode in _VALID_MODES else _norm_mode(mode)
    if norm == "none":
        return q.to(out_dtype) if q.dtype != out_dtype else q
    if scale is None:
        raise ValueError(f"ZERO FALLBACK: dequantize_kv_slot(mode={norm!r}) requires non-None scale")
    if norm in ("int8", "fp8"):
        return ((q.float() if norm == "int8" else e4m3fn_floats(q)) * scale.unsqueeze(-1)).to(out_dtype)
    # int4_asymmetric
    if zp is None:
        raise ValueError("ZERO FALLBACK: dequantize_kv_slot(mode='int4_asymmetric') requires non-None zp")
    lo = (q & 0x0F).float()
    hi = ((q >> 4) & 0x0F).float()
    unpacked = torch.stack((lo, hi), dim=-1).flatten(-2)
    return ((unpacked - zp.unsqueeze(-1)) * scale.unsqueeze(-1)).to(out_dtype)
