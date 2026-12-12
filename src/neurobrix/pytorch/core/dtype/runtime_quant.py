"""Calibration-free runtime weight quantizer: none, INT8, and group INT4 (+ Hadamard).

Explicitly refuses 2-bit quantization (`ZERO FALLBACK`, owner rule TG-45782012).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from neurobrix.core.state.price import validate_weight_quant_option

VALID_RUNTIME_QUANT_MODES = ("none", "int8", "int4")
_MODE_CODES = {"none": 0, "int8": 1, "int4": 2}
QUANT_CACHE_MAGIC = b"NBXQ1"


def parse_weight_quant_mode(mode: Optional[str]) -> Tuple[str, bool]:
    """Validate CLI `--quantize-weights` mode and return `(base_mode, hadamard)`."""
    norm = validate_weight_quant_option(mode)
    if norm == "int4_hadamard":
        return "int4", True
    return norm, False


def walsh_hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along the last dimension (`n` must be power of 2)."""
    n = int(x.shape[-1])
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"ZERO FALLBACK: Hadamard dimension must be a power of 2, got {n}")
    out = x.float().reshape(-1, n)
    h = 1
    while h < n:
        out = out.reshape(-1, n // (2 * h), 2, h)
        even = out[:, :, 0, :]
        odd = out[:, :, 1, :]
        out = torch.cat((even + odd, even - odd), dim=-1).reshape(-1, n)
        h *= 2
    return (out / math.sqrt(n)).reshape(x.shape)


@dataclass(frozen=True)
class QuantizedWeight:
    """Quantized runtime weight payload with stable binary cache header."""

    mode: str
    data: torch.Tensor
    scale: torch.Tensor
    orig_shape: Tuple[int, ...]
    orig_dtype: torch.dtype
    group_size: int = 0
    hadamard: bool = False
    pretransposed: bool = False

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def ndim(self) -> int:
        return len(self.orig_shape)

    def to(self, device: Union[str, torch.device]) -> "QuantizedWeight":
        return QuantizedWeight(
            mode=self.mode,
            data=self.data.to(device),
            scale=self.scale.to(device),
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
            group_size=self.group_size,
            hadamard=self.hadamard,
            pretransposed=self.pretransposed,
        )

    def with_pretransposed(self, flag: bool = True) -> "QuantizedWeight":
        return QuantizedWeight(
            mode=self.mode,
            data=self.data,
            scale=self.scale,
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
            group_size=self.group_size,
            hadamard=self.hadamard,
            pretransposed=bool(flag),
        )

    def nbytes_total(self) -> int:
        return int(self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size())

    def header_bytes(self) -> bytes:
        mode_id = _MODE_CODES[self.mode]
        base = struct.pack(
            "<5sBBHBB",
            QUANT_CACHE_MAGIC,
            1,
            mode_id,
            int(self.group_size),
            int(self.hadamard),
            len(self.orig_shape),
        )
        dims = b"".join(struct.pack("<I", int(d)) for d in self.orig_shape)
        return base + dims


def _quantize_int4_groups(
    fp32: torch.Tensor,
    group_size: int,
    hadamard: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if int(group_size) < 2 or int(group_size) % 2 != 0:
        raise ValueError(f"ZERO FALLBACK: int4 group_size must be even and >= 2, got {group_size}")
    if fp32.shape[-1] % group_size != 0:
        raise ValueError(
            f"ZERO FALLBACK: last dim {fp32.shape[-1]} must be divisible by group_size={group_size}"
        )
    grouped = fp32.reshape(-1, group_size)
    if hadamard:
        grouped = walsh_hadamard_transform(grouped)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0.0, absmax / 7.0, torch.ones_like(absmax))
    q = torch.clamp(torch.round(grouped / scale), -7, 7).to(torch.int8) + 8
    packed = (q[:, 0::2].to(torch.uint8) & 0x0F) | ((q[:, 1::2].to(torch.uint8) & 0x0F) << 4)
    return packed, scale


def quantize_tensor(
    tensor: torch.Tensor,
    mode: str = "int8",
    *,
    group_size: int = 64,
    hadamard: bool = False,
) -> QuantizedWeight:
    """Quantize `tensor` using `none`, symmetric `int8`, or group `int4` (+ optional Hadamard)."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(
            f"ZERO FALLBACK: unsupported runtime_quant mode {mode!r} "
            f"(supported: {VALID_RUNTIME_QUANT_MODES}; 2-bit is explicitly refused)"
        )
    if norm_mode == "none":
        return QuantizedWeight("none", tensor, torch.ones((1,), dtype=torch.float32), tuple(tensor.shape), tensor.dtype)

    if not tensor.is_floating_point() or tensor.ndim < 1:
        raise ValueError(f"ZERO FALLBACK: quantize_tensor requires floating tensor, got {tensor.dtype}")

    fp32 = tensor.float()
    if norm_mode == "int8":
        flat = fp32.reshape(-1, fp32.shape[-1])
        absmax = flat.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
        q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
        return QuantizedWeight("int8", q, scale, tuple(tensor.shape), tensor.dtype)

    packed, scale = _quantize_int4_groups(fp32, int(group_size), bool(hadamard))
    return QuantizedWeight(
        "int4",
        packed,
        scale,
        tuple(tensor.shape),
        tensor.dtype,
        group_size=int(group_size),
        hadamard=bool(hadamard),
    )


def _apply_group_hadamard(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply orthonormal Walsh-Hadamard transform along the last dim of `x` in `group_size` blocks."""
    orig_shape = x.shape
    return walsh_hadamard_transform(x.reshape(-1, int(group_size))).reshape(orig_shape).to(dtype=x.dtype)


def dequantize_tensor(
    qw: QuantizedWeight,
    *,
    out_dtype: Optional[torch.dtype] = None,
    apply_hadamard: bool = True,
) -> torch.Tensor:
    """Restore a `QuantizedWeight` to `out_dtype` (or `qw.orig_dtype`)."""
    target_dtype = out_dtype if out_dtype is not None else qw.orig_dtype
    if qw.mode == "none":
        w = qw.data.to(dtype=target_dtype) if qw.data.dtype != target_dtype else qw.data
    elif qw.mode == "int8":
        w = (qw.data.float() * qw.scale).reshape(qw.orig_shape).to(dtype=target_dtype)
    else:
        lo = (qw.data & 0x0F).to(torch.int8) - 8
        hi = ((qw.data >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).reshape(-1, qw.group_size).float() * qw.scale
        if apply_hadamard and qw.hadamard:
            unpacked = walsh_hadamard_transform(unpacked)
        w = unpacked.reshape(qw.orig_shape).to(dtype=target_dtype)
    return w.t() if qw.pretransposed and w.ndim == 2 else w


def _materialize_weight(
    weight: Union[torch.Tensor, QuantizedWeight],
    dtype: torch.dtype,
    *,
    apply_hadamard: bool = True,
) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        return dequantize_tensor(weight, out_dtype=dtype, apply_hadamard=apply_hadamard)
    return weight.to(dtype=dtype) if weight.dtype != dtype else weight


def quantized_linear(
    x: torch.Tensor,
    weight: Union[torch.Tensor, QuantizedWeight],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply linear projection; for `hadamard` weights, rotate `x` instead of `W`."""
    if isinstance(weight, QuantizedWeight) and weight.hadamard and not weight.pretransposed:
        x = _apply_group_hadamard(x, weight.group_size)
        return F.linear(x, _materialize_weight(weight, x.dtype, apply_hadamard=False), bias)
    return F.linear(x, _materialize_weight(weight, x.dtype), bias)


def quantized_mm(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.mm` for dense tensors; rotate activation `a` for pretransposed Hadamard `b`."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.mm(a, b)
    if isinstance(b, QuantizedWeight) and b.hadamard and b.pretransposed and not isinstance(a, QuantizedWeight):
        a_rot = _apply_group_hadamard(a, b.group_size)
        return torch.ops.aten.mm(a_rot, _materialize_weight(b, a_rot.dtype, apply_hadamard=False))
    dtype = a.dtype if isinstance(a, torch.Tensor) else b.dtype
    return torch.ops.aten.mm(_materialize_weight(a, dtype), _materialize_weight(b, dtype))


def quantized_addmm(
    bias: torch.Tensor,
    a: torch.Tensor,
    b: Union[torch.Tensor, QuantizedWeight],
    *,
    beta: float = 1,
    alpha: float = 1,
) -> torch.Tensor:
    """Fast-path `torch.addmm` for dense tensors; rotate activation `a` for pretransposed Hadamard `b`."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.addmm(bias, a, b, beta=beta, alpha=alpha)
    if isinstance(b, QuantizedWeight) and b.hadamard and b.pretransposed and not isinstance(a, QuantizedWeight):
        a_rot = _apply_group_hadamard(a, b.group_size)
        return torch.ops.aten.addmm(bias, a_rot, _materialize_weight(b, a_rot.dtype, apply_hadamard=False), beta=beta, alpha=alpha)
    dtype = a.dtype if isinstance(a, torch.Tensor) else b.dtype
    return torch.ops.aten.addmm(bias, _materialize_weight(a, dtype), _materialize_weight(b, dtype), beta=beta, alpha=alpha)


def quantized_matmul(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.matmul` for dense tensors; rotate activation `a` for pretransposed Hadamard `b`."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.matmul(a, b)
    if isinstance(b, QuantizedWeight) and b.hadamard and b.pretransposed and not isinstance(a, QuantizedWeight):
        a_rot = _apply_group_hadamard(a, b.group_size)
        return torch.ops.aten.matmul(a_rot, _materialize_weight(b, a_rot.dtype, apply_hadamard=False))
    dtype = a.dtype if isinstance(a, torch.Tensor) else b.dtype
    return torch.ops.aten.matmul(_materialize_weight(a, dtype), _materialize_weight(b, dtype))


def measure_quant_loss(original: torch.Tensor, restored: torch.Tensor) -> Dict[str, float]:
    """Return reconstruction `mse`, `rmse`, and `cosine_similarity` in FP32."""
    a = original.float().reshape(-1)
    b = restored.float().reshape(-1)
    mse = float(F.mse_loss(b, a).item())
    cos = float(F.cosine_similarity(b, a, dim=0).item())
    return {"mse": mse, "rmse": math.sqrt(mse), "cosine_similarity": cos}


def resolve_quantized_linear_op(op_name: str):
    return {"mm": quantized_mm, "addmm": quantized_addmm, "matmul": quantized_matmul, "linear": quantized_linear}[op_name]
