"""Calibration-free runtime weight quantizer (`int8` with persistent NBXQ1 cache).

Explicitly refuses 2-bit and PyTorch-slow int4 modes (`ZERO FALLBACK`).
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.core.state.quant_cache_layout import VALID_RUNTIME_QUANT_MODES as VALID_RUNTIME_QUANT_MODES
_MODE_CODES = {"int8": 1}
QUANT_CACHE_MAGIC = b"NBXQ1"


@dataclass(frozen=True)
class QuantizedWeight:
    """Quantized runtime weight payload with stable binary cache header."""

    mode: str
    data: torch.Tensor
    scale: torch.Tensor
    orig_shape: Tuple[int, ...]
    orig_dtype: torch.dtype
    pretransposed: bool = False

    @property
    def dtype(self) -> torch.dtype:
        return self.orig_dtype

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
            pretransposed=self.pretransposed,
        )

    def with_pretransposed(self, flag: bool = True) -> "QuantizedWeight":
        return QuantizedWeight(
            mode=self.mode,
            data=self.data,
            scale=self.scale,
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
            pretransposed=bool(flag),
        )

    def nbytes_total(self) -> int:
        return int(self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size())

    def header_bytes(self) -> bytes:
        mode_id = _MODE_CODES[self.mode]
        base = struct.pack("<5sBBHBB", QUANT_CACHE_MAGIC, 1, mode_id, 0, 0, len(self.orig_shape))
        dims = b"".join(struct.pack("<I", int(d)) for d in self.orig_shape)
        return base + dims


def quantize_tensor(tensor: torch.Tensor, mode: str = "int8") -> QuantizedWeight:
    """Quantize `tensor` using symmetric per-row `int8`."""
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode != "int8":
        raise ValueError(f"ZERO FALLBACK: quantize_tensor expects int8, got {mode!r}")
    if not tensor.is_floating_point() or tensor.ndim < 1:
        raise ValueError(f"ZERO FALLBACK: quantize_tensor requires floating tensor, got {tensor.dtype}")
    flat = tensor.float().reshape(-1, tensor.shape[-1])
    absmax = flat.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
    q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
    return QuantizedWeight("int8", q, scale, tuple(tensor.shape), tensor.dtype)


def dequantize_tensor(qw: QuantizedWeight, *, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Restore a `QuantizedWeight` to `out_dtype` (or `qw.orig_dtype`)."""
    target_dtype = out_dtype if out_dtype is not None else qw.orig_dtype
    w = (qw.data.float() * qw.scale).reshape(qw.orig_shape).to(dtype=target_dtype)
    return w.t() if qw.pretransposed and w.ndim == 2 else w


def _materialize_weight(weight: Union[torch.Tensor, QuantizedWeight], dtype: torch.dtype) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        return dequantize_tensor(weight, out_dtype=dtype)
    return weight


def quantized_linear(
    x: torch.Tensor,
    weight: Union[torch.Tensor, QuantizedWeight],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply linear projection; fast-path dense weights directly to `aten.linear`."""
    if not isinstance(weight, QuantizedWeight):
        return torch.ops.aten.linear(x, weight, bias)
    return F.linear(x, _materialize_weight(weight, x.dtype), bias)


def quantized_mm(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.mm` for dense tensors; dequantize `QuantizedWeight` on the fly."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.mm(a, b)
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
    """Fast-path `torch.addmm` for dense tensors; dequantize `QuantizedWeight` on the fly."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.addmm(bias, a, b, beta=beta, alpha=alpha)
    dtype = a.dtype if isinstance(a, torch.Tensor) else b.dtype
    return torch.ops.aten.addmm(bias, _materialize_weight(a, dtype), _materialize_weight(b, dtype), beta=beta, alpha=alpha)


def quantized_matmul(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.matmul` for dense tensors; dequantize `QuantizedWeight` on the fly."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.matmul(a, b)
    dtype = a.dtype if isinstance(a, torch.Tensor) else b.dtype
    return torch.ops.aten.matmul(_materialize_weight(a, dtype), _materialize_weight(b, dtype))


def resolve_quantized_linear_op(op_name: str):
    return {"mm": quantized_mm, "addmm": quantized_addmm, "matmul": quantized_matmul, "linear": quantized_linear}[op_name]
