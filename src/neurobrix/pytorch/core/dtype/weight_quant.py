"""Runtime weight quantization of the PyTorch branch: the torch counterpart of the tensor library's weight quantization
(`QuantizedWeight`, `quantize_tensor`, `quantized_linear` / `quantized_matmul`, the NBXQ1 file),
read by pytorch/core/runtime/runtime_quant.py as its Triton twin reads the library.

Storage, the library's layout: `int8` is `[N, K]` int8 codes and one float32 scale a row (`[N]`, max(amax / 127, 1e-8));
`int4` is one float32 scale a row and group of `group_size` input columns (`[N, K / group]`, max(amax / 7, 1e-8)) and
the codes `q + 8` as nibbles, the even column in the low nibble; `int4_hadamard` first rotates every group of the
weight's input columns by the orthonormal Hadamard matrix, and the activation is rotated the same way at the GEMM.

The GEMM is torch's own, chosen by a named rule on the device type and the activation dtype, never by trying a kernel:
  * int8 (`int8_gemm_route`): `aten::_weight_int8pack_mm` where the torch build registers it for the device and its
    kernel reads the activation dtype (CPU and MPS: fp32/fp16/bf16); else the weight-only GEMM of gpt-fast, the int8
    weight cast to the activation dtype, its product never rounded unscaled to a half dtype and its row scales never
    rounded at all: "cast" (fp32: the product in fp32, the fp32 scales on the output), "cast_fp32_out" (a half dtype
    where the device registers `aten::mm.dtype`: the product stored in fp32, scaled in fp32, then rounded), and
    "dequantize" (a half dtype elsewhere: the weight scaled in fp32, then rounded, before the product). A half GEMM
    takes "cast_fp32_out" only as a matrix-vector product (`int8_gemv_rows`, the Triton twin's cut): a larger one
    (a prefill) takes "dequantize", which widens no output. Each casts in row slices no wider in bytes than the whole
    weight at a half dtype (`cast_slices`); Prism prices what every route the device takes holds
    (`int8_gemm_transients`).
  * int4 (`int4_kernel_for`): torch's int4 pack and GEMM for the device type (CPU: `_weight_int4pack_mm_for_cpu`; CUDA
    from compute capability 8.0 and MPS: `_weight_int4pack_mm`), packed once when the weight moves to its device
    (`QuantizedWeight.to`); refused by name where the device has none.
The output is in the activation dtype; a bias is added after the product, out of place.
"""
from __future__ import annotations

import json
import logging
import math
import os
import struct
import uuid
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.pytorch.core.dtype.config import parse_dtype

logger = logging.getLogger(__name__)

QUANT_CACHE_MAGIC = b"NBXQ1"
_F32, _F16, _BF16 = torch.float32, torch.float16, torch.bfloat16
_FLOAT_DTYPES = (_F16, _BF16, _F32)
#: the dispatch key a torch device type registers its kernels under
_DISPATCH_KEYS = {"cpu": "CPU", "cuda": "CUDA", "mps": "MPS"}
#: the activation dtypes `aten::_weight_int8pack_mm` is taken for (its scales in the same dtype), by device type: the CPU
#: and MPS kernels read fp32/fp16/bf16, fp16 is not named: an fp16 row scale is subnormal below a row amax of 127 x
#: 2^-14 (7.7e-3) and 0 below 127 x 2^-24 (7.6e-6), so an fp16 activation takes the half gpt-fast routes, whose scales
#: stay fp32. CUDA is not named: its kernel (`weight_int8pack_mm_kernel(const float*, ...)`,
#: fp32 alone) is one GEMV a row of the activation, slower than the gpt-fast cast at every M measured on a V100
#: (N 18944, K 3584: 1.32 against 0.83 ms at M 1, 382 against 11.6 ms at M 1024)
INT8PACK_DTYPES = {"cpu": (_F32, _BF16), "mps": (_F32, _BF16)}
#: the half activation dtypes of the gpt-fast weight-only GEMM: an int8 code is up to 127 times the row scale, so a half
#: activation's product is stored in fp32 or its weight scaled before the product; fp32 holds its unscaled product
_HALF_DTYPES = (_F16, _BF16)
#: the bytes an element of a weight slice holds while each gpt-fast route runs: its cast in the activation dtype, and
#: for "dequantize" the fp32 scaled copy it rounds from
_SLICE_BYTES = {"cast": lambda dt: dt.itemsize, "cast_fp32_out": lambda dt: dt.itemsize,
                "dequantize": lambda dt: _F32.itemsize + dt.itemsize}
#: the bytes an element of the transient weight may take, a slice's cast at most the whole weight at this width: the
#: widest half dtype's
_TRANSIENT_ITEMSIZE = max(d.itemsize for d in (_F16, _BF16))
#: the bits of an int8 code, and the word one FMA lane reads: an int8 GEMM over M rows with M * 8 <= 32 is a
#: matrix-vector product, the cut the Triton twin's library dispatches its split-K GEMV at (M * quant_bits <= 32)
INT8_BITS = 8
_GEMV_WORD_BITS = 32


def dtype_name(dtype: torch.dtype) -> str:
    """The name of a torch dtype as the library writes a dtype (`float16`, `bfloat16`, `float32`, `int16`)."""
    return str(dtype).removeprefix("torch.")


def _base_mode(mode: str) -> str:
    return "int4" if mode in ("int4", "int4_hadamard") else mode


def _registered(op: str, device_type: str, overload: str = "default") -> bool:
    """Whether this torch build registers a kernel for `aten::<op>.<overload>` under the dispatch key of
    `device_type`."""
    key = _DISPATCH_KEYS.get(device_type)
    return key is not None and getattr(getattr(torch.ops.aten, op), overload).has_kernel_for_dispatch_key(key)


def int8_gemv_rows() -> int:
    """The most activation rows an int8 GEMM runs as a matrix-vector product: M * INT8_BITS <= 32, 4 rows, the Triton
    twin's GEMV cut. The one bound of the half routes: at most these rows a half GEMM takes "cast_fp32_out" (its fp32
    [M, N] output at most 4 x N x 4 bytes), past them "dequantize" (no widened output, so a prefill chunk is never
    priced an fp32 [tokens, N] output). A decode step of more rows (a speculative or n-gram verify of 4 drafts or more,
    a batched serve of more than 4 live requests) takes "dequantize" too: correct, at about 3x a one-row GEMV on a V100
    (N 18944, K 3584: 1.88 against 0.66 ms at M 1). The library's GEMV also asks K >= 256; the cut here keeps the
    row bound alone: K changes only what the GEMM holds (memory), both routes run any K."""
    return _GEMV_WORD_BITS // INT8_BITS


def int8_gemm_route(device_type: str, dtype: torch.dtype, rows: int) -> Optional[str]:
    """The int8 GEMM an activation of `dtype` and `rows` rows on a device of `device_type` runs through: "int8pack"
    (torch's `_weight_int8pack_mm`, registered for the device and named for that dtype), else a gpt-fast route (module
    docstring): "cast" (fp32), "cast_fp32_out" (a half dtype over at most `int8_gemv_rows()` rows where
    `aten::mm.dtype` is registered for the device), "dequantize" (any other half GEMM); None for any other dtype:
    refused by name at the GEMM."""
    return _int8_gemm_route(device_type, dtype, rows <= int8_gemv_rows())


@lru_cache(maxsize=None)
def _int8_gemm_route(device_type: str, dtype: torch.dtype, gemv: bool) -> Optional[str]:
    route = None
    if dtype in INT8PACK_DTYPES.get(device_type, ()) and _registered("_weight_int8pack_mm", device_type):
        route = "int8pack"
    elif dtype in _HALF_DTYPES:
        route = "cast_fp32_out" if gemv and _registered("mm", device_type, "dtype") else "dequantize"
    elif dtype == _F32:
        route = "cast"
    logger.info("[RuntimeQuant] int8 gemm: device=%s activation=%s rows%s%d route=%s%s", device_type,
                dtype_name(dtype), "<=" if gemv else ">", int8_gemv_rows(), route,
                f" cast_slices={cast_slices(route, dtype)}" if route in _SLICE_BYTES else "")
    return route


#: the routes are read once a device type, dtype and side of the GEMV cut: a test that changes the registration
#: clears them
int8_gemm_route.cache_clear = _int8_gemm_route.cache_clear


class Int4Kernel(NamedTuple):
    """Torch's int4 pack and GEMM on one device type: the facts its kernels impose (torch 2.14)."""
    packer: str                                  # the `torch.ops.aten` op that packs the weight
    kernel: str                                  # the `torch.ops.aten` op of the GEMM
    dtypes: Tuple[torch.dtype, ...]              # the activation dtypes it reads (its scales and zeros in the same)
    min_capability: Optional[Tuple[int, int]]    # the lowest compute capability its kernel image is built for
    n_multiple: int                              # the output rows its packing takes in one tile
    inner_k_tiles: Tuple[int, ...]               # the K tilings its packer accepts, widest first


# CPU: the packer reads the codes as int32 [N, K] and tiles 16 output rows. CUDA (tinygemm): bf16 alone, no kernel image
# below sm_80, the packer reads uint8 [N, K/2] with the even column in the high nibble and tiles 8 rows. MPS: the same
# packer input and tile, fp32/fp16/bf16 activations. The kernels read their scales in the activation dtype
# (`INT4_RUN_DTYPES`).
INT4_GEMMS = {
    "cpu": Int4Kernel("_convert_weight_to_int4pack_for_cpu", "_weight_int4pack_mm_for_cpu", (_F32, _F16, _BF16), None,
                      16, (2,)),
    "cuda": Int4Kernel("_convert_weight_to_int4pack", "_weight_int4pack_mm", (_BF16,), (8, 0), 8, (8, 4)),
    "mps": Int4Kernel("_convert_weight_to_int4pack", "_weight_int4pack_mm", (_F32, _F16, _BF16), None, 8, (2,)),
}


def int4_kernel_for(device_type: str, capability: Optional[Tuple[int, int]]) -> Int4Kernel:
    """Torch's int4 GEMM on a device of `device_type` (compute `capability`, None off CUDA), refused by name where the
    device has none."""
    spec = INT4_GEMMS.get(device_type)
    if spec is None:
        raise RuntimeError(f"ZERO FALLBACK: torch has no int4 weight GEMM on {device_type}")
    for op in (spec.packer, spec.kernel):
        if not _registered(op, device_type):
            raise RuntimeError(f"ZERO FALLBACK: this torch build registers no {_DISPATCH_KEYS[device_type]} kernel "
                               f"for aten::{op}")
    if spec.min_capability is not None and (capability is None or tuple(capability) < spec.min_capability):
        need = ".".join(map(str, spec.min_capability))
        have = ".".join(map(str, capability)) if capability is not None else "unknown"
        raise RuntimeError(f"ZERO FALLBACK: aten::{spec.kernel} is built for compute capability {need} and above; "
                           f"the device has {have}")
    return spec


#: the dtype a packed int4 GEMM runs an activation dtype in, its scales read in the same: an fp16 scale is subnormal below
#: a group amax of 7 x 2^-14 and 0 below 7 x 2^-24, so an fp16 activation runs the kernel in fp32 (activation, scales
#: and product unrounded) in row blocks (`int4_row_block`), each output block rounded once to fp16
INT4_RUN_DTYPES = {_F16: _F32}


#: the fp32 rows of `k` elements `hadamard_rotate` holds for one activation row: its fp32 copy, the rotated product,
#: and the rounded result with the finiteness check's masks (at most one more fp32 row), with margin
_ROTATION_F32_ROWS = 4


def int4_row_block(n: int, k: int, run: torch.dtype, rotate: bool = False, *, cast: bool = True) -> int:
    """The activation rows an int4 GEMM over an [n, k] weight runs at a time: as many as keep the block's transients
    within the packed codes' bytes (ceil(n / 2) x k), at least one. When `cast` is True (`run != x.dtype`,
    `INT4_RUN_DTYPES`), each row holds its `run` copy and its `run` output ([rows, k + n]); when `rotate` is True
    (int4_hadamard), each row holds the rotation's fp32 rows (`_ROTATION_F32_ROWS` of `k`)."""
    per_row = ((k + n) * run.itemsize if cast else 0) + (_ROTATION_F32_ROWS * k * _F32.itemsize if rotate else 0)
    return max(1, (math.ceil(n / 2) * k) // per_row)


def int4_gemm_transients(device_type: str, dtype: torch.dtype, mode: str) -> Tuple[Tuple[int, int, int], ...]:
    """What an `mode` (int4, int4_hadamard) GEMM holds beside its operands on a device of `device_type` for an
    activation of `dtype`, in the entries of `int8_gemm_transients`: an activation the kernel runs in another dtype
    (`INT4_RUN_DTYPES`), or rotated first (int4_hadamard), holds a row block's copies (`int4_row_block`), at most the
    packed codes' bytes: ceil(n / 2) rows of 1 byte, (2, 1, 0). Empty where the kernel runs the activation itself, or
    the device has no int4 GEMM reading it."""
    spec = INT4_GEMMS.get(device_type)
    blocked = dtype in INT4_RUN_DTYPES or mode == "int4_hadamard"
    return ((2, 1, 0),) if spec is not None and dtype in spec.dtypes and blocked else ()


#: The output rows an int4 weight must divide by for every device's int4 packing to take it: the runtime keeps any
#: other weight dense (`runtime_quant._is_eligible_linear`), and Prism prices it so.
INT4_ROW_MULTIPLE = math.lcm(*(s.n_multiple for s in INT4_GEMMS.values()))


@dataclass(frozen=True)
class QuantizedWeight:
    """A quantized 2D weight `[N, K]`. Unpacked (`kernel` None) `data` and `scale` are the NBXQ1 layout above; an int4
    weight moved to its device holds the operands of its device's int4 kernel instead (`kernel` names it): the packed
    codes and the scales and zeros `[K / group, N, 2]` in float32. `pretransposed` marks a weight bound where the graph
    reads `W.T`; the data is never transposed, the GEMM computes `x @ W.T` either way."""

    mode: str
    data: torch.Tensor
    scale: torch.Tensor
    orig_shape: Tuple[int, int]
    orig_dtype: torch.dtype
    group_size: int = 64
    pretransposed: bool = False
    kernel: Optional[str] = None

    @property
    def dtype(self) -> torch.dtype:
        return self.orig_dtype

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def ndim(self) -> int:
        return len(self.orig_shape)

    def nbytes_total(self) -> int:
        return int(self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size())

    def to(self, device: Union[str, torch.device]) -> "QuantizedWeight":
        """This weight on `device`; an int4 weight packed there for its device's int4 kernel (`int4_kernel_for`)."""
        dev = torch.device(device)
        if self.kernel is not None:
            if dev.type != self.device.type:
                raise RuntimeError(f"ZERO FALLBACK: an {self.mode} weight packed for aten::{self.kernel} on "
                                   f"{self.device.type} cannot move to {dev}: its packed layout belongs to that device")
            return replace(self, data=self.data.to(dev), scale=self.scale.to(dev))
        moved = replace(self, data=self.data.to(dev), scale=self.scale.to(dev))
        return _pack_int4(moved) if _base_mode(self.mode) == "int4" else moved

    def with_pretransposed(self, flag: bool = True) -> "QuantizedWeight":
        return replace(self, pretransposed=bool(flag))


@lru_cache(maxsize=None)
def _hadamard_matrix(size: int, device: str) -> torch.Tensor:
    """The orthonormal (and symmetric) Sylvester Hadamard matrix of `size`, a power of two, in fp32 on `device`."""
    h = torch.ones(1, 1)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / float(size) ** 0.5).to(device)


def _narrow(dtype: torch.dtype) -> bool:
    """`dtype` holds a smaller range than bf16 (fp16, fp8): a rotation of in-range values can leave it."""
    return dtype.is_floating_point and torch.finfo(dtype).max < torch.finfo(torch.bfloat16).max


def hadamard_rotate(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Rotate every `group_size` block of `x`'s last dimension by the orthonormal Hadamard matrix (its own inverse),
    computed in fp32 and returned in `x`'s dtype; a narrow activation the rotation takes out of its range is refused."""
    h = _hadamard_matrix(int(group_size), str(x.device))
    shape = x.shape
    rotated = (x.float().reshape(*shape[:-1], shape[-1] // group_size, group_size) @ h).reshape(shape)
    out = rotated.to(x.dtype)
    if _narrow(x.dtype) and bool((~torch.isfinite(out) & torch.isfinite(rotated)).any()):
        raise RuntimeError(f"ZERO FALLBACK: a {dtype_name(x.dtype)} activation rotated by the Hadamard matrix "
                           f"(group {group_size}) leaves the dtype's range ({rotated.abs().max().item():.6g}), where the "
                           f"unrotated one fits it")
    return out


def quantize_tensor(tensor: torch.Tensor, mode: str = "int8", *, group_size: int = 64) -> QuantizedWeight:
    """Quantize a 2D float weight `[N, K]` (fp16/bf16/fp32) to `int8`, `int4` or `int4_hadamard`, in fp32 on its own
    device (`torch.round`: half to even), into the NBXQ1 layout."""
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode == "none":
        raise ValueError(f"ZERO FALLBACK: quantize_tensor expects int8, int4 or int4_hadamard, got {mode!r}")
    if tensor.ndim != 2:
        raise ValueError(f"ZERO FALLBACK: quantize_tensor expects a 2D tensor, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"ZERO FALLBACK: quantize_tensor requires float16/bfloat16/float32 input, got {tensor.dtype}")
    n, k = int(tensor.shape[0]), int(tensor.shape[1])
    w = tensor.float()
    if norm_mode == "int8":
        scale = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        return QuantizedWeight("int8", q.contiguous(), scale.reshape(n).contiguous(), (n, k), tensor.dtype,
                               group_size=int(group_size))
    g = int(group_size)
    if k % 2 or k % g:
        raise ValueError(f"ZERO FALLBACK: K={k} must be divisible by 2 and group_size={g} for int4")
    if norm_mode == "int4_hadamard":
        w = hadamard_rotate(w, g)
    grouped = w.reshape(n, k // g, g)
    scale = (grouped.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = (torch.clamp(torch.round(grouped / scale), -8, 7) + 8).to(torch.uint8).reshape(n, k)
    nibbles = q[:, 0::2] | (q[:, 1::2] << 4)
    return QuantizedWeight(norm_mode, nibbles.contiguous(), scale.reshape(n, k // g).contiguous(), (n, k),
                           tensor.dtype, group_size=g)


def int4_codes(qw: QuantizedWeight) -> torch.Tensor:
    """The `[N, K]` int32 codes `q + 8` (0..15) of an unpacked int4 weight: the CPU packer's input."""
    lo, hi = (qw.data & 0x0F).to(torch.int32), (qw.data >> 4).to(torch.int32)
    return torch.stack([lo, hi], dim=-1).reshape(qw.data.shape[0], -1)


def int4pack_bytes(qw: QuantizedWeight) -> torch.Tensor:
    """The `[N, K/2]` uint8 the CUDA and MPS packer reads: the even column's code in the high nibble (torch's own
    `w[:, ::2] << 4 | w[:, 1::2]`), the NBXQ1 nibbles swapped."""
    return (((qw.data & 0x0F) << 4) | (qw.data >> 4)).contiguous()


def _pack_int4(qw: QuantizedWeight) -> QuantizedWeight:
    """An unpacked int4 weight already on its device, packed for its device's int4 kernel (scales and zeros in fp32)."""
    dev = qw.device
    spec = int4_kernel_for(dev.type, tuple(torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else None)
    n, k = int(qw.orig_shape[0]), int(qw.orig_shape[1])
    if n % spec.n_multiple:
        raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight {tuple(qw.orig_shape)} has {n} output rows; "
                           f"aten::{spec.packer} packs them by {spec.n_multiple}")
    tiles = next(t for t in spec.inner_k_tiles if k % (t * 16) == 0)
    pack = getattr(torch.ops.aten, spec.packer)
    packed = pack(int4_codes(qw).contiguous(), tiles) if dev.type == "cpu" else pack(int4pack_bytes(qw), tiles)
    scale = qw.scale.float().t()
    scales_and_zeros = torch.stack([scale, torch.zeros_like(scale)], dim=-1).contiguous()
    return replace(qw, data=packed, scale=scales_and_zeros, kernel=spec.kernel)


def cast_slices(route: str, dtype: torch.dtype) -> int:
    """The row slices a gpt-fast `route` casts an int8 weight in for an activation of `dtype`: as many as keep the
    bytes each slice holds (`_SLICE_BYTES`) no wider than the whole weight at a half dtype, within one row where the
    rows do not divide: "cast" fp32 2, "cast_fp32_out" 1, "dequantize" 3. Prism prices the largest slice
    (`prism/quant_price.gemm_transient_bytes`)."""
    return math.ceil(_SLICE_BYTES[route](dtype) / _TRANSIENT_ITEMSIZE)


def _per_slice(x2: torch.Tensor, qw: QuantizedWeight, slices: int, gemm) -> torch.Tensor:
    if slices == 1:
        return gemm(x2, qw.data, qw.scale)
    rows = math.ceil(qw.data.shape[0] / slices)
    return torch.cat([gemm(x2, w, s) for w, s in zip(qw.data.split(rows), qw.scale.split(rows))], dim=-1)


def _cast(x2, w, s):
    """fp32: the product of the cast codes, then the fp32 row scales on the output."""
    return F.linear(x2, w.to(x2.dtype)).mul_(s)


def _cast_fp32_out(x2, w, s):
    """A half dtype: the product of the cast codes stored in fp32 (`aten::mm.dtype`), scaled in fp32, then rounded."""
    return torch.mm(x2, w.to(x2.dtype).t(), out_dtype=_F32).mul_(s).to(x2.dtype)


def _dequantize(x2, w, s):
    """A half GEMM past the GEMV cut, or any half GEMM where `aten::mm.dtype` is not registered: the codes scaled in
    fp32, rounded to the activation dtype, the product."""
    return F.linear(x2, w.to(_F32).mul_(s.unsqueeze(1)).to(x2.dtype))


_GPT_FAST_GEMMS = {"cast": _cast, "cast_fp32_out": _cast_fp32_out, "dequantize": _dequantize}


def route_transient(route: str, dtype: torch.dtype) -> Tuple[int, int, int]:
    """What a gpt-fast GEMM of `route` holds beside its operands while it runs, for an activation of `dtype`: (the row
    slices it casts the weight in, the bytes an element of a slice holds, the bytes an element of its [M, N] output
    holds before it is rounded to `dtype`, 0 where it is not widened)."""
    return cast_slices(route, dtype), _SLICE_BYTES[route](dtype), _F32.itemsize if route == "cast_fp32_out" else 0


def int8_gemm_transients(device_type: str, dtype: torch.dtype) -> Tuple[Tuple[int, int, int], ...]:
    """What an int8 GEMM holds beside its operands on a device of `device_type` for an activation of `dtype`, one
    entry a route it takes there (a GEMV of at most `int8_gemv_rows()` rows, and a larger GEMM): (the row slices it
    casts the weight in, the bytes an element of a slice holds, the bytes an output column holds widened: at most
    `int8_gemv_rows()` rows times 4 on "cast_fp32_out", 0 elsewhere). Empty where no route casts its weight. Prism
    prices the largest (`prism/quant_price.gemm_transient_bytes`)."""
    gemv = int8_gemv_rows()
    out = []
    for rows in (gemv, gemv + 1):
        route = int8_gemm_route(device_type, dtype, rows)
        if route not in _SLICE_BYTES:
            continue
        slices, item, out_item = route_transient(route, dtype)
        entry = (slices, item, out_item * rows)
        if entry not in out:
            out.append(entry)
    return tuple(out)


def _int8_gemm(x2: torch.Tensor, qw: QuantizedWeight) -> torch.Tensor:
    route = int8_gemm_route(x2.device.type, x2.dtype, int(x2.shape[0]))
    if route == "int8pack":
        return getattr(torch.ops.aten, "_weight_int8pack_mm")(x2.contiguous(), qw.data, qw.scale.to(x2.dtype))
    if route in _GPT_FAST_GEMMS:
        return _per_slice(x2, qw, cast_slices(route, x2.dtype), _GPT_FAST_GEMMS[route])
    raise RuntimeError(f"ZERO FALLBACK: an int8 weight has no GEMM for a {dtype_name(x2.dtype)} activation on "
                       f"{x2.device.type}: this torch build registers no aten::_weight_int8pack_mm reading it there")


def _int4_gemm(x2: torch.Tensor, qw: QuantizedWeight) -> torch.Tensor:
    if qw.kernel is None:
        raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight reached a GEMM unpacked; it is packed when it moves to "
                           f"its device (`QuantizedWeight.to`)")
    spec = INT4_GEMMS[x2.device.type]
    if x2.dtype not in spec.dtypes:
        raise RuntimeError(f"ZERO FALLBACK: aten::{qw.kernel} on {x2.device.type} reads "
                           f"{'/'.join(dtype_name(d) for d in spec.dtypes)} activations, not {dtype_name(x2.dtype)}")
    kernel = getattr(torch.ops.aten, qw.kernel)
    run, rotate = INT4_RUN_DTYPES.get(x2.dtype, x2.dtype), qw.mode == "int4_hadamard"
    cast = run != x2.dtype
    if not cast and not rotate:
        return kernel(x2.contiguous(), qw.data, qw.group_size, qw.scale.to(x2.dtype))
    n, k = int(qw.orig_shape[0]), int(qw.orig_shape[1])
    rows, scale = int4_row_block(n, k, run, rotate, cast=cast), qw.scale.to(run)
    if not cast and x2.shape[0] <= rows:
        return kernel(hadamard_rotate(x2, qw.group_size).contiguous(), qw.data, qw.group_size, scale)
    out = x2.new_empty(x2.shape[0], n)
    for start in range(0, x2.shape[0], rows):
        block = x2[start:start + rows]
        if rotate:
            block = hadamard_rotate(block, qw.group_size)
        out[start:start + rows] = kernel((block.to(run) if cast else block).contiguous(), qw.data, qw.group_size, scale)
    return out


def quantized_linear(x: torch.Tensor, weight: Union[QuantizedWeight, torch.Tensor],
                     bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """`x @ weight.T (+ bias)` through the weight's quantized GEMM, in `x`'s dtype; the bias is added after, out of place."""
    if not isinstance(weight, QuantizedWeight):
        return F.linear(x, weight, bias)
    x2 = x.reshape(-1, x.shape[-1])
    y = _int8_gemm(x2, weight) if weight.mode == "int8" else _int4_gemm(x2, weight)
    y = y.reshape(*x.shape[:-1], int(weight.orig_shape[0]))
    if bias is not None:
        y = y + bias
    return y.to(x.dtype)


def quantized_matmul(a: torch.Tensor, b: Union[QuantizedWeight, torch.Tensor]) -> torch.Tensor:
    """`a @ b` where `b` may be a `QuantizedWeight` (its product is `a @ W.T`, `W` the `[N, K]` weight)."""
    if not isinstance(b, QuantizedWeight):
        return torch.matmul(a, b)
    return quantized_linear(a, b, bias=None)


def save_quantized_tensor(qw: QuantizedWeight, path: Union[str, os.PathLike]) -> Path:
    """Write an unpacked `QuantizedWeight` atomically as NBXQ1: magic, u32 header length, JSON header, data, scale."""
    if qw.kernel is not None:
        raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight packed for aten::{qw.kernel} has no NBXQ1 layout")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_cpu, scale_cpu = qw.data.detach().cpu().contiguous(), qw.scale.detach().cpu().contiguous()
    data_raw, scale_raw = data_cpu.numpy().tobytes(), scale_cpu.numpy().tobytes()
    header = {
        "mode": qw.mode,
        "orig_shape": list(qw.orig_shape),
        "orig_dtype": dtype_name(qw.orig_dtype),
        "group_size": int(qw.group_size),
        "pretransposed": bool(qw.pretransposed),
        "data_shape": list(data_cpu.shape),
        "data_dtype": dtype_name(data_cpu.dtype),
        "data_nbytes": len(data_raw),
        "scale_shape": list(scale_cpu.shape),
        "scale_dtype": dtype_name(scale_cpu.dtype),
        "scale_nbytes": len(scale_raw),
    }
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(QUANT_CACHE_MAGIC + struct.pack("<I", len(hdr)) + hdr + data_raw + scale_raw)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


def load_quantized_tensor(path: Union[str, os.PathLike], *, device: Union[str, torch.device] = "cpu") -> QuantizedWeight:
    """Read an NBXQ1 file into a `QuantizedWeight` on `device` (`QuantizedWeight.to`: int4 packed there)."""
    blob = Path(path).read_bytes()
    if blob[:len(QUANT_CACHE_MAGIC)] != QUANT_CACHE_MAGIC or len(blob) < len(QUANT_CACHE_MAGIC) + 4:
        raise ValueError(f"ZERO FALLBACK: invalid NBXQ1 header in {path}")
    offset = len(QUANT_CACHE_MAGIC)
    (hdr_len,) = struct.unpack_from("<I", blob, offset)
    offset += 4
    hdr = json.loads(blob[offset:offset + hdr_len].decode("utf-8"))
    offset += hdr_len
    data_n, scale_n = int(hdr["data_nbytes"]), int(hdr["scale_nbytes"])
    if len(blob) < offset + data_n + scale_n:
        raise ValueError(f"ZERO FALLBACK: truncated NBXQ1 payload in {path}")

    def _tensor(raw: bytes, dtype: str, shape) -> torch.Tensor:
        flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(parse_dtype(dtype))
        return flat.reshape(tuple(int(d) for d in shape)).clone()

    data = _tensor(blob[offset:offset + data_n], hdr["data_dtype"], hdr["data_shape"])
    scale = _tensor(blob[offset + data_n:offset + data_n + scale_n], hdr["scale_dtype"], hdr["scale_shape"])
    qw = QuantizedWeight(hdr["mode"], data, scale, tuple(int(d) for d in hdr["orig_shape"]),
                         parse_dtype(hdr["orig_dtype"]), group_size=int(hdr["group_size"]),
                         pretransposed=bool(hdr["pretransposed"]))
    return qw.to(device)
