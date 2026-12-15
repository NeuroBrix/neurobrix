"""Calibration-free runtime weight quantizer (`int8`, `int4`, `int4_hadamard`) with a persistent NBXQ1 cache.

`int8` is symmetric per output row; `int4` is symmetric per group of `INT4_GROUP_SIZE` input columns, stored as the nibble
`q + 8` (even column in the low nibble), and `int4_hadamard` first rotates every group of the weight's input columns by the
orthonormal Hadamard matrix, so the activations are rotated the same way at the GEMM (the Triton branch's semantics).

A quantized weight runs through torch's native weight-only GEMM where the device has one for its compute dtype
(`fused_gemm_for`, the one capability rule; a half activation is widened to the fp32 a kernel reads), bound once when the
weight reaches its device (`bind_fused_gemm`). A kernel bounded to a GEMV (`FusedGemm.gemv_bits`) computes the decode rows,
and a wider product, like an `int8` weight with no kernel, runs the dense GEMM of its dequantized row tiles, as many rows at
once as the device's free bytes hold (`_quantized_product`, the Triton twin's per-tile dequant). An `int4` weight with no
kernel is refused by name: the PyTorch branch has no int4 GEMM of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import struct
from typing import Callable, Optional, Tuple, Union

import torch

from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.pytorch.torch_device_memory import usable_bytes as _free_device_bytes
from neurobrix.core.state.quant_cache_layout import VALID_RUNTIME_QUANT_MODES as VALID_RUNTIME_QUANT_MODES

_MODE_CODES = {"int8": 1, "int4": 2, "int4_hadamard": 3}
QUANT_CACHE_MAGIC = b"NBXQ1"
#: input columns per int4 scale, the Triton branch's group (nbxtensor `quantize_weight_2d`), one the native kernels accept
INT4_GROUP_SIZE = 64


@dataclass(frozen=True)
class FusedGemm:
    """One native weight-only GEMM: the facts its kernel imposes, read from torch 2.14's registrations and kernel checks."""

    kernel: str                                  # the `torch.ops.aten` op
    packer: Optional[str]                        # the `torch.ops.aten` op that packs its weight, None: read as it is
    dispatch_key: str                            # the key the build must register it for
    dtypes: Tuple[torch.dtype, ...]              # the activation dtypes it reads (its scales take the same dtype)
    min_capability: Optional[Tuple[int, int]]    # the lowest compute capability its kernel image is built for
    n_multiple: int                              # the output rows its packing takes in one tile
    #: rows x weight bits up to which the kernel computes a product (a weight-streaming GEMV); above it the weight's
    #: tiles are dequantized for the device's dense GEMM. The nbxtensor rule its Triton twin runs by
    #: (`quantized_matmul_gpu`: Split-K GEMV while `M * quant_bits <= 32`, the 32-bit FMA word measured on V100, a
    #: Tensor-Core GEMM above). None: the kernel computes every product.
    gemv_bits: Optional[int] = None

    def reads(self, dtype: torch.dtype) -> Optional[torch.dtype]:
        """The dtype this kernel reads a `dtype` activation in: `dtype` itself, else the narrowest of its own dtypes
        that holds every `dtype` value exactly (an fp16 or bf16 activation widened to fp32), else None. The kernel
        accumulates in fp32 and the product returns to the activation's dtype (`_fused_linear`), so a widened
        activation computes what the dense GEMM of that dtype computes, without the weight ever dequantized."""
        if dtype in self.dtypes:
            return dtype
        held = [d for d in self.dtypes if d.is_floating_point and torch.promote_types(dtype, d) == d]
        return min(held, key=lambda d: torch.finfo(d).bits) if held else None


_F32, _F16, _BF16 = torch.float32, torch.float16, torch.bfloat16
# int8: `_weight_int8pack_mm` (CPU: f32/f16/bf16; CUDA: `weight_int8pack_mm_kernel(const float*, ...)` reads fp32 alone,
# built for every arch: a half activation is widened to it, `FusedGemm.reads`). int4: the CPU kernel packs 16 output rows;
# the CUDA tinygemm kernel takes bf16 alone
# (`A.dtype() == at::kBFloat16`) and its translation unit holds no function below sm_80: a lower card has no int4 kernel image.
_FUSED_GEMMS = {
    ("cpu", "int8"): FusedGemm("_weight_int8pack_mm", None, "CPU", (_F32, _F16, _BF16), None, 1),
    ("cuda", "int8"): FusedGemm("_weight_int8pack_mm", None, "CUDA", (_F32,), None, 1, gemv_bits=32),
    ("cpu", "int4"): FusedGemm("_weight_int4pack_mm_for_cpu", "_convert_weight_to_int4pack_for_cpu", "CPU", (_F32, _F16, _BF16),
                               None, 16),
    ("cuda", "int4"): FusedGemm("_weight_int4pack_mm", "_convert_weight_to_int4pack", "CUDA", (_BF16,), (8, 0), 8),
}
# each bound kernel, by (kernel, device type): its dtypes and its GEMV bound, read at every fused GEMM
_KERNELS = {(s.kernel, dev): s for (dev, _), s in _FUSED_GEMMS.items()}


def _base_mode(mode: str) -> str:
    return "int4" if mode in ("int4", "int4_hadamard") else mode


def _has_kernel(op: str, dispatch_key: str) -> bool:
    """Whether this torch build registers a `dispatch_key` kernel for `aten::<op>`."""
    return getattr(torch.ops.aten, op).default.has_kernel_for_dispatch_key(dispatch_key)


def fused_gemm_for(device_type: str, capability: Optional[Tuple[int, int]], dtype: torch.dtype,
                   mode: str) -> Tuple[Optional[FusedGemm], str]:
    """The native weight-only GEMM a `mode` weight runs through on a device of `device_type` (compute `capability`, None off
    CUDA) computing in `dtype`, and why: `(spec, "")`, or `(None, reason)` when that device has none for that dtype."""
    spec = _FUSED_GEMMS.get((device_type, _base_mode(mode)))
    if spec is None:
        return None, f"no fused {mode} GEMM is admitted on {device_type}"
    for op in (spec.kernel, spec.packer):
        if op is not None and not _has_kernel(op, spec.dispatch_key):
            return None, f"this torch build registers no {spec.dispatch_key} kernel for aten::{op}"
    if spec.min_capability is not None and (capability is None or tuple(capability) < spec.min_capability):
        need = ".".join(map(str, spec.min_capability))
        have = ".".join(map(str, capability)) if capability is not None else "unknown"
        return None, f"aten::{spec.kernel} is built for compute capability {need} and above; the device has {have}"
    if spec.reads(dtype) is None:
        return None, (f"aten::{spec.kernel} on {device_type} reads {'/'.join(str(d).split('.')[-1] for d in spec.dtypes)} "
                      f"activations, none of which holds the compute dtype {str(dtype).split('.')[-1]} exactly")
    return spec, ""


def int4_row_multiple() -> int:
    """The output rows an int4 weight must divide by for every admitted fused int4 GEMM to take it packed
    (`bind_fused_gemm` restores a weight whose rows its kernel cannot tile to a dense weight in the compute dtype)."""
    return math.lcm(*(s.n_multiple for (_, mode), s in _FUSED_GEMMS.items() if mode == "int4"))


def device_gemm_facts(device: Union[str, torch.device]) -> Tuple[str, Optional[Tuple[int, int]]]:
    """The device type and compute capability `fused_gemm_for` reads, from the device itself."""
    dev = torch.device(device)
    return dev.type, (tuple(torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else None)


@dataclass(frozen=True)
class QuantizedWeight:
    """Quantized runtime weight payload with stable binary cache header.

    Unbound, `data`/`scale` are the cache's layout (int8: `[N, K]` int8 and `[N, 1]` fp32; int4: `[N, K/2]` nibbles and
    `[N, K/group]` fp32). Bound (`kernel` set), they are that kernel's operands on the weight's device, in its dtype."""

    mode: str
    data: torch.Tensor
    scale: torch.Tensor
    orig_shape: Tuple[int, ...]
    orig_dtype: torch.dtype
    pretransposed: bool = False
    group_size: int = 0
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

    def to(self, device: Union[str, torch.device]) -> "QuantizedWeight":
        if self.kernel is not None and torch.device(device).type != self.device.type:
            raise RuntimeError(f"ZERO FALLBACK: a weight bound to aten::{self.kernel} on {self.device.type} "
                               f"cannot move to {device}: its packed layout belongs to that device type")
        return replace(self, data=self.data.to(device), scale=self.scale.to(device))

    def with_pretransposed(self, flag: bool = True) -> "QuantizedWeight":
        return replace(self, pretransposed=bool(flag))

    def nbytes_total(self) -> int:
        return int(self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size())

    def header_bytes(self) -> bytes:
        mode_id = _MODE_CODES[self.mode]
        base = struct.pack("<5sBBHBB", QUANT_CACHE_MAGIC, 1, mode_id, int(self.group_size), 0, len(self.orig_shape))
        dims = b"".join(struct.pack("<I", int(d)) for d in self.orig_shape)
        return base + dims


@lru_cache(maxsize=None)
def _hadamard_matrix(size: int, device: str) -> torch.Tensor:
    """The orthonormal (and symmetric) Sylvester Hadamard matrix of `size`, a power of two, in fp32 on `device`."""
    h = torch.ones(1, 1)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / float(size) ** 0.5).to(device)


def hadamard_rotate(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Rotate every `group_size` block of `x`'s last dimension by the orthonormal Hadamard matrix (its own inverse), in fp32."""
    h = _hadamard_matrix(int(group_size), str(x.device))
    shape = x.shape
    rotated = (x.float().reshape(*shape[:-1], shape[-1] // group_size, group_size) @ h).reshape(shape)
    out = rotated.to(x.dtype)
    if _narrow(x.dtype) and bool((~torch.isfinite(out) & torch.isfinite(rotated)).any()):
        raise RuntimeError(f"ZERO FALLBACK: a {str(x.dtype).split('.')[-1]} activation rotated by the Hadamard matrix "
                           f"(group {group_size}) leaves the dtype's range ({rotated.abs().max().item():.6g}), where the "
                           f"unrotated one fits it")
    return out


def _narrow(dtype: torch.dtype) -> bool:
    """`dtype` holds a smaller range than bf16 (fp16, fp8): a sum or a rotation of in-range values can leave it."""
    return dtype.is_floating_point and torch.finfo(dtype).max < torch.finfo(torch.bfloat16).max


def quantize_tensor(tensor: torch.Tensor, mode: str = "int8") -> QuantizedWeight:
    """Quantize `tensor`: symmetric per-row `int8`, or symmetric per-group `int4` (rotated first for `int4_hadamard`)."""
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode == "none":
        raise ValueError(f"ZERO FALLBACK: quantize_tensor expects int8, int4 or int4_hadamard, got {mode!r}")
    if not tensor.is_floating_point() or tensor.ndim < 1:
        raise ValueError(f"ZERO FALLBACK: quantize_tensor requires floating tensor, got {tensor.dtype}")
    if norm_mode == "int8":
        flat = tensor.float().reshape(-1, tensor.shape[-1])
        absmax = flat.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
        q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
        return QuantizedWeight("int8", q, scale, tuple(tensor.shape), tensor.dtype)
    g = INT4_GROUP_SIZE
    if tensor.ndim != 2 or tensor.shape[1] % g:
        raise ValueError(f"ZERO FALLBACK: {norm_mode} needs a 2D weight whose input columns divide by {g}, "
                         f"got {tuple(tensor.shape)}")
    w = tensor.float()
    if norm_mode == "int4_hadamard":
        w = hadamard_rotate(w, g)
    n, k = w.shape
    grouped = w.reshape(n, k // g, g)
    scale = (grouped.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = (torch.clamp(torch.round(grouped / scale), -7, 7) + 8).to(torch.uint8).reshape(n, k)
    nibbles = q[:, 0::2] | (q[:, 1::2] << 4)
    return QuantizedWeight(norm_mode, nibbles.contiguous(), scale.reshape(n, k // g), tuple(tensor.shape), tensor.dtype,
                           group_size=g)


def _int4_codes(qw: QuantizedWeight) -> torch.Tensor:
    """The `[N, K]` int4 codes `q + 8` (0..15) of an unbound int4 weight, as int32."""
    lo, hi = (qw.data & 0x0F).to(torch.int32), (qw.data >> 4).to(torch.int32)
    return torch.stack([lo, hi], dim=-1).reshape(qw.data.shape[0], -1)


def tinygemm_bytes(qw: QuantizedWeight) -> torch.Tensor:
    """The `[N, K/2]` uint8 the CUDA tinygemm packer reads: the even column's code in the high nibble (torch's own
    `(w[:, ::2] << 4 | w[:, 1::2])`), the cache's nibbles swapped."""
    return (((qw.data & 0x0F) << 4) | (qw.data >> 4)).contiguous()


def dequantize_tensor(qw: QuantizedWeight, *, out_dtype: Optional[torch.dtype] = None,
                      rows: Optional[slice] = None) -> torch.Tensor:
    """Restore a `QuantizedWeight` to `out_dtype` (or `qw.orig_dtype`), in its original basis: the whole weight, or the
    stored rows `rows` alone, as `dequantize_tensor(qw)[rows]` in the stored `[N, K]` basis (`[:, rows]` of a pretransposed
    weight): an int8 weight's rows each carry their own scale, and a GEMM over a weight that does not fit the device
    dequantized whole reads it tile by tile (`_quantized_product`)."""
    target_dtype = out_dtype if out_dtype is not None else qw.orig_dtype
    if rows is not None:
        if _base_mode(qw.mode) != "int8" or len(qw.orig_shape) != 2:
            raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight {tuple(qw.orig_shape)} is dequantized whole: only a 2D "
                               f"int8 weight is stored by row")
        n = qw.data.shape[0]
        w = qw.data[rows].float().mul_(qw.scale.float().reshape(n, 1)[rows])    # the scale applied in place
    elif _base_mode(qw.mode) == "int8":
        w = qw.data.float().mul_(qw.scale.float().reshape(qw.data.shape[0], 1)).reshape(qw.orig_shape)
    elif qw.kernel is not None:
        raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight bound to aten::{qw.kernel} runs only through that kernel, "
                           f"as a [N, K] weight of a linear; it reached a GEMM in the [K, N] orientation")
    else:
        codes = _int4_codes(qw).float() - 8.0
        n, k = codes.shape
        w = (codes.reshape(n, k // qw.group_size, qw.group_size) * qw.scale.float().unsqueeze(-1)).reshape(n, k)
        if qw.mode == "int4_hadamard":
            w = hadamard_rotate(w, qw.group_size)
    w = w.to(dtype=target_dtype)
    return w.t() if qw.pretransposed and w.ndim == 2 else w


def _scales_in(qw: QuantizedWeight, dtype: torch.dtype, kernel: str) -> torch.Tensor:
    """`qw`'s scales in `dtype`, the dtype `kernel` reads them in; refused by name where one does not survive the cast (a
    non-zero scale rounded to zero, or one out of the dtype's range): its row or group would compute from a wrong weight."""
    return _scales_kept(qw, qw.scale, qw.scale.to(dtype), f"in {str(dtype).split('.')[-1]}, the dtype aten::{kernel} "
                        f"reads them in")


def _scales_kept(qw: QuantizedWeight, before: torch.Tensor, after: torch.Tensor, where: str) -> torch.Tensor:
    """`after`, refused by name where a scale of `before` did not survive into it (a non-zero one rounded to zero, or
    one out of range): its row or group would compute from a wrong weight."""
    lost = int(((after == 0) & (before != 0)).sum()) + int((~torch.isfinite(after)).sum())
    if lost:
        raise RuntimeError(f"ZERO FALLBACK: {lost} of the {before.numel()} scales of an {qw.mode} weight "
                           f"{tuple(qw.orig_shape)} round to zero or overflow {where}")
    return after


def bind_fused_gemm(qw: QuantizedWeight, spec: Optional[FusedGemm],
                    dtype: torch.dtype) -> Union[QuantizedWeight, torch.Tensor]:
    """Bind a weight already on its device to `spec`'s kernel computing in `dtype` (`fused_gemm_for`'s answer for that device).

    An int8 weight with no kernel stays as it is (its row tiles dequantized at each GEMM, `_quantized_product`). An int4
    weight whose output rows the kernel's packing cannot tile is restored once to a dense `dtype` weight holding its int4
    values."""
    if spec is None:
        if _base_mode(qw.mode) == "int4":
            raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight reached {qw.device} with no fused int4 GEMM to run it")
        return qw
    n, k = int(qw.orig_shape[0]), int(qw.orig_shape[-1])
    if n % spec.n_multiple:
        return dequantize_tensor(qw, out_dtype=dtype)
    if spec.packer is None:
        return replace(qw, scale=_scales_in(qw, spec.reads(dtype), spec.kernel).reshape(n), kernel=spec.kernel)
    g = qw.group_size
    if qw.mode == "int4_hadamard":
        _hadamard_matrix(g, str(qw.device))       # built now, on its device, so no capture or decode step creates it
    scale = _scales_in(qw, spec.reads(dtype), spec.kernel).t()
    scales_and_zeros = torch.stack([scale, torch.zeros_like(scale)], dim=-1).contiguous()
    pack = getattr(torch.ops.aten, spec.packer)
    if spec.dispatch_key == "CPU":
        packed = pack(_int4_codes(qw).contiguous(), 2)
    else:
        # tinygemm tiles K by 16 x innerKTiles (8, else 4: K divides by the group of 64)
        packed = pack(tinygemm_bytes(qw), 8 if k % 128 == 0 else 4)
    return replace(qw, data=packed, scale=scales_and_zeros, kernel=spec.kernel)


def _fused_kernel_call(qw: QuantizedWeight) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    op = getattr(torch.ops.aten, qw.kernel)
    if qw.kernel == "_weight_int8pack_mm":
        return lambda x2, scales: op(x2, qw.data, scales)
    return lambda x2, scales: op(x2, qw.data, qw.group_size, scales)


def _fused_linear(x: torch.Tensor, qw: QuantizedWeight, bias: Optional[torch.Tensor] = None,
                  alpha: float = 1, beta: float = 1) -> torch.Tensor:
    """`alpha * (x @ W.T) (+ beta * bias)` through the weight's bound kernel, computed in the dtype that holds both the
    activations and the bound scales unrounded (`torch.promote_types`); the result returns to `x.dtype`. `alpha` scales
    the kernel's scales (and zero points), so the product is scaled before the kernel stores it; the bias is scaled and
    added in float32 at least, before the narrowing, as aten::addmm's epilogue does. A kernel that reads no such dtype
    (an fp32 activation at the CUDA int4 kernel, which reads bf16 alone) is refused by name: rounding the activation
    would compute the op below the precision its graph or a precision pin asks."""
    x2 = x.reshape(-1, x.shape[-1])
    compute = torch.promote_types(x2.dtype, qw.scale.dtype)
    reads = _KERNELS[(qw.kernel, x.device.type)].dtypes
    if compute not in reads:
        raise RuntimeError(f"ZERO FALLBACK: aten::{qw.kernel} on {x.device.type} reads "
                           f"{'/'.join(str(d).split('.')[-1] for d in reads)} activations; a "
                           f"{str(x2.dtype).split('.')[-1]} activation reached a weight bound for "
                           f"{str(qw.scale.dtype).split('.')[-1]}, and that kernel would round it")
    x2 = x2.to(compute)
    scales = qw.scale.to(compute)
    if alpha == 0:      # the zero product, the activation unread (aten::addmm's alpha 0: a non-finite row gives its bias)
        x2, scales = torch.zeros_like(x2), torch.zeros_like(scales)
    elif alpha != 1:
        scales = _scales_kept(qw, scales, scales * alpha, f"scaled by alpha {alpha!r}")
    if qw.mode == "int4_hadamard":
        x2 = hadamard_rotate(x2, qw.group_size)
    y = _fused_kernel_call(qw)(x2.contiguous(), scales)
    if bias is not None:
        # the kernel stores its product in `compute`: a finite row's product past a narrow dtype's range is an infinity
        # no bias brings back, where a bias added before the narrowing (aten::addmm) can; a row read from a non-finite
        # activation keeps its non-finite product
        if _narrow(y.dtype) and bool((torch.isfinite(x2).all(-1) & ~torch.isfinite(y).all(-1)).any()):
            raise RuntimeError(f"ZERO FALLBACK: aten::{qw.kernel} stored a {str(y.dtype).split('.')[-1]} product past "
                               f"the dtype's range before its bias was added")
        wide = torch.promote_types(y.dtype, torch.float32)
        y = y.to(wide) + bias.to(wide) * beta
    y = y.to(x.dtype)
    return y.reshape(*x.shape[:-1], y.shape[-1])


def _fused_as_transposed(b) -> bool:
    """`b` is a bound weight reaching `mm`/`addmm`/`matmul` as `W.T`, the orientation its kernel computes."""
    return isinstance(b, QuantizedWeight) and b.kernel is not None and b.pretransposed


def _row_tiles(qw: QuantizedWeight, dtype: torch.dtype, m_rows: int, out_bytes: int) -> list:
    """The stored rows of `qw` in the tiles a GEMM dequantizes at once: as many rows as the bytes this process may still
    take on the weight's device hold (`torch_device_memory.usable_bytes`) beside the product's own buffers
    (`out_bytes`). A row costs its float32 dequantization (the scale applied in place), its copy in `dtype` and a
    float32 copy of that (the reduction reads the rounded weight widened), with the float32 column of the activation
    or of the product it meets; the previous tile is released before the next is made. One tile covering every row
    where the weight fits whole, or where the device states no budget; an int4 weight, packed by group, is always one
    tile."""
    n, k = int(qw.data.shape[0]), int(qw.orig_shape[-1])
    free = _free_device_bytes(qw.device)
    if free is None or _base_mode(qw.mode) != "int8" or len(qw.orig_shape) != 2:
        return [slice(0, n)]
    f32 = torch.finfo(torch.float32).bits // 8
    per_row = k * (2 * f32 + torch.finfo(dtype).bits // 8) + m_rows * f32
    step = max(1, min(n, (free - out_bytes) // per_row))
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def _quantized_product(a: torch.Tensor, qw: QuantizedWeight, dtype: torch.dtype, transpose: bool = False,
                       bias: Optional[torch.Tensor] = None, beta: float = 1, alpha: float = 1) -> torch.Tensor:
    """`beta * bias + alpha * (a @ R)` (no bias: `a @ R`) for a 2D `a`, where `R` is `qw` dequantized to `dtype` as a GEMM
    reads it (`dequantize_tensor`), transposed when `transpose` (a linear's `W.T`). The weight is never held dequantized
    whole when it does not fit the device: its stored rows are read in tiles (`_row_tiles`), the technique of the Triton
    twin's GEMM (nbxtensor `quantized_matmul_gpu` dequantizes each tile inside its kernel). A stored row is an output
    column of the product when `R` is the stored `W.T`, written into the one output; it is a slice of the reduction
    otherwise, accumulated in place at float32 or wider (`dtype` promoted) before the one narrowing. One tile is the
    dense GEMM of the whole weight, exactly. A contraction `a` and `R` do not share is refused by name, as aten::mm
    refuses it; at alpha 0 the activation is not read (aten::addmm's zero product, as the fused route)."""
    out_cols = (not qw.pretransposed) if transpose else qw.pretransposed
    n_out = int(qw.data.shape[0]) if out_cols else int(qw.orig_shape[-1])
    inner = int(qw.orig_shape[-1]) if out_cols else int(qw.data.shape[0])
    if a.ndim != 2 or int(a.shape[1]) != inner:
        raise RuntimeError(f"ZERO FALLBACK: an activation {tuple(a.shape)} meets a quantized {qw.mode} weight "
                           f"{tuple(qw.orig_shape)} over a contraction of {inner}: the shapes cannot be multiplied")
    m = int(a.shape[0])
    acc_dtype = torch.promote_types(dtype, torch.float32)
    size = (m * n_out * torch.finfo(dtype).bits // 8 if out_cols                   # the one output
            else m * n_out * (torch.finfo(acc_dtype).bits + torch.finfo(dtype).bits) // 8)   # accumulator + narrowed
    tiles = _row_tiles(qw, dtype, m, size)

    def r_of(rows):
        w = dequantize_tensor(qw, out_dtype=dtype, rows=rows)
        return w.t() if transpose else w

    if len(tiles) == 1:
        r = r_of(None)
        return torch.ops.aten.mm(a, r) if bias is None else torch.ops.aten.addmm(bias, a, r, beta=beta, alpha=alpha)
    if bias is not None and alpha == 0:                  # the zero product: the activation unread, the bias scaled
        out = torch.zeros((m, n_out), dtype=acc_dtype, device=a.device)
        if beta != 0:
            out = out.add_(bias.to(acc_dtype), alpha=beta)
        return out.to(dtype)
    if out_cols:
        out = torch.empty((m, n_out), dtype=dtype, device=a.device)
        for rows in tiles:
            b = None if bias is None else (bias[..., rows] if bias.ndim and bias.shape[-1] == n_out else bias)
            r = r_of(rows)
            out[:, rows] = torch.ops.aten.mm(a, r) if b is None else torch.ops.aten.addmm(b, a, r, beta=beta, alpha=alpha)
            del r                                        # released before the next tile is made
        return out
    acc = torch.zeros((m, n_out), dtype=acc_dtype, device=a.device)
    for rows in tiles:
        r = r_of(rows).to(acc_dtype)
        acc.addmm_(a[:, rows].to(acc_dtype), r)
        del r                                            # released before the next tile is made
    if bias is not None:
        acc.mul_(alpha)
        if beta != 0:                                    # addmm reads no bias at beta 0
            acc.add_(bias.to(acc_dtype), alpha=beta)
    return acc.to(dtype)


def _runs_fused(qw: QuantizedWeight, rows: int) -> bool:
    """A bound weight's product runs through its kernel: always, or up to its GEMV bound (`FusedGemm.gemv_bits`: the
    rows a weight-streaming kernel computes faster than the dense GEMM of the dequantized tiles)."""
    spec = _KERNELS[(qw.kernel, qw.device.type)]
    bits = 8 if _base_mode(qw.mode) == "int8" else 4
    return spec.gemv_bits is None or rows * bits <= spec.gemv_bits


def _whole(w: Union[torch.Tensor, QuantizedWeight], dtype: torch.dtype) -> torch.Tensor:
    """A GEMM operand as a dense tensor: a quantized left operand (a weight read as `A @ b`, which no model graph forms
    over a projection) is dequantized whole to `dtype`."""
    return dequantize_tensor(w, out_dtype=dtype) if isinstance(w, QuantizedWeight) else w


def quantized_linear(
    x: torch.Tensor,
    weight: Union[torch.Tensor, QuantizedWeight],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply linear projection; dense weights go straight to `aten.linear`, bound ones to their fused kernel, others to
    the GEMM of their dequantized tiles."""
    if not isinstance(weight, QuantizedWeight):
        return torch.ops.aten.linear(x, weight, bias)
    x2 = x.reshape(-1, x.shape[-1])
    if weight.kernel is not None and not weight.pretransposed and _runs_fused(weight, int(x2.shape[0])):
        return _fused_linear(x, weight, bias)
    y = _quantized_product(x2, weight, x.dtype, transpose=True, bias=bias)
    return y.reshape(*x.shape[:-1], y.shape[-1])


def quantized_mm(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.mm` for dense tensors; a bound `W.T` runs its fused kernel, another `QuantizedWeight` the GEMM of
    its dequantized tiles."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.mm(a, b)
    if isinstance(a, QuantizedWeight):
        dtype = b.dtype if isinstance(b, torch.Tensor) else a.dtype
        return torch.ops.aten.mm(_whole(a, dtype), _whole(b, dtype))
    if _fused_as_transposed(b) and _runs_fused(b, int(a.shape[0])):
        return _fused_linear(a, b)
    return _quantized_product(a, b, a.dtype)


def quantized_addmm(
    bias: torch.Tensor,
    a: torch.Tensor,
    b: Union[torch.Tensor, QuantizedWeight],
    *,
    beta: float = 1,
    alpha: float = 1,
) -> torch.Tensor:
    """Fast-path `torch.addmm` for dense tensors; a bound `W.T` runs its fused kernel, others the GEMM of their
    dequantized tiles."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.addmm(bias, a, b, beta=beta, alpha=alpha)
    if isinstance(a, QuantizedWeight):
        dtype = b.dtype if isinstance(b, torch.Tensor) else a.dtype
        return torch.ops.aten.addmm(bias, _whole(a, dtype), _whole(b, dtype), beta=beta, alpha=alpha)
    if _fused_as_transposed(b) and _runs_fused(b, int(a.shape[0])):
        # beta 0: the bias is not read; otherwise it is scaled and added in float32 at least, before the narrowing
        return _fused_linear(a, b, None if beta == 0 else bias, alpha=alpha, beta=beta)
    return _quantized_product(a, b, a.dtype, bias=bias, beta=beta, alpha=alpha)


def quantized_matmul(a: torch.Tensor, b: Union[torch.Tensor, QuantizedWeight]) -> torch.Tensor:
    """Fast-path `torch.matmul` for dense tensors; a bound `W.T` runs its fused kernel, others the GEMM of their
    dequantized tiles (a batched activation read as its rows)."""
    if not isinstance(b, QuantizedWeight) and not isinstance(a, QuantizedWeight):
        return torch.ops.aten.matmul(a, b)
    if isinstance(a, QuantizedWeight):
        dtype = b.dtype if isinstance(b, torch.Tensor) else a.dtype
        return torch.ops.aten.matmul(_whole(a, dtype), _whole(b, dtype))
    a2 = a.reshape(-1, a.shape[-1])
    if _fused_as_transposed(b) and _runs_fused(b, int(a2.shape[0])):
        return _fused_linear(a, b)
    y = _quantized_product(a2, b, a.dtype)
    return y.reshape(*a.shape[:-1], y.shape[-1])


def resolve_quantized_linear_op(op_name: str):
    return {"mm": quantized_mm, "addmm": quantized_addmm, "matmul": quantized_matmul, "linear": quantized_linear}[op_name]
