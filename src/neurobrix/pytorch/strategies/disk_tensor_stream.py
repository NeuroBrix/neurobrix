"""Universal intra-tensor disk streaming for oversized non-block tensors (PyTorch branch).

Streams 2D weight tables (`embed_tokens`, `lm_head`, large `linear` projections) directly from
safetensors files in bounded row/channel chunks via `safe_open(...).get_slice(...)`, and evicts OS
file-cache pages afterwards via `mapped_pages.evict_path_pages`.

Pure PyTorch (`torch`), zero `nbxtensor` / `triton` imports, zero model-specific branches.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F

import os
from neurobrix.pytorch.mapped_pages import advise_nocache_fd, evict_path_pages

_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "f16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "f32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
    "f64": torch.float64,
    "int8": torch.int8,
    "i8": torch.int8,
    "uint8": torch.uint8,
    "u8": torch.uint8,
    "int32": torch.int32,
    "i32": torch.int32,
    "int64": torch.int64,
    "i64": torch.int64,
}


def _resolve_dtype(dtype: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().lower().removeprefix("torch.")
        if key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key]
    raise ValueError(f"ZERO FALLBACK: unsupported tensor dtype {dtype!r} for disk tensor streaming")


@dataclass(frozen=True)
class DiskTensorSource:
    """Descriptor for a 1D/2D tensor stored in a safetensors shard on disk."""

    file_path: str
    tensor_name: str
    shape: Tuple[int, ...]
    dtype: Any

    @property
    def torch_dtype(self) -> torch.dtype:
        return _resolve_dtype(self.dtype)

    @property
    def element_size(self) -> int:
        return int(torch.empty((), dtype=self.torch_dtype).element_size())

    @property
    def nbytes(self) -> int:
        return int(math.prod(int(d) for d in self.shape)) * self.element_size


def _advise_path_nocache(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        advise_nocache_fd(fd)
    finally:
        os.close(fd)


def choose_chunk_bytes(free_bytes: int, row_bytes: int, budget_fraction: float = 0.25) -> int:
    """Choose a row-aligned chunk byte budget from `free_bytes` and `row_bytes`."""
    if free_bytes <= 0:
        raise ValueError(f"ZERO FALLBACK: free_bytes must be > 0, got {free_bytes}")
    if row_bytes <= 0:
        raise ValueError(f"ZERO FALLBACK: row_bytes must be > 0, got {row_bytes}")
    if not (0.0 < budget_fraction <= 1.0):
        raise ValueError(f"ZERO FALLBACK: budget_fraction must be in (0, 1], got {budget_fraction}")
    budget = int(free_bytes * budget_fraction)
    rows = max(1, budget // int(row_bytes))
    return rows * int(row_bytes)


def needs_disk_tensor_stream(tensor_bytes: int, free_bytes: int, safety_fraction: float = 0.5) -> bool:
    """Return True when `tensor_bytes` exceeds `free_bytes * safety_fraction`."""
    if tensor_bytes < 0:
        raise ValueError(f"ZERO FALLBACK: tensor_bytes must be >= 0, got {tensor_bytes}")
    if free_bytes < 0:
        raise ValueError(f"ZERO FALLBACK: free_bytes must be >= 0, got {free_bytes}")
    if not (0.0 < safety_fraction <= 1.0):
        raise ValueError(f"ZERO FALLBACK: safety_fraction must be in (0, 1], got {safety_fraction}")
    return float(tensor_bytes) > float(free_bytes) * float(safety_fraction)


def stream_embedding(
    indices: torch.Tensor,
    source: DiskTensorSource,
    *,
    chunk_bytes: int,
    target_dtype: Optional[Any] = None,
    device: Optional[Union[str, torch.device]] = None,
    evict_pages: bool = True,
) -> torch.Tensor:
    """Lookup `indices` from a 2D safetensors embedding table without materializing the whole table."""
    if len(source.shape) != 2:
        raise ValueError(f"stream_embedding requires a 2D tensor, got shape {source.shape}")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")

    if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
        raise ValueError(f"stream_embedding requires integer indices, got {indices.dtype}")
    vocab_size, embed_dim = int(source.shape[0]), int(source.shape[1])
    if vocab_size <= 0 or embed_dim <= 0:
        raise ValueError(f"stream_embedding requires positive dimensions, got {source.shape}")

    row_bytes = embed_dim * source.element_size
    if int(chunk_bytes) < row_bytes:
        raise ValueError(f"ZERO FALLBACK: chunk_bytes ({chunk_bytes}) is smaller than one row ({row_bytes} bytes)")
    rows_per_chunk = int(chunk_bytes) // row_bytes
    out_dtype = _resolve_dtype(target_dtype) if target_dtype is not None else source.torch_dtype
    out_device = torch.device(device) if device is not None else indices.device

    flat_idx = indices.reshape(-1)
    if flat_idx.numel() == 0:
        return torch.empty((*indices.shape, embed_dim), dtype=out_dtype, device=out_device)

    if bool(((flat_idx < 0) | (flat_idx >= vocab_size)).any().item()):
        raise IndexError(f"stream_embedding index out of range for vocab_size={vocab_size}")

    out_flat = torch.empty((flat_idx.numel(), embed_dim), dtype=out_dtype, device=out_device)

    if evict_pages:
        _advise_path_nocache(source.file_path)
    from safetensors import safe_open

    with safe_open(source.file_path, framework="pt", device="cpu") as f:
        sl = f.get_slice(source.tensor_name)
        if tuple(int(d) for d in sl.get_shape()) != tuple(source.shape):
            raise ValueError(f"stream_embedding shape mismatch for {source.tensor_name}: index={source.shape}, shard={tuple(sl.get_shape())}")
        for start in range(0, vocab_size, rows_per_chunk):
            end = min(vocab_size, start + rows_per_chunk)
            mask = (flat_idx >= start) & (flat_idx < end)
            if not bool(mask.any().item()):
                continue
            chunk = sl[start:end]
            local_idx = (flat_idx[mask] - start).to(device=chunk.device, dtype=torch.long)
            picked = chunk[local_idx]
            if picked.dtype != out_dtype:
                picked = picked.to(dtype=out_dtype)
            if picked.device != out_device:
                picked = picked.to(device=out_device)
            out_flat[mask] = picked
            del chunk, local_idx, picked

    if evict_pages:
        evict_path_pages(source.file_path)

    return out_flat.reshape(*indices.shape, embed_dim)


def stream_linear(
    x: torch.Tensor,
    weight_source: DiskTensorSource,
    bias_source: Optional[DiskTensorSource] = None,
    *,
    chunk_bytes: int,
    target_dtype: Optional[Any] = None,
    evict_pages: bool = True,
) -> torch.Tensor:
    """Compute `F.linear(x, weight, bias)` in bounded output-channel chunks from disk."""
    if x.ndim < 1:
        raise ValueError(f"stream_linear requires x.ndim >= 1, got {x.ndim}")
    if len(weight_source.shape) != 2:
        raise ValueError(f"stream_linear requires a 2D weight tensor, got shape {weight_source.shape}")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")

    out_features, in_features = int(weight_source.shape[0]), int(weight_source.shape[1])
    if in_features != int(x.shape[-1]):
        raise ValueError(
            f"stream_linear input feature mismatch: x.shape[-1]={x.shape[-1]} vs weight.shape[1]={in_features}"
        )
    if bias_source is not None and tuple(bias_source.shape) != (out_features,):
        raise ValueError(
            f"stream_linear bias shape mismatch: expected {(out_features,)}, got {bias_source.shape}"
        )

    row_bytes = in_features * weight_source.element_size
    if int(chunk_bytes) < row_bytes:
        raise ValueError(f"ZERO FALLBACK: chunk_bytes ({chunk_bytes}) is smaller than one row ({row_bytes} bytes)")
    rows_per_chunk = int(chunk_bytes) // row_bytes
    compute_dtype = _resolve_dtype(target_dtype) if target_dtype is not None else x.dtype
    x_cast = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x

    out = torch.empty((*x.shape[:-1], out_features), dtype=compute_dtype, device=x.device)

    if evict_pages:
        _advise_path_nocache(weight_source.file_path)
    from safetensors import safe_open

    with safe_open(weight_source.file_path, framework="pt", device="cpu") as wf:
        w_sl = wf.get_slice(weight_source.tensor_name)
        if tuple(int(d) for d in w_sl.get_shape()) != tuple(weight_source.shape):
            raise ValueError(f"stream_linear weight shape mismatch for {weight_source.tensor_name}: index={weight_source.shape}, shard={tuple(w_sl.get_shape())}")
        if bias_source is None:
            _stream_linear_loop(x_cast, w_sl, None, out, out_features, rows_per_chunk, compute_dtype)
        elif bias_source.file_path == weight_source.file_path:
            b_sl = wf.get_slice(bias_source.tensor_name)
            if tuple(int(d) for d in b_sl.get_shape()) != tuple(bias_source.shape):
                raise ValueError(f"stream_linear bias shape mismatch for {bias_source.tensor_name}: index={bias_source.shape}, shard={tuple(b_sl.get_shape())}")
            _stream_linear_loop(x_cast, w_sl, b_sl, out, out_features, rows_per_chunk, compute_dtype)
        else:
            with safe_open(bias_source.file_path, framework="pt", device="cpu") as bf:
                b_sl = bf.get_slice(bias_source.tensor_name)
                if tuple(int(d) for d in b_sl.get_shape()) != tuple(bias_source.shape):
                    raise ValueError(f"stream_linear bias shape mismatch for {bias_source.tensor_name}: index={bias_source.shape}, shard={tuple(b_sl.get_shape())}")
                _stream_linear_loop(x_cast, w_sl, b_sl, out, out_features, rows_per_chunk, compute_dtype)

    if evict_pages:
        evict_path_pages(weight_source.file_path)
        if bias_source is not None and bias_source.file_path != weight_source.file_path:
            evict_path_pages(bias_source.file_path)

    return out


def _stream_linear_loop(
    x_cast: torch.Tensor,
    w_sl: Any,
    b_sl: Any,
    out: torch.Tensor,
    out_features: int,
    rows_per_chunk: int,
    compute_dtype: torch.dtype,
) -> None:
    for start in range(0, out_features, rows_per_chunk):
        end = min(out_features, start + rows_per_chunk)
        w_chunk = w_sl[start:end].to(device=x_cast.device, dtype=compute_dtype)
        b_chunk = b_sl[start:end].to(device=x_cast.device, dtype=compute_dtype) if b_sl is not None else None
        out[..., start:end] = F.linear(x_cast, w_chunk, b_chunk)
        del w_chunk, b_chunk
