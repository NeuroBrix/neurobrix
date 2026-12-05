"""PyTorch tensor axis slicing, stitching, and contraction accumulation for ChunkedPiece.

Implements the seven tensor slice helpers for the PyTorch branch (`neurobrix.pytorch.strategies.chunked_piece`)
using native PyTorch operations (`narrow`, `unflatten`, `contiguous`, `view`, `reshape`, `torch.empty`, `copy_`,
`.to`), without importing `nbxtensor`.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "take_slice",
    "take_slice_cyclic",
    "put_slice",
    "whole_shape",
    "own",
    "accumulate",
    "store",
]


def _normalize_axis(axis: int, ndim: int) -> int:
    return axis + ndim if axis < 0 else axis


def whole_shape(part_shape: Sequence[int], axis: int, total: int, length: int) -> Tuple[int, ...]:
    """Return the full tensor shape corresponding to a slice of `length` rows out of `total`."""
    dims = [int(dim) for dim in part_shape]
    ax = _normalize_axis(axis, len(dims))
    dims[ax] = (dims[ax] // length) * total
    return tuple(dims)


def take_slice(
    tensor: torch.Tensor,
    axis: int,
    total: int,
    inner: Optional[int],
    start: int,
    length: int,
) -> torch.Tensor:
    """Return a contiguous slice `[start, start + length)` along `axis` of `tensor`."""
    dims = tuple(int(dim) for dim in tensor.shape)
    ax = _normalize_axis(axis, len(dims))
    extent = dims[ax]
    if inner is None:
        return tensor.narrow(ax, 0, (extent // total) * length).contiguous()
    outer = extent // (total * inner)
    if outer * total * inner != extent:
        raise RuntimeError(f"take_slice: extent {extent} on axis {axis} is not P*{total}*{inner}")
    split_view = tensor.unflatten(ax, (outer, total, inner))
    sliced = split_view.narrow(ax + 1, start, length).contiguous()
    out_shape = dims[:ax] + (outer * length * inner,) + dims[ax + 1:]
    return sliced.reshape(out_shape)


def put_slice(
    full: torch.Tensor,
    part: torch.Tensor,
    axis: int,
    total: int,
    inner: int,
    start: int,
    length: int,
) -> None:
    """Write a slice result `part` into the preallocated contiguous `full` tensor."""
    dims = tuple(int(dim) for dim in full.shape)
    ax = _normalize_axis(axis, len(dims))
    outer = dims[ax] // (total * inner)
    prefix, suffix = dims[:ax], dims[ax + 1:]
    target = full.view(*prefix, outer, total, inner, *suffix).narrow(ax + 1, start, length)
    target.copy_(part.reshape(*prefix, outer, length, inner, *suffix))


def take_slice_cyclic(
    tensor: torch.Tensor,
    axis: int,
    total: int,
    inner: Optional[int],
    start: int,
    length: int,
) -> torch.Tensor:
    """Slice `[start, start + length)` along `axis` modulo `total`, wrapping across boundaries."""
    if 0 <= start and start + length <= total:
        return take_slice(tensor, axis, total, inner, start, length)
    if inner is None:
        return take_slice(tensor, axis, total, inner, 0, length)
    chunks = []
    pos = start % total
    remaining = length
    while remaining > 0:
        span = min(remaining, total - pos)
        chunks.append((take_slice(tensor, axis, total, inner, pos, span), span))
        remaining -= span
        pos = 0
    head_tensor, head_span = chunks[0]
    out_shape = whole_shape(head_tensor.shape, axis, length, head_span)
    assembled = torch.empty(out_shape, dtype=head_tensor.dtype, device=head_tensor.device)
    cursor = 0
    for chunk, span in chunks:
        put_slice(assembled, chunk, axis, length, inner, cursor, span)
        cursor += span
    return assembled


def own(tensor: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Return a fresh contiguous copy of `tensor` (in `dtype` when given) safe from arena reuse."""
    target_dtype = tensor.dtype if dtype is None else dtype
    copy_buf = torch.empty(tuple(int(dim) for dim in tensor.shape), dtype=target_dtype, device=tensor.device)
    copy_buf.copy_(tensor)
    return copy_buf


def accumulate(
    acc: Optional[torch.Tensor],
    part: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sum a contraction partial `part` into running accumulator `acc` in `dtype`."""
    if acc is None:
        return own(part, dtype)
    cast_part = part if part.dtype == dtype else part.to(dtype)
    return acc + cast_part


def store(acc: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return `acc` converted once to output `dtype` (or as-is if already `dtype`)."""
    return acc if acc.dtype == dtype else own(acc, dtype)
