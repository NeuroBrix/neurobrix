"""Bounded chunked SSD-backed mmap streaming for oversized Triton weights (zero torch).

Streams `embed_tokens` rows or `[chunk_rows, in_features]` slices of `lm_head` / large linear
layers from `ShardMaps(access=mmap.ACCESS_READ, no_cache=True)` and immediately reclaims
mapped pages (`read_mapped_tensor` -> `ShardMaps.give_back`) so host memory stays bounded to a
single chunk regardless of vocabulary or layer size.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

import nbxtensor
from nbxtensor.io import SF_DTYPE_INFO
from neurobrix.triton.mapped_pages import ShardMaps, can_drop_pages, read_mapped_tensor


def _require_sf_dtype(sf_dtype: str) -> tuple:
    info = SF_DTYPE_INFO.get(sf_dtype)
    if info is None:
        raise ValueError(f"Unsupported disk tensor stream dtype: {sf_dtype!r}")
    return info


def stream_embedding_rows(
    shard_maps: ShardMaps,
    shard_path: str,
    base_offset: int,
    token_ids: Sequence[int],
    vocab_size: int,
    hidden_dim: int,
    sf_dtype: str,
    *,
    device: str,
) -> nbxtensor.Tensor:
    """Gather only `token_ids` rows from an mmap-backed `[vocab_size, hidden_dim]` table."""
    info = _require_sf_dtype(sf_dtype)
    row_bytes = int(hidden_dim) * info[2]
    dev_str = str(device)
    rows = []
    for tid in token_ids:
        idx = int(tid)
        if idx < 0 or idx >= vocab_size:
            raise IndexError(f"Token id {idx} out of range for vocab_size={vocab_size}")
        offset = int(base_offset) + idx * row_bytes
        rows.append(
            read_mapped_tensor(shard_maps, shard_path, offset, (1, hidden_dim), sf_dtype, device=dev_str)
        )
    if not rows:
        empty = nbxtensor.from_numpy(np.empty((0, hidden_dim), dtype=np.float32), device="cpu").to(dtype=info[1])
        return empty if dev_str.startswith("cpu") else empty.to(dev_str)
    return nbxtensor.cat(rows, dim=0) if len(rows) > 1 else rows[0]


def stream_linear_chunks(
    shard_maps: ShardMaps,
    shard_path: str,
    base_offset: int,
    hidden: nbxtensor.Tensor,
    out_features: int,
    in_features: int,
    sf_dtype: str,
    *,
    chunk_bytes: int,
) -> nbxtensor.Tensor:
    """Compute `hidden @ weight.T` via `nbxtensor` ops by streaming `[chunk_rows, in_features]` slices."""
    if int(chunk_bytes) <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    info = _require_sf_dtype(sf_dtype)
    row_bytes = int(in_features) * info[2]
    chunk_rows = max(1, int(chunk_bytes) // max(1, row_bytes))
    dev = str(getattr(hidden, "device", "cpu"))
    dev_chunks = []
    for start_row in range(0, out_features, chunk_rows):
        nrows = min(chunk_rows, out_features - start_row)
        offset = int(base_offset) + start_row * row_bytes
        w_t = read_mapped_tensor(shard_maps, shard_path, offset, (nrows, in_features), sf_dtype, device=dev)
        dev_chunks.append(nbxtensor.matmul(hidden, nbxtensor.transpose(w_t, 0, 1)))
    return nbxtensor.cat(dev_chunks, dim=-1) if len(dev_chunks) > 1 else dev_chunks[0]


def disk_stream_supported() -> bool:
    """Return True when SSD mmap page eviction (`MADV_DONTNEED`) is available for disk streaming."""
    return can_drop_pages()


def execute_disk_stream_tensors(
    shard_maps: ShardMaps,
    specs: Mapping[str, Mapping] | Iterable[Mapping],
    inputs: dict,
    *,
    device: str,
) -> dict:
    """Execute `plan.disk_stream_tensors` entries (`embed` or `linear`/`lm_head`); no-op if empty."""
    if not specs:
        return {}
    items = specs.values() if isinstance(specs, Mapping) else specs
    out = {}
    for spec in items:
        kind = spec["kind"]
        name = spec.get("name") or spec.get("weight_key")
        rows, cols = spec["shape"]
        sf_dtype = spec["sf_dtype"]
        if kind == "embed":
            out[name] = stream_embedding_rows(
                shard_maps,
                spec["shard_path"],
                spec["base_offset"],
                inputs[spec.get("input_key", "token_ids")],
                rows,
                cols,
                sf_dtype,
                device=device,
            )
        elif kind in ("linear", "lm_head"):
            out[name] = stream_linear_chunks(
                shard_maps,
                spec["shard_path"],
                spec["base_offset"],
                inputs[spec.get("input_key", "input")],
                rows,
                cols,
                sf_dtype,
                chunk_bytes=spec["chunk_bytes"],
            )
        else:
            raise ValueError(f"Unsupported disk_stream_tensors kind: {kind!r}")
    return out
