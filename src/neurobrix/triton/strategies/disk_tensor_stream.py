"""Bounded chunked SSD-backed mmap streaming for oversized Triton weights (zero torch).

Streams `embed_tokens` rows or `[chunk_rows, in_features]` slices of `lm_head` / large linear
layers from `ShardMaps(access=mmap.ACCESS_READ, no_cache=True)` and immediately reclaims
mapped pages (`read_mapped_slice` -> `ShardMaps.give_back`) so host memory stays bounded to a
single chunk regardless of vocabulary or layer size.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

import nbxtensor
from neurobrix.triton.mapped_pages import ShardMaps, can_drop_pages, read_mapped_slice


_NP_DTYPES = {
    "float32": np.float32,
    "float16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
}


def _np_dtype(dtype_str: str):
    dt = _NP_DTYPES.get(dtype_str)
    if dt is None:
        raise ValueError(f"Unsupported disk tensor stream dtype: {dtype_str!r}")
    return dt


def stream_embedding_rows(
    shard_maps: ShardMaps,
    shard_path: str,
    base_offset: int,
    token_ids: Sequence[int],
    vocab_size: int,
    hidden_dim: int,
    dtype_str: str = "float32",
    device: str = "cpu",
):
    """Gather only `token_ids` rows from an mmap-backed `[vocab_size, hidden_dim]` table."""
    np_dt = _np_dtype(dtype_str)
    elem_bytes = np.dtype(np_dt).itemsize
    row_bytes = hidden_dim * elem_bytes
    rows = []
    for tid in token_ids:
        idx = int(tid)
        if idx < 0 or idx >= vocab_size:
            raise IndexError(f"Token id {idx} out of range for vocab_size={vocab_size}")
        offset = base_offset + idx * row_bytes
        row = read_mapped_slice(shard_maps, shard_path, offset, row_bytes, np_dt).reshape(1, hidden_dim)
        rows.append(row)
    gathered = np.concatenate(rows, axis=0) if rows else np.empty((0, hidden_dim), dtype=np_dt)
    if device == "cpu":
        return nbxtensor.from_numpy(gathered, device="cpu")
    return nbxtensor.from_numpy(gathered, device="cpu").to(device)


def stream_linear_chunks(
    shard_maps: ShardMaps,
    shard_path: str,
    base_offset: int,
    hidden,
    out_features: int,
    in_features: int,
    dtype_str: str = "float32",
    chunk_rows: int = 4096,
):
    """Compute `hidden @ weight.T` by streaming `[chunk_rows, in_features]` slices from mmap."""
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be > 0, got {chunk_rows}")
    np_dt = _np_dtype(dtype_str)
    elem_bytes = np.dtype(np_dt).itemsize
    row_bytes = in_features * elem_bytes
    raw_dev = getattr(hidden, "device", "cpu")
    dev = raw_dev.kind if hasattr(raw_dev, "kind") else str(raw_dev)
    if dev == "cpu":
        h_np = hidden.numpy() if hasattr(hidden, "numpy") else np.asarray(hidden)
        out_chunks = []
        for start_row in range(0, out_features, chunk_rows):
            nrows = min(chunk_rows, out_features - start_row)
            offset = base_offset + start_row * row_bytes
            nbytes = nrows * row_bytes
            w_np = read_mapped_slice(shard_maps, shard_path, offset, nbytes, np_dt).reshape(nrows, in_features)
            out_chunks.append(np.matmul(h_np, w_np.T))
        res_np = np.concatenate(out_chunks, axis=-1) if len(out_chunks) > 1 else out_chunks[0]
        return nbxtensor.from_numpy(res_np, device="cpu")

    dev_chunks = []
    for start_row in range(0, out_features, chunk_rows):
        nrows = min(chunk_rows, out_features - start_row)
        offset = base_offset + start_row * row_bytes
        nbytes = nrows * row_bytes
        w_np = read_mapped_slice(shard_maps, shard_path, offset, nbytes, np_dt).reshape(nrows, in_features)
        w_t = nbxtensor.from_numpy(w_np, device="cpu").to(dev)
        dev_chunks.append(nbxtensor.matmul(hidden, nbxtensor.transpose(w_t, 0, 1)))
    return nbxtensor.cat(dev_chunks, dim=-1) if len(dev_chunks) > 1 else dev_chunks[0]


def disk_stream_supported() -> bool:
    """Return True when SSD mmap page eviction (`MADV_DONTNEED`) is available for disk streaming."""
    return can_drop_pages()



def execute_disk_stream_tensors(shard_maps: ShardMaps, specs, inputs: dict) -> dict:
    """Execute opt-in `plan.disk_stream_tensors` entries (`embed` or `linear`/`lm_head`); no-op if empty."""
    if not specs:
        return {}
    out = {}
    for spec in specs:
        kind = spec["kind"]
        name = spec["name"]
        if kind == "embed":
            out[name] = stream_embedding_rows(
                shard_maps,
                spec["shard_path"],
                spec.get("base_offset", 0),
                inputs[spec.get("input_key", "token_ids")],
                spec["vocab_size"],
                spec["hidden_dim"],
                dtype_str=spec.get("dtype", "float32"),
                device=spec.get("device", "cpu"),
            )
        elif kind in ("linear", "lm_head"):
            out[name] = stream_linear_chunks(
                shard_maps,
                spec["shard_path"],
                spec.get("base_offset", 0),
                inputs[spec.get("input_key", "hidden")],
                spec["out_features"],
                spec["in_features"],
                dtype_str=spec.get("dtype", "float32"),
                chunk_rows=spec.get("chunk_rows", 4096),
            )
        else:
            raise ValueError(f"Unsupported disk_stream_tensors kind: {kind!r}")
    return out
