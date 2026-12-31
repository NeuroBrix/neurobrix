"""Bounded chunked SSD-backed mmap streaming for oversized Triton weights (zero torch).

Streams `embed_tokens` rows or `[chunk_rows, in_features]` slices of `lm_head` / large linear
layers from `ShardMaps(access=mmap.ACCESS_READ, no_cache=True)` and immediately reclaims
mapped pages (`read_mapped_tensor` -> `ShardMaps.give_back`) so host memory stays bounded to a
single chunk regardless of vocabulary or layer size.
"""
from __future__ import annotations

import operator
import os
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

import nbxtensor
from nbxtensor.device import device_names as _device_names
from nbxtensor.dtype import parse_dtype
from nbxtensor.dtype.itemsize import itemsize as _dtype_itemsize
from nbxtensor.io import SF_DTYPE_INFO
from neurobrix.triton.dtype import out_of_graph_store_half
from neurobrix.triton.mapped_pages import ShardMaps, can_drop_pages, read_mapped_tensor
from neurobrix.triton.strategies.ssd_readahead import SSDReadaheadRing, ShardSpan, advise_willneed


def _require_sf_dtype(sf_dtype: str) -> tuple:
    info = SF_DTYPE_INFO.get(sf_dtype)
    if info is None:
        raise ValueError(f"Unsupported disk tensor stream dtype: {sf_dtype!r}")
    return info


def _resolve_target_dtype(sf_dtype: str, compute_dtype: Any):
    """Apply the resident loader's `stored_dtype_in_compute` rule to a disk-streamed tensor."""
    nbx_dtype = _require_sf_dtype(sf_dtype)[1]
    if compute_dtype is None:
        return nbx_dtype
    if isinstance(compute_dtype, str):
        compute_dtype = parse_dtype(compute_dtype)
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    return stored_dtype_in_compute(nbx_dtype, compute_dtype)


def row_bytes_for_stream(sf_dtype: str, cols: int, compute_dtype: Any = None) -> tuple:
    """Return `(stored_row_bytes, eff_row_bytes, target_dtype)` for streaming `cols`-wide rows of `sf_dtype`."""
    info = _require_sf_dtype(sf_dtype)
    target_dtype = _resolve_target_dtype(sf_dtype, compute_dtype)
    row_bytes = int(cols) * int(info[2])
    target_itemsize = int(_dtype_itemsize(target_dtype))
    eff_row_bytes = int(cols) * (int(info[2]) + target_itemsize) if target_dtype != info[1] else row_bytes
    return row_bytes, eff_row_bytes, target_dtype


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
    compute_dtype: Any = None,
) -> nbxtensor.Tensor:
    """Gather only `token_ids` rows from an mmap-backed `[vocab_size, hidden_dim]` table."""
    info = _require_sf_dtype(sf_dtype)
    target_dtype = _resolve_target_dtype(sf_dtype, compute_dtype)
    row_bytes = int(hidden_dim) * info[2]
    dev_str = str(device)
    rows = []
    for tid in token_ids:
        if isinstance(tid, bool):
            raise TypeError(f"Token id must be an integer, not bool ({tid!r})")
        try:
            idx = operator.index(tid)
        except TypeError:
            raise TypeError(f"Token id must be an integer, got {type(tid).__name__} ({tid!r})") from None
        if idx < 0 or idx >= vocab_size:
            raise IndexError(f"Token id {idx} out of range for vocab_size={vocab_size}")
        offset = int(base_offset) + idx * row_bytes
        rows.append(
            read_mapped_tensor(shard_maps, shard_path, offset, (1, hidden_dim), sf_dtype, device=dev_str)
        )
    if not rows:
        empty = nbxtensor.from_numpy(np.empty((0, hidden_dim), dtype=np.float32), device="cpu").to(dtype=target_dtype)
        return empty if dev_str.startswith("cpu") else _device_names().to_named_device(empty, dev_str)
    out = nbxtensor.cat(rows, dim=0) if len(rows) > 1 else rows[0]
    return out if parse_dtype(str(out.dtype)) == target_dtype else out.to(target_dtype)


def _chunk_span(
    shard_path: str,
    base_offset: int,
    start_row: int,
    nrows: int,
    in_features: int,
    row_bytes: int,
    sf_dtype: str,
    target_dtype: Any,
) -> ShardSpan:
    """Build the exact `ShardSpan` for one `[nrows, in_features]` chunk starting at `start_row`."""
    return ShardSpan(
        key="w",
        shard_path=str(shard_path),
        offset=int(base_offset) + int(start_row) * int(row_bytes),
        nbytes=int(nrows) * int(row_bytes),
        shape=(int(nrows), int(in_features)),
        sf_dtype=sf_dtype,
        target_dtype=target_dtype,
    )


def _move_host_chunk(tensor: nbxtensor.Tensor, dev: str) -> nbxtensor.Tensor:
    """Transfer a host `nbxtensor.Tensor` to `dev` using public `nbxtensor` API only."""
    prefix, _, tail = str(dev or "cpu").strip().lower().partition(":")
    if prefix == "cpu":
        return tensor
    dev_idx = int(tail) if tail.isdigit() else 0
    return tensor.to_device(dev_idx)


def _acquire_chunk_weight(
    ring: Optional[SSDReadaheadRing],
    shard_maps: ShardMaps,
    span: ShardSpan,
    start_row: int,
    dev: str,
) -> nbxtensor.Tensor:
    """Acquire one chunk weight on `dev` from `ring` (releasing its RAM slot immediately) or `read_mapped_tensor`."""
    if ring is not None and ring.active:
        w_host = ring.acquire(start_row, [span])["w"]
        w_t = _move_host_chunk(w_host, dev)
        ring.release(start_row)
        return w_t
    return read_mapped_tensor(shard_maps, span.shard_path, span.offset, span.shape, span.sf_dtype, device=dev)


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
    compute_dtype: Any = None,
    readahead_ring: Optional[SSDReadaheadRing] = None,
) -> nbxtensor.Tensor:
    """Compute `hidden @ weight.T` via `nbxtensor` ops by streaming `[chunk_rows, in_features]` slices.

    Overlaps SSD->RAM readahead of `start_row + chunk_rows` via a bounded 2-slot `SSDReadaheadRing`
    (`<= 2 * chunk_bytes`) on discrete accelerators (or explicit `readahead_ring`), and OS
    `advise_willneed` on host CPU while preserving `give_back` / `MADV_DONTNEED`.
    """
    if int(chunk_bytes) <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    row_bytes, eff_row_bytes, target_dtype = row_bytes_for_stream(sf_dtype, in_features, compute_dtype)
    if eff_row_bytes > 0 and int(chunk_bytes) < eff_row_bytes:
        raise ValueError(f"ZERO FALLBACK: chunk_bytes ({chunk_bytes}) is smaller than one weight row ({eff_row_bytes} bytes)")
    chunk_rows = max(1, int(chunk_bytes) // max(1, eff_row_bytes))
    dev = str(getattr(hidden, "device", "cpu"))
    out = None
    lead_slices = (slice(None),) * max(0, len(hidden.shape) - 1)
    has_file = bool(shard_path) and os.path.isfile(str(shard_path))
    owns_ring = False
    ring = readahead_ring
    if ring is None and has_file and out_features > chunk_rows and dev.split(":", 1)[0] != "cpu":
        ring = SSDReadaheadRing(max_slots=2, pinned_cap_mb=0.0, device=dev, no_cache=True)
        owns_ring = True
    try:
        for start_row in range(0, out_features, chunk_rows):
            nrows = min(chunk_rows, out_features - start_row)
            cur_span = _chunk_span(shard_path, base_offset, start_row, nrows, in_features, row_bytes, sf_dtype, target_dtype)
            w_t = _acquire_chunk_weight(ring, shard_maps, cur_span, start_row, dev)
            if parse_dtype(str(w_t.dtype)) != target_dtype:
                w_t = w_t.to(target_dtype)
            next_row = start_row + chunk_rows
            if has_file and next_row < out_features:
                next_nrows = min(chunk_rows, out_features - next_row)
                next_span = _chunk_span(shard_path, base_offset, next_row, next_nrows, in_features, row_bytes, sf_dtype, target_dtype)
                if ring is not None and ring.active:
                    ring.prefetch(next_row, [next_span])
                else:
                    advise_willneed(next_span.shard_path, next_span.offset, next_span.nbytes)
            h_cast = hidden if getattr(hidden, "dtype", None) == w_t.dtype else hidden.to(w_t.dtype)
            part = nbxtensor.matmul(h_cast, nbxtensor.transpose(w_t, 0, 1), contract_half=out_of_graph_store_half())
            if out is None:
                if start_row == 0 and nrows == out_features:
                    del w_t
                    return part
                out = nbxtensor.empty((*hidden.shape[:-1], int(out_features)), dtype=part.dtype, device=dev)
            elif getattr(part, "dtype", None) != getattr(out, "dtype", None):
                part = part.to(out.dtype)
            out[(*lead_slices, slice(start_row, start_row + nrows))] = part
            del w_t, part
    finally:
        if owns_ring and ring is not None:
            ring.close()
    return out


def disk_stream_supported() -> bool:
    """Return True when SSD mmap page eviction (`MADV_DONTNEED`) is available for disk streaming."""
    return can_drop_pages()


def execute_disk_stream_tensors(
    shard_maps: ShardMaps,
    specs: Mapping[str, Mapping] | Iterable[Mapping],
    inputs: dict,
    *,
    device: str,
    compute_dtype: Any = None,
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
                compute_dtype=compute_dtype,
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
                compute_dtype=compute_dtype,
            )
        else:
            raise ValueError(f"Unsupported disk_stream_tensors kind: {kind!r}")
    return out


class DiskStreamEmbedRef:
    """The handle of a declared token table whose rows are read from disk (`TokenRows`)."""

    def __init__(self, strategy: Any, specs: Mapping[str, Any], device: str, compute_dtype: Any = None):
        self.strategy = strategy
        self.specs = specs
        self.device = str(device)
        self.compute_dtype = compute_dtype

    @property
    def dtype(self):
        spec = next(s for s in self.specs.values() if s.get("kind") == "embed")
        return _resolve_target_dtype(spec["sf_dtype"], self.compute_dtype)

    @property
    def shape(self) -> tuple:
        spec = next(s for s in self.specs.values() if s.get("kind") == "embed")
        return tuple(int(d) for d in spec["shape"])

    def stream_ids(self, ids: Sequence[int]) -> nbxtensor.Tensor:
        out = self.strategy.run_disk_stream_embed(
            self.specs, ids, device=self.device, compute_dtype=self.compute_dtype
        )
        return out.reshape(1, len(ids), int(out.shape[-1]))
