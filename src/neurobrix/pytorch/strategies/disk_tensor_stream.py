"""Bounded chunked SSD-backed mmap streaming for oversized PyTorch weights (zero nbxtensor).

Streams `embed_tokens` rows or `[chunk_rows, in_features]` slices of `lm_head` / large linear
layers from `ShardMaps(no_cache=True)` and immediately reclaims mapped pages
(`read_mapped_tensor` -> `ShardMaps.give_back`) so host memory stays bounded to a
single chunk regardless of vocabulary or layer size. The torch copy of
`triton/strategies/disk_tensor_stream.py`.
"""
from __future__ import annotations

import operator
import os
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch

from neurobrix.pytorch.mapped_pages import ShardMaps, can_drop_pages, read_mapped_tensor
from neurobrix.pytorch.strategies.ssd_readahead import SSDReadaheadRing, ShardSpan, advise_willneed
from neurobrix.pytorch.torch_dtypes import canonical_name, from_safetensors


def _require_sf_dtype(sf_dtype: str) -> torch.dtype:
    try:
        return getattr(torch, from_safetensors(sf_dtype))
    except ValueError:
        raise ValueError(f"Unsupported disk tensor stream dtype: {sf_dtype!r}") from None


def _resolve_target_dtype(sf_dtype: str, compute_dtype: Any) -> torch.dtype:
    """Apply the resident loader's `compiled_weight_dtype` rule to a disk-streamed tensor."""
    stored = _require_sf_dtype(sf_dtype)
    if compute_dtype is None:
        return stored
    from neurobrix.core.dtype.config import compiled_weight_dtype
    return getattr(torch, compiled_weight_dtype(canonical_name(stored), canonical_name(compute_dtype)))


def row_bytes_for_stream(sf_dtype: str, cols: int, compute_dtype: Any = None) -> tuple:
    """Return `(stored_row_bytes, eff_row_bytes, target_dtype)` for streaming `cols`-wide rows of `sf_dtype`."""
    stored = _require_sf_dtype(sf_dtype)
    target_dtype = _resolve_target_dtype(sf_dtype, compute_dtype)
    row_bytes = int(cols) * stored.itemsize
    eff_row_bytes = int(cols) * (stored.itemsize + target_dtype.itemsize) if target_dtype != stored else row_bytes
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
) -> torch.Tensor:
    """Gather only `token_ids` rows from an mmap-backed `[vocab_size, hidden_dim]` table."""
    stored = _require_sf_dtype(sf_dtype)
    target_dtype = _resolve_target_dtype(sf_dtype, compute_dtype)
    row_bytes = int(hidden_dim) * stored.itemsize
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
        return torch.empty((0, hidden_dim), dtype=target_dtype, device=dev_str)
    out = torch.cat(rows, dim=0) if len(rows) > 1 else rows[0]
    return out if out.dtype == target_dtype else out.to(target_dtype)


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


def _move_host_chunk(tensor: torch.Tensor, dev: str) -> torch.Tensor:
    """Transfer a host `torch.Tensor` to `dev` (no-op when already on `dev`)."""
    return tensor if str(tensor.device) == dev else tensor.to(device=dev)


def _acquire_chunk_weight(
    ring: Optional[SSDReadaheadRing],
    shard_maps: ShardMaps,
    span: ShardSpan,
    start_row: int,
    dev: str,
) -> torch.Tensor:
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
    hidden: torch.Tensor,
    out_features: int,
    in_features: int,
    sf_dtype: str,
    *,
    chunk_bytes: int,
    compute_dtype: Any = None,
) -> torch.Tensor:
    """Compute `hidden @ weight.T` via torch ops by streaming `[chunk_rows, in_features]` slices.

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
    dev = str(hidden.device)
    out = torch.empty((*hidden.shape[:-1], int(out_features)), dtype=target_dtype, device=dev)
    has_file = bool(shard_path) and os.path.isfile(str(shard_path))
    ring = (
        SSDReadaheadRing(max_slots=2, pinned_cap_mb=0.0, device=dev, no_cache=True)
        if (has_file and out_features > chunk_rows and dev.split(":", 1)[0] != "cpu")
        else None
    )
    try:
        for start_row in range(0, out_features, chunk_rows):
            nrows = min(chunk_rows, out_features - start_row)
            cur_span = _chunk_span(shard_path, base_offset, start_row, nrows, in_features, row_bytes, sf_dtype, target_dtype)
            w_t = _acquire_chunk_weight(ring, shard_maps, cur_span, start_row, dev)
            if w_t.dtype != target_dtype:
                w_t = w_t.to(target_dtype)
            next_row = start_row + chunk_rows
            if has_file and next_row < out_features:
                next_nrows = min(chunk_rows, out_features - next_row)
                next_span = _chunk_span(shard_path, base_offset, next_row, next_nrows, in_features, row_bytes, sf_dtype, target_dtype)
                if ring is not None and ring.active:
                    ring.prefetch(next_row, [next_span])
                else:
                    advise_willneed(next_span.shard_path, next_span.offset, next_span.nbytes)
            h_cast = hidden if hidden.dtype == w_t.dtype else hidden.to(w_t.dtype)
            out[..., start_row:start_row + nrows] = torch.matmul(h_cast, torch.transpose(w_t, 0, 1))
            del w_t
    finally:
        if ring is not None:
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

    def stream_ids(self, ids: Sequence[int]) -> torch.Tensor:
        out = self.strategy.run_disk_stream_embed(
            self.specs, ids, device=self.device, compute_dtype=self.compute_dtype
        )
        return out.reshape(1, len(ids), int(out.shape[-1]))
