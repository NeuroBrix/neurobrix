"""Triton-branch mapped-page eviction and slice reads over `nbxtensor.io` (zero torch)."""
from __future__ import annotations

import numpy as np

from nbxtensor.io import ShardMaps, advise_no_cache, can_drop_pages, mapped_view

_SF_DTYPE_BY_NP = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
}


def read_mapped_slice(
    shard_maps: ShardMaps,
    shard_path: str,
    offset: int,
    nbytes: int,
    np_dtype,
) -> np.ndarray:
    """Copy `nbytes` at `offset` from `shard_path` via `nbxtensor.io.mapped_view` and give back the span's pages."""
    dt = np.dtype(np_dtype)
    count = nbytes // dt.itemsize
    if count <= 0:
        return np.empty((0,), dtype=dt)
    sf_dtype = _SF_DTYPE_BY_NP.get(dt)
    if sf_dtype is None:
        raise ValueError(f"Unsupported mapped slice dtype: {dt!r}")
    mapping = shard_maps.map(shard_path)
    host_tensor = mapped_view(mapping, offset, (count,), sf_dtype)
    shard_maps.note(host_tensor, shard_path, offset, nbytes)
    try:
        return host_tensor.numpy().copy()
    finally:
        shard_maps.give_back(host_tensor)


__all__ = ["ShardMaps", "advise_no_cache", "can_drop_pages", "mapped_view", "read_mapped_slice"]
