"""Triton-branch mapped-page eviction and slice reads over `nbxtensor.io` (zero torch)."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

import nbxtensor
from nbxtensor.device import device_names as _device_names
from nbxtensor.io import SF_DTYPE_INFO, ShardMaps, can_drop_pages, mapped_view

_SF_DTYPE_BY_NP = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.float64): "F64",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
    np.dtype(np.int16): "I16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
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


def read_mapped_tensor(
    shard_maps: ShardMaps,
    shard_path: str,
    offset: int,
    shape: Tuple[int, ...],
    sf_dtype: str,
    *,
    device: str,
) -> nbxtensor.Tensor:
    """Read `shape` of `sf_dtype` from `shard_path` at `offset` onto `device` and give back the mapped pages."""
    info = SF_DTYPE_INFO.get(sf_dtype)
    if info is None:
        raise ValueError(f"Unsupported safetensors dtype for mapped read: {sf_dtype!r}")
    elem_count = math.prod(int(d) for d in shape)
    nbytes = elem_count * info[2]
    dev_str = str(device)
    if nbytes <= 0:
        empty = nbxtensor.from_numpy(np.empty(shape, dtype=np.float32), device="cpu").to(dtype=info[1])
        return empty if dev_str.startswith("cpu") else _device_names().to_named_device(empty, dev_str)
    mapping = shard_maps.map(shard_path)
    host_tensor = mapped_view(mapping, offset, shape, sf_dtype)
    shard_maps.note(host_tensor, shard_path, offset, nbytes)
    try:
        if not dev_str.startswith("cpu"):
            return _device_names().to_named_device(host_tensor, dev_str)
        if sf_dtype == "BF16":
            return host_tensor.to(dtype=nbxtensor.DType.float32).to(dtype=nbxtensor.DType.bfloat16)
        return nbxtensor.from_numpy(host_tensor.numpy().copy(), device="cpu")
    finally:
        shard_maps.give_back(host_tensor)


__all__ = ["ShardMaps", "can_drop_pages", "mapped_view", "read_mapped_slice", "read_mapped_tensor"]
