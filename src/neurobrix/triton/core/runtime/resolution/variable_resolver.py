"""Triton-branch variable conversion and tensor allocation helpers (no torch, R33)."""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import nbxtensor
import numpy as np
from nbxtensor import random as _nbx_random
from nbxtensor.dtype import parse_dtype


def from_numpy(arr: np.ndarray) -> nbxtensor.Tensor:
    """Convert a contiguous NumPy array into an NBXTensor on the Triton device."""
    return nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr))


def allocate_nbx(
    name: str,
    init_type: str,
    shape: tuple[int, ...],
    dtype_str: str,
    device: Any,
    defaults: dict[str, Any],
    dump_fn: Callable[[str, Any], None],
    resolver_node: dict[str, Any],
) -> nbxtensor.Tensor:
    """Allocate or draw an NBXTensor variable for the Triton branch."""
    dt = parse_dtype(str(dtype_str).replace("torch.", ""))
    dev = device if isinstance(device, str) else "cuda"
    if init_type == "empty":
        return nbxtensor.empty(shape, dtype=dt, device=dev)
    if init_type == "zeros":
        return nbxtensor.zeros(shape, dtype=dt, device=dev)
    if init_type == "ones":
        return nbxtensor.ones(shape, dtype=dt, device=dev)
    if init_type == "randn":
        fixed = os.environ.get("NBX_FIXED_LATENT")
        if fixed and fixed.endswith(".npy") and os.path.exists(fixed):
            arr = np.load(fixed)
            if tuple(arr.shape) == tuple(shape):
                return nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr)).to(dt)
        if _nbx_random.active():
            t = nbxtensor.Tensor.from_numpy(np.ascontiguousarray(_nbx_random.init_draw(shape))).to(dt)
        elif defaults.get("seed") is not None:
            raise RuntimeError(
                f"ZERO FALLBACK: '{name}' is a seeded run's initial draw (seed {defaults.get('seed')}) "
                "and the run stream is not armed — the executor arms it for every mode before any "
                "variable resolves (one draw for both engines)."
            )
        else:
            t = nbxtensor.randn(list(shape), dtype=dt, device=dev)
        dump_fn(name, t.numpy)
        return t
    if init_type == "uniform":
        return nbxtensor.rand(list(shape), dtype=dt, device=dev)
    if init_type == "full":
        fill_value = resolver_node.get("fill_value")
        if fill_value is None:
            raise RuntimeError(f"Variable '{name}' uses init='full' but no 'fill_value' specified")
        np_dt = np.float32 if str(dt).endswith("bfloat16") else np.dtype(str(dt).split(".")[-1].rstrip("_"))
        return nbxtensor.Tensor.from_numpy(np.full(tuple(shape), fill_value, dtype=np_dt)).to(dt)
    raise RuntimeError(
        f"Variable '{name}' has unknown init type '{init_type}'.\n"
        f"Supported: empty, zeros, ones, randn, uniform, full"
    )
