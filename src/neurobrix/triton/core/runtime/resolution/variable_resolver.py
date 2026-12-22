"""Triton-branch variable conversion and tensor allocation helpers (no torch, R33)."""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import nbxtensor
import numpy as np
from nbxtensor.dtype import parse_dtype

from neurobrix.triton import run_stream


def from_numpy(arr: np.ndarray) -> nbxtensor.Tensor:
    """Convert a contiguous NumPy array into an NBXTensor on the Triton device."""
    return nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr))


def allocate_nbx(
    name: str,
    init_type: str,
    shape: tuple[int, ...],
    dtype_str: str,
    device: Any,
    dump_fn: Callable[[str, Any], None],
    resolver_node: dict[str, Any],
) -> nbxtensor.Tensor:
    """The Triton branch's `allocate`: NBXTensor end-to-end, in the dtype the rule declares. A random init is the run
    stream's next draw (`neurobrix.triton.run_stream`), the same bytes as the PyTorch branch's."""
    dt = parse_dtype(str(dtype_str).replace("torch.", ""))
    dev = device if isinstance(device, str) else "cuda"
    if init_type == "empty":
        return nbxtensor.empty(shape, dtype=dt, device=dev)
    if init_type == "zeros":
        return nbxtensor.zeros(shape, dtype=dt, device=dev)
    if init_type == "ones":
        return nbxtensor.ones(shape, dtype=dt, device=dev)
    if init_type == "randn":
        # Diagnostic, read-only (default off): NBX_FIXED_LATENT=<path.npy>
        # loads the initial noise from an array of the same shape so the
        # two engines (or a vendor pipeline) start from a bit-identical
        # latent for an op-by-op divergence diff.
        fixed = os.environ.get("NBX_FIXED_LATENT")
        if fixed and fixed.endswith(".npy") and os.path.exists(fixed):
            arr = np.load(fixed)
            if tuple(arr.shape) == tuple(shape):
                return nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr)).to(dt)
        # THE ONE DRAW (owner 2026-10-13): the initial noise is the run stream's next draw, the creator's CPU
        # generator for the seed, in the dtype the creator draws it in. It lands on the process's card.
        t = run_stream.normal(shape, dt)
        dump_fn(name, lambda: t.to(nbxtensor.DType.float32).numpy())
        return t
    if init_type == "uniform":
        return run_stream.uniform(shape, dt)
    if init_type == "full":
        fill_value = resolver_node.get("fill_value")
        if fill_value is None:
            raise RuntimeError(f"Variable '{name}' uses init='full' but no 'fill_value' specified")
        dt_name = dt.name.rstrip("_")
        np_dt = np.float32 if dt_name == "bfloat16" else np.dtype(dt_name)
        return nbxtensor.Tensor.from_numpy(np.full(tuple(shape), fill_value, dtype=np_dt)).to(dt)
    raise RuntimeError(
        f"Variable '{name}' has unknown init type '{init_type}'.\n"
        f"Supported: empty, zeros, ones, randn, uniform, full"
    )
