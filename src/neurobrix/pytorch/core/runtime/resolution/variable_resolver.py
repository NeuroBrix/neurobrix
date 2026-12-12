"""The PyTorch branch's part of the variable resolver (`core/runtime/resolution/variable_resolver.py`): an array
entering the engine as a torch tensor, the run-scoped seeded `torch.Generator`, and the `allocate` resolution method
in torch tensors. The Triton branch's are in the common resolver, on NBXTensor (`_allocate_nbx`, R33)."""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import torch

from neurobrix.core.runtime.resolution.variable_resolver import dump_init_latent
from neurobrix.pytorch import run_stream


def from_numpy(arr: np.ndarray) -> torch.Tensor:
    """A contiguous array as a torch tensor sharing its memory."""
    return torch.from_numpy(arr)


def seeded_generator(device: Any, seed: int) -> torch.Generator:
    """A `torch.Generator` on `device` seeded with `seed` (`VariableResolver.sampling_generator`)."""
    return torch.Generator(device=device).manual_seed(seed)


def allocate(resolver, name: str, init_type: str, shape_tuple: tuple, dtype_str: str,
             resolver_node: Dict[str, Any]) -> torch.Tensor:
    """The `allocate` resolution method in torch tensors on `resolver.device`: `init_type` one of empty, zeros, ones,
    randn, uniform, full; `dtype_str` the runtime defaults' dtype, a torch dtype name. Anything else is refused by
    name."""
    if not hasattr(torch, dtype_str):
        raise RuntimeError(f"Invalid torch dtype: {dtype_str}")
    dtype = getattr(torch, dtype_str)
    device = resolver.device

    if init_type == "empty":
        return torch.empty(shape_tuple, dtype=dtype, device=device)

    elif init_type == "zeros":
        return torch.zeros(shape_tuple, dtype=dtype, device=device)

    elif init_type == "ones":
        return torch.ones(shape_tuple, dtype=dtype, device=device)

    elif init_type == "randn":
        # Diagnostic, read-only (default off): NBX_FIXED_LATENT=<path>
        # loads the initial noise latent from a file (matching shape) so
        # NeuroBrix and a vendor pipeline can be run on a BIT-IDENTICAL
        # initial latent for a same-input op-by-op divergence diff.
        _fl = os.environ.get("NBX_FIXED_LATENT")
        if _fl and os.path.exists(_fl):
            # `.npy` so ONE file drives both engines: the triton branch
            # reads numpy (it may not import torch, R33), so a torch-only
            # format here would make this seam mode-asymmetric (R30).
            if _fl.endswith(".npy"):
                _ft = torch.from_numpy(np.ascontiguousarray(np.load(_fl))).to(device)
            else:
                _ft = torch.load(_fl, map_location=device, weights_only=True)
            if tuple(_ft.shape) == tuple(shape_tuple):
                return _ft.to(dtype=dtype, device=device)
        # THE ONE DRAW (owner 2026-10-13): a seeded run draws its initial noise from the branch's run
        # stream (`neurobrix.pytorch.run_stream`, the vendor's CPU generator for the seed); a seedless run
        # keeps torch's unseeded draw.
        if run_stream.active():
            _t = run_stream.next_normal(shape_tuple).to(device=device, dtype=dtype)
        elif resolver.defaults.get("seed") is not None:
            raise RuntimeError(
                f"ZERO FALLBACK: '{name}' is a seeded run's initial draw (seed "
                f"{resolver.defaults.get('seed')}) and the run stream is not armed \u2014 the executor arms "
                "it for every mode before any variable resolves (one draw for both engines).")
        else:
            _t = torch.randn(shape_tuple, dtype=dtype, device=device)
        dump_init_latent(
            name, lambda: _t.detach().to(
                torch.float32 if _t.dtype == torch.bfloat16 else _t.dtype).cpu().numpy())
        return _t

    elif init_type == "uniform":
        # Uniform [0, 1) from the run-scoped sampling stream
        generator = resolver.sampling_generator()
        if generator is not None:
            return torch.rand(shape_tuple, dtype=dtype, device=device, generator=generator)
        return torch.rand(shape_tuple, dtype=dtype, device=device)

    elif init_type == "full":
        fill_value = resolver_node.get("fill_value")
        if fill_value is None:
            raise RuntimeError(f"Variable '{name}' uses init='full' but no 'fill_value' specified")
        return torch.full(shape_tuple, fill_value, dtype=dtype, device=device)

    else:
        raise RuntimeError(
            f"Variable '{name}' has unknown init type '{init_type}'.\n"
            f"Supported: empty, zeros, ones, randn, uniform, full"
        )
