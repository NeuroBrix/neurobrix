"""The PyTorch branch's part of the variable resolver (`core/runtime/resolution/variable_resolver.py`): an array
entering the engine as a torch tensor, and the `allocate` resolution method in torch tensors. The Triton branch's are in the common resolver, on NBXTensor (`_allocate_nbx`, R33)."""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import torch
from torch import from_numpy as from_numpy   # an array entering the engine: the common resolver's door name

from neurobrix.core.runtime.resolution.variable_resolver import dump_init_latent
from neurobrix.pytorch import run_stream


def allocate(resolver, name: str, init_type: str, shape_tuple: tuple, dtype_str: str,
             resolver_node: Dict[str, Any]) -> torch.Tensor:
    """The `allocate` resolution method in torch tensors on `resolver.device`: `init_type` one of empty, zeros, ones,
    randn, uniform, full; `dtype_str` the dtype the rule declares, a torch dtype name. Anything else is refused by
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
        # THE ONE DRAW (owner 2026-10-13): the initial noise is the run stream's next draw, the creator's CPU
        # generator for the seed, in the dtype the creator draws it in.
        _t = run_stream.next_normal(shape_tuple, dtype).to(device)
        dump_init_latent(
            name, lambda: _t.detach().to(
                torch.float32 if _t.dtype == torch.bfloat16 else _t.dtype).cpu().numpy())
        return _t

    elif init_type == "uniform":
        return run_stream.next_uniform(shape_tuple).to(device=device, dtype=dtype)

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
