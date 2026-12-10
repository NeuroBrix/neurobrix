"""The Triton branch's tensor constructions of the input synthesizer (`core/runtime/resolution/input_synthesizer.py`):
the three tensors a synthesis rule builds, as NBXTensors on the synthesized inputs' device and dtype.
Zero `torch` import (Red Line A1)."""
from __future__ import annotations

import sys
from typing import Any, Callable, Optional, Tuple

import numpy as np

from nbxtensor import Tensor
from nbxtensor.dtype import parse_dtype as _nbx_dtype


def is_torch_input(x: Any) -> bool:
    """True for a torch.Tensor without importing torch (torch is already in sys.modules if one exists)."""
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(x, torch_mod.Tensor)


def is_branch_tensor(x: Any) -> bool:
    """True for an NBXTensor or a torch-typed input arriving at the Triton synthesizer."""
    return isinstance(x, Tensor) or is_torch_input(x)


def device_and_dtype(inputs: dict) -> Tuple[Any, Any]:
    """Extract `(device_str, dtype_name)` from the first NBXTensor or torch-typed input, or `(None, None)`."""
    for val in inputs.values():
        if isinstance(val, Tensor):
            dev = val.device
            idx = dev.index if dev is not None else None
            return (f"cuda:{idx}" if idx is not None else None), val.dtype.name
        if is_torch_input(val):
            return str(val.device), str(val.dtype)
    return None, None


def synthesis_constructors(device: Any, dtype: Any, dominant_dtype: str) -> Tuple[Callable, Callable, Callable]:
    """(`full2`, `filled`, `latent_ids`) for a component's synthesis rules as NBXTensors."""
    if dtype is None:
        dtype = dominant_dtype

    def _np_dtype(name):
        name = str(name).replace("torch.", "")
        return np.float32 if name == "bfloat16" else np.dtype(name)

    def _place(arr, dtype_name):
        t = Tensor.from_numpy(np.ascontiguousarray(arr))
        want = _nbx_dtype(str(dtype_name).replace("torch.", ""))
        if t.dtype != want:
            t = t.to(want)
        if device is not None and ":" in str(device):
            idx = int(str(device).split(":")[1])
            if idx != t.device.index or t.device.kind == "cpu":
                t = t.to_device(str(device))
        return t

    def full2(row, n):
        return _place(np.tile(np.asarray([row], dtype=_np_dtype(dtype)), (n, 1)), dtype)

    def filled(shape, value):
        return _place(np.full(tuple(shape), value, dtype=_np_dtype(dtype)), dtype)

    def latent_ids(latent_h: int, latent_w: int, rule_dtype: Optional[str]):
        ids = np.zeros((latent_h, latent_w, 3), dtype=np.float32)
        ids[..., 1] = ids[..., 1] + np.arange(latent_h, dtype=np.float32)[:, None]
        ids[..., 2] = ids[..., 2] + np.arange(latent_w, dtype=np.float32)[None, :]
        return _place(ids.reshape(-1, 3), rule_dtype or "float32")

    return full2, filled, latent_ids
