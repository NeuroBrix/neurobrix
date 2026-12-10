"""The PyTorch branch's tensor constructions of the input synthesizer (`core/runtime/resolution/input_synthesizer.py`):
the three tensors a synthesis rule builds, as torch tensors on the synthesized inputs' device and dtype. The Triton
branch builds its own from numpy arrays in the common synthesizer (R33)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch


def synthesis_constructors(device: Any, dtype: Any, dominant_dtype: str) -> Tuple[Callable, Callable, Callable]:
    """(`full2`, `filled`, `latent_ids`) for a component's synthesis rules. `dtype`: the dtype of the inputs already
    given, or None: the topology's dominant dtype by name (float16 when torch has no dtype of that name).

    `full2(row, n)`: `row` repeated on `n` rows; `filled(shape, value)`: zeros (value 0) or ones; `latent_ids(h, w,
    rule_dtype)`: the (h*w, 3) latent position ids, in `rule_dtype` when the rule names one."""
    if dtype is None:
        dtype = getattr(torch, dominant_dtype, torch.float16)

    def full2(row, n):
        return torch.tensor([row], device=device, dtype=dtype).repeat(n, 1)

    def filled(shape, value):
        return (torch.zeros if value == 0 else torch.ones)(shape, device=device, dtype=dtype)

    def latent_ids(latent_h: int, latent_w: int, rule_dtype: Optional[str]):
        ids = torch.zeros(latent_h, latent_w, 3)
        ids[..., 1] = ids[..., 1] + torch.arange(latent_h)[:, None]
        ids[..., 2] = ids[..., 2] + torch.arange(latent_w)[None, :]
        tensor = ids.reshape(-1, 3).to(device=device)
        if rule_dtype:
            tensor = tensor.to(getattr(torch, rule_dtype, torch.float32))
        return tensor

    return full2, filled, latent_ids


def is_branch_tensor(x: Any) -> bool:
    """True for a torch.Tensor."""
    return isinstance(x, torch.Tensor)


def is_torch_input(x: Any) -> bool:
    """True for a torch.Tensor."""
    return isinstance(x, torch.Tensor)


def device_and_dtype(inputs: dict) -> Tuple[Any, Any]:
    """Extract `(device, dtype)` from the first torch.Tensor in `inputs`, or `(None, None)`."""
    for val in inputs.values():
        if isinstance(val, torch.Tensor):
            return val.device, val.dtype
    return None, None
