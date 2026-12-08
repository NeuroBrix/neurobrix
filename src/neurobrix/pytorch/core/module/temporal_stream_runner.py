"""The PyTorch branch's allocations of the temporal stream runner (`core/module/temporal_stream_runner.py`): a torch
chunk's output buffer, and a torch state's copy parked in host memory. The common runner allocates an NBXTensor
through its library and a torch tensor here."""
from __future__ import annotations

from typing import List

import torch


def empty_like_shape(ref: torch.Tensor, shape: List[int]) -> torch.Tensor:
    """An uninitialised tensor of `shape` in `ref`'s dtype, on `ref`'s device."""
    return torch.empty(*shape, dtype=ref.dtype, device=ref.device)


def host_copy(t: torch.Tensor) -> torch.Tensor:
    """`t` copied to host memory, pinned when `t` is on a CUDA card."""
    host = torch.empty(tuple(t.shape), dtype=t.dtype, pin_memory=t.is_cuda)
    host.copy_(t)
    return host
