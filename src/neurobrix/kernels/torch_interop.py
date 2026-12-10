"""The engine's torch entry for NBXTensor: routed to the Triton branch's `kernels.torch_interop`
through `branch_door.module`. Common code never imports `nbxtensor` directly."""
from __future__ import annotations

from neurobrix import branch_door


def torch_to_nbx(tensor, device=None):
    """A torch tensor (or a numpy array) as an NBXTensor, through the Triton branch's DLPack entry."""
    return branch_door.module("kernels", "torch_interop", mode="triton").torch_to_nbx(tensor, device=device)
