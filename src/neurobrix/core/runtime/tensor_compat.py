"""Dual-tensor type compatibility helpers routed through `branch_door`."""
from __future__ import annotations

from typing import Any, Optional

from neurobrix import branch_door


def aten() -> Optional[Any]:
    """The ATen library (`torch`) on the PyTorch branch, or `None` on the Triton branch (R33)."""
    if branch_door.side() != "pytorch":
        return None
    return branch_door.module("core", "runtime.tensor_compat").module()


def is_torch_tensor(x: Any) -> bool:
    """True for a `torch.Tensor` on the PyTorch branch (without importing torch on Triton)."""
    if branch_door.side() != "pytorch":
        return False
    return branch_door.module("core", "runtime.tensor_compat").matches(x)


def is_nbx_tensor(x: Any) -> bool:
    """True for an `nbxtensor.Tensor` on the Triton branch (without importing nbxtensor on PyTorch)."""
    if branch_door.side() != "triton":
        return False
    return branch_door.module("core", "runtime.tensor_compat").matches(x)


def is_tensor(x: Any) -> bool:
    """True for a tensor of the active branch."""
    return branch_door.module("core", "runtime.tensor_compat").matches(x)
