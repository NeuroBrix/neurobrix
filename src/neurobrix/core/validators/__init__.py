"""NeuroBrix validators: the container's structural check (`nbx_validator`, read by `neurobrix validate`) and the
compiled branch's tensor checks (`tensor_validator`).

A layered validation pipeline (fusion, memory, numerical, op, shape and sync validators, runtime guards) stood here
until 2026-10-30, re-exported by this file and called by nothing in the engine, its tools or its tests: deleted.
"""

from .nbx_validator import NBXValidator, validate_nbx, ValidationLevel, NBXValidationError

__all__ = ["TensorValidator", "NBXValidator", "validate_nbx", "ValidationLevel", "NBXValidationError"]


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"TensorValidator": "tensor_validator"})
