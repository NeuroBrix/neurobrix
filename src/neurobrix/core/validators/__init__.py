"""NeuroBrix validators: the container's structural check (`nbx_validator`, read by `neurobrix validate`) and the
compiled branch's tensor checks (`tensor_validator`).

A layered validation pipeline (fusion, memory, numerical, op, shape and sync validators, runtime guards) stood here
until 2026-10-30, re-exported by this file and called by nothing in the engine, its tools or its tests: deleted.
"""

from .nbx_validator import (
    NBXValidationError,
    NBXValidator,
    ValidationLevel,
    validate_nbx,
)

__all__ = ["NBXValidationError", "NBXValidator", "ValidationLevel", "validate_nbx"]
