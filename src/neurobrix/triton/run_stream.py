"""The Triton branch's draws from the run's seeded stream (`nbxtensor.random`, the CPU generator the creators seed), as
tensors: drawn on the host in the dtype asked, the bits the creator draws in that dtype, then placed on `device`. A run
with no seed armed is refused by the stream itself. The PyTorch branch's twin is `neurobrix.pytorch.run_stream`."""
from __future__ import annotations

from typing import Any, Sequence

from nbxtensor import DType, Tensor
from nbxtensor.random import next_normal, next_uniform


def normal(shape: Sequence[int], dtype: DType, device: Any = None) -> Tensor:
    """The stream's next standard normals."""
    return Tensor.from_numpy(next_normal(shape, dtype=dtype), dtype=dtype, device=device)


def uniform(shape: Sequence[int], dtype: DType, device: Any = None) -> Tensor:
    """The stream's next [0, 1) uniforms (drawn in float32)."""
    return Tensor.from_numpy(next_uniform(shape), device=device).to(dtype)
