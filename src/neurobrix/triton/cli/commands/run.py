"""The Triton branch's part of `nbx run` (`neurobrix.cli.commands.run`): device count, peak
memory, device OOM test, kernel profiling, compiler prewarm, and device drain through `nbxtensor`
and `neurobrix.triton.*`. Zero `torch` import (Red Line A1)."""
from __future__ import annotations

from typing import Any, Callable, List

from nbxtensor import device as _nbx_device
from nbxtensor.device import prewarm_compiler      # Triton's 1.3 s cache key, computed while the model loads
from nbxtensor.errors import OutOfDeviceMemory
from nbxtensor.memory import driver_bytes_peak as device_peak     # the run's device peak in bytes, from its allocator
from nbxtensor.profile import ranked_call as profiled_call       # `fn()` inside the library's kernel-time session

from neurobrix.triton.device_ops import drain_current

#: what the run command reads through the branch door (`branch_door.module("cli", "commands.run")`)
__all__ = ["device_indices", "device_oom_test", "device_peak", "drain_current", "prewarm_compiler", "profiled_call"]


def device_indices(hw_profile) -> List[int]:
    """Profile device indices within the Triton device count."""
    count = _nbx_device.count()
    return [int(d.index) for d in hw_profile.devices if int(d.index) < count]


def device_oom_test() -> Callable[[Any], bool]:
    """Whether an error is a Triton device out-of-memory."""
    return lambda x: isinstance(x, OutOfDeviceMemory)
