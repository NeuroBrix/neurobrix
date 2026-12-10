"""The Triton branch's part of `nbx run` (`neurobrix.cli.commands.run`): device count, peak
memory, device OOM test, kernel profiling, compiler prewarm, and device drain through `nbxtensor`
and `neurobrix.triton.*`. Zero `torch` import (Red Line A1)."""
from __future__ import annotations

from typing import Any, Callable, List

from nbxtensor import device as _nbx_device, memory as _nbx_memory, profile as _nbx_profile
from nbxtensor.device import prewarm_compiler as _prewarm_compiler
from nbxtensor.errors import OutOfDeviceMemory

from neurobrix.triton.device_ops import drain_current as _drain_current


def device_indices(hw_profile) -> List[int]:
    """Profile device indices within the Triton device count."""
    count = _nbx_device.count()
    return [int(d.index) for d in hw_profile.devices if int(d.index) < count]


def device_peak() -> int:
    """The Triton run's device peak in bytes from its allocator."""
    return _nbx_memory.driver_bytes_peak()


def device_oom_test() -> Callable[[Any], bool]:
    """Whether an error is a Triton device out-of-memory."""
    return lambda x: isinstance(x, OutOfDeviceMemory)


def profiled_call(fn: Callable[[], Any], out_path: str | None) -> Any:
    """Run `fn()` inside `nbxtensor.profile.ranked_call`."""
    return _nbx_profile.ranked_call(fn, out_path)


def prewarm_compiler() -> None:
    """Prewarm Triton's 1.3 s cache key while the model loads."""
    _prewarm_compiler()


def drain_current() -> None:
    """Drain the Triton device's current stream."""
    _drain_current()
