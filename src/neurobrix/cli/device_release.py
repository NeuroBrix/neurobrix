"""The devices given back by a command that starts again as a child process and waits on it (`process_restart.
start_again`'s `release`, where no exec replaces the process): the refused run's objects dropped first, then every
device this process holds through the tensor library given back whole (`nbxtensor.device.release_device_context`:
the library's caches and handles there, then the device's context). Afterwards the process touches no device.

Contract
  given_back(exc) -> a callable with no argument, for `start_again(..., release=)`. `exc`: the refusal the command
  starts again after; its traceback's frames hold the refused run (its executors, its weights, its plan) and are
  cleared, then the garbage collector frees what they held, through the library's allocator.

Only a process that runs the Triton engine gives devices back through the tensor library: a PyTorch-engine process never
uses it (its frames are still cleared; its devices go with its exit). A process that never loaded the tensor library
holds no device through it: nothing is given back there either. A device the library cannot give back (its backend has no reset,
or the driver refuses it: `ContextRelease` "refused", the library's state of that device left as it was) is said, once,
and the run goes on: the child starts, the device's context lives until this process exits. Tensors of the refused run
still alive at the release are no reason to refuse it (the library's per-device generation: their later frees are
no-ops for the context they belonged to), so nothing here waits on them.
"""
from __future__ import annotations

import gc
import logging
import sys
import traceback
from typing import Callable, Optional
from neurobrix import branch_door

_log = logging.getLogger(__name__)


def given_back(exc: Optional[BaseException]) -> Callable[[], None]:
    """The release `start_again` calls before it starts the child (module docstring)."""
    return lambda: give_back(exc)


def give_back(exc: Optional[BaseException]) -> None:
    """The refused run dropped, then every device of the process given back (module docstring)."""
    _drop_the_refused_run(exc)
    from neurobrix import branch_door
    if branch_door.side() != "triton":          # the PyTorch branch never uses the tensor library
        return
    if "nbxtensor" not in sys.modules:          # never loaded: no device held through it
        return
    device = branch_door.library("nbxtensor", "device")
    for index in range(_device_count(device)):
        answer = device.release_device_context(index)
        if answer.status == "refused":
            _log.warning(f"Device {index} is not given back before the command starts again: {answer.reason}")


def _drop_the_refused_run(exc: Optional[BaseException]) -> None:
    """The frames of `exc` and of the exceptions it was raised from cleared (the caller's own frame, still running, is
    left), then a collection: the refused run's objects are freed now, not at this process's exit."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__
    gc.collect()


def _device_count(device) -> int:
    """How many devices the library sees; 0 when it cannot tell (nothing is given back then, said)."""
    try:
        return int(device.count())
    except Exception as refused:          # the runtime's refusal of the count: the run goes on, the devices held
        _log.warning(f"The devices are not given back before the command starts again: {refused}")
        return 0
