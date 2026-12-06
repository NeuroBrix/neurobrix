"""Start this command again in a fresh process, the card given back first: the one way the engine re-executes itself.

Used where a run must start over in a new process (one process runs one branch, a backend is process-global): the
door's engine switch (`cli/slow_consent.offer_the_cpu_plan`) and the restart after an Intel GPU's refusal
(`pytorch/prism/intel_refusal.handle` and its Triton twin).

Contract
  start_again(cmd, *, env=None, release=None)   does not return. `cmd`: the command, its interpreter first; `env`:
  the child's environment (None: this process's); `release`: called once, with no argument, where the process cannot
  be replaced (below), to give the devices back before the child starts — the caller's branch supplies it, so this
  module imports neither torch nor the tensor library and every branch may call it.

Where an exec replaces the process (Linux, macOS), every descriptor but the standard three is made close-on-exec,
then the exec: the device driver library opens some of its device files without close-on-exec, and one that outlived
the exec kept the old device context held in the new program (hundreds of MB on a card that had little free); the
exec now closes them all, as the process's exit would, and the driver frees the context. Where none does (Windows),
`release` gives the devices back, the command runs as a child, and this process exits with the child's status — it
only waits, and touches no device after `release`.
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Callable, List, Mapping, NoReturn, Optional

__all__ = ["start_again"]


def start_again(cmd: List[str], *, env: Optional[Mapping[str, str]] = None,
                release: Optional[Callable[[], None]] = None) -> NoReturn:
    """The command started again as `cmd` in place of this process (module docstring); never returns."""
    if _exec_replaces_the_process():
        _closed_on_exec()
        if env is None:
            os.execv(cmd[0], cmd)
        os.execve(cmd[0], cmd, dict(env))
    if release is not None:
        release()
    sys.exit(subprocess.run(cmd, env=None if env is None else dict(env)).returncode)


def _exec_replaces_the_process() -> bool:
    """Whether the system has an exec that replaces the running process (POSIX): Windows has none."""
    return os.name != "nt"


def _closed_on_exec() -> None:
    """Every descriptor of this process above the standard three made close-on-exec. One that closed since it was
    listed (the listing's own) is skipped; any other failure to mark one stops the restart: a descriptor left
    inheritable would outlive the exec, and the device context with it."""
    import errno
    for fd in _open_descriptors():
        if fd > 2:
            try:
                os.set_inheritable(fd, False)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise


def _open_descriptors() -> List[int]:
    """The descriptors this process holds: the kernel's listing (Linux `/proc/self/fd`, macOS and the BSDs `/dev/fd`),
    else every number below the process's limit (`RLIMIT_NOFILE`) — all of them, never a part. A process with no limit
    and no listing is refused: which of its descriptors survive the exec cannot be established."""
    for where in ("/proc/self/fd", "/dev/fd"):
        try:
            return [int(name) for name in os.listdir(where)]
        except (OSError, ValueError):
            continue
    import resource
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if soft == resource.RLIM_INFINITY or soft < 0:
        raise RuntimeError("The command cannot start again: this system lists no descriptor of the process and sets no "
                           "limit to their numbers, so the descriptors the refused engine holds cannot all be closed "
                           "before the exec. Start the command again yourself.")
    return list(range(int(soft)))
