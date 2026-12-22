"""The path a descriptor of this process is open on, on Linux and on macOS."""
from __future__ import annotations

import os


def path_of(fd: int) -> str:
    """The path `fd` is open on, as the kernel holds it: `/proc/self/fd` where there is one, else `F_GETPATH`."""
    if os.path.isdir("/proc/self/fd"):
        return os.readlink(f"/proc/self/fd/{fd}")
    import fcntl
    return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0"))
