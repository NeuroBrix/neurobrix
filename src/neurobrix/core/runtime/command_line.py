"""A command list written out as one line a person can paste into the shell of the machine it runs on.

POSIX quoting (`shlex.join`) is wrong in cmd and PowerShell, and Windows quoting (`subprocess.list2cmdline`) is wrong in
a POSIX shell: every printed or recorded command goes through this one function, which picks by the running platform.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from typing import Sequence


def printable(cmd: Sequence[str]) -> str:
    """`cmd` as one line quoted for this platform's shell: Windows rules on Windows, POSIX rules elsewhere."""
    args = [str(a) for a in cmd]
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)
