"""The command that installs Python packages from PyPI by name, no machine's configuration answering in its place."""
from __future__ import annotations

import os
import shutil
import sys
from typing import Dict, List

PYPI = "https://pypi.org/simple"
_STRIPPED = ("PIP_EXTRA_INDEX_URL", "PIP_INDEX_URL", "PIP_FIND_LINKS", "UV_EXTRA_INDEX_URL", "UV_INDEX_URL")


def installer_env() -> Dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _STRIPPED}
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def pip_install() -> List[str]:
    """The head of the command, for this interpreter: uv's where it is, else pip's."""
    uv = shutil.which("uv")
    return [uv, "pip", "install", "--python", sys.executable] if uv else [sys.executable, "-I", "-m", "pip", "install"]
