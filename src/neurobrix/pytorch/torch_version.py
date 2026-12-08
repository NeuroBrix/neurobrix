"""THE TORCH THE PyTorch BRANCH IS VALIDATED WITH: one version, written once, here (project policy 23/11/2026, row 275).

The engine is frozen on that torch: the PyTorch branch (`--compiled`, `--sequential`) runs on torch 2.14.0 and on no
other. pyproject.toml's `pytorch` extra pins the same release (`torch==2.14.0`; a CUDA build such as 2.14.0+cu126
satisfies it, its local label being ignored by a bare `==`), and a test reads the extra against this constant, so the
two cannot drift. The Triton branch never imports torch and never reaches this file.

That torch release requires one triton below Python 3.15 and none from 3.15 on (its CUDA wheels' `Requires-Dist`
line, recorded here verbatim once as VALIDATED_TORCH_TRITON). pyproject.toml's triton requirement mirrors it (a test
reads both): the same specifier where torch asks for it, so installing the PyTorch branch keeps the triton the engine
was installed with instead of replacing it; from Python 3.15, where triton 3.8 publishes no wheel and torch asks for
none, the first triton with a wheel for it.
"""
from __future__ import annotations

import importlib
import importlib.util
import sysconfig
from pathlib import Path
from typing import Optional

#: the release (no local label) of the torch the PyTorch branch is validated with
VALIDATED_TORCH = "2.14.0"

#: the triton requirement that torch release declares, verbatim from its CUDA wheels' metadata
VALIDATED_TORCH_TRITON = 'triton~=3.8.0; platform_system == "Linux" and python_version < "3.15"'


def release_of(version: str) -> str:
    """`2.14.0+cu126` -> `2.14.0`: the release part, local label dropped."""
    return str(version).split("+", 1)[0]


def require_validated_torch() -> None:
    """Refuse, by name, an installed torch whose release is not VALIDATED_TORCH; nothing is skipped or guessed instead.
    Asked by the branch door when a process chooses the PyTorch branch (branch_door.choose), before anything runs."""
    import torch
    have = release_of(torch.__version__)
    if have != VALIDATED_TORCH:
        raise RuntimeError(
            f"ZERO FALLBACK: this engine is validated with torch {VALIDATED_TORCH}, no other; this environment has "
            f"torch {torch.__version__}: run `neurobrix setup --branch pytorch` to install the validated "
            f"torch=={VALIDATED_TORCH} build matched to your OS, GPU, and driver")


def find_torch_lib_dir() -> Optional[Path]:
    """Locate the engine environment's `torch/lib` directory without importing `torch`."""
    importlib.invalidate_caches()
    spec = importlib.util.find_spec("torch")
    if spec is not None:
        if spec.submodule_search_locations:
            candidate = Path(list(spec.submodule_search_locations)[0]) / "lib"
            if candidate.is_dir():
                return candidate
        if spec.origin:
            candidate = Path(spec.origin).resolve().parent / "lib"
            if candidate.is_dir():
                return candidate
    for key in ("platlib", "purelib"):
        base = sysconfig.get_paths().get(key)
        if base:
            candidate = Path(base) / "torch" / "lib"
            if candidate.is_dir():
                return candidate
    return None
