"""THE TORCH THE PyTorch BRANCH IS VALIDATED WITH: one version, written once, here (project policy 23/11/2026, row 275).

The engine is frozen on that torch: the PyTorch branch (`--compiled`, `--sequential`) runs on torch 2.14.0 and on no
other. pyproject.toml's `pytorch` extra pins the same release (`torch==2.14.0`; a CUDA build such as 2.14.0+cu126
satisfies it, its local label being ignored by a bare `==`), and a test reads the extra against this constant, so the
two cannot drift. The Triton branch never imports torch and never reaches this file.

That torch release requires one triton (its wheels' `Requires-Dist: triton~=3.8.0`), recorded here once as
VALIDATED_TORCH_TRITON: pyproject.toml's triton requirement is the same specifier (a test reads both), so installing the
PyTorch branch keeps the triton the engine was installed with instead of replacing it.
"""
from __future__ import annotations

#: the release (no local label) of the torch the PyTorch branch is validated with
VALIDATED_TORCH = "2.14.0"

#: the triton specifier that torch release requires (its wheels' metadata), the engine's own triton requirement too
VALIDATED_TORCH_TRITON = "~=3.8.0"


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
