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

#: the sound library beside it (`pytorch/sound_tools.py`), as the `pytorch` extra names it: published on PyPI for the
#: platforms of its marker, for every torch from 2.11 on
TORCHAUDIO_REQUIREMENT = (
    "torchaudio>=2.11.0; (sys_platform == 'linux' and (platform_machine == 'x86_64' or platform_machine == 'aarch64')) "
    "or (sys_platform == 'darwin' and platform_machine == 'arm64') or (sys_platform == 'win32' and platform_machine == 'AMD64')")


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


def torch_present() -> bool:
    """Whether PyTorch is installed, asked without importing it."""
    import sys
    return "torch" in sys.modules or importlib.util.find_spec("torch") is not None


def import_torch():
    """Import and return the `torch` module for the PyTorch branch."""
    import torch
    return torch


def torch_verify_code(backend: str, want_ver: str, expected_arch: str) -> str:
    """Return the `-c` verification snippet for a freshly installed PyTorch build."""
    ver_check = (
        f"have_rel = torch.__version__.split('+', 1)[0]; "
        f"ver_ok = (have_rel == {want_ver!r}) if {want_ver!r} else True; "
    )
    if backend == "cuda":
        return (
            "import torch, sys; "
            "from neurobrix.core.runtime.setup_resolver import cuda_arch_runnable; "
            + ver_check
            + "ok = torch.cuda.is_available(); "
            "archs = torch.cuda.get_arch_list() if ok else []; "
            f"has = cuda_arch_runnable({expected_arch!r}, archs) if {expected_arch!r} else ok; "
            "print(f'torch={torch.__version__} ver_ok={ver_ok} cuda={ok} runnable={has} archs={archs}'); "
            "sys.exit(0 if (ver_ok and ok and has) else 1)"
        )
    if backend == "rocm":
        return (
            "import torch, sys; "
            + ver_check
            + "ok = torch.cuda.is_available(); "
            "print(f'torch={torch.__version__} ver_ok={ver_ok} rocm_hip={getattr(torch.version, \"hip\", None)} avail={ok}'); "
            "sys.exit(0 if (ver_ok and ok) else 1)"
        )
    if backend == "xpu":
        return (
            "import torch, sys; "
            + ver_check
            + "ok = hasattr(torch, 'xpu') and torch.xpu.is_available(); "
            "print(f'torch={torch.__version__} ver_ok={ver_ok} xpu={ok}'); "
            "sys.exit(0 if (ver_ok and ok) else 1)"
        )
    if backend == "mps":
        return (
            "import torch, sys; "
            + ver_check
            + "ok = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); "
            "print(f'torch={torch.__version__} ver_ok={ver_ok} mps={ok}'); "
            "sys.exit(0 if (ver_ok and ok) else 1)"
        )
    return (
        "import torch, sys; "
        + ver_check
        + "print(f'torch={torch.__version__} ver_ok={ver_ok} cpu=True'); "
        "sys.exit(0 if ver_ok else 1)"
    )
