"""The two engines and what each needs installed.

The Triton branch (`triton`, `triton_sequential`) runs on nbxtensor, triton and numpy; torch is not among its
dependencies (R33). The PyTorch branch (`compiled`, `sequential`) is torch itself, installed for the host's OS, GPU,
and driver by `neurobrix setup --branch pytorch` (or `neurobrix setup`). A PyTorch-branch mode asked for where torch is not installed is refused here,
by name, before anything is loaded — never a ModuleNotFoundError from deep inside a run, never a silent switch to the
other branch (ZERO FALLBACK). With no mode asked for, the run takes the Triton engine where a GPU is in sight, whether
torch is installed or not (the default engine, orders row 251), the PyTorch engine on Windows and on a machine with no
GPU in sight (the Triton branch computes on a device, and its CPU backend is a separate package), and says so on its
launch line.

Whether torch is installed is read from the import system's finder, which locates a package without importing it:
the Triton branch asks the question and stays torch-free.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import sys
from neurobrix import branch_door

#: the modes of the PyTorch branch (torch.Tensor, ATen); the others are the Triton branch's
PYTORCH_MODES = ("compiled", "sequential")
#: the modes of the Triton branch (NBXTensor, @triton.jit)
TRITON_MODES = ("triton", "triton_sequential")


class PyTorchBranchNotInstalledError(RuntimeError):
    """A PyTorch-branch mode was asked for and torch is not installed."""


class TritonBranchNotInstalledError(RuntimeError):
    """A Triton-branch mode (`what`) was asked for and triton is not installed: the library's own refusal where it has
    one (`said`, an Apple GPU's), else where a triton comes from on this platform (`triton_missing_message`)."""

    def __init__(self, what: str, said: str = ""):
        super().__init__(said or triton_missing_message(what))


class CensusShadowNotCoveredError(RuntimeError):
    """A PyTorch-branch mode was asked for in a census shadow (`NBX_CENSUS=1`, kernels/census.py), which covers the
    Triton modes only."""


def require_engine(mode: str) -> None:
    """Refuse, by name, a mode no engine answers, a mode whose branch (torch, triton) is not installed, or a PyTorch
    mode in a census shadow — before any profile is read, any plan solved or any weight loaded.

    The census shadow (2026-09-24): a shadow enumerates the keys a plan demands and EXECUTES NOTHING. The Triton
    branch is held to that by `metal_device.py`, which refuses to open the Metal runtime under NBX_CENSUS=1. The ATen
    path has no pure key-formation walk: run on, it measured the device into the generated profile and planned on live
    free memory, and `_prepare_devices` skipped the host-availability clamp, so a plan the real run refuses was
    ACCEPTED and the engine went on to load mmap'd weights — on NFS a SIGBUS with no traceback and no output
    (PixArt-XL-1024, 2026-09-24). Every command that runs a model asks this (`run`, `upscale` and `calibrate` through
    `cli/engine_choice.choose_engine`, `serve`, the executor), so the door stands before all of them."""
    if mode in PYTORCH_MODES and os.environ.get("NBX_CENSUS") == "1":
        raise CensusShadowNotCoveredError(
            f"ZERO FALLBACK: the census shadow does not cover --{mode}.\n"
            "  A shadow forms keys from the graph and executes nothing, and the ATen path has no pure walk: it would "
            "measure the device, plan on live memory and load weights, which under a shadow means a plan accepted "
            "above the real budget and, on an mmap'd container, a SIGBUS with no traceback and no output.\n"
            "  Census the Triton modes (`--triton`, `--triton-sequential`), which are held to purity by the Metal "
            "device door, and run --compiled / --sequential WITHOUT NBX_CENSUS to get a real plan and a real refusal.\n"
            "  Giving mode 1 its own key-formation walk is owed (docs/reference/owed-proofs.md, 2026-09-24).")
    if mode in TRITON_MODES:
        if importlib.util.find_spec("triton") is None:
            mb = branch_door.library("nbxtensor.device", "metal_backend")()
            TritonMetalNotInstalledError, ensure_triton_metal_or_raise = mb.TritonMetalNotInstalledError, mb.ensure_triton_metal_or_raise
            try:
                ensure_triton_metal_or_raise()      # an Apple GPU: the library's refusal names its Metal triton
            except TritonMetalNotInstalledError as exc:
                raise TritonBranchNotInstalledError(f"execution mode {mode!r}", str(exc)) from None
            raise TritonBranchNotInstalledError(f"execution mode {mode!r}")
        return
    if mode not in PYTORCH_MODES:
        raise ValueError(f"execution mode {mode!r} is none of {PYTORCH_MODES + TRITON_MODES}")
    if importlib.util.find_spec("torch") is None:
        raise PyTorchBranchNotInstalledError(torch_missing_message(f"execution mode {mode!r}"))


def torch_missing_message(what: str) -> str:
    """The one message a user without torch reads when `what` (a mode, a command) needs the PyTorch branch: what it
    needs, the setup command that installs the matched PyTorch build, and that the Triton branch needs none."""
    return (f"{what} runs on the PyTorch engine, and PyTorch is not installed in this environment ({sys.executable}).\n"
            f"  To install the PyTorch build matched to your OS, GPU, and driver, run:\n"
            f"      neurobrix setup --branch pytorch\n"
            f"  Or run the Triton engine, which needs no PyTorch: add --triton (or --triton-sequential).")


def triton_missing_message(what: str) -> str:
    """What a user without triton reads when `what` needs the Triton branch: the install line where neurobrix's triton
    requirement holds (where PyPI ships a triton wheel, pyproject.toml), else that PyPI has none for this platform and
    the PyTorch engine runs here. Read from the installed metadata; metadata that cannot say it is named."""
    import importlib.metadata
    import platform
    from packaging.requirements import Requirement
    try:
        reqs = [Requirement(r) for r in importlib.metadata.requires("neurobrix") or []]
    except importlib.metadata.PackageNotFoundError:
        return (f"{what} runs on the Triton engine and triton is not installed; this python has no package metadata "
                f"for neurobrix (a source tree on the path), so whether PyPI ships a triton for this platform cannot "
                f"be read: install it, pip install -e . from the source tree")
    here = {"sys_platform": sys.platform, "platform_machine": platform.machine()}     # what the message names
    req = next((r for r in reqs if r.name == "triton" and (r.marker is None or r.marker.evaluate(here))), None)
    here = " ".join(here.values())
    install = "run `neurobrix setup --branch pytorch` (installs the matched PyTorch build), and run with --compiled"
    if req is not None:     # the PyTorch engine as it stands here: its flag with torch installed, else its install
        return (f"{what} runs on the Triton engine, and triton is not installed in this environment "
                f"({sys.executable}).\n  neurobrix asks for it on {here}: pip install \"{req.name}{req.specifier}\"\n"
                f"  Or run the PyTorch engine, which needs no triton: "
                f"{'--compiled' if importlib.util.find_spec('torch') is not None else install} (or --sequential).")
    return (f"{what} runs on the Triton engine, which needs triton, and PyPI publishes no triton for {here}: the Triton "
            f"engine does not run on this platform.\n  The PyTorch engine runs here: {install} (or --sequential).")


@functools.lru_cache(maxsize=1)
def gpu_in_sight() -> bool:
    """Whether this process has a GPU in sight, from setup's hardware probe as this process sees it
    (setup_resolver.has_accelerator: NVML and sysfs with CUDA_VISIBLE_DEVICES applied by the engine's one rule): the
    same answer `neurobrix setup` installs for, and no GPU runtime is initialised here, so a launcher still forks a
    daemon that drives the GPU. Read once per process."""
    from neurobrix.core.runtime.setup_resolver import has_accelerator
    return has_accelerator()


def default_mode() -> tuple:
    """The mode of a run that names none, and the launch line that says it: `compiled` on Windows
    (matching Windows packaging) and on a machine with no GPU in sight (the Triton branch computes on a device only),
    `triton` on Linux/macOS with a GPU, whether torch is installed or not. A mode asked for by its flag is never changed."""
    if sys.platform == "win32":
        return "compiled", "engine: compiled (the default on Windows; --sequential runs eager PyTorch, --triton runs the Triton branch)"
    if not gpu_in_sight():
        return "compiled", "engine: compiled (the default on a machine without a GPU: the Triton branch needs one; --sequential runs eager PyTorch)"
    return "triton", "engine: triton (the default; --compiled or --sequential runs the PyTorch branch)"
