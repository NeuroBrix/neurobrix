"""Triton-branch CLI/runtime helpers (no torch, R33)."""
from __future__ import annotations

import logging
import sys

_log = logging.getLogger("neurobrix.cli.device_release")


def compiler_missing(exc: BaseException) -> str | None:
    """Return a user-facing compiler-missing hint when `nbxtensor` is loaded and recognizes `exc`."""
    if "nbxtensor" not in sys.modules:
        return None
    from nbxtensor import device as _nbx_device

    return _nbx_device.install_help().compiler_missing(exc)


def release_all_device_contexts() -> list[tuple[int, str, str]]:
    """Release held NBX device contexts if `nbxtensor` was loaded; return `(index, status, reason)` rows."""
    if "nbxtensor" not in sys.modules:
        return []
    from nbxtensor import device as _nbx_device

    try:
        count = int(_nbx_device.count())
    except Exception as e:
        _log.warning(f"Devices not given back before the command starts again: {e}")
        raise
    out: list[tuple[int, str, str]] = []
    for index in range(count):
        ans = _nbx_device.release_device_context(index)
        status = str(ans.status)
        out.append((index, status, str(ans.reason) if status == "refused" else ""))
    return out


def metal_verify_code() -> str:
    """Return the `-c` verification snippet for a freshly installed Triton Metal runtime."""
    return "import triton; print('triton', triton.__version__)"


def triton_backend_refusal() -> str | None:
    """Return refusal message if the Triton backend for this host is missing or on cleared storage, else None."""
    from nbxtensor import device as _nbx_device
    from neurobrix.core.paths import BackendOnClearedStorage, refuse_a_backend_on_cleared_storage

    cpu_backend = _nbx_device.cpu_backend()
    metal_backend = _nbx_device.metal_backend()
    try:
        metal_backend.ensure_triton_metal_or_raise()          # Apple GPUs: the out-of-tree Metal backend
        refuse_a_backend_on_cleared_storage()   # the workshop's rule on the selected Metal backend
        cpu_backend.ensure_triton_cpu_or_raise()            # a CPU-only profile: triton-cpu is a separate package
    except (metal_backend.TritonMetalNotInstalledError,
            cpu_backend.TritonCPUNotInstalledError,
            BackendOnClearedStorage) as exc:
        return str(exc)
    return None


def declare_proof_cards(cards: list) -> None:
    """Declare the visible ordinals of cards given to this run for element-wise proofs."""
    from nbxtensor import tuning as _nbx_tuning

    _nbx_tuning.declare_proof_cards(cards)


def is_apple_silicon() -> bool:
    """Whether the host is an Apple Silicon Mac."""
    from nbxtensor import device as _nbx_device

    return _nbx_device.is_apple_silicon()


def hidden_gpus_note() -> str:
    """Return `: GPUs hidden by <var>=<val> (the driver sees N)` when devices are hidden, else empty."""
    from nbxtensor import device as _nbx_device

    hidden = _nbx_device.install_help().hidden_gpus()
    return f": GPUs hidden by {hidden[0]}={hidden[1]!r} (the driver sees {hidden[2]})" if hidden else ""


def triton_engine_status(mac_triton_hint: str, hidden_said_fn, apple_silicon_fn) -> tuple[bool, str]:
    """Return `(ready, message)` for the Triton engine (`neurobrix doctor`)."""
    try:
        import nbxtensor
        import triton
    except ImportError as exc:
        import sys
        if apple_silicon_fn():
            return False, f"not installed ({exc}): {mac_triton_hint}"
        if sys.platform == "win32":
            return False, "not available on Windows (no Triton wheel on PyPI; PyTorch engine is used)"
        return False, f"not installed ({exc}): install nbxtensor and its Triton runtime for this platform"
    from nbxtensor import device as _nbx_device

    triton_floor = _nbx_device.backend_floor()
    try:
        triton_floor.ensure(getattr(triton, "__version__", ""))
    except (triton_floor.TritonBelowFloor, ValueError) as exc:
        return False, str(exc)
    cpu_backend_installed = _nbx_device.cpu_backend_installed
    try:
        backend, visible = _nbx_device.gpu_backend(), _nbx_device.count()   # a runtime that refuses to count: said, never 0
    except RuntimeError as exc:    # what to install (nbxtensor.device.install_help()), or the runtime's own refusal
        return False, f"GPU runtime not usable: {exc}"
    if visible > 0:
        return True, f"ready on {backend} (nbxtensor {nbxtensor.__version__}, Triton {triton.__version__})"
    cpu = cpu_backend_installed()      # no device this process sees: what the engine can run on is the CPU, or nothing
    return cpu, f"no {backend} device visible{hidden_said_fn()}; " + (
        "runs on the CPU (triton-cpu)" if cpu else "triton-cpu not installed: nothing to run on"
    )


def gpu_drivers_report(apple_silicon: bool, debug_log) -> None:
    """Print or log GPU driver and BLAS diagnostics (`neurobrix doctor`)."""
    from nbxtensor import device as _nbx_device

    if apple_silicon:
        # an Apple GPU sits on no PCI bus nbxtensor reads: said as what it is, never "no GPU found"
        print("  GPU drivers:    Apple GPU (Metal), part of macOS")
        blas = _nbx_device.cpu_blas()         # macOS 14's Accelerate: its threads are not controlled, said
        if blas.blas()[0] == blas.ACCELERATE_UNCONTROLLED:
            print("  " + blas.uncontrolled_note().replace("BLAS: ", "BLAS:           ", 1))
        return
    report = _nbx_device.install_help().report
    debug_log("  GPU drivers:    " + report().replace("\n", "\n                  "))
