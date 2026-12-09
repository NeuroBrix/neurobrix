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
        return []
    out: list[tuple[int, str, str]] = []
    for index in range(count):
        ans = _nbx_device.release_device_context(index)
        status = str(ans.status)
        out.append((index, status, str(ans.reason) if status == "refused" else ""))
    return out
