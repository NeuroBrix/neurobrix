"""PyTorch-branch OOM annotation helper (zero `nbxtensor`).

Formats the same band-split diagnosis as `nbxtensor.memory.oom_advice` for OOM
causes carrying `requested` and `driver_free` attributes, while passing raw
`torch.OutOfMemoryError` messages (which already include free/total figures)
and non-memory exceptions through untouched.
"""
from __future__ import annotations

import math

import torch

_BYTES_PER_MB = 1024 * 1024


def _format_mb(nbytes: float) -> str:
    return f"{nbytes / _BYTES_PER_MB:,.0f} MB"


def what_would_have_fit(oom) -> str:
    """Describe in one clause what band split would have fit `oom`."""
    requested = getattr(oom, "requested", None)
    free = getattr(oom, "driver_free", None)
    if not requested or free is None:
        return ""

    clauses = []
    shortfall = getattr(oom, "shortfall", None)
    if shortfall:
        clauses.append(f"short by {_format_mb(shortfall)}")

    if free <= 0:
        clauses.append("the card reports nothing free: no band split can help here")
    else:
        bands = math.ceil(requested / free)
        clauses.append(f"it would fit in {bands} bands of about {_format_mb(requested / bands)}")

    total = getattr(oom, "driver_total", None)
    if total and requested > total:
        clauses.append(
            f"and no band split alone reaches it — the request of {_format_mb(requested)} "
            f"exceeds the card's entire {_format_mb(total)}"
        )

    return "; ".join(clauses)


def annotate(message: str, cause) -> str:
    """Append band-split advice to `message` when `cause` carries OOM measurements."""
    if not isinstance(cause, BaseException):
        return message
    if getattr(cause, "requested", None) is None or not hasattr(cause, "driver_free"):
        if isinstance(cause, torch.OutOfMemoryError):
            return message
        return message
    advice = what_would_have_fit(cause)
    if not advice:
        return message
    return f"{message} | what would have fit: {advice}"
