"""The Triton branch's install probe for `core/runtime/engines.py`."""
from __future__ import annotations

from nbxtensor.device import metal_backend as _metal_backend


def check_metal_or_raise(mode: str, refusal_cls) -> None:
    """When `triton` is absent on Apple Silicon, raise `refusal_cls` with the Metal triton message."""
    mb = _metal_backend()
    TritonMetalNotInstalledError, ensure_triton_metal_or_raise = (
        mb.TritonMetalNotInstalledError,
        mb.ensure_triton_metal_or_raise,
    )
    try:
        ensure_triton_metal_or_raise()
    except TritonMetalNotInstalledError as exc:
        raise refusal_cls(f"execution mode {mode!r}", str(exc)) from None
    raise refusal_cls(f"execution mode {mode!r}")
