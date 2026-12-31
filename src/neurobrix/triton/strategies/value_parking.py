"""A value between a streamed component's pieces, parked on the host and brought back - the runtime of
`Partition.swapped` (`LayerStreamingStrategy._run_pieces`, Prism's `LayerPartitioner._greedy_swapped`).

The Triton branch's twin of `pytorch/strategies/value_parking.py`, Torch-free (RED_LINES.md lines 16-19): an
NBXTensor moves with `to_host(pinned=True)` / `to_device(device)` (the pinned host buffer is what an upload reads
fastest); anything that is not a tensor (a dict of inputs, a scalar) passes through unchanged; a tensor of another
class is refused by name. A device name is read by nbxtensor's `accelerator_index`."""
from __future__ import annotations

from typing import Any, Optional

# what a strided value may hold twice on the card while it leaves: a device-to-host copy reads one dense run of bytes, so
# a view that is not one is packed on the card first - whole, a 1 GB view of a 3 GB map asked a full card for 1 GB more
_PACKED_BYTES = 32 << 20


def _refuse_foreign(value: Any) -> Any:
    """`value` itself when it is no tensor; a tensor that is no NBXTensor is refused by name."""
    if hasattr(value, "device") and hasattr(value, "to"):
        raise RuntimeError(f"ZERO FALLBACK: the Triton branch parks NBXTensors only, got {type(value).__name__}")
    return value


def _cross_in_runs(value: Any, place: Any) -> Any:
    """`value` into `place`, its dense twin on the host, `_PACKED_BYTES` packed on the card at most; returns `place`."""
    size = value.numel() * value.element_size()
    if value.is_contiguous() or size <= _PACKED_BYTES:
        place.copy_(value)
        return place
    axis = next(i for i, extent in enumerate(value.shape) if extent > 1)
    extent = value.shape[axis]
    step = max(1, extent * _PACKED_BYTES // size)
    for start in range(0, extent, step):
        length = min(step, extent - start)
        _cross_in_runs(value.narrow(axis, start, length), place.narrow(axis, start, length))
    return place


def to_host(value: Any, *, pinned: bool = True) -> Any:
    """`value` on the host (itself when it already is, or is no tensor)."""
    if hasattr(value, "to_host") and hasattr(value, "device"):          # nbxtensor.Tensor
        if value.device.kind == "cpu":
            return value
        if value.is_contiguous():
            return value.to_host(pinned=bool(pinned))
        from nbxtensor import Tensor
        return _cross_in_runs(value, Tensor.empty_host(value.shape, value.nbx_dtype, pinned=bool(pinned)))
    return _refuse_foreign(value)


def to_device(value: Any, device: Optional[str]) -> Any:
    """`value` on `device` (the piece's executor's), itself when it already is there or is no tensor."""
    if not device:
        return value
    from nbxtensor import Device
    if Device.parse(device).kind == "cpu":
        return value
    if hasattr(value, "to_device") and hasattr(value, "device"):        # nbxtensor.Tensor
        return value.to_device(device)                                  # itself when it is there already
    return _refuse_foreign(value)


def is_parked(value: Any, device: Optional[str]) -> bool:
    """Whether `value` is a tensor of the host while `device` (the piece's executor's) is an accelerator."""
    if not device:
        return False
    from nbxtensor import Device
    if Device.parse(device).kind == "cpu":
        return False
    if hasattr(value, "to_device") and hasattr(value, "device"):        # nbxtensor.Tensor
        return value.device.kind == "cpu"
    _refuse_foreign(value)
    return False
