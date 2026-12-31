"""A value between a streamed component's pieces, parked on the host and brought back - the runtime of
`Partition.swapped` (`LayerStreamingStrategy._run_pieces`, Prism's `LayerPartitioner._greedy_swapped`).

The PyTorch branch's: a torch tensor moves with `.to(device)` (card to card through `card_handoff`); anything that is
not a tensor (a dict of inputs, a scalar) passes through unchanged. A device name is read by
`neurobrix.core.device_utils.accelerator_index`."""
from __future__ import annotations

from typing import Any, Optional

# what a strided value may hold twice on the card while it leaves: a device-to-host copy reads one dense run of bytes, so
# a view that is not one is packed on the card first - whole, a 1 GB view of a 3 GB map asked a full card for 1 GB more
_PACKED_BYTES = 32 << 20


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
    """`value` on the host (itself when it already is, or is no tensor), dense and in page-locked memory when `pinned`
    and the card is an NVIDIA one."""
    # torch.Tensor on ANY accelerator: `is_cuda` is False on MPS, and a value "parked" by it stayed in Metal's pool -
    # mochi-1-preview's VAE at an 8 GB rung held three whole 2 981 MB maps on the device the plan had put on the host
    # (Apple silicon, 2026-10-27 12:06)
    dev = getattr(value, "device", None)
    kind = getattr(dev, "type", None) or str(dev or "cpu").split(":", 1)[0]
    if hasattr(value, "to") and dev is not None and kind != "cpu":
        import torch
        if kind == "cuda" and isinstance(value, torch.Tensor) and (pinned or not value.is_contiguous()):
            host = torch.empty_like(value, device="cpu", pin_memory=pinned, memory_format=torch.contiguous_format)
            return _cross_in_runs(value, host)
        return value.to("cpu")
    return value


def to_device(value: Any, device: Optional[str]) -> Any:
    """`value` on `device` (the piece's executor's), itself when it already is there or is no tensor."""
    from neurobrix.core.device_utils import accelerator_index
    index = accelerator_index(device)
    if index is None:
        return value
    from neurobrix.core.runtime.tensor_compat import is_torch_tensor
    if is_torch_tensor(value):
        if str(value.device) == str(device):
            return value
        from neurobrix.pytorch.core.runtime.card_handoff import to_card         # card to card: never torch's own copy
        return to_card(value, device)
    return value


def is_parked(value: Any, device: Optional[str]) -> bool:
    """Whether `value` is a tensor of the host while `device` (the piece's executor's) is an accelerator."""
    from neurobrix.core.device_utils import accelerator_index
    from neurobrix.core.runtime.tensor_compat import is_torch_tensor
    return accelerator_index(device) is not None and is_torch_tensor(value) and value.device.type == "cpu"
