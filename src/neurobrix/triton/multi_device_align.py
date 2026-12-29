"""Multi-device operand alignment helpers for `TritonSequence` (zero torch, R33).

Extracted from `neurobrix.triton.sequence` so the hot loop and `compute_op_devices`
stay concise while mirroring `pytorch/core/runtime/graph/compiled_sequence.py`:
- A weightless op before the first weighted op has `op.device_idx is None`; on the
  slow path its target card is the first device tensor in `args` (or `kwargs`),
  and all remaining operands are transferred onto that card.
- An op with no card of its own whose operands are all on the host stays there; one with a card has every operand moved
  onto it, a host weight alone included.
- The card an op is told (a device argument, by position or by keyword) is the card it runs on.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Set, Tuple

from nbxtensor import Device, Tensor, device as _nbx_device
from neurobrix.core.runtime.op_arguments import put_card
from nbxtensor.memory import needs_move as _default_needs_move, transfer_tensor as _default_transfer_tensor


_device = functools.lru_cache(maxsize=None)(Device)       # one object per (backend, index): the hot loop asks per op


def card(index: int) -> Device:
    """Card `index` of the backend in force, as the library names it ("cuda:1", "hip:0", "metal:0")."""
    return _device(_nbx_device.gpu_backend(), index)


@dataclass(frozen=True)
class DeviceArg:
    """A compiled device argument: the sequence's own card, None when the graph names none. In a multi-device run the
    op's card is written over it (`tell_card`). The backend is asked at the call: a graph compiles without one."""
    device_idx: Optional[int]

    def resolve(self, _arena: Any) -> Optional[Device]:
        return None if self.device_idx is None else card(self.device_idx)


def find_device_arg(args: Iterable[Any]) -> Optional[int]:
    """Return the device index of the first non-CPU Tensor in `args` (scanning
    nested lists/tuples one level deep), or None if no device tensor is present."""
    for a in args:
        if isinstance(a, Tensor) and a.device.kind != "cpu":
            return a.device.index
        if isinstance(a, (list, tuple)):
            for item in a:
                if isinstance(item, Tensor) and item.device.kind != "cpu":
                    return item.device.index
    return None


def card_of_weights(tensors: Iterable[Any]) -> Tuple[Optional[int], Set[int], bool]:
    """`(card, cards, on_host)` of the weights one op reads: the card of the largest one held on a card (the matrix,
    not its bias), every card that holds one, and whether one is on the host. A host tensor's index (0) is a
    placeholder: it names no card."""
    card, largest, cards, on_host = None, -1, set(), False
    for tensor in tensors:
        device = getattr(tensor, "device", None)
        if not hasattr(device, "index"):
            continue
        if device.kind == "cpu":
            on_host = True
            continue
        cards.add(device.index)
        numel = tensor.numel() if hasattr(tensor, "numel") else 0
        if numel > largest:
            largest, card = numel, device.index
    return card, cards, on_host


def transfer_args(
    args: Sequence[Any],
    target_dev: int,
    *,
    needs_move_fn: Callable[[Any, int], bool] = _default_needs_move,
    transfer_fn: Callable[[Any, int], Any] = _default_transfer_tensor,
) -> Any:
    """Transfer Tensor args (and 1-level nested lists/tuples) to `target_dev`, host weights with no device operand
    beside them included. The op that has no card is `align_slow_op`'s case: it never gets here."""
    new_args = []
    for a in args:
        if isinstance(a, Tensor) and needs_move_fn(a, target_dev):
            new_args.append(transfer_fn(a, target_dev))
        elif isinstance(a, (list, tuple)):
            moved = [
                transfer_fn(item, target_dev)
                if isinstance(item, Tensor) and needs_move_fn(item, target_dev)
                else item
                for item in a
            ]
            new_args.append(type(a)(moved))
        else:
            new_args.append(a)
    return type(args)(new_args)


def transfer_kwargs(
    kwargs: Dict[str, Any],
    target_dev: int,
    *,
    needs_move_fn: Callable[[Any, int], bool] = _default_needs_move,
    transfer_fn: Callable[[Any, int], Any] = _default_transfer_tensor,
) -> Dict[str, Any]:
    """Transfer Tensor kwargs (and 1-level nested lists/tuples) to `target_dev`."""
    new_kw = {}
    for k, v in kwargs.items():
        if isinstance(v, Tensor) and needs_move_fn(v, target_dev):
            new_kw[k] = transfer_fn(v, target_dev)
        elif isinstance(v, (list, tuple)):
            moved = [
                transfer_fn(item, target_dev)
                if isinstance(item, Tensor) and needs_move_fn(item, target_dev)
                else item
                for item in v
            ]
            new_kw[k] = type(v)(moved)
        else:
            new_kw[k] = v
    return new_kw


def op_card(op_device_idx: Optional[int], args: Sequence[Any], kwargs: Dict[str, Any]) -> Optional[int]:
    """The card a multi-device op runs on: its own, else (an op before the first weighted one) that of its first device
    operand; None when it has neither."""
    if op_device_idx is not None:
        return op_device_idx
    found = find_device_arg(args)
    return find_device_arg(kwargs.values()) if found is None and kwargs else found


def tell_card(places: Sequence[Any], op_device_idx: Optional[int], args: list, kwargs: Dict[str, Any]) -> None:
    """Write the card an op runs on (`op_card`) at the `places` of its call that hold a device (`device_places`)."""
    told = op_card(op_device_idx, args, kwargs) if places else None
    if told is not None:
        put_card(places, args, kwargs, card(told))


def align_slow_op(
    op_device_idx: Optional[int],
    args: Sequence[Any],
    kwargs: Dict[str, Any],
    *,
    needs_move_fn: Callable[[Any, int], bool] = _default_needs_move,
    transfer_fn: Callable[[Any, int], Any] = _default_transfer_tensor,
    device_places: Tuple[Any, ...] = (),
) -> Tuple[Optional[int], Any, Dict[str, Any]]:
    """Resolve `target` for a slow-path multi-device op, move mismatched operands, and write `target` at the op's
    `device_places`."""
    target = op_card(op_device_idx, args, kwargs)
    if target is not None:
        args = transfer_args(args, target, needs_move_fn=needs_move_fn, transfer_fn=transfer_fn)
        if kwargs:
            kwargs = transfer_kwargs(kwargs, target, needs_move_fn=needs_move_fn, transfer_fn=transfer_fn)
        if device_places:
            args = list(args)
            tell_card(device_places, target, args, kwargs)
    return target, args, kwargs


def slot_input_needs_transfer(
    all_input_slots: Sequence[int],
    input_slot_lo: int,
    input_slot_hi: int,
    current_activation_device: Optional[int],
    slot_device: Dict[int, int],
) -> bool:
    """Return True if an op\x27s input slots require slow-path device alignment."""
    seen_in_devs = set()
    for s in all_input_slots:
        if input_slot_lo <= s < input_slot_hi:
            return True
        src_dev = slot_device.get(s)
        if src_dev is None:
            continue
        if current_activation_device is not None:
            if src_dev != current_activation_device:
                return True
        else:
            seen_in_devs.add(src_dev)
            if len(seen_in_devs) > 1:
                return True
    return False
