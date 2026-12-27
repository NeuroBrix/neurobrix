"""Multi-device operand alignment helpers for `TritonSequence` (zero torch, R33).

Extracted from `neurobrix.triton.sequence` so the hot loop and `compute_op_devices`
stay concise while mirroring `pytorch/core/runtime/graph/compiled_sequence.py`:
- A weightless op before the first weighted op has `op.device_idx is None`; on the
  slow path its target card is the first device tensor in `args` (or `kwargs`),
  and all remaining operands are transferred onto that card.
- Zero3 metadata ops whose operands are all CPU are never promoted.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

from nbxtensor import Tensor
from nbxtensor.memory import needs_move as _default_needs_move, transfer_tensor as _default_transfer_tensor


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


def transfer_args(
    args: Sequence[Any],
    target_dev: int,
    *,
    needs_move_fn: Callable[[Any, int], bool] = _default_needs_move,
    transfer_fn: Callable[[Any, int], Any] = _default_transfer_tensor,
) -> Any:
    """Transfer Tensor args (and 1-level nested lists/tuples) to `target_dev`.
    Preserves zero3 CPU-only metadata ops by returning `args` unchanged when no
    device tensor is present."""
    if find_device_arg(args) is None:
        return args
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
    return new_args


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


def align_slow_op(
    op_device_idx: Optional[int],
    args: Sequence[Any],
    kwargs: Dict[str, Any],
    *,
    needs_move_fn: Callable[[Any, int], bool] = _default_needs_move,
    transfer_fn: Callable[[Any, int], Any] = _default_transfer_tensor,
    transfer_kwargs_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
) -> Tuple[Optional[int], Any, Dict[str, Any]]:
    """Resolve `target` for a slow-path multi-device op and move mismatched operands."""
    target = op_device_idx
    if target is None:
        target = find_device_arg(args)
    if target is None and kwargs:
        target = find_device_arg(kwargs.values())
    if target is not None:
        args = transfer_args(args, target, needs_move_fn=needs_move_fn, transfer_fn=transfer_fn)
        if kwargs:
            kwargs = (transfer_kwargs_fn(kwargs, target) if transfer_kwargs_fn is not None
                      else transfer_kwargs(kwargs, target, needs_move_fn=needs_move_fn, transfer_fn=transfer_fn))
            if "device" in kwargs:
                kwargs["device"] = f"cuda:{target}"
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
