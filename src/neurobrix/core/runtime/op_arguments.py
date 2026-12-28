"""An op's call arguments, read where a built graph keeps them, for both engine branches.

A built op records its call three ways: the positional `args`, the `kwargs` dict, and each argument again as a named
attribute of the op. An argument is read at its schema position first, then in `kwargs`, then as the named attribute.
A value the graph wraps (`{"type": "scalar", "value": v}`, `{"type": "list", "value": [...]}`,
`{"type": "dtype", "value": "torch.float32"}`) is read as `v`.

Absent and explicit `None` are distinct:
- An argument absent everywhere is refused by name (`RuntimeError`).
- An argument explicitly recorded as `None` (the ATen schema value for an optional parameter) returns `when_none`.

Torch-free and library-free: plain graph data.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# aten::bucketize.Tensor(Tensor self, Tensor boundaries, *, bool out_int32, bool right):
# (name, schema position) of each flag (no default table).
BUCKETIZE_POSITIONS: Tuple[Tuple[str, int], ...] = (("out_int32", 2), ("right", 3))

_WRAPPED_TYPES = ("scalar", "list", "dtype", "layout", "device", "memory_format")
_ABSENT = object()


def _unwrap(raw: Any) -> Any:
    if isinstance(raw, dict) and raw.get("type") in _WRAPPED_TYPES:
        return raw.get("value")
    return raw


def _locate_argument(attrs: Dict[str, Any], name: str, position: Optional[int]) -> Any:
    """Return the unwrapped argument value (including explicit None), or _ABSENT when absent everywhere."""
    args = attrs.get("args") or []
    kwargs = attrs.get("kwargs") or {}
    saw_none = False
    if position is not None and position < len(args):
        v = _unwrap(args[position])
        if v is not None:
            return v
        saw_none = True
    if name in kwargs:
        v = _unwrap(kwargs[name])
        if v is not None:
            return v
        saw_none = True
    if name in attrs:
        v = _unwrap(attrs[name])
        if v is not None:
            return v
        saw_none = True
    return None if saw_none else _ABSENT


def op_argument(
    attrs: Dict[str, Any],
    name: str,
    position: Optional[int],
    *,
    op: str,
    when_none: Any = None,
) -> Any:
    """Read mandatory ATen schema argument `name` at `position`, else `kwargs`, else named attribute.

    Absent everywhere -> raises `RuntimeError` naming `op` and `name`.
    Explicitly recorded as `None` -> returns `when_none` (ATen schema behavior for Optional args).
    """
    val = _locate_argument(attrs, name, position)
    if val is _ABSENT:
        raise RuntimeError(
            f"ZERO FALLBACK: {op} is missing required argument {name!r} (pos={position}); "
            f"this container is from an older format or incomplete - re-download it with "
            f"`neurobrix remove <model> && neurobrix import <model>`."
        )
    if val is None:
        return when_none
    return val


def optional_argument(attrs: Dict[str, Any], name: str, position: Optional[int]) -> Any:
    """Read an optional (non-mandatory) argument, returning None when absent or explicitly None."""
    val = _locate_argument(attrs, name, position)
    return None if val is _ABSENT else val


#: where each view's layout arguments sit: (name, position in the op's schema, default; None where the schema has none)
VIEW_ARGS = {"aten::slice": (("dim", 1, 0), ("step", 4, 1)), "aten::narrow": (("dim", 1, None),),
             "aten::split": (("dim", 2, 0),), "aten::split_with_sizes": (("dim", 2, 0),), "aten::chunk": (("dim", 2, 0),),
             "aten::select": (("dim", 1, None),), "aten::unbind": (("dim", 1, 0),),
             "aten::transpose": (("dim0", 1, None), ("dim1", 2, None)), "aten::permute": (("dims", 1, None),),
             "aten::as_strided": (("stride", 2, None),)}


def _number(v):
    """An argument as the graph writes it (a bare value, `{"type": "scalar", "value": ...}`, `{"type": "list", ...}`)
    as an int or a list of ints; None where it is not one (a symbol, a tensor)."""
    if isinstance(v, dict):
        v = v.get("value") if v.get("type") in ("scalar", "list") else None
    if isinstance(v, list):
        items = [_number(x) for x in v]
        return items if all(isinstance(x, int) for x in items) else None
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def view_arguments(uid: str, kind: str, attrs: Dict[str, Any]) -> Dict[str, Any]:
    """The layout arguments of the view `kind`, read where the graph keeps the op's call: its positional `args`, then
    its `kwargs`, then the named attribute; an argument absent everywhere takes its schema default. One that is absent
    with no default, or is not a number, is refused by name: the view's layout is not settled by its attributes."""
    said: Dict[str, Any] = {}
    for name, pos, default in VIEW_ARGS.get(kind, ()):
        raw = optional_argument(attrs, name, pos)
        raw = default if raw is None else raw
        said[name] = _number(raw)
        if said[name] is None:
            raise RuntimeError(f"ZERO FALLBACK: the view {uid} ({kind}) has the {name} {raw!r}, not a "
                               f"number: its layout, and the copy a kernel makes of it, is not priced")
    return said


def positional_scalars(
    attrs: Dict[str, Any], limit: Optional[int] = None, *, kinds: Tuple[str, ...] = ("scalar",)
) -> Tuple[Any, ...]:
    """Non-tensor wrapped positional values of `kinds` in `attrs['args'][:limit]` (symbolic dicts skipped)."""
    args = attrs.get("args") or []
    if limit is not None:
        args = args[:limit]
    return tuple(a.get("value") for a in args if isinstance(a, dict) and a.get("type") in kinds)


def _named_scalar(attrs: Dict[str, Any], name: str) -> Any:
    kwargs = attrs.get("kwargs") or {}
    for raw in (kwargs.get(name), attrs.get(name)):
        if isinstance(raw, dict):
            raw = raw.get("value") if raw.get("type") == "scalar" else None
        if raw is not None:
            return raw
    return None


def mul_has_large_scalar(attrs: Dict[str, Any]) -> bool:
    """True when `aten::mul` multiplies by a numeric scalar of magnitude > 1 (`args`, `kwargs['other']`, or `other`)."""
    cands = positional_scalars(attrs, limit=2) or (_named_scalar(attrs, "other"),)
    return any(isinstance(s, (int, float)) and not isinstance(s, bool) and abs(s) > 1.0 for s in cands)


def adds_unscaled(op: Dict[str, Any]) -> bool:
    """False for an add or a sub that scales its second operand (`alpha` other than 1): a pass that absorbs the op, or
    writes it into that operand, computes a + b."""
    op_name = op.get("op_type") or op.get("op") or "aten::add"
    return op_argument(op.get("attributes") or {}, "alpha", 2, op=op_name, when_none=1) == 1


def stated_argument(attrs: Dict[str, Any], name: str, op: str) -> Any:
    """The keyword argument `name` the graph states for its op `op`; absent or None is refused by name."""
    value = _locate_argument(attrs, name, None)
    if value is _ABSENT or value is None:
        raise KeyError(
            f"ZERO FALLBACK: the graph's {op} states no '{name}' (it states {sorted(attrs.get('kwargs') or attrs)})"
        )
    return value


def gated_delta_facts(attrs: Dict[str, Any]) -> Tuple[bool, float, float]:
    """(queries and keys are normalised, the norm's epsilon, the queries' scale) of a `custom::gated_delta_rule`."""
    op = "custom::gated_delta_rule"
    return (bool(stated_argument(attrs, "qk_l2norm", op)), float(stated_argument(attrs, "eps", op)),
            float(stated_argument(attrs, "scale", op)))


def asks_only_a_dtype(attrs: Dict[str, Any]) -> bool:
    """An `aten::_to_copy` whose every argument beside `dtype` asks nothing: null, or a flag that is false. A device, a
    layout or a memory format it names makes it a transfer."""
    kwargs = attrs.get("kwargs") or {}
    for name in kwargs:
        if name == "dtype":
            continue
        val = optional_argument({"kwargs": kwargs}, name, None)
        if val is not None and val is not False:
            return False
    return True


def graph_device_kind(value: Any) -> str:
    """What a graph's device attribute names: "accelerator" (written so, or "cuda" in an older container) or "cpu". The
    index after ":" is the card of the builder's machine, never read: a card is Prism's to choose. Any other word is
    refused by name."""
    kind = str(value).split(":")[0]
    if kind in ("accelerator", "cuda"):
        return "accelerator"
    if kind == "cpu":
        return "cpu"
    raise ValueError(f"ZERO FALLBACK: a graph's device attribute is 'accelerator', 'cuda' or 'cpu', not {value!r}")


def told_device(arg: Dict[str, Any], card: Any) -> Any:
    """What a compiled op is told for the graph's device argument `arg`: `card`, whichever word names it (a graph's
    `cpu` too: its `arange` feeds card operands), or None when the graph writes none."""
    if arg.get("value") is None:
        return None
    graph_device_kind(arg["value"])
    return card


def _converts(op_type: str) -> bool:
    """Whether the op is `aten::to` or `aten::_to_copy`: the ops that hand back their input, not a tensor of their own."""
    return op_type.split("::")[-1].split(".")[0] in ("to", "_to_copy")


def stated_kwargs(op_type: str, attrs: Dict[str, Any]) -> Dict[str, Any]:
    """The op's `kwargs` without the null device of a conversion: `device: null` asks for no move, so no card is ever
    written over it."""
    kwargs = attrs.get("kwargs") or {}
    if "device" in kwargs and _converts(op_type) and _unwrap(kwargs["device"]) is None:
        return {k: v for k, v in kwargs.items() if k != "device"}
    return kwargs


def device_places(op_type: str, attrs: Dict[str, Any]) -> Tuple[Any, ...]:
    """Where the op's call holds a device: the positions of its device arguments, and "device" for the keyword. The
    executor writes the card the op runs on there (`put_card`). A conversion that states none has none; an op that makes
    a tensor of its own (`ones_like`, `new_zeros`, ...) makes it on its card, its device null or not."""
    places: Tuple[Any, ...] = tuple(i for i, a in enumerate(attrs.get("args") or [])
                                    if isinstance(a, dict) and a.get("type") == "device" and a.get("value") is not None)
    return places + (("device",) if "device" in stated_kwargs(op_type, attrs) else ())


def put_card(places: Tuple[Any, ...], args: List[Any], kwargs: Dict[str, Any], card: Any) -> None:
    """Write `card` at every place of an op's resolved call that holds a device (`device_places`)."""
    for place in places:
        if place == "device":
            kwargs[place] = card
        else:
            args[place] = card


def bucketize_flags(attrs: Dict[str, Any]) -> Tuple[bool, bool]:
    """(out_int32, right) of an `aten::bucketize` op. Absent or non-bool flags are refused by name."""
    flags = []
    for name, position in BUCKETIZE_POSITIONS:
        value = op_argument(attrs, name, position, op="aten::bucketize", when_none=None)
        if not isinstance(value, bool):
            raise ValueError(f"ZERO FALLBACK: aten::bucketize's {name} is {value!r}, not a bool")
        flags.append(value)
    return flags[0], flags[1]
