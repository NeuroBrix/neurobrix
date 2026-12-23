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

from typing import Any, Dict, Optional, Tuple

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


def bucketize_flags(attrs: Dict[str, Any]) -> Tuple[bool, bool]:
    """(out_int32, right) of an `aten::bucketize` op. Absent or non-bool flags are refused by name."""
    flags = []
    for name, position in BUCKETIZE_POSITIONS:
        value = op_argument(attrs, name, position, op="aten::bucketize", when_none=None)
        if not isinstance(value, bool):
            raise ValueError(f"ZERO FALLBACK: aten::bucketize's {name} is {value!r}, not a bool")
        flags.append(value)
    return flags[0], flags[1]
