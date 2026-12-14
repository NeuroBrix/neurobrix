"""An op's call arguments, read where a built graph keeps them, for both engine branches.

A built op records its call three ways: the positional `args`, the `kwargs` dict, and each argument again as a named
attribute of the op. An argument is read at its schema position first, then in `kwargs`, then as the named attribute;
absent everywhere, or recorded as None, it takes its schema default. A value the graph wraps
(`{"type": "scalar", "value": v}`) is read as `v`.

The flags of an op whose kernel takes them as Python values are read here once per op, at compile time, so both
branches hand their kernel the same values whatever form the graph recorded them in (a keyword-only flag recorded
positionally, or carried only as a named attribute, reaches the kernel all the same).

Torch-free and library-free: plain graph data.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

# aten::bucketize.Tensor(Tensor self, Tensor boundaries, *, bool out_int32=False, bool right=False):
# (name, schema position, default) of each flag.
BUCKETIZE_FLAGS: Tuple[Tuple[str, int, bool], ...] = (("out_int32", 2, False), ("right", 3, False))


def graph_argument(attrs: Dict[str, Any], name: str, position: int, default: Any) -> Any:
    """The argument `name` (schema position `position`) of the op whose graph attributes are `attrs`: its positional
    arg, else its kwarg, else its named attribute, else `default`; a scalar wrapper unwrapped, None read as absent."""
    args = attrs.get("args") or []
    kwargs = attrs.get("kwargs") or {}
    for raw in (args[position] if position < len(args) else None, kwargs.get(name), attrs.get(name)):
        if isinstance(raw, dict) and raw.get("type") == "scalar":
            raw = raw.get("value")
        if raw is not None:
            return raw
    return default


def bucketize_flags(attrs: Dict[str, Any]) -> Tuple[bool, bool]:
    """(out_int32, right) of an `aten::bucketize` op. A flag that is not a bool is refused by name: the index each
    element gets, or its dtype, would not be the build's."""
    flags = []
    for name, position, default in BUCKETIZE_FLAGS:
        value = graph_argument(attrs, name, position, default)
        if not isinstance(value, bool):
            raise ValueError(f"ZERO FALLBACK: aten::bucketize's {name} is {value!r}, not a bool")
        flags.append(value)
    return flags[0], flags[1]
