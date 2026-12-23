"""An op's call arguments, read where a built graph keeps them, for both engine branches.

A built op records its call three ways: the positional `args`, the `kwargs` dict, and each argument again as a named
attribute of the op. An argument is read at its schema position first, then in `kwargs`, then as the named attribute;
absent everywhere, or recorded as None, it takes its schema default. A value the graph wraps
(`{"type": "scalar", "value": v}`, `{"type": "list", "value": [...]}`,
`{"type": "dtype", "value": "torch.float32"}`) is read as `v`.

The flags of an op whose kernel takes them as Python values are read here once per op, at compile time, so both
branches hand their kernel the same values whatever form the graph recorded them in (a keyword-only flag recorded
positionally, or carried only as a named attribute, reaches the kernel all the same).

Torch-free and library-free: plain graph data.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

# aten::bucketize.Tensor(Tensor self, Tensor boundaries, *, bool out_int32=False, bool right=False):
# (name, schema position, default) of each flag.
BUCKETIZE_FLAGS: Tuple[Tuple[str, int, bool], ...] = (("out_int32", 2, False), ("right", 3, False))


def graph_argument(attrs: Dict[str, Any], name: str, position: Optional[int], default: Any) -> Any:
    """The argument `name` (schema position `position`, None when it is keyword-only) of the op whose graph attributes
    are `attrs`: its positional arg, else its kwarg, else its named attribute, else `default`; a scalar,
    list or dtype wrapper unwrapped, None read as absent."""
    args = attrs.get("args") or []
    kwargs = attrs.get("kwargs") or {}
    for raw in (args[position] if position is not None and position < len(args) else None, kwargs.get(name), attrs.get(name)):
        if isinstance(raw, dict) and raw.get("type") in ("scalar", "list", "dtype"):
            raw = raw.get("value")
        if raw is not None:
            return raw
    return default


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
        raw = graph_argument(attrs, name, pos, default)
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
    return graph_argument(op.get("attributes") or {}, "alpha", 2, 1) == 1


def stated_argument(attrs: Dict[str, Any], name: str, op: str) -> Any:
    """The keyword argument `name` the graph states for its op `op` (`graph_argument`'s reading); an op that does not
    state it is refused by name."""
    value = graph_argument(attrs, name, None, None)
    if value is None:
        raise KeyError(f"ZERO FALLBACK: the graph's {op} states no '{name}' (it states {sorted(attrs.get('kwargs') or attrs)})")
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
    return all(graph_argument({"kwargs": kwargs}, name, None, False) is False for name in kwargs if name != "dtype")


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
