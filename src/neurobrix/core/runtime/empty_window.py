"""A convolution with no window to read makes an empty output, for both engine branches.

A strided convolution over an axis shorter than its kernel by less than its stride has exactly zero windows there:
`(n + 2p - d(k - 1) - 1) // s + 1 == 0`. The shape algebra of a built graph says so and the op after it (a cat with the
first frame, in a causal video encoder given one image) reads an extent of 0. torch and nbxtensor refuse to run such a
convolution, though there is nothing to compute; this module answers it without calling them. An extent below zero is no
convolution: it stays with the library, which refuses it by name.

Torch-free and library-free: plain graph data; the input's own `new_empty` allocates.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from neurobrix.core.runtime.op_arguments import op_argument
from neurobrix.core.runtime.symbols import binding_lengths

_CONVOLUTIONS = ("aten::convolution", "aten::_convolution")


def _reach(graph: Dict[str, Any], op_uid: str) -> Optional[Tuple[int, List[Tuple[int, int]]]]:
    """(the output's channels, (dilated kernel minus both paddings, stride) of each axis) of the convolution `op_uid`;
    None for another op, a transposed one, a kernel the graph gives no fixed shape, or one every input fills."""
    ops = graph.get("ops") or {}
    op = ops.get(op_uid) if isinstance(ops, dict) else next((o for o in ops if o.get("op_uid") == op_uid), None)
    if op is None or op.get("op_type") not in _CONVOLUTIONS:
        return None
    name, attrs = op["op_type"], op.get("attributes") or {}
    if op_argument(attrs, "transposed", 6, op=name, when_none=False):
        return None
    info = (graph.get("tensors") or {}).get((op.get("input_tensor_ids") or [None, None])[1]) or {}
    dims = (info.get("symbolic_shape") or {}).get("dims") or info.get("shape") or []
    if len(dims) < 3 or not all(isinstance(d, int) for d in dims):
        return None
    rank = len(dims) - 2

    def per_axis(arg: str, position: int, when_none: int) -> Sequence[int]:
        v = op_argument(attrs, arg, position, op=name, when_none=when_none)
        v = list(v) if isinstance(v, (list, tuple)) else [v]
        return v * rank if len(v) == 1 else v

    axes = [(int(d) * (k - 1) + 1 - 2 * int(p), int(s)) for k, s, p, d in
            zip(dims[2:], per_axis("stride", 3, 1), per_axis("padding", 4, 0), per_axis("dilation", 5, 1))]
    return (dims[0], axes) if any(need > 1 for need, _s in axes) else None


def empty_without_a_window(graph: Dict[str, Any], op_uid: str, func: Callable) -> Callable:
    """`func`, the function that runs `op_uid`, made to return an empty output, of its input's dtype and device, when an
    axis has exactly zero windows; `func` itself for an op that cannot meet one. Whatever serves the op goes through
    here (the native kernel, a chunked or tiled one)."""
    reach = _reach(graph, op_uid)
    if reach is None:
        return func
    channels, axes = reach

    def convolution(*args: Any, **kwargs: Any) -> Any:
        x = args[0] if args else kwargs.get("input")
        shape = getattr(x, "shape", None)
        if shape is not None and len(shape) == len(axes) + 2:
            extents = [(int(n) - need) // stride + 1 for n, (need, stride) in zip(shape[2:], axes)]
            if min(extents) == 0:
                return x.new_empty((int(shape[0]), channels, *extents))
        return func(*args, **kwargs)
    convolution.__dict__.update(getattr(func, "__dict__", {}))
    return convolution


def answering(graph: Dict[str, Any], op_uid: str, func: Callable, resolver: Callable[[], Any]) -> Callable:
    """`func` with what every function of an op owes the run, whichever serves it: an empty output where a convolution
    has no window, then the lengths the op makes bound (`symbols.binding_lengths`; `resolver()`: the run's)."""
    return binding_lengths(graph, op_uid, empty_without_a_window(graph, op_uid, func), resolver)
