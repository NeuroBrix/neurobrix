"""The Triton engines' ops whose flags are bound from the graph op, not passed at the call.

`bound_op(name, attrs)` answers the callable for an op listed here, its flags read once from the op's graph attributes
(`neurobrix.core.runtime.op_arguments`), or None for any other op (the caller resolves it by name). The callable takes
the op's tensors as the graph passes them and ignores the flags the call also carries: they were read already, in
whichever form the graph recorded them. Each op runs through the tensor library's public functional API.

Torch-free (R33). The compiled branch has its own table over torch (`neurobrix.pytorch.core.runtime.graph.attribute_bound_ops`).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from neurobrix.core.runtime.op_arguments import bucketize_flags


def _bucketize(attrs: Dict[str, Any]) -> Callable:
    from nbxtensor.functional import bucketize as _bucketize_op
    out_int32, right = bucketize_flags(attrs)

    def bucketize(x, boundaries, *_flags, **_named):
        return _bucketize_op(x, boundaries, out_int32=out_int32, right=right)
    return bucketize


def _linalg_vector_norm(attrs: Dict[str, Any]) -> Callable:
    from nbxtensor.linalg import vector_norm as _vector_norm_op

    def linalg_vector_norm(x, ord=2.0, dim=None, keepdim=False, **_named):
        return _vector_norm_op(x, 2.0 if ord is None else ord, dim, keepdim)
    return linalg_vector_norm


_BOUND = {"bucketize": _bucketize, "linalg_vector_norm": _linalg_vector_norm}


def bound_op(name: str, attrs: Dict[str, Any]) -> Optional[Callable]:
    """The callable of the op `name` (bare ATen name) with its flags bound from `attrs`, or None if it has none here."""
    make = _BOUND.get(name)
    return make(attrs) if make is not None else None
