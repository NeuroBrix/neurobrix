"""The Triton engines' ops whose flags are bound from the graph op, not passed at the call.

`bound_op(name, attrs)` answers the callable for an op listed here, its flags read once from the op's graph attributes
(`neurobrix.core.runtime.graph.op_arguments`), or None for any other op (the caller resolves it by name). The callable takes
the op's tensors as the graph passes them and ignores the flags the call also carries: they were read already, in
whichever form the graph recorded them. Each op runs through the tensor library's public functional API.

Torch-free (R33). The compiled branch has its own table over torch (`neurobrix.pytorch.core.runtime.graph.attribute_bound_ops`).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from neurobrix.core.runtime.graph.op_arguments import bucketize_flags


def _bucketize(attrs: Dict[str, Any]) -> Callable:
    from nbxtensor.functional import bucketize as _bucketize_op
    out_int32, right = bucketize_flags(attrs)

    def bucketize(x, boundaries, *_flags, **_named):
        return _bucketize_op(x, boundaries, out_int32=out_int32, right=right)
    return bucketize


def _linalg_norm(attrs: Dict[str, Any]) -> Callable:
    """Bind ATen `aten::linalg_norm` to `nbxtensor.linalg.vector_norm` strictly for
    vector norms and `ord=None` (Euclidean/Frobenius), refusing matrix norms by name."""
    from nbxtensor.linalg import vector_norm as _vector_norm_op

    def linalg_norm(x, ord=None, dim=None, keepdim=False, **_named):
        if ord is None:
            return _vector_norm_op(x, 2.0, dim, keepdim)
        if isinstance(ord, bool) or not isinstance(ord, (int, float)):
            raise RuntimeError(
                f"ZERO FALLBACK: aten::linalg_norm matrix norm ord={ord!r} is not supported on Triton."
            )
        is_vec = (x.ndim == 1) or isinstance(dim, int) or (isinstance(dim, (list, tuple)) and len(dim) == 1)
        if not is_vec:
            raise RuntimeError(
                f"ZERO FALLBACK: aten::linalg_norm matrix norm ord={ord!r} over dim={dim!r} "
                f"on {x.ndim}-D tensor is not supported on Triton."
            )
        return _vector_norm_op(x, float(ord), dim, keepdim)
    return linalg_norm


_BOUND = {"bucketize": _bucketize, "linalg_norm": _linalg_norm}


def bound_op(name: str, attrs: Dict[str, Any]) -> Optional[Callable]:
    """The callable of the op `name` (bare ATen name) with its flags bound from `attrs`, or None if it has none here."""
    make = _BOUND.get(name)
    return make(attrs) if make is not None else None
