"""What a graph states of its inputs' extents, held against the inputs a run hands it - one rule for both branches.

A graph states each axis of an input as a symbol (any extent) or as a number (that extent alone). An input of another
extent on a numbered axis is refused by name: cutting it into blocks of the number, or padding it up to it, runs
another request than the one asked. So is an input of another number of axes: where the missing one goes is the flow's
to know, not this boundary's to guess. Shapes only; no tensor library."""
from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.runtime import symexpr


class InputExtentRefused(RuntimeError):
    """An input carries other axes than its graph declares, or another extent than the number on one of them."""


def _input_dim(dim) -> Optional[int]:
    """One dim of a graph input in the symbolic vocabulary (`symexpr`): None for a symbol (a dict leaf, an
    expression node or a bare string id), the int for a literal (a bare int, or one wrapped in a dict)."""
    if isinstance(dim, str) or symexpr.is_symbolic(dim):
        return None
    return symexpr.evaluate(dim, _no_symbol, symexpr.SHAPE)


def _no_symbol(sid, node):
    raise symexpr.ExpressionError(f"a literal dim cannot name a symbol ({sid!r}): {node!r}")


def declared_dims(spec: Mapping[str, Any]) -> Tuple[Optional[int], ...]:
    """The dims a graph declares for one tensor: an int where it freezes the axis, None where it leaves it open."""
    return tuple(_input_dim(dim) for dim in (spec.get("symbolic_shape") or {}).get("dims") or spec["shape"])


def first_input_dims(dag: Mapping[str, Any]) -> Tuple[Optional[int], ...]:
    """`declared_dims` of the graph's first input, the one a front end feeds."""
    return declared_dims(dag["tensors"][dag["input_tensor_ids"][0]])


def _handed(inputs: Mapping[str, Any], tid: str, name: str) -> Optional[Any]:
    """The input a run hands for `name`: by tensor id, by name, or inside a nested mapping (`a.b`)."""
    if tid in inputs:
        return inputs[tid]
    value: Any = inputs
    for part in name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def refuse_other_extents(dag: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
    """Refuse the first input of `inputs` (by tensor id or by name) whose extent is not the number `dag` declares on that
    axis, or that has another number of axes. An input the run does not hand is its binder's to judge."""
    tensors = dag["tensors"]
    for tid in dag["input_tensor_ids"]:
        spec = tensors[tid]
        name = spec.get("input_name")
        if name is None:                    # a cut graph's boundary value: the engine's own, not the request's
            continue
        dims = (spec.get("symbolic_shape") or {}).get("dims") or spec["shape"]
        shape = getattr(_handed(inputs, tid, name), "shape", None)
        if shape is None:
            continue
        if len(shape) != len(dims):
            raise InputExtentRefused(
                f"ZERO FALLBACK: input {name!r} of component {dag.get('component_name')!r} has the shape "
                f"{[int(d) for d in shape]}, and its graph declares {len(dims)} axes: {list(dims)}.")
        for axis, (declared, handed) in enumerate(zip(dims, shape)):
            if type(declared) is int and int(handed) != declared:
                raise InputExtentRefused(
                    f"ZERO FALLBACK: input {name!r} of component {dag.get('component_name')!r} has extent {int(handed)} on "
                    f"axis {axis}, where its graph declares the number {declared} and no symbol: this graph runs that "
                    f"extent alone, and the input is neither cut nor padded to it. The container must be rebuilt with "
                    f"that axis as a symbol.")
