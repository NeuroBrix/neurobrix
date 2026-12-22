"""What a graph states of its inputs' extents, held against the inputs a run hands it - one rule for both branches.

A graph states each axis of an input as a symbol (any extent) or as a number (that extent alone). An input of another
extent on a numbered axis is refused by name: cutting it into blocks of the number, or padding it up to it, runs
another request than the one asked. Shapes only; no tensor library."""
from typing import Any, Mapping, Optional


class InputExtentRefused(RuntimeError):
    """An input carries another extent than the number its graph declares on that axis."""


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
    axis. An input the run does not hand, or hands at another rank, is its
    binder's to judge."""
    tensors = dag["tensors"]
    for tid in dag["input_tensor_ids"]:
        spec = tensors[tid]
        name = spec.get("input_name")
        if name is None:                    # a cut graph's boundary value: the engine's own, not the request's
            continue
        dims = (spec.get("symbolic_shape") or {}).get("dims") or spec["shape"]
        shape = getattr(_handed(inputs, tid, name), "shape", None)
        if shape is None or len(shape) != len(dims):
            continue
        for axis, (declared, handed) in enumerate(zip(dims, shape)):
            if type(declared) is int and int(handed) != declared:
                raise InputExtentRefused(
                    f"ZERO FALLBACK: input {name!r} of component {dag.get('component_name')!r} has extent {int(handed)} on "
                    f"axis {axis}, where its graph declares the number {declared} and no symbol: this graph runs that "
                    f"extent alone, and the input is neither cut nor padded to it. The container must be rebuilt with "
                    f"that axis as a symbol.")
