"""The ops of a graph that read no weight, no image and no cached state: the position tables, the frequencies of a
sampler's step, the relative position buckets of a text encoder, the lengths of a sound - ONE rule for both engines and
for Prism. Their values are the creator's formulas, not the model's data: they stay in the dtype the graph states,
whatever the compute dtype, and cost nothing beside a layer. Taken down by their autocast class, the exponent of a step's
sinusoid was divided in bf16 and its angles were off by 1 rad (Sana, Wan, PixArt), and 3 % of T5's buckets moved.

An input that holds one number per row of the batch (a step, a guidance strength: rank 1 or less) is such a coordinate
too; the flow has already given it its creator's dtype (`config.timestep_dtype`). Pure: no tensor library."""
from __future__ import annotations

import functools
from typing import Any, Dict, FrozenSet, Mapping, Optional

_FLOATING = ("float16", "bfloat16", "float32", "float64")
_WIDE = ("float32", "float64")
_COMPLEX = ("complex64", "complex128")
#: A creation that reads its template's shape and none of its values (PixArt's grid counts the ones of its image).
_SHAPED_LIKE = frozenset({"ones_like", "zeros_like", "full_like", "empty_like", "new_ones", "new_zeros", "new_full", "new_empty"})


def _dtype(meta: Optional[Mapping[str, Any]]) -> str:
    return str((meta or {}).get("dtype") or "").replace("torch.", "")


def one_number_a_row(meta: Mapping[str, Any]) -> bool:
    """True for a tensor of rank 1 or less, by its built shape (a graph states one for each of its inputs)."""
    shape = meta.get("shape")
    return shape is not None and len(shape) <= 1


@functools.lru_cache(maxsize=1)
def _retyped_classes() -> FrozenSet[str]:
    """The ops an engine casts by their class: the lower-precision and the float32 one. The others keep what they read."""
    from neurobrix.core.dtype.op_classes import autocast_class
    return autocast_class("lower") | autocast_class("float32")


def weight_free_op_uids(dag: Optional[Dict[str, Any]]) -> FrozenSet[str]:
    """The ops of an autocast class built in float32 or wider whose every ancestor is a creation, an integer input, a
    constant the container embeds or one number per row. A random draw is data, and so is a tensor nothing in the graph
    explains (a piece's seam)."""
    from neurobrix.core.runtime.stored_constants import embedded_constant
    ops = (dag or {}).get("ops") or {}
    tensors = (dag or {}).get("tensors") or {}
    if not ops:
        return frozenset()
    graph_inputs = set(dag.get("input_tensor_ids") or ())
    made = {t for op in ops.values() for t in op.get("output_tensor_ids") or ()}

    def is_free(tid: str) -> bool:
        meta = tensors.get(tid) or {}
        if embedded_constant(meta):
            return True
        if not (tid in graph_inputs or meta.get("is_input")):
            return False
        name = _dtype(meta)
        return bool(name) and (name not in _FLOATING + _COMPLEX or one_number_a_row(meta))

    free = {t for t in tensors if t not in made and is_free(t)}
    found = set()
    for uid in dag.get("execution_order") or list(ops):
        op = ops.get(uid)
        if op is None:
            continue
        name = op.get("op_type", "").split("::")[-1].split(".")[0]
        if name.startswith("rand") or not (name in _SHAPED_LIKE
                                           or all(t in free for t in op.get("input_tensor_ids") or ())):
            continue
        outs = op.get("output_tensor_ids") or ()
        free.update(outs)
        if name in _retyped_classes() and outs and _dtype(tensors.get(outs[0])) in _WIDE:
            found.add(uid)
    return frozenset(found)
