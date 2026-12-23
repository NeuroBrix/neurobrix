"""Whether a component input enters at its BUILT width or at the compute dtype - ONE sentence for both engines
and for Prism (`TritonDtypeEngine._target_dtype_for_input`, `tensor_resolver.get_input_dtype`, `runtime_widths`).

An input built wider than the graph's OWN parameters is a value the build marks wider than the model - Allegro's
float32 timestep on bf16 weights (its sinusoidal embedding needs it whole; 777 became 776 in bf16, the halo of
2026-10-18) - and enters at its built width, its first consumer casting it as that op's class dictates. So does an
input that holds one number per row (rank 1 or less: a sampler's step, a guidance strength), whatever the parameters'
width: the flow gives it its creator's value (`config.timestep_dtype`), and a step of 987.3 entered fp16 as 987.5. Any
other input built at the parameters' width is simply the model's width: a model stored and built float32 that the policy runs
at fp16 (orpheus-3b, 2026-10-18: the lm_head's input entered float32 against fp16 weights and its first matmul
refused) enters at the compute dtype, as every input did before the rule. A graph without a floating parameter
(an embedding gather, a codec of buffers) is measured against the compute dtype itself. Pure: no torch (R33) and no
tensor library (R34) - each branch hands in its own width reader (`itemsize`: a dtype name -> bytes per element).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from neurobrix.core.dtype.weight_free import one_number_a_row

_FLOATING_NAMES = ("float16", "bfloat16", "float32", "float64", "half", "float", "double")


def built_parameter_width(graph_tensors: Mapping[str, Any], itemsize: Callable[[str], int]) -> Optional[int]:
    """Bytes per element (read by the caller's `itemsize`) of the widest floating parameter the graph was built
    with, or None when it has none."""
    widest = None
    for tid, meta in (graph_tensors or {}).items():
        if not (tid.startswith("param::") or (meta or {}).get("is_parameter")):
            continue
        name = str((meta or {}).get("dtype") or "").replace("torch.", "")
        if name not in _FLOATING_NAMES:
            continue
        w = itemsize(name)
        widest = w if widest is None else max(widest, w)
    return widest


def enters_at_built_width(input_itemsize: int, compute_itemsize: int, graph_tensors: Mapping[str, Any],
                          itemsize: Callable[[str], int], meta: Mapping[str, Any]) -> bool:
    """True when a floating input of `input_itemsize` bytes (`meta`: its entry in the graph) enters at its built
    width: one number per row, wider than the compute dtype; any other wider than the graph's parameters, or - a graph
    without a floating parameter - wider than the compute dtype. `itemsize` is the calling branch's width reader."""
    if one_number_a_row(meta):
        return int(input_itemsize) > int(compute_itemsize)
    reference = built_parameter_width(graph_tensors, itemsize)
    if reference is None:
        reference = compute_itemsize
    return int(input_itemsize) > int(reference)
