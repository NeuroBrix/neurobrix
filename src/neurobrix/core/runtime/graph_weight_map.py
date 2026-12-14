"""The graph's weight map: every param / buffer tensor id of a graph -> the weight bound to it (`graph_weight_map`).

The executor binds it to its compiled sequence at every run. It is built again only when the weight dict, its keys or
its tensors, or the graph's tensors changed: a decode step binds the same map every token, and the walk over the
graph's tensors was ~0.9 ms of each. No torch (R33).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple


def graph_weight_map(weights: Dict[str, Any], tensors: Dict[str, Any], held: Optional[tuple],
                     resolve: Callable[[str, Dict[str, Any]], Optional[str]]) -> Tuple[Dict[str, Any], tuple]:
    """(the map, what to hold for the next call): every param / buffer tensor id of `tensors` -> the weight of
    `weights` that `resolve(name, weights)` names for it (`GraphExecutor.resolve_by_trailing_suffix`), a name it names
    none of left out. `held` is what the previous call returned to hold (None at the first): its map is returned again
    when neither the weights nor the graph's tensors changed since."""
    sig = (id(weights), tuple(weights), tuple(map(id, weights.values())), id(tensors), len(tensors))
    if held is not None and held[0] == sig:
        return held[1], held

    def _resolve_weight(name: str):
        key = resolve(name, weights)
        return None if key is None else weights.get(key)
    weight_map = {}
    for tid in tensors:
        if tid.startswith("param::"):
            t = _resolve_weight(tid[7:])
            if t is not None:
                weight_map[tid] = t
        elif tid.startswith("buffer::"):
            t = _resolve_weight(tid[8:])
            if t is not None:
                weight_map[tid] = t
    return weight_map, (sig, weight_map)
