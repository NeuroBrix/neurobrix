"""The graph's weight map: every param / buffer tensor id of a graph -> the weight bound to it (`graph_weight_map`).

The executor binds it to its compiled sequence at every run. It is built again only when the weight dict, its keys or
its tensors, or the graph's tensors changed: a decode step binds the same map every token, and the walk over the
graph's tensors was ~0.9 ms of each. No torch (R33).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def graph_weight_map(weights: Dict[str, Any], tensors: Dict[str, Any],
                     held: Optional[tuple]) -> Tuple[Dict[str, Any], tuple]:
    """(the map, what to hold for the next call): every param / buffer tensor id of `tensors` -> the weight of
    `weights` held under its graph name (a declared tie is held under it too, `GraphExecutor._bind_tied_weights`),
    a name `weights` does not hold left out - the bind refuses it by name. `held` is what the previous call returned
    to hold (None at the first): its map is returned again when neither the weights nor the graph's tensors changed
    since."""
    sig = (id(weights), tuple(weights), tuple(map(id, weights.values())), id(tensors), len(tensors))
    if held is not None and held[0] == sig:
        return held[1], held

    weight_map = {}
    for tid in tensors:
        name = tid[7:] if tid.startswith("param::") else tid[8:] if tid.startswith("buffer::") else None
        if name is not None and name in weights:
            weight_map[tid] = weights[name]
    return weight_map, (sig, weight_map)
