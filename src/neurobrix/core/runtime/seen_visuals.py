"""What each component that reads the images or the videos of a request receives, before anything runs: what a plan sizes
that component at. The preparation is the one the run makes, for both branches."""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import numpy as np

from neurobrix.core.module.vision.visual import Visual, VisualPass, graph_inputs, input_kinds, named_inputs


def visual_shapes(topology: Mapping[str, Any], comp: str, graph: Callable[[str], Mapping[str, Any]],
                  visuals: Sequence[Visual]) -> Dict[str, Any]:
    """{input name of `comp`: its shape, or the array itself where its values bind symbols (a grid, the sizes, the mask)}
    for the largest pass of `visuals`: the tower on the pixels, its projection on the vectors the tower makes of them."""
    vlm = topology["flow"]["vlm"]
    tower, projection = vlm.get("vision_component"), vlm.get("vision_projection_component")
    visual, largest = max(((visual, one) for visual in visuals for one in visual.passes), key=lambda run: run[1].pixels.size)
    seen = _handed(graph(tower), tower, largest, largest.pixels)
    if comp == tower:
        return seen
    return _handed(graph(projection), projection, largest,
                   np.broadcast_to(np.float32(0), _vectors(graph(tower), seen, visual, graph(projection), projection)))


def _handed(graph: Mapping[str, Any], comp: str, one: VisualPass, vectors: np.ndarray) -> Dict[str, Any]:
    return {name: value.shape if value is vectors else value
            for name, value in named_inputs(graph, comp, vectors, one.places, one.mask).items()}


def _vectors(tower: Mapping[str, Any], seen: Mapping[str, Any], visual: Visual, projection: Mapping[str, Any],
             name: str) -> Tuple[int, ...]:
    """The shape of the tower's vectors for one pass, at the rank the projection declares. A tower that keeps the rows its
    mask names learns their number as it runs: a pass gives an equal share of the places the visual fills."""
    from neurobrix.core.runtime.connections import output_extents, output_tensor
    from neurobrix.core.runtime.symbols import mentioned_symbols, output_symbols
    first = output_tensor(tower, "output_0", "the vision tower's output_0")
    if mentioned_symbols(first["symbolic_shape"]["dims"], output_symbols(tower)):
        rows, width = visual.count // len(visual.passes), first["shape"][-1]
    else:
        made = output_extents(tower, "output_0", seen, "the vision tower's output_0")
        rows, width = int(np.prod(made[:-1])), made[-1]
    flat = len(graph_inputs(projection)[input_kinds(projection, name)["vectors"]]["shape"]) == 2
    return (rows, width) if flat else (1, rows, width)
