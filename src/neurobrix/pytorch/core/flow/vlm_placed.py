"""The vectors of an image, of a video or of a sound a language model reads at places of its prompt (PyTorch branch):
the component that reads the sense, the projection when the container has one, and the vectors its creator keeps. Its
Triton twin is triton/flow/vlm_placed.py; the prompt they are placed in is core/flow/placed_prompt.py."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from neurobrix.core.config.container_contract import read_fact, read_member
from neurobrix.core.flow.placed_prompt import ORDER_WHERE, SIGHT, kept_output, kept_places, sole_input, sound_inputs
from neurobrix.core.flow.sound_passes import SoundReader
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.module.vision.visual import Visual, graph_inputs, named_inputs


class SenseVectors(NamedTuple):
    """`main` [1, N, width], what the language model reads at the N places; `levels`, the tower's further outputs, each
    [N, width], for a model that adds them inside its first layers."""
    main: torch.Tensor
    levels: Tuple[torch.Tensor, ...] = ()


def joined(parts: Sequence[torch.Tensor], dim: int) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat([part.to(parts[0].device) for part in parts], dim=dim)


def _runs_of(flow, component: str, runs: Iterable[Mapping[str, Any]], outputs: Sequence[int] = ()) -> List[List[Any]]:
    """`component`, loaded once, run on each of `runs` at its own dtype: for each its vectors [1, N, width], then its
    `outputs` by number (None where it makes none)."""
    ctx, made = flow.ctx, []
    dtype, resolved = ctx.compute_dtype(component), ctx.variable_resolver.resolved
    for inputs in runs:
        bound = {}
        for name, value in inputs.items():
            value = torch.from_numpy(np.ascontiguousarray(value)) if isinstance(value, np.ndarray) else value
            bound[name] = value.to(device=ctx.primary_device, dtype=dtype if value.is_floating_point() else None)
        vectors = flow.run_component(component, bound)
        made.append([vectors.reshape(1, *vectors.shape) if vectors.ndim == 2 else vectors,
                     *(resolved.get(f"{component}.output_{k}") for k in outputs)])
    if not ctx.persistent_mode and not (resolved.get("global.duplex") or resolved.get("duplex")):
        flow.unload_component_weights(component)
        release_flow_memory(ctx.primary_device)
    return made


def visual_vectors(flow, vlm: Mapping[str, Any], visuals: Sequence[Visual], levels: int = 0) -> SenseVectors:
    """The vectors of `visuals`, end to end, and the `levels` further outputs the language model's graph asks for."""
    cache = flow.ctx.pkg.cache_path
    tower = read_fact(vlm, "vision_component", where=ORDER_WHERE, kind=str)
    projection = read_fact(vlm, "vision_projection_component", where=ORDER_WHERE, kind=str, nullable=True)
    graph = _graph(cache, tower)
    passes = [one for visual in visuals for one in visual.passes]
    wanted = [visual.count if len(visual.passes) == 1 else None for visual in visuals for _ in visual.passes]
    made = _runs_of(flow, tower, (named_inputs(graph, tower, *one) for one in passes),
                    range(1, levels + 1) if levels else () if projection else (1,))
    if projection is not None:
        graph = _graph(cache, projection)
        main = [run[0] for run in _runs_of(flow, projection, (
            _at_declared_rank(graph, named_inputs(graph, projection, run[0], one.places, one.mask), run[0])
            for run, one in zip(made, passes)))]
    else:
        main = [run[0] if levels else _merged(run, count) for run, count in zip(made, wanted)]
    vectors, places = joined(main, 1), sum(visual.count for visual in visuals)
    if int(vectors.shape[1]) != places:
        raise RuntimeError(f"ZERO FALLBACK: '{projection or tower}' made {int(vectors.shape[1])} vectors for the "
                           f"{places} places of what this request sees in the prompt.")
    for k in range(1, levels + 1):
        if any(run[k] is None for run in made):
            raise RuntimeError(f"ZERO FALLBACK: the language model's graph asks for {levels} levels of the image, and "
                               f"'{tower}' made no output {k}.")
    return SenseVectors(vectors, tuple(joined([run[k] for run in made], 0) for k in range(1, levels + 1)))


def _graph(cache_path, component: str) -> Dict[str, Any]:
    return read_member(f"{cache_path}/components/{component}/graph.json")


def _at_declared_rank(graph: Mapping[str, Any], inputs: Dict[str, Any], vectors: torch.Tensor) -> Dict[str, Any]:
    """`inputs` with `vectors` [1, N, width] as [N, width] when the graph declares its input so."""
    declared = graph_inputs(graph)
    return {name: vectors.reshape(-1, vectors.shape[-1]) if value is vectors and len(declared[name]["shape"]) == 2
            else value for name, value in inputs.items()}


def _merged(run: Sequence[Any], count: Optional[int]) -> torch.Tensor:
    """The vectors of a tower without a projection. One that also returns its patches before they are merged gives those
    first, and the merged ones as output 1."""
    vectors, second = run
    if second is None or int(vectors.shape[1]) == count or second.ndim not in (2, 3) \
            or int(second.shape[-2]) != count:
        return vectors
    return second.reshape(1, *second.shape) if second.ndim == 2 else second


def sound_vectors(flow, vlm: Mapping[str, Any], sounds: Sequence[Any],
                  read: SoundReader) -> Tuple[torch.Tensor, List[int]]:
    """(the vectors [1, N, width] of `sounds`, each a path or samples at the model's rate, end to end; how many each has),
    in the passes `read` makes of them; the components are loaded once for all of them."""
    component = read_fact(vlm, "audio_component", where=ORDER_WHERE, kind=str)
    projection = read_fact(vlm, "audio_projection_component", where=ORDER_WHERE, kind=str, nullable=True)
    passes, counts = read(flow.ctx, sounds)
    made = [run[0] for run in _runs_of(flow, component, (one.inputs for one in passes))]
    if projection is not None:
        name = sole_input(flow.ctx.pkg.cache_path, projection)
        made = [run[0] for run in _runs_of(flow, projection, ({name: vectors} for vectors in made))]
    for vectors, one in zip(made, passes):
        if int(vectors.shape[1]) != one.made:
            raise RuntimeError(f"ZERO FALLBACK: '{projection or component}' made {int(vectors.shape[1])} vectors of a "
                               f"sound its tower's settings count {one.made} for.")
    return joined([vectors[:, :one.count] if one.count < one.made else vectors for vectors, one in zip(made, passes)], 1), counts


def _kept_sound_vectors(flow, vlm: Mapping[str, Any], sounds: Sequence[str]) -> List[torch.Tensor]:
    """The vectors of each of `sounds`, whose component marks the ones to keep, or whose frames are one vector each; the
    components are loaded once for all of them."""
    inputs = [sound_inputs(flow.ctx, vlm, sound) for sound in sounds]
    component, kept = vlm["audio_component"], kept_output(vlm, inputs[0])
    projection = read_fact(vlm, "audio_projection_component", where=ORDER_WHERE, kind=str, nullable=True)
    runs = _runs_of(flow, component, inputs, () if kept is None else (kept,))
    made = [run[0] for run in runs]
    if projection is not None:
        name = sole_input(flow.ctx.pkg.cache_path, projection)
        made = [run[0] for run in _runs_of(flow, projection, ({name: vectors} for vectors in made))]
    if kept is None:
        return made
    return [_only_kept(vectors, run[1], component, kept) for vectors, run in zip(made, runs)]


def _only_kept(vectors: torch.Tensor, mask: Optional[torch.Tensor], component: str, kept: int) -> torch.Tensor:
    """The `vectors` of a sound that output `kept` of its `component`, a mask, keeps."""
    if mask is None:
        raise RuntimeError(f"ZERO FALLBACK: '{component}' made no output {kept}, the mask of its vectors.")
    places = kept_places(mask.cpu().numpy(), int(vectors.shape[1]), f"'{component}' output {kept}")
    return vectors.index_select(1, torch.tensor(places, device=vectors.device))


def placed_vectors(flow, vlm: Mapping[str, Any], visuals: Sequence[Visual],
                   sounds: Sequence[str]) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    """({`SIGHT` or "audio": the vectors, end to end} of the images and videos, and of the sounds of the request, no entry for what
    it lacks; how many each sound made)."""
    out = {SIGHT: visual_vectors(flow, vlm, visuals).main} if visuals else {}
    heard = _kept_sound_vectors(flow, vlm, sounds) if sounds else []
    if heard:
        out["audio"] = joined(heard, 1)
    return out, [int(one.shape[1]) for one in heard]
