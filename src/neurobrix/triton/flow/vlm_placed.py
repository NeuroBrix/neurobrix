"""The vectors of an image or of a sound a language model reads at places of its prompt (Triton branch): the component
that reads the sense, the projection when the container has one, and the vectors its creator keeps. Its PyTorch twin is
pytorch/core/flow/vlm_placed.py; the prompt they are placed in is core/flow/placed_prompt.py."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import nbxtensor
import numpy as np
from nbxtensor import Tensor
from nbxtensor.memory import release_flow_memory

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.placed_prompt import ORDER_WHERE, kept_output, kept_places, sole_input, sound_inputs


def _outputs_of(flow, component: str, inputs: Mapping[str, Any]) -> Tensor:
    """`component` run once over `inputs`, each at the component's own dtype; its vectors [1, N, width]."""
    ctx = flow.ctx
    resolved, dtype = ctx.variable_resolver.resolved, ctx.compute_dtype(component)
    flow._ensure_weights_loaded(component)
    for name, value in inputs.items():
        value = Tensor.from_numpy(np.ascontiguousarray(value)) if isinstance(value, np.ndarray) else value
        value = value.to(dtype) if value.is_floating_point() else value
        resolved[f"global.{name}"] = resolved[f"{component}.{name}"] = value
    flow._execute_component(component, "forward", None)
    vectors = flow._get_component_output(component)
    if vectors is None:
        raise RuntimeError(f"ZERO FALLBACK: '{component}' produced no output.")
    if not ctx.persistent_mode:
        flow._unload_component_weights(component)
        release_flow_memory(ctx.primary_device)
    return vectors.reshape(1, *vectors.shape) if vectors.ndim == 2 else vectors


def sense_vectors(flow, component: str, projection: Optional[str], inputs: Mapping[str, Any],
                  kept: Optional[int] = None) -> Tensor:
    """`component` over `inputs`, then `projection` (None: the component's vectors have the width of the language model
    already), then the vectors the component's output `kept` marks (None: all of them). [1, N, width]"""
    vectors = _outputs_of(flow, component, inputs)
    mask = None if kept is None else flow.ctx.variable_resolver.resolved.get(f"{component}.output_{kept}")
    if kept is not None and mask is None:
        raise RuntimeError(f"ZERO FALLBACK: '{component}' made no output {kept}, the mask of its vectors.")
    if projection is not None:
        vectors = _outputs_of(flow, projection, {sole_input(flow.ctx.pkg.cache_path, projection): vectors})
    if mask is None:
        return vectors
    places = kept_places(mask.numpy(), int(vectors.shape[1]), f"'{component}' output {kept}")
    return nbxtensor.index_select(vectors, 1, Tensor.from_numpy(np.array(places, dtype=np.int64)))


def placed_vectors(flow, vlm: Dict[str, Any], image: Optional[Mapping[str, Any]], audio_path) -> Dict[str, Tensor]:
    """{sense: its vectors} for the image inputs and the sound of the request, each None when the request has none."""
    out = {}
    if image is not None:
        out["image"] = sense_vectors(
            flow, read_fact(vlm, "vision_component", where=ORDER_WHERE, kind=str),
            read_fact(vlm, "vision_projection_component", where=ORDER_WHERE, kind=str, nullable=True), image)
    if audio_path is not None:
        inputs = sound_inputs(flow.ctx, vlm, audio_path)
        out["audio"] = sense_vectors(
            flow, vlm["audio_component"],
            read_fact(vlm, "audio_projection_component", where=ORDER_WHERE, kind=str, nullable=True), inputs,
            kept_output(vlm, inputs))
    return out
