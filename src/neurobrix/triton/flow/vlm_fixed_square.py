"""Triton zero-Torch fixed-square (`pad_square_resize`) vision + projector brick (exact mirror of vlm_longest_edge.py)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import nbxtensor as nt
from nbxtensor.memory import release_flow_memory

from neurobrix.core.flow.vlm_fixed_square import first_graph_input_key

_log = logging.getLogger(__name__)


def run_fixed_square_vision(
    ctx,
    ops: Tuple[Callable, Callable, Callable, Callable],
    vlm: Dict[str, Any],
    vision_name: str,
    vis_tensors: Dict[str, Any],
    pixel_values,
    dtype,
) -> Tuple[Any, int, Tuple[int, int, int]]:
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    expected = vlm.get("num_image_tokens")
    if expected is None or int(expected) <= 0:
        raise RuntimeError("ZERO FALLBACK: pad_square_resize requires positive topology.flow.vlm.num_image_tokens.")
    expected_n = int(expected)

    start = time.perf_counter()
    ensure_loaded(vision_name)
    if isinstance(pixel_values, np.ndarray):
        pv_t = nt.from_numpy(np.ascontiguousarray(pixel_values)).to(ctx.compute_dtype(vision_name))
    else:
        pv_t = pixel_values.to(ctx.compute_dtype(vision_name)) if hasattr(pixel_values, "to") else pixel_values
    vis_in_key = first_graph_input_key(vis_tensors, "images")
    resolved[f"{vision_name}.{vis_in_key}"] = resolved[f"global.{vis_in_key}"] = pv_t
    exec_comp(vision_name, "forward", None)
    vis_out = get_out(vision_name)
    if vis_out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision component {vision_name!r} produced no output.")
    if not ctx.persistent_mode:
        unload_comp(vision_name)
        release_flow_memory(ctx.primary_device)

    proj_name = vlm.get("vision_projection_component")
    modal = _run_projector(ctx, ops, proj_name, vis_out) if proj_name else vis_out
    if modal.ndim == 2:
        modal = modal.reshape(1, int(modal.shape[0]), int(modal.shape[1]))
    modal = modal.to(dtype)
    n_modal = int(modal.shape[1])
    _log.debug(f"   [{vision_name}] {n_modal} fixed-square vision tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
    if n_modal != expected_n:
        raise RuntimeError(f"ZERO FALLBACK: fixed-square vision output has {n_modal} tokens, expected {expected_n}.")
    return modal, n_modal, (1, 1, n_modal)


def _run_projector(ctx, ops, proj_name: str, vis_out):
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    ensure_loaded(proj_name)
    gp = Path(ctx.pkg.cache_path) / "components" / proj_name / "graph.json"
    pt = json.loads(gp.read_text(encoding="utf-8")).get("tensors", {}) if gp.exists() else {}
    proj_in_key = first_graph_input_key(pt, "x_or_tuple")
    proj_in = vis_out.to(ctx.compute_dtype(proj_name)) if hasattr(vis_out, "to") else vis_out
    resolved[f"{proj_name}.{proj_in_key}"] = resolved[f"global.{proj_in_key}"] = proj_in
    exec_comp(proj_name, "forward", None)
    out = get_out(proj_name)
    if out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision projection {proj_name!r} produced no output.")
    if not ctx.persistent_mode:
        unload_comp(proj_name)
        release_flow_memory(ctx.primary_device)
    return out
