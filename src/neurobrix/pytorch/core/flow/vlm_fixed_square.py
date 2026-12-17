"""PyTorch fixed-square (`pad_square_resize`) vision + projector brick (exact mirror of vlm_longest_edge.py)."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch

from neurobrix.core.flow.vlm_fixed_square import first_graph_input_key
from neurobrix.core.memory.manager import release_flow_memory

_log = logging.getLogger(__name__)


def run_fixed_square_vision(
    ctx,
    ops: Tuple[Callable, Callable, Callable, Callable],
    vlm: Dict[str, Any],
    vision_name: str,
    vis_tensors: Dict[str, Any],
    pixel_values,
    device,
    dtype,
) -> Tuple[torch.Tensor, int, Tuple[int, int, int]]:
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    expected = vlm.get("num_image_tokens")
    if expected is None or int(expected) <= 0:
        raise RuntimeError("ZERO FALLBACK: pad_square_resize requires positive topology.flow.vlm.num_image_tokens.")
    expected_n = int(expected)

    start = time.perf_counter()
    ensure_loaded(vision_name)
    pv_dev = (torch.from_numpy(pixel_values).to(device=device, dtype=dtype)
              if isinstance(pixel_values, np.ndarray) else pixel_values.to(device=device, dtype=dtype))
    vis_in_key = first_graph_input_key(vis_tensors, "images")
    resolved[f"{vision_name}.{vis_in_key}"] = resolved[f"global.{vis_in_key}"] = pv_dev
    exec_comp(vision_name, "forward", None)
    vis_out = get_out(vision_name)
    if vis_out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision component {vision_name!r} produced no output.")
    if not ctx.persistent_mode:
        unload_comp(vision_name)
        release_flow_memory(ctx.primary_device)

    proj_name = vlm.get("vision_projection_component")
    modal = _run_projector(ctx, ops, proj_name, vis_out, device, dtype) if proj_name else vis_out
    if modal.dim() == 2:
        modal = modal.unsqueeze(0)
    modal = modal.to(device=device, dtype=dtype)
    n_modal = int(modal.shape[1])
    _log.debug(f"   [{vision_name}] {n_modal} fixed-square vision tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
    if n_modal != expected_n:
        raise RuntimeError(f"ZERO FALLBACK: fixed-square vision output has {n_modal} tokens, expected {expected_n}.")
    return modal, n_modal, (1, 1, n_modal)


def _run_projector(ctx, ops, proj_name: str, vis_out: torch.Tensor, device, dtype) -> torch.Tensor:
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    ensure_loaded(proj_name)
    proj_tensors = (getattr(ctx.executors.get(proj_name), "_dag", None) or {}).get("tensors", {})
    proj_in_key = first_graph_input_key(proj_tensors, "x_or_tuple")
    proj_in = vis_out.to(device=device, dtype=dtype)
    resolved[f"{proj_name}.{proj_in_key}"] = resolved[f"global.{proj_in_key}"] = proj_in
    exec_comp(proj_name, "forward", None)
    out = get_out(proj_name)
    if out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision projection {proj_name!r} produced no output.")
    if not ctx.persistent_mode:
        unload_comp(proj_name)
        release_flow_memory(ctx.primary_device)
    return out
