"""Triton 2-D longest_edge_patch_grid vision + projector brick (ZERO Torch, public nbxtensor API)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

from neurobrix.core.runtime.prompt_length import image_positions
import nbxtensor
from nbxtensor.memory import release_flow_memory

_log = logging.getLogger(__name__)


def is_longest_edge_vlm(vlm: Dict[str, Any]) -> bool:
    prep = vlm.get("preprocessing") or {}
    ptype = prep.get("type") if isinstance(prep, dict) and prep.get("type") else (vlm.get("input") or {}).get("preprocessing")
    return ptype == "longest_edge_patch_grid"


def validate_visual_inputs(vlm: Dict[str, Any], resolved: Dict[str, Any],
                           has_image: bool, has_video: bool, grid_thw, video_grid_thw, audio_path) -> bool:
    if has_image and has_video:
        raise RuntimeError("ZERO FALLBACK: one visual modality per request - provide --input-image or --input-video, not both.")
    if audio_path and (has_image or has_video):
        raise RuntimeError("ZERO FALLBACK: one modality per request - this flow reads the image or video and would leave the "
                           "sound unread; provide --audio or --input-image / --input-video, not both.")
    from neurobrix.core.flow.vlm_fixed_square import is_fixed_square_vlm
    le = is_longest_edge_vlm(vlm)
    if has_image and not is_fixed_square_vlm(vlm) and ((resolved.get("global.image_sizes") is None) if le else (grid_thw is None)):
        key = "global.image_sizes" if le else (vlm.get("input") or {}).get("grid_variable")
        raise RuntimeError(f"ZERO FALLBACK: image request missing {key}.")
    if has_video and video_grid_thw is None:
        raise RuntimeError("ZERO FALLBACK: video request missing the grid input (global.video_grid_thw).")
    return le


def run_longest_edge_vision(
    ctx, ops: Tuple[Callable, Callable, Callable, Callable], vlm: Dict[str, Any],
    vision_name: str, vis_tensors: Dict[str, Any],
    pixel_values, image_sizes, dtype, merge: int, read_small_ints,
) -> Tuple[Any, int, Tuple[int, int, int]]:
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    start = time.perf_counter()
    ensure_loaded(vision_name)
    pv_t = pixel_values.to(ctx.compute_dtype(vision_name)) if hasattr(pixel_values, "to") else pixel_values
    resolved[f"{vision_name}.pixel_values"] = resolved["global.pixel_values"] = pv_t
    if "input::image_sizes" in vis_tensors:
        resolved[f"{vision_name}.image_sizes"] = image_sizes
    resolved["global.image_sizes"] = image_sizes
    exec_comp(vision_name, "forward", None)
    vis_out = get_out(vision_name)
    if vis_out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision component '{vision_name}' produced no output.")
    if not ctx.persistent_mode:
        unload_comp(vision_name)
        release_flow_memory(ctx.primary_device)
    proj_name = vlm.get("vision_projection_component")
    modal = _run_projector(ctx, ops, proj_name, vis_out, image_sizes) if proj_name else vis_out
    if modal.ndim == 2:
        modal = modal.reshape(1, int(modal.shape[0]), int(modal.shape[1]))
    modal = modal.to(dtype)
    n_modal = int(modal.shape[1])
    _log.debug(f"   [{vision_name}] {n_modal} projected vision tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
    patch_size = (vlm.get("preprocessing") or {}).get("patch_size")
    if patch_size is None or int(patch_size) <= 0:
        raise RuntimeError("ZERO FALLBACK: longest_edge_patch_grid requires preprocessing.patch_size.")
    h_px, w_px = read_small_ints(image_sizes, 2)
    t, h, w = 1, h_px // int(patch_size), w_px // int(patch_size)
    expected = image_positions([(t, h, w)], merge)
    if n_modal != expected:
        raise RuntimeError(f"ZERO FALLBACK: vision output has {n_modal} tokens, expected {expected} for {h_px}x{w_px}.")
    return modal, n_modal, (t, h, w)


def with_row_tokens(modal, rows: int, row_embeds):
    """[1, rows * cols, H] image vectors with the vector of its closing token (`row_embeds` [1, rows, H]) after each row:
    [1, rows * (cols + 1), H]."""
    cols = int(modal.shape[1]) // rows
    pieces = []
    for r in range(rows):
        pieces += [modal[:, r * cols:(r + 1) * cols], row_embeds[:, r:r + 1]]
    return nbxtensor.cat(pieces, dim=1)


def _run_projector(ctx, ops, proj_name: str, vis_out, image_sizes):
    ensure_loaded, exec_comp, get_out, unload_comp = ops
    resolved = ctx.variable_resolver.resolved
    ensure_loaded(proj_name)
    gp = Path(ctx.pkg.cache_path) / "components" / proj_name / "graph.json"
    if not gp.exists():
        raise RuntimeError(f"ZERO FALLBACK: missing projector graph contract at {gp}.")
    pt = json.loads(gp.read_text(encoding="utf-8")).get("tensors", {})
    feat_shape = (pt.get("input::image_features") or {}).get("shape") or []
    proj_in = vis_out.to(ctx.compute_dtype(proj_name))
    if proj_in.ndim == 3 and len(feat_shape) == 2:
        proj_in = proj_in.reshape(int(proj_in.shape[1]), int(proj_in.shape[2]))
    resolved[f"{proj_name}.image_features"] = resolved["global.image_features"] = proj_in
    resolved[f"{proj_name}.image_sizes"] = resolved["global.image_sizes"] = image_sizes
    exec_comp(proj_name, "forward", None)
    out = get_out(proj_name)
    if out is None:
        raise RuntimeError(f"ZERO FALLBACK: vision projection '{proj_name}' produced no output.")
    if not ctx.persistent_mode:
        unload_comp(proj_name)
        release_flow_memory(ctx.primary_device)
    return out
