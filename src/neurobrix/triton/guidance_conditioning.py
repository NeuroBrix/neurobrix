"""Triton zero-Torch conditioning brick for guidance-embedding denoisers (global.guidance, txt_ids, img_ids).

R33/R34-pure mirror of ``pytorch/core/runtime/resolution/guidance_conditioning.py``.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from nbxtensor import Tensor

from neurobrix.core.runtime.resolution.guidance_conditioning_spec import (
    build_img_ids_array,
    resolve_guidance_embedding_spec,
    text_position_ids,
    txt_ids_carry_a_sequence_axis,
)
from neurobrix.core.runtime.resolution.packed_latent_spec import latent_packing_spec

__all__ = [
    "prepare_guidance_conditioning",
    "size_text_position_ids",
    "synthesize_position_ids",
    "txt_ids_carry_a_sequence_axis",
]


def synthesize_position_ids(
    ctx: Any,
    comp_inputs: List[str],
    comp_shapes: Dict[str, Any],
    packing: Optional[Dict[str, Any]] = None,
) -> None:
    """Synthesize the img_ids coordinate grid as an NBXTensor into ctx.variable_resolver (txt_ids wait for the pre-loop)."""
    if "img_ids" in comp_inputs and "img_ids" in comp_shapes:
        latent_h_rt = ctx.variable_resolver.defaults.get("latent_height")
        latent_w_rt = ctx.variable_resolver.defaults.get("latent_width")
        ids = build_img_ids_array(comp_shapes["img_ids"], packing, latent_h_rt, latent_w_rt)
        ctx.variable_resolver.set("global.img_ids", Tensor.from_numpy(ids))


def size_text_position_ids(ctx: Any) -> None:
    """After the pre-loop: global.txt_ids sized on the text states the guidance-embedding denoiser reads."""
    arr = text_position_ids(ctx.pkg.topology, _packing(ctx), ctx.variable_resolver)
    if arr is not None:
        ctx.variable_resolver.set("global.txt_ids", Tensor.from_numpy(arr))


def _packing(ctx: Any) -> Optional[Dict[str, Any]]:
    spec = resolve_guidance_embedding_spec(ctx.pkg.topology)
    if spec is None:
        return None
    return latent_packing_spec(ctx.pkg.cache_path, [spec[0]], ctx.pkg.manifest.get("model_name"))


def prepare_guidance_conditioning(ctx: Any, guidance_scale: float) -> bool:
    """Inject global.guidance and synthesize img_ids unconditionally for guidance-embedding denoisers.

    global.txt_ids is sized after the pre-loop (`size_text_position_ids`), on the text states' real length.

    Runs whatever the guidance decision, so a guidance_scale <= 1.0 works cleanly.
    Returns True if the topology declares a guidance-embedding denoiser, else False.
    """
    spec = resolve_guidance_embedding_spec(ctx.pkg.topology)
    if spec is None:
        return False
    comp_name, comp_inputs, comp_shapes = spec
    guidance_arr = np.array([float(guidance_scale)], dtype=np.float32)
    ctx.variable_resolver.set("global.guidance", Tensor.from_numpy(guidance_arr))
    packing = latent_packing_spec(ctx.pkg.cache_path, [comp_name], ctx.pkg.manifest.get("model_name"))
    synthesize_position_ids(ctx, comp_inputs, comp_shapes, packing=packing)
    return True
