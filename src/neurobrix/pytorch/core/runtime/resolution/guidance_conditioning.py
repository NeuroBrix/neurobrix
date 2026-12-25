"""PyTorch conditioning brick for guidance-embedding denoisers (global.guidance, txt_ids, img_ids).

Mirror of ``triton/guidance_conditioning.py`` (NBXTensor, zero-Torch).
"""

from typing import Any, Dict, List, Optional

import torch

from neurobrix.core.runtime.resolution.guidance_conditioning_spec import (
    build_img_ids_array,
    guidance_latent_packing,
    resolve_guidance_embedding_spec,
    text_position_ids,
    txt_ids_carry_a_sequence_axis,
)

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
    """Synthesize the img_ids coordinate grid into ctx.variable_resolver (txt_ids wait for the pre-loop)."""
    if "img_ids" in comp_inputs and "img_ids" in comp_shapes:
        latent_h_rt = ctx.variable_resolver.defaults.get("latent_height")
        latent_w_rt = ctx.variable_resolver.defaults.get("latent_width")
        ids = build_img_ids_array(comp_shapes["img_ids"], packing, latent_h_rt, latent_w_rt)
        ctx.variable_resolver.set("global.img_ids", torch.from_numpy(ids))


def size_text_position_ids(ctx: Any) -> None:
    """After the pre-loop: global.txt_ids sized on the text states the guidance-embedding denoiser reads."""
    arr = text_position_ids(ctx.pkg.topology, guidance_latent_packing(ctx.pkg), ctx.variable_resolver)
    if arr is not None:
        ctx.variable_resolver.set("global.txt_ids", torch.from_numpy(arr))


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
    ctx.variable_resolver.set(
        "global.guidance",
        torch.tensor([float(guidance_scale)], dtype=torch.float32),
    )
    packing = guidance_latent_packing(ctx.pkg)
    synthesize_position_ids(ctx, comp_inputs, comp_shapes, packing=packing)
    return True
