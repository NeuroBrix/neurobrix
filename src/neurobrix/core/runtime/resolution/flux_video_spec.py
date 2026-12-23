"""FLUX family detection, latent packing specs, and conditioning shape arithmetic.

Pure Python topology and integer shape math (torch-free, nbxtensor-free), shared by both
engine flows and Prism.
"""
from typing import Any, List, Optional


def is_flux_family(ctx: Any, components: List[str]) -> bool:
    """True iff a loop denoiser declares an ``img_ids`` input (FLUX-family)."""
    comps = ctx.pkg.topology.get("components", {})
    for c in components:
        inputs = comps.get(c, {}).get("interface", {}).get("inputs", []) or []
        if "img_ids" in inputs:
            return True
    return False


def declared_packing(topology: dict, loop_components) -> Optional[list]:
    """The loop denoiser's declared 3-D `hidden_states` shape when the topology packs the latent
    FLUX-style (the flow packs a 4-D state to it), else None."""
    components_data = topology.get("components", {})
    for comp_name in loop_components:
        comp_shapes = components_data.get(comp_name, {}).get("shapes", {})
        hs_shape = comp_shapes.get("hidden_states", [])
        # 3D hidden_states shape = [B, seq, dim] means packing is needed
        if len(hs_shape) == 3:
            return hs_shape
    return None


def packed_4d_shape(shape) -> list:
    """[B, C, H, W] -> [B, (H/2)*(W/2), C*4] - the shape `_pack_latents` produces."""
    b, c, h, w = (int(d) for d in shape)
    return [b, (h // 2) * (w // 2), c * 4]


def packed_5d_shape(shape) -> list:
    """[B, C, T, H, W] -> [B, T*(H/2)*(W/2), C*4] - the shape `_pack_latents_5d` produces (the
    derived census binds the denoiser's `img` with it)."""
    b, c, t, h, w = (int(d) for d in shape)
    return [b, t * (h // 2) * (w // 2), c * 4]


def conditioning_shapes(b: int, num_tokens: int, packed_dim: int, channels: int, frames: int,
                        height: int, width: int, txt_seq: int) -> dict:
    """The shapes `prepare` synthesizes, from the packed state and its packing: the patch side
    p = sqrt(packed_dim / C); img_ids [b, t*(h/p)*(w/p), 3]; txt_ids [b, txt_seq, 3]; cond
    [b, num_tokens, (C+1)*p^2]. `prepare` builds with them; Prism and the derived census bind with them."""
    p = int(round((packed_dim / channels) ** 0.5)) or 1
    lh, lw = height // p, width // p
    return {"img_ids": [b, frames * lh * lw, 3], "txt_ids": [b, txt_seq, 3],
            "cond": [b, num_tokens, (channels + 1) * p * p], "p": p, "lh": lh, "lw": lw}


def image_places(images: dict, channels: int, frames: int, height: int, width: int) -> dict:
    """{latent frame: the latents of the image told for it} of `images` ({place: latents [1, C, 1, H, W]}, -1 the last
    frame). Refused by name: a video of one latent frame, which is a picture and takes no image, and latents of another
    shape than a frame of the video."""
    if images and frames == 1:
        raise RuntimeError("ZERO FALLBACK: an image is given for a video of one latent frame, which is a picture: ask for "
                           "more frames (--num-frames), or leave --input-image and --last-image out.")
    for place, latents in images.items():
        if tuple(latents.shape) != (1, channels, 1, height, width):
            raise RuntimeError(f"ZERO FALLBACK: the encoder gives latents {tuple(latents.shape)} for the image at place "
                               f"{place} and a frame of this video is {(1, channels, 1, height, width)}.")
    return {place % frames: latents for place, latents in images.items()}
