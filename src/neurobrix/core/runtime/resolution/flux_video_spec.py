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
    """{latent frame: the latents [1, C, 1, H, W] told for it} of `images` ({place: latents [1, C, n, H, W]}: one latent
    frame for an image, several for a clip, which start at place 0 or end at place -1). Refused by name: a video of one
    latent frame, which is a picture and takes no image, and latents of another shape than frames of the video."""
    if images and frames == 1:
        raise RuntimeError("ZERO FALLBACK: an image is given for a video of one latent frame, which is a picture: ask for "
                           "more frames (--num-frames), or leave --input-image, --last-image and --video out.")
    told = {}
    for place, latents in images.items():
        count = int(latents.shape[2]) if len(latents.shape) == 5 else 0
        if tuple(latents.shape) != (1, channels, count, height, width) or not 1 <= count <= frames:
            raise RuntimeError(f"ZERO FALLBACK: the encoder gives latents {tuple(latents.shape)} for the image at place "
                               f"{place} and this video is {(1, channels, frames, height, width)}.")
        first = place if place >= 0 else frames + place + 1 - count
        told.update({first + n: latents.narrow(2, n, 1).contiguous() for n in range(count)})
    return told
