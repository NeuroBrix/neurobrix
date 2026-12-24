"""Latent patch-packing contract reader and conditioning shape arithmetic.

Pure Python contract validation and integer shape math (torch-free, nbxtensor-free),
shared by both engine branches and Prism.
"""
from typing import Any, List, Optional

POS_ID_LAYOUTS = ("txt_ids_3ch_zero", "txt_ids_4ch_sequence")


def validate_latent_packing(raw: Any, *, where: str) -> Optional[dict]:
    """Validate a declared `config.latent_packing` entry (None or contract dict)."""
    if raw is None:
        return None
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    if not isinstance(raw, dict):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} must be a dict or null, got {type(raw).__name__}."
        )
    packed = read_fact(raw, "packed", where=where, kind=bool)
    patch_size = read_fact(raw, "patch_size", where=where, kind=int)
    if patch_size <= 0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where}.patch_size must be > 0, got {patch_size!r}."
        )
    packed_rank = read_fact(raw, "packed_rank", where=where, kind=int)
    pos_id_layout = read_fact(raw, "pos_id_layout", where=where, kind=str, allowed=POS_ID_LAYOUTS)
    if not packed:
        return None
    return {
        "packed": True,
        "patch_size": patch_size,
        "packed_rank": packed_rank,
        "pos_id_layout": pos_id_layout,
    }


def latent_packing_spec(
    cache_path: Any,
    loop_components: List[str],
    model: Optional[str] = None,
) -> Optional[dict]:
    """Read `config.latent_packing` (contract 2.2) from each loop denoiser profile.json.

    Returns the validated packing dict when `packed` is True, or None when every loop denoiser
    declares `latent_packing: null`. Refuses missing `cache_path`, missing `latent_packing`,
    and partial or malformed dicts by name (red line 23).
    """
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    if cache_path is None:
        raise ContractRefusal(
            "ZERO FALLBACK (red line 23): latent_packing_spec requires cache_path to read config.latent_packing."
        )
    for comp in loop_components:
        config, where = component_config(cache_path, comp, model)
        raw = read_fact(config, "latent_packing", where=where, kind=dict, nullable=True)
        spec = validate_latent_packing(raw, where=f"{where}.latent_packing")
        if spec is not None:
            return spec
    return None


def packed_4d_shape(shape, patch_size: int) -> list:
    """[B, C, H, W] -> [B, (H/p)*(W/p), C*p^2] - the shape `_pack_latents` produces."""
    b, c, h, w = (int(d) for d in shape)
    p = int(patch_size)
    return [b, (h // p) * (w // p), c * p * p]


def packed_5d_shape(shape, patch_size: int) -> list:
    """[B, C, T, H, W] -> [B, T*(H/p)*(W/p), C*p^2] - the shape `_pack_latents_5d` produces."""
    b, c, t, h, w = (int(d) for d in shape)
    p = int(patch_size)
    return [b, t * (h // p) * (w // p), c * p * p]


def conditioning_shapes(b: int, num_tokens: int, channels: int, frames: int,
                        height: int, width: int, txt_seq: int, patch_size: int) -> dict:
    """The shapes `prepare` synthesizes from the declared `patch_size`: img_ids [b, t*(h/p)*(w/p), 3];
    txt_ids [b, txt_seq, 3]; cond [b, num_tokens, (C+1)*p^2]."""
    p = int(patch_size)
    if p <= 0:
        raise RuntimeError(f"ZERO FALLBACK: conditioning_shapes requires patch_size > 0, got {patch_size!r}.")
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
