"""FLUX-video (Open-Sora-v2) positional-id + cond synthesis (compiled mode).

Open-Sora-v2's MMDiT is a FLUX-style **packed-latent video** denoiser. The vendor
pipeline prepares, OUTSIDE the built graph:
  * a packed image latent  img    [B, num_tokens, C*p^2]
  * FLUX 3-axis positional  img_ids [B, num_tokens, 3] over the (T, H/p, W/p) grid
  * text positional ids     txt_ids [B, txt_seq, 3]  (all zeros)
  * a channel-concat cond   cond   [B, num_tokens, (C+1)*p^2]
For pure T2V the cond is all-zeros (mask + masked-reference are both empty - the
vendor `prepare_inference_condition` t2v branch leaves them zero). These tensors
are not produced by any built component, so NeuroBrix synthesizes them at runtime.

DATA-DRIVEN + gated: only fires for a loop denoiser that declares an ``img_ids``
input (FLUX-family only - CogVideoX / Wan / Mochi do not). Inert for every other
model. Mirror: ``triton/flux_video_conditioning.py`` (NBXTensor, R33-pure).
"""

import torch
from typing import Any, Callable, Optional
from neurobrix.core.runtime.resolution.flux_video_spec import conditioning_shapes, image_places, is_flux_family  # noqa: F401

IMG_IDS_VAR = "global.img_ids"
TXT_IDS_VAR = "global.txt_ids"
COND_VAR = "global.cond"


def _resolve_txt(ctx: Any) -> Optional[torch.Tensor]:
    """The T5 text embedding (drives txt_ids length)."""
    for k in ("text_encoder.last_hidden_state", "text_encoder.output_0",
              "global.encoder_hidden_states"):
        v = ctx.variable_resolver.resolved.get(k)
        if v is None:
            try:
                v = ctx.variable_resolver.get(k)
            except Exception:
                v = None
        if isinstance(v, torch.Tensor):
            return v
    return None


def prepare(ctx: Any, packed_state: torch.Tensor, packing_info: dict, images: dict, pack: Callable) -> None:
    """Synthesize img_ids / txt_ids / cond into the variable resolver.

    Args:
      packed_state: [B, num_tokens, C*p^2] (after the 5D pack).
      packing_info: {channels, frames, height, width, ndim:5} from the 5D pack.
      images: {place: latents of the image told for it}, empty for a video of the text alone.
      pack: the 5D pack of the state, which folds the cond alike.
    """
    device = packed_state.device
    dtype = packed_state.dtype
    b, num_tokens, packed_dim = packed_state.shape
    c = int(packing_info["channels"])
    t = int(packing_info["frames"])
    txt = _resolve_txt(ctx)
    txt_seq = int(txt.shape[1]) if txt is not None else 0
    shp = conditioning_shapes(b, num_tokens, packed_dim, c, t, int(packing_info["height"]),
                              int(packing_info["width"]), txt_seq)
    p, lh, lw = shp["p"], shp["lh"], shp["lw"]

    # img_ids: FLUX 3-axis grid (frame, row, col) over (t, lh, lw).
    ids = torch.zeros(t, lh, lw, 3, device=device, dtype=torch.float32)
    ids[..., 0] = torch.arange(t, device=device, dtype=torch.float32)[:, None, None]
    ids[..., 1] = torch.arange(lh, device=device, dtype=torch.float32)[None, :, None]
    ids[..., 2] = torch.arange(lw, device=device, dtype=torch.float32)[None, None, :]
    img_ids = ids.reshape(1, t * lh * lw, 3).repeat(b, 1, 1).to(dtype)

    # txt_ids: zeros [B, txt_seq, 3] - txt_seq from the T5 embedding.
    txt_ids = torch.zeros(*shp["txt_ids"], device=device, dtype=dtype)

    # cond [B, num_tokens, (C+1)*p^2]: the mask (1 at the places told by an image) then the images' latents, zeros
    # elsewhere (hpcaitech/Open-Sora@7ad6a96a opensora/utils/sampling.py:187-189); all zeros with no image.
    if images:
        told = image_places(images, c, t, int(packing_info["height"]), int(packing_info["width"]))
        whole = torch.zeros(b, c + 1, t, int(packing_info["height"]), int(packing_info["width"]), device=device, dtype=dtype)
        for frame, latents in told.items():
            whole[:, 0, frame] = 1
            whole[:, 1:, frame] = latents[:, :, 0].to(device=device, dtype=dtype)
        cond = pack(whole)
    else:
        cond = torch.zeros(*shp["cond"], device=device, dtype=dtype)

    vr = ctx.variable_resolver
    for name, val in ((IMG_IDS_VAR, img_ids), (TXT_IDS_VAR, txt_ids), (COND_VAR, cond)):
        vr.set(name, val)
        vr.resolved[name] = val


def blank(cond: torch.Tensor) -> torch.Tensor:
    """The cond of a pass told of no image."""
    return torch.zeros_like(cond)


def restored(latents: torch.Tensor, images: dict) -> torch.Tensor:
    """The denoised latents [B, C, T, H, W] with the images' own back at their places."""
    out = latents.clone()
    for frame, given in image_places(images, *latents.shape[1:]).items():
        out[:, :, frame] = given[:, :, 0].to(device=latents.device, dtype=latents.dtype)
    return out
