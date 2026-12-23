"""FLUX-video (Open-Sora-v2) positional-id + cond synthesis (triton mode).

R33/R34-pure mirror of ``pytorch/core/runtime/resolution/flux_video_conditioning.py``.
Open-Sora-v2's MMDiT is a FLUX-style packed-latent video denoiser; the vendor
pipeline prepares, OUTSIDE the built graph:
  * FLUX 3-axis positional  img_ids [B, num_tokens, 3] over the (T, H/p, W/p) grid
  * text positional ids     txt_ids [B, txt_seq, 3]  (all zeros)
  * a channel-concat cond   cond    [B, num_tokens, (C+1)*p^2]  (all zeros for T2V)
None are produced by any built component, so NeuroBrix synthesizes them at
runtime. ``img_ids`` is the FLUX positional grid that EmbedND turns into the
rotary cos/sin - it MUST bit-match compiled or the (correct) half-split rotary
rotates by the wrong positions.

R34: the positional ids are deterministic index generation, not neural compute -
built with numpy CPU glue (the same allowance used by ``i2v_conditioning.py``),
then materialized as Tensor on the packed-state device. Zero torch, zero
vendor import.
"""

import nbxtensor
import numpy as np
from typing import Any, Callable, Optional
from neurobrix.core.runtime.resolution.flux_video_spec import conditioning_shapes, image_places, is_flux_family  # noqa: F401

from nbxtensor import Tensor

IMG_IDS_VAR = "global.img_ids"
TXT_IDS_VAR = "global.txt_ids"
COND_VAR = "global.cond"


def _resolve_txt(ctx: Any) -> Optional[Tensor]:
    """The T5 text embedding (drives txt_ids length)."""
    res = ctx.variable_resolver.resolved
    for k in ("text_encoder.last_hidden_state", "text_encoder.output_0",
              "global.encoder_hidden_states"):
        v = res.get(k)
        if v is None:
            try:
                v = ctx.variable_resolver.get(k)
            except Exception:
                v = None
        if isinstance(v, Tensor):
            return v
    return None


def prepare(ctx: Any, packed_state: Tensor, packing_info: dict, images: dict, pack: Callable) -> None:
    """Synthesize img_ids / txt_ids / cond into the variable resolver.

    Args:
      packed_state: [B, num_tokens, C*p^2] (after the 5D pack).
      packing_info: {channels, frames, height, width, ndim:5} from the 5D pack.
      images: {place: latents of the image told for it}, empty for a video of the text alone.
      pack: the 5D pack of the state, which folds the cond alike.
    """
    dev_idx = packed_state.device.index
    dtype = packed_state.dtype
    b, num_tokens, packed_dim = packed_state.shape
    c = int(packing_info["channels"])
    t = int(packing_info["frames"])
    txt = _resolve_txt(ctx)
    txt_seq = int(txt.shape[1]) if txt is not None else 0
    # patch side from the packing (C*p^2 = packed_dim -> p = sqrt(packed_dim/C)) - the one shape rule
    shp = conditioning_shapes(b, num_tokens, packed_dim, c, t, int(packing_info["height"]),
                              int(packing_info["width"]), txt_seq)
    p, lh, lw = shp["p"], shp["lh"], shp["lw"]

    # img_ids: FLUX 3-axis grid (frame, row, col) over (t, lh, lw). Built in
    # float32 then cast to the packed dtype - bit-mirror of the compiled path.
    ids = np.zeros((t, lh, lw, 3), dtype=np.float32)
    ids[..., 0] = np.arange(t, dtype=np.float32)[:, None, None]
    ids[..., 1] = np.arange(lh, dtype=np.float32)[None, :, None]
    ids[..., 2] = np.arange(lw, dtype=np.float32)[None, None, :]
    ids = ids.reshape(1, t * lh * lw, 3)
    ids = np.broadcast_to(ids, (b, t * lh * lw, 3))
    img_ids = Tensor.from_numpy(ids, device=dev_idx).to(dtype)

    # txt_ids: zeros [B, txt_seq, 3] - txt_seq from the T5 embedding.
    txt_ids = nbxtensor.zeros(tuple(shp["txt_ids"]), dtype=dtype, device=dev_idx)

    # cond [B, num_tokens, (C+1)*p^2]: the mask (1 at the places told by an image) then the images' latents, zeros
    # elsewhere (hpcaitech/Open-Sora@7ad6a96a opensora/utils/sampling.py:187-189); all zeros with no image.
    if images:
        h, w = int(packing_info["height"]), int(packing_info["width"])
        told = image_places(images, c, t, h, w)
        empty = nbxtensor.zeros((1, c + 1, 1, h, w), dtype=dtype, device=dev_idx)
        one = nbxtensor.ones((1, 1, 1, h, w), dtype=dtype, device=dev_idx)
        cond = pack(nbxtensor.cat([nbxtensor.cat([one, told[f].to(dtype).to(packed_state.device)], dim=1) if f in told else empty
                                   for f in range(t)], dim=2))
        if b > 1:
            cond = cond.repeat(b, 1, 1)
    else:
        cond = nbxtensor.zeros(tuple(shp["cond"]), dtype=dtype, device=dev_idx)

    vr = ctx.variable_resolver
    for name, val in ((IMG_IDS_VAR, img_ids), (TXT_IDS_VAR, txt_ids), (COND_VAR, cond)):
        vr.set(name, val)
        vr.resolved[name] = val


def blank(cond: Tensor) -> Tensor:
    """The cond of a pass told of no image."""
    return nbxtensor.zeros(tuple(cond.shape), dtype=cond.dtype, device=cond.device.index)


def restored(latents: Tensor, images: dict) -> Tensor:
    """The denoised latents [B, C, T, H, W] with the images' own back at their places."""
    b, c, t, h, w = latents.shape
    told = image_places(images, c, t, h, w)
    frames = [told[f].to(latents.dtype).to(latents.device).expand(b, c, 1, h, w).contiguous() if f in told
              else latents.narrow(2, f, 1).contiguous() for f in range(t)]
    return nbxtensor.cat(frames, dim=2)
