"""VACE control conditioning (data-driven, R23-gated).

WanVACE denoisers take TWO extra inputs each diffusion step that the standard
Wan transformer does not:

  * ``control_hidden_states``  - a 96-channel latent control signal, built (once,
    step-invariant) as ``cat([inactive_latent(16), reactive_latent(16),
    reshaped_mask(64)], dim=1)``. The 32 latent channels come from VAE-encoding
    the control video split into an *inactive* part (kept, ``video·(1-mask)``)
    and a *reactive* part (generated, ``video·mask``); the 64 mask channels come
    from folding the 8×8 spatial VAE-downsample factor of the binary mask into
    the channel dim (WanVACEPipeline.prepare_masks).
  * ``control_hidden_states_scale`` - a per-VACE-layer scale vector,
    ``ones(len(vace_layers))``, injected at the layers listed in the transformer
    config's ``vace_layers``.

Unlike Wan-I2V (which channel-concats its condition ONTO the noise latents - see
``i2v_conditioning.py``), VACE feeds these as *separate* transformer inputs, so
the runtime stores them as ``global.control_hidden_states`` /
``global.control_hidden_states_scale`` and the InputResolver binds them by the
zero-semantic ``global.<name>`` fallback.

The CLI builds the vendor's pair - ``V * (1 - M)`` and ``V * M`` for a control
clip V and a mask M (1 = generate) - on the encoder's batch axis, so one
``vae_encoder`` pass makes both halves: all-generate (no image) is V = 0, M = 1;
an input image is its padded clip with its frame kept (M = 0 there).

Driven entirely by the ``vace_control_conditioning`` registry flag on the
denoiser component. No flag → ``conditioning_spec`` returns None and every
function below is inert (R23 zero blast radius on other models).
"""

from typing import Any, Optional

import torch

from neurobrix.core.runtime.resolution.vace_spec import SPEC_KEYS, conditioning_spec  # noqa: F401
from neurobrix.core.runtime.resolution.i2v_spec import vae_latent_stats
from neurobrix.pytorch.core.runtime.resolution.i2v_conditioning import to_channels_first
import logging

CONTROL_VAR = "global.control_hidden_states"
SCALE_VAR = "global.control_hidden_states_scale"
MASK_VAR = "global.vace_pixel_mask"


def build_control(ctx: Any, spec: dict, encode_ref_fn: Any = None) -> Optional[torch.Tensor]:
    """Build control_hidden_states = cat([inactive, reactive, mask], dim=1) as the vendor does.

    The vae_encoder encoded the pair the CLI built (batch 0 = ``V * (1 - M)``, batch 1 =
    ``V * M``, image_dsp.vace_control_pair_np); both are normalized as the vendor normalizes
    (``(x - mean) / std``) and the pixel mask ``global.vace_pixel_mask`` is folded into the
    mask channels on the latent grid (image_dsp.vace_fold_mask_np). Returns None if the
    vae_encoder output is not yet resolved.
    """
    from neurobrix.core.module.vision.image_dsp import vace_fold_mask_np

    cond_comp = spec["condition_component"]
    latent = ctx.variable_resolver.resolved.get(f"{cond_comp}.output_0")
    if latent is None:
        latent = ctx.variable_resolver.get(f"{cond_comp}.output_0")
    if not isinstance(latent, torch.Tensor):
        return None
    pixel_mask = ctx.variable_resolver.resolved.get(MASK_VAR)
    if pixel_mask is None:
        raise RuntimeError(f"ZERO FALLBACK: VACE control needs {MASK_VAR}, the pixel mask the CLI builds")

    mean, std, latent_channels = vae_latent_stats(ctx, spec["condition_component"])
    latent = to_channels_first(latent, latent_channels)  # [2, C, T, H, W]
    if latent.shape[0] != 2:
        raise RuntimeError(
            f"ZERO FALLBACK: the VACE control encoder must see the (inactive, reactive) pair on its "
            f"batch axis, got batch {latent.shape[0]}")
    device, dtype = latent.device, latent.dtype

    # Normalize exactly as the vendor pipeline: (x - mean) * (1/std).
    if mean is not None and std is not None:
        mean_t = torch.tensor(mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
        std_t = (1.0 / torch.tensor(std, device=device, dtype=dtype)).view(1, -1, 1, 1, 1)
        latent = (latent - mean_t) * std_t

    video_latents = torch.cat([latent[0:1], latent[1:2]], dim=1)  # [1, 2*z_dim, T, H, W]
    _b, _c, lt, lh, lw = video_latents.shape
    pm = pixel_mask.detach().cpu().numpy() if isinstance(pixel_mask, torch.Tensor) else pixel_mask
    mask = torch.from_numpy(vace_fold_mask_np(pm, lt, lh, lw, int(spec["mask_channels"]))).to(
        device=device, dtype=dtype)
    ref_images = ctx.variable_resolver.resolved.get("global.vace_reference_images")
    if ref_images:
        if encode_ref_fn is None:
            raise RuntimeError("ZERO FALLBACK: VACE reference_images require encode_ref_fn to encode each reference frame alone.")
        ref_latents = []
        for ref_arr in ref_images:
            rz = encode_ref_fn(cond_comp, ref_arr)
            rz = to_channels_first(rz, latent_channels).to(device=device, dtype=dtype)
            if mean is not None and std is not None:
                rz = (rz - mean_t) * std_t
            ref_latents.append(torch.cat([rz, torch.zeros_like(rz)], dim=1))
        video_latents = torch.cat(ref_latents + [video_latents], dim=2)
        zero_mask = torch.zeros((1, int(spec["mask_channels"]), len(ref_latents), lh, lw), device=device, dtype=dtype)
        mask = torch.cat([zero_mask, mask], dim=2)
    control = torch.cat([video_latents, mask], dim=1)  # [1, 2*z_dim + mask_ch, ...]

    import os as _os
    if _os.environ.get("NBX_DIAG_VACE") == "1":
        _lf = latent.float()
        logging.getLogger(__name__).debug(f"   [NBX-DIAG-VACE] vae_latent shape={list(latent.shape)} "
                   f"norm mean={_lf.mean():.3f} std={_lf.std():.3f} | "
                   f"control shape={list(control.shape)} mask mean={float(mask.float().mean()):.3f} "
                   f"(expect C={2 * latent_channels + int(spec['mask_channels'])})")
    return control


def build_scale(spec: dict, device, dtype, scale: float) -> torch.Tensor:
    """control_hidden_states_scale = full(len(vace_layers), scale) (Amendment 63 section 2)."""
    return torch.full((len(spec["vace_layers"]),), float(scale), device=device, dtype=dtype)


def batch_for_cfg(control: torch.Tensor) -> torch.Tensor:
    """Repeat the batch-1 control to batch=2 for the batched CFG forward.

    The control signal is shared across CFG cond/uncond (the vendor passes the
    SAME tensor to both forwards), so in batched mode it is repeated [c, c] to
    match the batch=2 hidden_states. Mirrors i2v_conditioning.apply's repeat.
    """
    if control.shape[0] == 1:
        return torch.cat([control, control], dim=0)
    return control
