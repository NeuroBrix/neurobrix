"""Triton-branch universal vae_encoder latent conditioning brick (img2img / v2v + --strength).

Twin of `neurobrix.pytorch.core.flow.latent_conditioning` using `nbxtensor` public API only (zero Torch).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from nbxtensor import Tensor

from neurobrix.core.runtime.resolution.latent_statistics import LatentScale, encoded_latents


def _align_latent_layout(
    clean_latents: Tensor,
    noise: Tensor,
    channels: int,
) -> Tensor:
    if len(clean_latents.shape) == len(noise.shape) and len(clean_latents.shape) >= 1 and clean_latents.shape[0] > noise.shape[0]:
        clean_latents = clean_latents[:noise.shape[0]]
    if len(clean_latents.shape) == 5 and len(noise.shape) == 5:
        if clean_latents.shape[1] == channels and clean_latents.shape[2] == channels:
            raise RuntimeError(
                f"ZERO FALLBACK: the vae_encoder gives a latent of shape {tuple(clean_latents.shape)}: as many frames as "
                f"its {channels} channels, and nothing says which axis is which. Ask for another number of frames."
            )
        if clean_latents.shape[1] != channels and clean_latents.shape[2] == channels:
            clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
    if len(clean_latents.shape) == len(noise.shape) and len(clean_latents.shape) >= 2 and clean_latents.shape[1] == 2 * noise.shape[1]:
        clean_latents = clean_latents[:, :noise.shape[1]]
    if tuple(clean_latents.shape) != tuple(noise.shape):
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not match "
            f"denoiser noise shape {tuple(noise.shape)}"
        )
    return clean_latents


def _apply_vae_norm(latents: Tensor, scale: LatentScale) -> Tensor:
    """The encoder's latents in the denoiser's space: what the engine applies of the scale, then the statistics."""
    latents = encoded_latents(latents, scale)
    if scale.mean is not None:
        shape = (1, -1) + (1,) * (len(latents.shape) - 2)
        mean = Tensor.from_numpy(np.asarray(scale.mean, dtype=np.float32).reshape(shape))
        inv_std = Tensor.from_numpy((1.0 / np.asarray(scale.std, dtype=np.float32)).reshape(shape))
        if getattr(latents, "device", None) is not None:
            mean = mean.to(latents.device)
            inv_std = inv_std.to(latents.device)
        latents = ((latents.float() - mean) * inv_std).to(latents.dtype)
    return latents


def condition_latents_from_vae_encoder(
    clean_latents: Tensor,
    noise: Tensor,
    driver: Any,
    first_step: int,
    scale: LatentScale,
    *,
    perm: Any = None,
) -> Tensor:
    """Normalize `clean_latents` by the VAE's `scale`, advance `driver` to `first_step`, and return the latents noised
    to it (at the end of the schedule no noise is left: the latents themselves)."""
    if perm is not None and len(clean_latents.shape) == 5 and len(noise.shape) == 5:
        latents = clean_latents
        if latents.shape[0] > noise.shape[0]:
            latents = latents[:noise.shape[0]]
        if latents.shape[1] == 2 * scale.channels:
            latents = latents[:, :scale.channels]
        if getattr(latents, "device", None) != getattr(noise, "device", None) and hasattr(latents, "to"):
            latents = latents.to(noise.device)
        if latents.dtype != noise.dtype:
            latents = latents.to(noise.dtype)
        latents = _apply_vae_norm(latents, scale)
        if tuple(perm) != (0, 1, 2, 3, 4):
            latents = latents.permute(*perm).contiguous()
        if tuple(latents.shape) != tuple(noise.shape):
            raise RuntimeError(
                f"ZERO FALLBACK: vae_encoder latent shape {tuple(latents.shape)} does not match "
                f"denoiser noise shape {tuple(noise.shape)}"
            )
    else:
        aligned = _align_latent_layout(clean_latents, noise, scale.channels)
        latents = aligned
        if getattr(latents, "device", None) != getattr(noise, "device", None) and hasattr(latents, "to"):
            latents = latents.to(noise.device)
        if latents.dtype != noise.dtype:
            latents = latents.to(noise.dtype)
        latents = _apply_vae_norm(latents, scale)
    driver.set_begin_index(first_step)
    return driver.add_noise(latents, noise)

apply_vae_norm = _apply_vae_norm
