"""PyTorch-branch universal vae_encoder latent conditioning brick (img2img / v2v + --strength).

Twin of `neurobrix.triton.flow.latent_conditioning` using `torch` exclusively.
"""
from __future__ import annotations

from typing import Any

import torch

from neurobrix.core.runtime.resolution.latent_statistics import LatentScale, encoded_latents


def _align_latent_layout(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    channels: int,
) -> torch.Tensor:
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 1 and clean_latents.shape[0] > noise.shape[0]:
        clean_latents = clean_latents[:noise.shape[0]]
    if clean_latents.dim() == 5 and noise.dim() == 5:
        if clean_latents.shape[1] == channels and clean_latents.shape[2] == channels:
            raise RuntimeError(
                f"ZERO FALLBACK: the vae_encoder gives a latent of shape {tuple(clean_latents.shape)}: as many frames as "
                f"its {channels} channels, and nothing says which axis is which. Ask for another number of frames."
            )
        if clean_latents.shape[1] != channels and clean_latents.shape[2] == channels:
            clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 2 and clean_latents.shape[1] == 2 * noise.shape[1]:
        clean_latents = clean_latents[:, :noise.shape[1]]
    if tuple(clean_latents.shape) != tuple(noise.shape):
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not match "
            f"denoiser noise shape {tuple(noise.shape)}"
        )
    return clean_latents


def _apply_vae_norm(latents: torch.Tensor, scale: LatentScale) -> torch.Tensor:
    """The encoder's latents in the denoiser's space: what the engine applies of the scale, then the statistics."""
    latents = encoded_latents(latents, scale)
    if scale.mean is not None:
        shape = [1, -1] + [1] * (latents.dim() - 2)
        mean = torch.tensor(scale.mean, device=latents.device, dtype=latents.dtype).view(*shape)
        std = torch.tensor(scale.std, device=latents.device, dtype=latents.dtype).view(*shape)
        latents = (latents - mean) / std
    return latents


def condition_latents_from_vae_encoder(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    driver: Any,
    first_step: int,
    scale: LatentScale,
    *,
    perm: Any = None,
) -> torch.Tensor:
    """Normalize `clean_latents` by the VAE's `scale`, advance `driver` to `first_step`, and return the latents noised
    to it (at the end of the schedule no noise is left: the latents themselves)."""
    if perm is not None and clean_latents.dim() == 5 and noise.dim() == 5:
        if clean_latents.shape[0] > noise.shape[0]:
            clean_latents = clean_latents[:noise.shape[0]]
        if clean_latents.shape[1] == 2 * scale.channels:
            clean_latents = clean_latents[:, :scale.channels]
        latents = _apply_vae_norm(clean_latents.to(device=noise.device, dtype=noise.dtype), scale)
        if tuple(perm) != (0, 1, 2, 3, 4):
            latents = latents.permute(*perm).contiguous()
        if tuple(latents.shape) != tuple(noise.shape):
            raise RuntimeError(
                f"ZERO FALLBACK: vae_encoder latent shape {tuple(latents.shape)} does not match "
                f"denoiser noise shape {tuple(noise.shape)}"
            )
    else:
        aligned = _align_latent_layout(clean_latents, noise, scale.channels)
        latents = _apply_vae_norm(aligned.to(device=noise.device, dtype=noise.dtype), scale)
    driver.set_begin_index(first_step)
    return driver.add_noise(latents, noise)

apply_vae_norm = _apply_vae_norm
