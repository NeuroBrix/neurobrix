"""PyTorch-branch universal vae_encoder latent conditioning brick (img2img / v2v + --strength).

Twin of `neurobrix.triton.flow.latent_conditioning` using `torch` exclusively.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from neurobrix.core.flow.latent_conditioning import strength_start_step


def _align_latent_layout(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    latent_channels: Optional[int],
    output_layout: Optional[str],
) -> torch.Tensor:
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 1 and clean_latents.shape[0] > noise.shape[0]:
        clean_latents = clean_latents[:noise.shape[0]]
    if clean_latents.dim() == 5 and noise.dim() == 5:
        ch = latent_channels if latent_channels is not None else noise.shape[1]
        if output_layout == "frames_first":
            clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
        elif output_layout != "channels_first":
            if clean_latents.shape[1] == ch and clean_latents.shape[2] == ch:
                raise RuntimeError(
                    f"ZERO FALLBACK: ambiguous 5D vae_encoder latent shape {tuple(clean_latents.shape)} "
                    f"with T == C == {ch}; container must declare vae_encoder output_layout."
                )
            if clean_latents.shape[1] != ch and clean_latents.shape[2] == ch:
                clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 2 and clean_latents.shape[1] == 2 * noise.shape[1]:
        clean_latents = clean_latents[:, :noise.shape[1]]
    if tuple(clean_latents.shape) != tuple(noise.shape):
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not match "
            f"denoiser noise shape {tuple(noise.shape)}"
        )
    return clean_latents


def _apply_vae_norm(latents: torch.Tensor, vae_spec: Mapping[str, Any]) -> torch.Tensor:
    mode = vae_spec.get("mode")
    if mode == "channel_stats":
        shape = [1, -1] + [1] * (latents.dim() - 2)
        mean = torch.tensor(vae_spec["latents_mean"], device=latents.device, dtype=latents.dtype).view(*shape)
        std = torch.tensor(vae_spec["latents_std"], device=latents.device, dtype=latents.dtype).view(*shape)
        return (latents - mean) / std
    if mode == "scale_shift":
        return (latents - float(vae_spec.get("shift_factor", 0.0))) * float(vae_spec["scaling_factor"])
    raise RuntimeError(f"ZERO FALLBACK: unsupported VAE normalization spec {vae_spec!r}")


def condition_latents_from_vae_encoder(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    driver: Any,
    strength: float,
    *,
    vae_spec: Mapping[str, Any],
) -> torch.Tensor:
    """Normalize `clean_latents` from `vae_spec`, advance `driver` via `set_begin_index`, and return `add_noise`."""
    timesteps = getattr(driver, "timesteps", None)
    if timesteps is None or len(timesteps) == 0:
        raise RuntimeError("ZERO FALLBACK: scheduler has no timesteps set before latent conditioning")
    if not hasattr(driver, "set_begin_index") or not hasattr(driver, "add_noise"):
        raise RuntimeError(
            f"ZERO FALLBACK: scheduler {type(driver).__name__} does not implement "
            f"set_begin_index/add_noise for img2img/v2v latent conditioning"
        )
    start_idx, _ = strength_start_step(len(timesteps), strength)
    aligned = _align_latent_layout(
        clean_latents, noise, vae_spec.get("latent_channels"), vae_spec.get("output_layout"),
    )
    latents = _apply_vae_norm(aligned.to(device=noise.device, dtype=noise.dtype), vae_spec)
    driver.set_begin_index(start_idx)
    return driver.add_noise(latents, noise, driver.timesteps[0])
