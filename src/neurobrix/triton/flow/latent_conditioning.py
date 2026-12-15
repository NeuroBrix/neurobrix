"""Triton-branch universal vae_encoder latent conditioning brick (img2img / v2v + --strength).

Twin of `neurobrix.pytorch.core.flow.latent_conditioning` using `nbxtensor` public API only (zero Torch).
"""
from __future__ import annotations

import math
from typing import Any, Tuple

import nbxtensor as nbx

from neurobrix.core.flow.latent_conditioning import strength_start_step


def _scalar(val: Any) -> float:
    return float(val.item()) if hasattr(val, "item") else float(val)


def condition_latents_from_vae_encoder(
    clean_latents: nbx.Tensor,
    noise: nbx.Tensor,
    driver: Any,
    strength: float,
    *,
    scaling_factor: float = 1.0,
    shift_factor: float = 0.0,
) -> Tuple[nbx.Tensor, int]:
    """Scale `clean_latents` by the container's VAE factors, truncate `driver.timesteps` (and `driver.sigmas` if
    present) by `strength`, and inject `noise` at the starting timestep according to the scheduler type.
    Returns `(noisy_latents, start_idx)`."""
    timesteps = getattr(driver, "timesteps", None)
    if timesteps is None or len(timesteps) == 0:
        raise RuntimeError("ZERO FALLBACK: scheduler has no timesteps set before latent conditioning")
    start_idx, _ = strength_start_step(len(timesteps), strength)
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 1 and clean_latents.shape[0] > noise.shape[0]:
        clean_latents = clean_latents[:noise.shape[0]]
    if (
        clean_latents.dim() == 5
        and noise.dim() == 5
        and clean_latents.shape[2] == noise.shape[1]
        and clean_latents.shape[1] in (noise.shape[2], 2 * noise.shape[2])
        and clean_latents.shape[1] != noise.shape[1]
    ):
        clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
    if clean_latents.dim() == noise.dim() and clean_latents.dim() >= 2 and clean_latents.shape[1] == 2 * noise.shape[1]:
        clean_latents = clean_latents[:, :noise.shape[1]]
    if tuple(clean_latents.shape) != tuple(noise.shape):
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not match "
            f"denoiser noise shape {tuple(noise.shape)}"
        )
    latents = clean_latents
    if getattr(latents, "device", None) != getattr(noise, "device", None) and hasattr(latents, "to"):
        latents = latents.to(noise.device)
    if latents.dtype != noise.dtype:
        latents = latents.to(noise.dtype)
    if float(shift_factor) != 0.0:
        latents = latents - float(shift_factor)
    if float(scaling_factor) != 1.0:
        latents = latents * float(scaling_factor)

    is_flow = (
        bool(getattr(driver, "is_flow_matching", False))
        or bool(getattr(driver, "use_flow_sigmas", False))
        or "flow" in type(driver).__name__.lower()
    )
    sigmas = getattr(driver, "sigmas", None)
    alphas_cumprod = getattr(driver, "alphas_cumprod", None)

    if hasattr(driver, "add_noise"):
        noisy = driver.add_noise(latents, noise, timesteps[start_idx:start_idx + 1])
    elif is_flow and sigmas is not None:
        sigma = _scalar(sigmas[start_idx])
        noisy = latents * (1.0 - sigma) + noise * sigma
    elif alphas_cumprod is not None:
        t_val = int(_scalar(timesteps[start_idx]))
        alpha_bar = _scalar(alphas_cumprod[t_val])
        noisy = latents * math.sqrt(alpha_bar) + noise * math.sqrt(max(0.0, 1.0 - alpha_bar))
    elif sigmas is not None:
        sigma = _scalar(sigmas[start_idx])
        noisy = latents + noise * sigma
    else:
        raise RuntimeError(
            f"ZERO FALLBACK: scheduler {type(driver).__name__} exposes neither add_noise, sigmas, nor alphas_cumprod "
            f"for img2img/v2v latent conditioning"
        )

    driver.timesteps = timesteps[start_idx:]
    if sigmas is not None:
        driver.sigmas = sigmas[start_idx:]
    ts_np = getattr(driver, "_ts_np", None)
    if ts_np is not None:
        driver._ts_np = ts_np[start_idx:]
    if hasattr(driver, "_step_index"):
        driver._step_index = None
    return noisy, start_idx
