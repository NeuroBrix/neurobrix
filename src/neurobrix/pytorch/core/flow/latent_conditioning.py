"""PyTorch-branch universal vae_encoder latent conditioning brick (img2img / v2v + --strength).

Twin of `neurobrix.triton.flow.latent_conditioning` using `torch` exclusively.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import torch

from neurobrix.core.runtime.resolution.latent_statistics import LatentScale, encoded_latents

_CANON_5D = ("batch", "channels", "time", "height", "width")


def align_latent_layout(
    clean_latents: torch.Tensor,
    expected_shape: Any,
    channels: int,
) -> torch.Tensor:
    """Align a vae_encoder latent to channels-first `expected_shape` (a shape tuple or a tensor).
    Permutes 5D [B, F, C, H, W] -> [B, C, F, H, W], trims batch / 2*C moments, and refuses ambiguous (F == C)
    or mismatched shapes by name."""
    target = tuple(int(d) for d in (expected_shape.shape if hasattr(expected_shape, "shape") else expected_shape))
    if clean_latents.dim() == len(target) and clean_latents.dim() >= 1 and clean_latents.shape[0] > target[0]:
        clean_latents = clean_latents[:target[0]]
    if clean_latents.dim() == 5 and len(target) == 5:
        if clean_latents.shape[1] == channels and clean_latents.shape[2] == channels:
            raise RuntimeError(
                f"ZERO FALLBACK: the vae_encoder gives a latent of shape {tuple(clean_latents.shape)}: as many frames as "
                f"its {channels} channels, and nothing says which axis is which. Ask for another number of frames."
            )
        if clean_latents.shape[1] != channels and clean_latents.shape[2] == channels:
            clean_latents = clean_latents.permute(0, 2, 1, 3, 4).contiguous()
    if clean_latents.dim() == len(target) and clean_latents.dim() >= 2 and clean_latents.shape[1] == 2 * target[1]:
        clean_latents = clean_latents[:, :target[1]]
    if tuple(clean_latents.shape) != target:
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not match "
            f"denoiser noise shape {target}"
        )
    return clean_latents


_align_latent_layout = align_latent_layout


def _apply_vae_norm(latents: torch.Tensor, scale: LatentScale) -> torch.Tensor:
    """The encoder's latents in the denoiser's space: what the engine applies of the scale, then the statistics."""
    latents = encoded_latents(latents, scale)
    if scale.mean is not None:
        shape = [1, -1] + [1] * (latents.dim() - 2)
        mean = torch.tensor(scale.mean, device=latents.device, dtype=latents.dtype).view(*shape)
        std = torch.tensor(scale.std, device=latents.device, dtype=latents.dtype).view(*shape)
        latents = (latents - mean) / std
    return latents


def _to_canonical_5d(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    channels: int,
    src_roles: Optional[Sequence[str]],
    dst_roles: Optional[Sequence[str]],
) -> torch.Tensor:
    if clean_latents.shape[0] > noise.shape[0]:
        clean_latents = clean_latents[:noise.shape[0]]
    if src_roles is None:
        if dst_roles is not None:
            canon_expected = tuple(int(noise.shape[list(dst_roles).index(r)]) for r in _CANON_5D)
        else:
            canon_expected = tuple(int(d) for d in noise.shape)
        return align_latent_layout(clean_latents, canon_expected, channels)
    if src_roles is not None:
        to_canon = tuple(list(src_roles).index(r) for r in _CANON_5D)
        if to_canon != (0, 1, 2, 3, 4):
            clean_latents = clean_latents.permute(*to_canon).contiguous()
    if clean_latents.shape[1] == 2 * channels:
        clean_latents = clean_latents[:, :channels]
    if clean_latents.shape[1] != channels:
        raise RuntimeError(
            f"ZERO FALLBACK: vae_encoder latent shape {tuple(clean_latents.shape)} does not have "
            f"{channels} channels at axis 1"
        )
    return clean_latents


def condition_latents_from_vae_encoder(
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    driver: Any,
    first_step: int,
    scale: LatentScale,
    *,
    src_roles: Optional[Sequence[str]] = None,
    dst_roles: Optional[Sequence[str]] = None,
) -> torch.Tensor:
    """Normalize `clean_latents` by the VAE's `scale` in channels-first layout, permute to the denoiser's layout,
    advance `driver` to `first_step`, and return the latents noised to it."""
    if clean_latents.dim() == 5 and noise.dim() == 5:
        aligned = _to_canonical_5d(clean_latents, noise, scale.channels, src_roles, dst_roles)
        latents = _apply_vae_norm(aligned.to(device=noise.device, dtype=noise.dtype), scale)
        to_dst = tuple(_CANON_5D.index(r) for r in dst_roles) if dst_roles is not None else None
        if to_dst is not None and tuple(to_dst) != (0, 1, 2, 3, 4):
            latents = latents.permute(*to_dst).contiguous()
        if tuple(latents.shape) != tuple(noise.shape):
            raise RuntimeError(
                f"ZERO FALLBACK: vae_encoder latent shape {tuple(latents.shape)} does not match "
                f"denoiser noise shape {tuple(noise.shape)}"
            )
    else:
        aligned = align_latent_layout(clean_latents, noise.shape, scale.channels)
        latents = _apply_vae_norm(aligned.to(device=noise.device, dtype=noise.dtype), scale)
    driver.set_begin_index(first_step)
    return driver.add_noise(latents, noise)


apply_vae_norm = _apply_vae_norm
