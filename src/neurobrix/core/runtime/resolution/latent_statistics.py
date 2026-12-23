"""How a VAE's latents stand to the ones its denoiser works on: ONE reader of the container's facts (contract 2.2,
`components/<vae>/profile.json :: config`) and the arithmetic both branches share.

A VAE may be trained on a normalised latent: its creator maps the denoised one back per channel before decoding,
`latent * latents_std + latents_mean`, then divides it by `scaling_factor` and adds `shift_factor`; encoding is the
reverse. `scaling_applied_by` says who does the last two: the component's own graph, or the engine."""
from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact


class LatentScale(NamedTuple):
    """`channels` of a latent; the `scale` and the `shift` the engine applies (1 and None when the graph does); the
    `mean` and the `std` of each channel, None for a VAE that declares none."""
    channels: int
    scale: float
    shift: Optional[float]
    mean: Optional[List[float]]
    std: Optional[List[float]]


def is_vae(cache_path: Any, component: str) -> bool:
    """A VAE component states its spatial compression; no other does."""
    return "vae_scale_factor" in component_config(cache_path, component)[0]


def latent_scale(cache_path: Any, component: str) -> LatentScale:
    """The facts of the VAE `component`, each refused by its name when it is absent."""
    config, where = component_config(cache_path, component)
    by_the_engine = read_fact(config, "scaling_applied_by", where=where, kind=str, allowed=("engine", "graph")) == "engine"
    channels = read_fact(config, "latent_channels", where=where, kind=int)
    scale = float(read_fact(config, "scaling_factor", where=where, kind=float))
    if scale <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'scaling_factor' = {scale}; it divides a latent.")
    shift = read_fact(config, "shift_factor", where=where, kind=float, nullable=True)
    mean, std = (read_fact(config, key, where=where, kind=list, nullable=True) for key in ("latents_mean", "latents_std"))
    if (mean is None) != (std is None) or mean is not None and not len(mean) == len(std) == channels:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} declares {channels} latent channels, "
                              f"'latents_mean' = {mean} and 'latents_std' = {std}.")
    return LatentScale(channels, scale if by_the_engine else 1.0, shift if by_the_engine else None, mean, std)


def latent_affine(cache_path: Any, component: str) -> Optional[Tuple[List[float], List[float]]]:
    """(std, mean) per latent channel of the VAE `component`, or None when it declares no statistics."""
    scale = latent_scale(cache_path, component)
    return None if scale.mean is None else (scale.std, scale.mean)


def decoded_latents(latents: Any, scale: LatentScale) -> Any:
    """The latents a decoder reads: divided by the scale, then shifted."""
    if scale.scale != 1.0:
        latents = latents / scale.scale
    return latents if scale.shift is None else latents + scale.shift


def encoded_latents(latents: Any, scale: LatentScale) -> Any:
    """What an encoder gave, brought to the scale the denoiser works at; its statistics are the branch's step."""
    if scale.shift is not None:
        latents = latents - scale.shift
    return latents if scale.scale == 1.0 else latents * scale.scale
