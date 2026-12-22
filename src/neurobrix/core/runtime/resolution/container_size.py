"""The container's VAE compressions - ONE reader for the executor, the plan and the CLI.

Pixels per latent cell (`vae_scale_factor`) and pixel frames per latent frame (`temporal_compression_ratio`) are
facts of the container's VAE components, as the contract places them: `components/<vae>/profile.json :: config.*`
(amendment 18, §2.2), and nowhere else. The manifest's `vae_scale_factor`, the defaults' `spatial_compression_ratio`
and `temporal_compression_ratio` and the runtime.json `attributes` were copies and are removed.

The engine never derives them: the build resolution over a built latent extent, a channel count mapped to 32 or 8, a
list of latent input names per component were guesses and are gone (red line 23). A container whose components state
neither answers None (a language model, a speech model, an image VAE has no temporal axis); VAE components that state
different values are refused by name.

Pure Python (no tensor): one copy shared by both branches."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member


def vae_fact(cache_path: Union[str, Path, None], key: str) -> Optional[int]:
    """`config.<key>` as the container's VAE components state it (one positive integer), or None when none does."""
    if cache_path is None:
        return None
    root = Path(str(cache_path)) / "components"
    if not root.is_dir():
        return None
    stated = {}
    for comp_dir in sorted(p for p in root.iterdir() if (p / "profile.json").is_file()):
        where = f"{comp_dir.name}/profile.json"
        config = read_fact(read_member(comp_dir / "profile.json"), "config", kind=dict, where=where)
        if key in config:
            value = read_fact(config, key, kind=int, where=f"{where} config")
            if value <= 0:
                raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} config.{key} is {value}; the contract "
                                      f"requires a positive integer.")
            stated[comp_dir.name] = value
    if len(set(stated.values())) > 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the VAE components state different values of "
                              f"config.{key} {stated}; the engine does not choose one.")
    return next(iter(stated.values()), None)


def vae_scale_factor(cache_path: Union[str, Path, None]) -> Optional[int]:
    """Pixels per latent cell, side by side (`config.vae_scale_factor`), or None for a container with no VAE."""
    return vae_fact(cache_path, "vae_scale_factor")


def vae_temporal_ratio(cache_path: Union[str, Path, None]) -> Optional[int]:
    """Pixel frames per latent frame (`config.temporal_compression_ratio`), or None for a container whose VAE has no
    temporal axis."""
    return vae_fact(cache_path, "temporal_compression_ratio")
