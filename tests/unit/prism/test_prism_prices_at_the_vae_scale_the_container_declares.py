"""Prism prices a latent at the VAE scale the container declares - the one derivation the CLI binds
the request with and the executor sizes its latents with (`container_size.vae_scale_factor`).

MEASURED 2026-10-05: SANA-Video_2B_720p declares 32 (`spatial_compression_ratio`; patch_size 4 on
top of its 4 blocks); Prism took 8 from the VAE's arch (`2 ** (len(block_out_channels) - 1)`) and
priced its transformer at 84x168 latents where the runtime runs 21x42 - 16x over: a 16 GB plan of
layer streaming, a guidance split and op-level bands, where the right scale plans lazy_sequential.

Injection: `_declared_vae_scale` returning the arch formula -> the patchifying cell 8, RED.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from neurobrix.pytorch.prism.solver import PrismSolver
from neurobrix.core.runtime.resolution.container_size import vae_scale_factor


def _container(path):
    return SimpleNamespace(cache_path=str(path))


def _write(root: Path, rel: str, data) -> None:
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))


def test_a_patchifying_vae_is_priced_at_its_declared_compression(tmp_path):
    """Four blocks (the arch says 8), a declared 32 on the VAE's profile config (contract 2.2): Prism prices at 32,
    the value the runtime's brick reads."""
    _write(tmp_path, "manifest.json", {"name": "m"})
    _write(tmp_path, "components/vae/config.json",
           {"decoder_block_out_channels": [128, 256, 512, 1024], "patch_size": 4})
    _write(tmp_path, "components/vae/profile.json", {"config": {"vae_scale_factor": 32}})
    assert PrismSolver._declared_vae_scale(_container(tmp_path)) == 32 == vae_scale_factor(tmp_path)


def test_a_container_without_a_latent_space_leaves_the_request_alone(tmp_path):
    _write(tmp_path, "manifest.json", {"name": "m"})
    assert PrismSolver._declared_vae_scale(_container(tmp_path)) is None
    assert PrismSolver._declared_vae_scale(_container("")) is None
