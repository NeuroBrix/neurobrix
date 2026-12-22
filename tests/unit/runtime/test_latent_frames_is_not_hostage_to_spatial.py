"""The temporal latent extent is derived even when the spatial one cannot be.

`_inject_dynamic_latent_dimensions` derives two independent things: the spatial latent size (from height, width and
the VAE's `config.vae_scale_factor`) and the temporal one, `latent_frames = (num_frames - 1) //
temporal_compression_ratio + 1`, which needs neither height, nor width, nor the spatial scale. Both compressions are
the VAE components' declared `config.*` (contract 2.2, `resolution.container_size`).

They shared one early-return path once, so the temporal derivation was hostage to the spatial one's preconditions:
`Open-Sora-v2` declares 51 frames and a temporal ratio of 4 but no height and no width; the method returned at the
height/width check, `latent_frames` was never computed, and the request died in the Triton denoise loop on
"Key 'latent_frames' not found in runtime/defaults.json" (2026-09-11). The container held the answer, 13.

Run: PYTHONPATH=src python -m pytest tests/unit/runtime/test_latent_frames_is_not_hostage_to_spatial.py
"""
from __future__ import annotations

import json
import types


def _executor(cache, flow="iterative_process", **vae_config):
    """A stand-in carrying what the method reads: the topology's flow type and the extracted container, whose VAE
    profile states the compressions."""
    from neurobrix import branch_door as _branch_door
    RuntimeExecutor = _branch_door.module("core.runtime", "executor").RuntimeExecutor
    (cache / "components" / "vae").mkdir(parents=True, exist_ok=True)
    (cache / "components" / "vae" / "profile.json").write_text(json.dumps({"config": vae_config}))
    ex = object.__new__(RuntimeExecutor)
    ex.pkg = types.SimpleNamespace(topology={"flow": {"type": flow}}, manifest={}, defaults={}, cache_path=cache)
    return ex


# Open-Sora-v2's request-side defaults (2026-09-10): no height, no width
OPEN_SORA = {"batch_size": 1, "dtype": "bfloat16", "fps": 24, "guidance_scale": 7.5, "num_frames": 51,
             "num_inference_steps": 50, "prompt": ""}


def test_latent_frames_is_derived_without_height_or_width(tmp_path):
    out = _executor(tmp_path, vae_scale_factor=8, temporal_compression_ratio=4)._inject_dynamic_latent_dimensions(
        dict(OPEN_SORA))
    assert out["latent_frames"] == (51 - 1) // 4 + 1 == 13
    assert "latent_height" not in out


def test_both_extents_are_derived_when_the_spatial_side_can_run(tmp_path):
    out = _executor(tmp_path, vae_scale_factor=8, temporal_compression_ratio=4)._inject_dynamic_latent_dimensions(
        dict(OPEN_SORA, height=256, width=512))
    assert (out["latent_frames"], out["latent_height"], out["latent_width"]) == (13, 32, 64)


def test_a_model_without_frames_gains_nothing(tmp_path):
    """An image model has no temporal extent and must not acquire one."""
    out = _executor(tmp_path, vae_scale_factor=32)._inject_dynamic_latent_dimensions({"height": 512, "width": 512})
    assert "latent_frames" not in out and out["latent_height"] == 16


def test_a_container_whose_vae_states_no_scale_derives_no_spatial_extent(tmp_path):
    """No declaration, no invention: the latent extents stay underived and a flow that reads one is refused there."""
    out = _executor(tmp_path, latent_channels=16)._inject_dynamic_latent_dimensions({"height": 512, "width": 512})
    assert "latent_height" not in out and "latent_width" not in out


def test_an_autoregressive_model_is_still_skipped_entirely(tmp_path):
    out = _executor(tmp_path, "autoregressive_generation", temporal_compression_ratio=4)\
        ._inject_dynamic_latent_dimensions(dict(OPEN_SORA))
    assert "latent_frames" not in out
