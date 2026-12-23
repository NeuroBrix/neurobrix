"""Each conditioning fact the contract places on a profile or a topology component is refused by name when it is
absent, outside its closed set, or declared twice (contract 2.2 and 2.6, red line 23).

The values these readers once supplied came back silently if a refusal were dropped: 16 latent channels, any style
string, the first of two VACE denoisers, the first of two components declaring the conditioning image's fit, a
temporal ratio of 0 folding nothing. One cell per refusal; removing it turns the cell red."""
import json
import types

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import size_policy
from neurobrix.core.runtime.resolution import i2v_spec, vace_spec

SPEC = {"style": "wan", "condition_component": "vae_encoder", "channel_dim": 1, "cond_frame_indices": [0],
        "mask_channels": 4, "image_required": True, "restore_latents": False}
VACE = {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}


def _ctx(tmp_path, configs):
    for name, config in configs.items():
        d = tmp_path / "components" / name
        d.mkdir(parents=True)
        (d / "profile.json").write_text(json.dumps({"config": config}))
    return types.SimpleNamespace(pkg=types.SimpleNamespace(manifest={"model_name": "m"}, cache_path=tmp_path))


def test_a_vae_without_its_latent_channels_is_refused(tmp_path):
    ctx = _ctx(tmp_path, {"vae": {"latents_mean": None, "latents_std": None}})
    with pytest.raises(ContractRefusal, match="has no 'latent_channels'"):
        i2v_spec.vae_latent_stats(ctx, "vae")
    ctx = _ctx(tmp_path / "b", {"vae": {"latents_mean": None, "latents_std": None, "latent_channels": 48}})
    assert i2v_spec.vae_latent_stats(ctx, "vae") == (None, None, 48)


@pytest.mark.parametrize("style", ["wan", "cogvideox", "state_video_mask", "opensora_mask_video"])
def test_each_declared_style_is_read(tmp_path, style):
    ctx = _ctx(tmp_path, {"transformer": {"i2v_latent_conditioning": {**SPEC, "style": style}}})
    assert i2v_spec.conditioning_spec(ctx, "transformer")["style"] == style


@pytest.mark.parametrize("key", i2v_spec.SPEC_KEYS)
def test_a_conditioning_without_one_of_its_facts_is_refused(tmp_path, key):
    ctx = _ctx(tmp_path, {"transformer": {"i2v_latent_conditioning": {k: v for k, v in SPEC.items() if k != key}}})
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        i2v_spec.conditioning_spec(ctx, "transformer")


def test_a_style_outside_its_closed_set_is_refused(tmp_path):
    ctx = _ctx(tmp_path, {"transformer": {"i2v_latent_conditioning": {**SPEC, "style": "svd"}}})
    with pytest.raises(ContractRefusal, match="'style' = 'svd' is outside its closed set"):
        i2v_spec.conditioning_spec(ctx, "transformer")


@pytest.mark.parametrize("ratio", [0, -4])
def test_a_temporal_ratio_that_folds_nothing_is_refused(tmp_path, ratio):
    ctx = _ctx(tmp_path, {"vae": {"temporal_compression_ratio": ratio}})
    with pytest.raises(ContractRefusal, match="temporal_compression_ratio"):
        i2v_spec.vae_temporal_ratio(ctx, "vae")


def test_two_denoisers_declaring_the_vace_control_are_refused(tmp_path):
    spec = {"vace_control_conditioning": dict(VACE), "vace_layers": [0, 2]}
    _ctx(tmp_path, {"transformer": spec, "transformer_2": spec})
    topo = {"flow": {"loop": {"components": ["transformer", "transformer_2"]}}}
    with pytest.raises(ContractRefusal, match=r"\['transformer', 'transformer_2'\].*one denoiser"):
        vace_spec.declaration(tmp_path, topo, "m")


def test_the_one_vace_denoiser_is_named(tmp_path):
    _ctx(tmp_path, {"transformer": {"vace_control_conditioning": dict(VACE), "vace_layers": [0, 2]},
                    "transformer_2": {}})
    topo = {"flow": {"loop": {"components": ["transformer", "transformer_2"]}}}
    assert vace_spec.declaration(tmp_path, topo, "m")[0] == "transformer"


FIT = {"crop": "center", "resample": "lanczos"}


def test_two_components_declaring_the_image_fit_are_refused():
    topo = {"components": {"vae_encoder": {"condition_image_fit": FIT}, "image_encoder": {"condition_image_fit": FIT}}}
    with pytest.raises(RuntimeError, match=r"\['image_encoder', 'vae_encoder'\]"):
        size_policy.condition_image_fit_of(topo, "m")


def test_the_one_component_declaring_the_fit_is_read():
    topo = {"components": {"vae_encoder": {"condition_image_fit": FIT}, "image_encoder": {}}}
    assert size_policy.condition_image_fit_of(topo, "m") == FIT
