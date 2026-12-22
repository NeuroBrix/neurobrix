"""The VAE's compressions are its components' declared `config.vae_scale_factor` and
`config.temporal_compression_ratio` (contract 2.2, `resolution.container_size`), and nothing else: the manifest's
copy, a build resolution over a built latent, a channel count mapped to 32 or 8 are gone (red line 23).

What this test does if the code is wrong: the first cell fails when a scale is read from anywhere but the VAE
profiles; the None cell when a container without a VAE is given one; the refusal cells when two VAE components that
disagree, or a non-positive value, are answered."""
import json

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.container_size import vae_scale_factor, vae_temporal_ratio


def _container(root, manifest=None, **configs):
    (root / "manifest.json").write_text(json.dumps(manifest or {}))
    for comp, config in configs.items():
        (root / "components" / comp).mkdir(parents=True)
        (root / "components" / comp / "profile.json").write_text(json.dumps({"config": config}))
    return root


def test_the_scale_and_the_ratio_are_the_vae_profiles(tmp_path):
    root = _container(tmp_path, {"vae_scale_factor": 16, "trace_resolution": 1024},
                      transformer={"in_channels": 16}, vae={"vae_scale_factor": 8, "temporal_compression_ratio": 4},
                      vae_encoder={"vae_scale_factor": 8, "temporal_compression_ratio": 4})
    assert vae_scale_factor(root) == 8
    assert vae_temporal_ratio(root) == 4


def test_a_container_without_a_vae_answers_none(tmp_path):
    root = _container(tmp_path, {"vae_scale_factor": 8}, model={"hidden_size": 64})
    assert vae_scale_factor(root) is None and vae_temporal_ratio(root) is None
    assert vae_scale_factor(None) is None


def test_an_image_vae_has_no_temporal_ratio(tmp_path):
    root = _container(tmp_path, vae={"vae_scale_factor": 32})
    assert (vae_scale_factor(root), vae_temporal_ratio(root)) == (32, None)


def test_two_vae_components_that_disagree_are_refused(tmp_path):
    root = _container(tmp_path, vae={"vae_scale_factor": 8}, image_vae={"vae_scale_factor": 16})
    with pytest.raises(ContractRefusal, match="state different values of config.vae_scale_factor"):
        vae_scale_factor(root)


def test_a_non_positive_scale_is_refused(tmp_path):
    root = _container(tmp_path, vae={"vae_scale_factor": 0})
    with pytest.raises(ContractRefusal, match="positive integer"):
        vae_scale_factor(root)


def test_a_profile_without_its_config_is_refused(tmp_path):
    (tmp_path / "components" / "vae").mkdir(parents=True)
    (tmp_path / "components" / "vae" / "profile.json").write_text(json.dumps({"dtype": "float16"}))
    with pytest.raises(ContractRefusal, match="vae/profile.json has no 'config'"):
        vae_scale_factor(tmp_path)
