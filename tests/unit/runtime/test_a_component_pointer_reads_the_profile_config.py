"""A `component.<c>.config.<key>` pointer of runtime/variables.json reads component `<c>`'s profile config (contract
2.2; amendment 17 points the latent channel axis at `component.vae.config.latent_channels`): the runtime.json
`attributes` copies are gone, so any other section, a missing key and a run with no container are refused by name.

What this test does if the code is wrong: the first cell fails when the pointer reads anything but the profile; the
refusal cells fail when an `attributes` pointer, an undeclared key or a container-less resolver is answered."""
import json

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver


def _resolver(cache_path):
    return VariableResolver({}, {}, cache_path, {}, {}, device="cpu", mode="compiled")


@pytest.fixture
def cache(tmp_path):
    vae = tmp_path / "components" / "vae"
    vae.mkdir(parents=True)
    (vae / "profile.json").write_text(json.dumps({"config": {"latent_channels": 32, "vae_scale_factor": 32}}))
    (vae / "runtime.json").write_text(json.dumps({"attributes": {"state_channels": 4}}))
    return tmp_path


def test_the_pointer_reads_the_profile_config(cache):
    assert _resolver(cache).resolve_pointer("component.vae.config.latent_channels") == 32


def test_an_attributes_pointer_is_refused(cache):
    with pytest.raises(ContractRefusal, match="component.<component>.config.<key>"):
        _resolver(cache).resolve_pointer("component.vae.attributes.state_channels")


def test_an_undeclared_key_is_refused_by_name(cache):
    with pytest.raises(ContractRefusal, match="components/vae/profile.json config has no 'z_dim'"):
        _resolver(cache).resolve_pointer("component.vae.config.z_dim")


def test_a_component_without_its_profile_is_refused(cache):
    with pytest.raises(ContractRefusal, match="profile.json does not exist"):
        _resolver(cache).resolve_pointer("component.transformer.config.in_channels")


def test_a_resolver_without_a_container_is_refused(cache):
    with pytest.raises(ContractRefusal, match="no container"):
        _resolver(None).resolve_pointer("component.vae.config.latent_channels")


def test_the_latent_channel_axis_is_named_by_its_profile_pointer():
    """`axis_alignment` reads the channel axis of a 5D `global.latents` by the pointer the contract writes
    (`component.vae.config.latent_channels`); the retired `.state_channels` names no axis."""
    from neurobrix.core.runtime.resolution.axis_alignment import latent_axis_roles_from_variables

    def variables(channels):
        return {"global.latents": {"resolver": {"shape_source": {
            "axis_0": "runtime.batch_size", "axis_1": channels, "axis_2": "runtime.latent_frames",
            "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width"}}}}
    assert latent_axis_roles_from_variables(variables("component.vae.config.latent_channels")) == [
        "batch", "channels", "time", "height", "width"]
    assert latent_axis_roles_from_variables(variables("component.vae.attributes.state_channels")) is None
