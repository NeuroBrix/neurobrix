"""The VACE conditioning spec is the container's, in both engines - never a model's constants.

`conditioning_spec` once filled a bare `vace_control_conditioning` flag with Wan2.1-VACE-1.3B's own numbers (15
control layers, 64 mask channels, z_dim 16, "vae_encoder"). The contract (2.2, amendment 18) places the whole spec on
the denoiser's profile: `config.vace_control_conditioning` {condition_component, z_dim, mask_channels,
items_per_pass} and `config.vace_layers`, the creator's list of control layers. A spec missing a key, or a bare flag,
is refused by name. Injection: the refusal removed from either engine -> RED."""
import json
import types

import pytest

import neurobrix.pytorch.core.runtime.resolution.vace_control_conditioning as CV
import neurobrix.core.runtime.resolution.vace_spec as SPEC
import neurobrix.triton.vace_control_conditioning as TV
from neurobrix.core.config.container_contract import ContractRefusal

FULL = {"condition_component": "enc", "z_dim": 48, "mask_channels": 16, "items_per_pass": 1}
LAYERS = [0, 5, 10, 15]


def _ctx(tmp_path, config):
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True)
    (comp / "profile.json").write_text(json.dumps({"config": config}))
    return types.SimpleNamespace(pkg=types.SimpleNamespace(manifest={"model_name": "m"}, cache_path=tmp_path))


@pytest.mark.parametrize("mod", [CV, TV], ids=["compiled", "triton"])
def test_a_full_spec_is_read_as_declared(mod, tmp_path):
    ctx = _ctx(tmp_path, {"vace_control_conditioning": dict(FULL), "vace_layers": LAYERS})
    assert mod.conditioning_spec(ctx, "transformer") == {**FULL, "vace_layers": LAYERS}


@pytest.mark.parametrize("mod", [CV, TV], ids=["compiled", "triton"])
@pytest.mark.parametrize("config,named", [
    ({"vace_control_conditioning": True, "vace_layers": LAYERS}, "'vace_control_conditioning' = True"),
    ({"vace_control_conditioning": {k: v for k, v in FULL.items() if k != "mask_channels"}, "vace_layers": LAYERS},
     "has no 'mask_channels'"),
    ({"vace_control_conditioning": dict(FULL)}, "has no 'vace_layers'"),
])
def test_an_incomplete_spec_is_refused_by_name(mod, tmp_path, config, named):
    with pytest.raises(ContractRefusal, match=named):
        mod.conditioning_spec(_ctx(tmp_path, config), "transformer")


@pytest.mark.parametrize("mod", [CV, TV], ids=["compiled", "triton"])
def test_no_declaration_is_inert(mod, tmp_path):
    assert mod.conditioning_spec(_ctx(tmp_path, {}), "transformer") is None


def test_a_component_without_its_profile_is_refused_by_name(tmp_path):
    with pytest.raises(ContractRefusal, match="profile.json does not exist"):
        SPEC.spec_of(tmp_path, "transformer", "m")


def test_both_engines_read_the_one_spec():
    assert CV.conditioning_spec is TV.conditioning_spec is SPEC.conditioning_spec
