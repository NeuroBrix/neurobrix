"""A denoiser steps by the convention it declares (contract 2.2): the scheduler's raw timestep in
[0, num_train_timesteps] becomes its input by `timestep_scale` and `timestep_convention`, its prediction is signed by
`output_sign`, its guidance passes combine by `cfg_formula`. One brick for both branches
(`core.runtime.resolution.denoiser_step`).

What it replaces, each a guess the engine made: a timestep scale of 1.0 unless the topology attributes said
otherwise, num_train_timesteps for a video flow-matching denoiser unless a scalar near 1000 multiplied a 'timestep'
tensor in its graph, a NextDiT inversion and negated velocity inferred from a list-batched graph and the scheduler's
class, a 'standard' guidance formula by default, the timestep in the dtype the card computes in.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution import denoiser_step as DS

FLUX = {"timestep_dtype": "float32", "timestep_scale": 0.001, "timestep_convention": "identity", "output_sign": 1,
        "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant"}
ZIMAGE = {"timestep_dtype": "float32", "timestep_scale": 1.0, "timestep_convention": "one_minus_t_over_1000", "output_sign": -1,
          "cfg_formula": "pos_plus_scale_diff", "guidance_schedule": "constant"}


def _container(tmp_path, config, component="transformer"):
    d = tmp_path / "components" / component
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.json").write_text(json.dumps({"config": config}))
    return tmp_path


@pytest.mark.parametrize("config", [FLUX, ZIMAGE])
def test_the_convention_is_read_as_declared(tmp_path, config):
    assert DS.denoiser_step_convention(_container(tmp_path, config), "transformer") == config


@pytest.mark.parametrize("key", ["timestep_dtype", "timestep_scale", "timestep_convention", "output_sign", "cfg_formula",
                                 "guidance_schedule"])
def test_each_missing_key_is_refused_by_name(tmp_path, key):
    config = {k: v for k, v in FLUX.items() if k != key}
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        DS.denoiser_step_convention(_container(tmp_path, config), "transformer")


@pytest.mark.parametrize("override, named", [
    ({"timestep_convention": "one_minus_sigma"}, "timestep_convention"),
    ({"timestep_dtype": "double"}, "timestep_dtype"),
    ({"output_sign": 0}, "output_sign"),
    ({"output_sign": True}, "output_sign"),
    ({"cfg_formula": "standard"}, "cfg_formula"),
    ({"guidance_schedule": "cosine"}, "guidance_schedule"),
    ({"timestep_scale": 0.0}, "positive multiplier"),
    ({"timestep_scale": -1.0}, "positive multiplier"),
    ({"timestep_scale": "1000"}, "timestep_scale"),
])
def test_a_value_outside_the_contract_is_refused_by_name(tmp_path, override, named):
    with pytest.raises(ContractRefusal, match=named):
        DS.denoiser_step_convention(_container(tmp_path, {**FLUX, **override}), "transformer")


def test_one_minus_t_over_1000_requires_the_unit_scale(tmp_path):
    with pytest.raises(ContractRefusal, match="requires 1.0"):
        DS.denoiser_step_convention(_container(tmp_path, {**ZIMAGE, "timestep_scale": 0.001}), "transformer")


def test_a_component_without_its_profile_or_container_is_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="profile.json"):
        DS.denoiser_step_convention(tmp_path, "transformer")
    with pytest.raises(ContractRefusal, match="no container"):
        DS.denoiser_step_convention(None, "transformer")


def test_the_model_timestep_is_the_declared_arithmetic_on_the_raw_timestep():
    for raw, convention, fed in ((750.0, FLUX, 0.75),                             # Flux: timestep / 1000
                                 (750.0, ZIMAGE, 0.25),                           # Z-Image: (1000 - t) / 1000
                                 (750.0, {**FLUX, "timestep_scale": 1.0}, 750.0)):
        value, dtype = DS.model_timestep(raw, convention)
        assert value == pytest.approx(fed) and dtype == "float32"


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("convention", [FLUX, ZIMAGE], ids=["scaled", "inverted"])
def test_the_model_timestep_is_scaled_in_the_creator_s_dtype_as_torch_does(dtype, convention):
    torch = pytest.importorskip("torch")
    raw = torch.linspace(0, 1000, 997)
    cast = raw.to(getattr(torch, dtype))
    want = (1000 - cast) / 1000 if convention is ZIMAGE else cast / 1000          # Flux: `timestep / 1000`
    got = [DS.model_timestep(float(t), {**convention, "timestep_dtype": dtype}) for t in raw]
    assert [value for value, _ in got] == want.double().tolist() and {fed for _, fed in got} == {"float32"}


def test_an_integer_timestep_is_fed_as_one_unless_the_creator_divides_it():
    whole = {**FLUX, "timestep_dtype": "int64", "timestep_scale": 1.0}
    assert DS.model_timestep(937.5, whole) == (937.0, "int64")
    value, dtype = DS.model_timestep(937.5, {**whole, "timestep_scale": 0.001})
    assert value == pytest.approx(0.937) and dtype == "float32"
    value, dtype = DS.model_timestep(937.5, {**ZIMAGE, "timestep_dtype": "int64"})
    assert value == pytest.approx(0.063) and dtype == "float32"


@pytest.mark.parametrize("dtype, raw, fed", [
    ("bfloat16", 999.0, 1000.0), ("bfloat16", 998.0, 1000.0), ("bfloat16", 994.0, 992.0), ("bfloat16", 251.0, 251.0),
    ("bfloat16", 499.0, 500.0), ("bfloat16", 497.0, 496.0), ("bfloat16", 0.0, 0.0),
    ("float16", 999.7, 999.5), ("float32", 0.1, float(np.float32(0.1))), ("int64", 999.7, 999.0)])
def test_a_timestep_is_the_creator_s_cast_whatever_the_card_computes_in(dtype, raw, fed):
    assert DS.timestep_in(dtype, raw) == fed


def test_the_timestep_s_cast_is_torch_s():
    torch = pytest.importorskip("torch")
    raw = torch.cat([torch.arange(0, 1001, dtype=torch.float32), torch.linspace(0, 1000, 997)])
    for name in DS.TIMESTEP_DTYPES:
        want = raw.to(getattr(torch, name)).double().tolist()
        assert [DS.timestep_in(name, float(t)) for t in raw] == want, name


def test_the_prediction_is_signed_as_declared():
    v = np.array([1.0, -2.5])
    np.testing.assert_array_equal(DS.signed_prediction(v, FLUX), v)
    np.testing.assert_array_equal(DS.signed_prediction(v, ZIMAGE), -v)


def test_the_loop_reads_the_convention_from_the_denoiser_s_profile(tmp_path):
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    steps = IterativeSteps.__new__(IterativeSteps)
    steps.ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=_container(tmp_path, FLUX), topology={}))
    (value, dtype), list_spec, conv = steps._step_timestep_and_convention("transformer", 250.0)
    assert (value, dtype, list_spec, conv) == (pytest.approx(0.25), "float32", None, FLUX)


def test_the_vae_decodes_the_latents_scaled_and_shifted_as_declared():
    """The unified image leg hands the VAE `latents / scaling_factor + shift_factor`, the shift only when declared."""
    from neurobrix.core.flow.image_gen import decoded_latents
    z = np.array([0.5, -1.0])
    np.testing.assert_allclose(decoded_latents(z, {"scaling_factor": 0.5, "shift_factor": 0.25}), [1.25, -1.75])
    np.testing.assert_allclose(decoded_latents(z, {"scaling_factor": 0.5, "shift_factor": None}), [1.0, -2.0])


def test_no_engine_file_guesses_a_step_convention():
    from pathlib import Path
    src = Path(DS.__file__).resolve().parents[3]
    for rel in ("pytorch/core/flow/iterative_process.py", "triton/flow/iterative_process.py",
                "core/flow/iterative_steps.py", "core/runtime/resolution/list_batched_denoiser.py",
                "pytorch/core/flow/image_gen.py", "triton/flow/image_gen.py"):
        text = (src / rel).read_text(encoding="utf-8")
        for guess in ("_get_component_timestep_scale", "_graph_scales_timestep_internally", "flow_step_convention",
                      "invert_model_timestep", "velocity_sign", '"timestep_scale"'):
            assert guess not in text, (rel, guess)
