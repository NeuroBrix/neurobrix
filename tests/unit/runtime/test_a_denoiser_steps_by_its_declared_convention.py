"""A denoiser steps by the convention it declares (contract 2.2): the scheduler's raw timestep in
[0, num_train_timesteps] becomes its input by `timestep_scale` and `timestep_convention`, its prediction is signed by
`output_sign`, its guidance passes combine by `cfg_formula`. One brick for both branches
(`core.runtime.resolution.denoiser_step`).

What it replaces, each a guess the engine made: a timestep scale of 1.0 unless the topology attributes said
otherwise, num_train_timesteps for a video flow-matching denoiser unless a scalar near 1000 multiplied a 'timestep'
tensor in its graph, a NextDiT inversion and negated velocity inferred from a list-batched graph and the scheduler's
class, a 'standard' guidance formula by default. A flow-matching scheduler emitted sigma in [0, 1] as its timestep;
it now emits sigma * num_train_timesteps and steps on sigma, as every other scheduler emits its raw timestep.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution import denoiser_step as DS

FLUX = {"timestep_scale": 0.001, "timestep_convention": "identity", "output_sign": 1,
        "cfg_formula": "uncond_plus_scale_diff"}
ZIMAGE = {"timestep_scale": 1.0, "timestep_convention": "one_minus_t_over_1000", "output_sign": -1,
          "cfg_formula": "pos_plus_scale_diff"}


def _container(tmp_path, config, component="transformer"):
    d = tmp_path / "components" / component
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.json").write_text(json.dumps({"config": config}))
    return tmp_path


@pytest.mark.parametrize("config", [FLUX, ZIMAGE])
def test_the_convention_is_read_as_declared(tmp_path, config):
    assert DS.denoiser_step_convention(_container(tmp_path, config), "transformer") == config


@pytest.mark.parametrize("key", ["timestep_scale", "timestep_convention", "output_sign", "cfg_formula"])
def test_each_missing_key_is_refused_by_name(tmp_path, key):
    config = {k: v for k, v in FLUX.items() if k != key}
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        DS.denoiser_step_convention(_container(tmp_path, config), "transformer")


@pytest.mark.parametrize("override, named", [
    ({"timestep_convention": "one_minus_sigma"}, "timestep_convention"),
    ({"output_sign": 0}, "output_sign"),
    ({"output_sign": True}, "output_sign"),
    ({"cfg_formula": "standard"}, "cfg_formula"),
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
    assert DS.model_timestep(750.0, FLUX) == pytest.approx(0.75)                 # Flux: timestep / 1000
    assert DS.model_timestep(750.0, ZIMAGE) == pytest.approx(0.25)               # Z-Image: (1000 - t) / 1000
    assert DS.model_timestep(750.0, {**FLUX, "timestep_scale": 1.0}) == 750.0    # the raw t as it is
    t = np.array([1000.0, 500.0], dtype=np.float32)
    np.testing.assert_allclose(DS.model_timestep(t, ZIMAGE), [0.0, 0.5])
    np.testing.assert_allclose(DS.model_timestep(t, FLUX), [1.0, 0.5])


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


def test_the_timestep_s_dtype_is_declared_or_refused_by_name(tmp_path):
    assert DS.declared_timestep_dtype(_container(tmp_path, {"timestep_dtype": "bfloat16"}), "transformer") == "bfloat16"
    with pytest.raises(ContractRefusal, match="has no 'timestep_dtype'"):
        DS.declared_timestep_dtype(_container(tmp_path, FLUX), "transformer")
    with pytest.raises(ContractRefusal, match="timestep_dtype"):
        DS.declared_timestep_dtype(_container(tmp_path, {"timestep_dtype": "double"}), "transformer")


def test_the_prediction_is_signed_as_declared():
    v = np.array([1.0, -2.5])
    np.testing.assert_array_equal(DS.signed_prediction(v, FLUX), v)
    np.testing.assert_array_equal(DS.signed_prediction(v, ZIMAGE), -v)


def test_the_loop_reads_the_convention_from_the_denoiser_s_profile(tmp_path):
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    steps = IterativeSteps.__new__(IterativeSteps)
    steps.ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=_container(tmp_path, FLUX), topology={}))
    t_model, list_spec, conv = steps._step_timestep_and_convention("transformer", 250.0)
    assert (t_model, list_spec, conv) == (pytest.approx(0.25), None, FLUX)


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_a_flow_scheduler_emits_the_raw_timestep_and_steps_on_sigma(side):
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import FlowEulerScheduler as S
    else:
        from neurobrix.triton.scheduler.flow_euler import TritonFlowEulerScheduler as S
    s = S({"num_train_timesteps": 1000, "shift": 1.0})
    s.set_timesteps(4)
    sigmas = np.asarray(s.sigmas.tolist() if hasattr(s.sigmas, "tolist") else s.sigmas, dtype=np.float64)
    np.testing.assert_allclose(sigmas, [1.0, 0.75, 0.5, 0.25])
    raw = [float(t.item()) if hasattr(t, "item") else float(t) for t in s.timesteps]
    np.testing.assert_allclose(raw, [1000.0, 750.0, 500.0, 250.0])
    if side == "pytorch":
        x = torch.zeros(1)
        out = s.step(torch.ones(1), s.timesteps[0], x)["prev_sample"]
        assert float(out) == pytest.approx(-0.25)                                 # dt = sigma_1 - sigma_0
    else:
        from nbxtensor import Tensor
        x = Tensor.from_numpy(np.zeros(1, dtype=np.float32))
        out = s.step(Tensor.from_numpy(np.ones(1, dtype=np.float32)), s.timesteps[0], x)["prev_sample"]
        assert float(out.numpy()[0]) == pytest.approx(-0.25)


def test_the_triton_scheduler_s_raw_timesteps_are_its_sigmas_times_the_train_steps_card_less(monkeypatch):
    """The Triton twin's schedule arithmetic without a card: its exposed timesteps are only wrapped as tensors, so the
    wrapping is replaced by the plain number and the raw values are read."""
    import neurobrix.triton.scheduler.flow_euler as FE
    monkeypatch.setattr(FE, "Tensor", SimpleNamespace(from_numpy=lambda a: float(a[0])))
    s = FE.TritonFlowEulerScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    s.set_timesteps(4)
    np.testing.assert_allclose(np.asarray(s.sigmas, dtype=np.float64), [1.0, 0.75, 0.5, 0.25])
    np.testing.assert_allclose(s.timesteps, [1000.0, 750.0, 500.0, 250.0])


@pytest.mark.parametrize("side", ["pytorch", "triton"])
@pytest.mark.parametrize("inverted, terminal", [(False, 0.0), (True, 1.0)], ids=["flow", "inverted flow"])
def test_every_step_advances_by_its_own_two_sigmas_card_less(monkeypatch, inverted, terminal, side):
    """The whole trajectory of both twins without a card: every step moves the latent by the difference of two
    consecutive sigmas, the last one to the terminal sigma. A shifted schedule gives each step its own width, so a step
    taken at another index, or on the raw timesteps, moves the latent by another amount. The Triton step reads its
    latent and its prediction through their operators alone, so numpy arrays stand for them."""
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import FlowEulerScheduler as S
        up = lambda a: torch.tensor(a, dtype=torch.float64)
    else:
        import neurobrix.triton.scheduler.flow_euler as FE
        monkeypatch.setattr(FE, "Tensor", SimpleNamespace(from_numpy=lambda a: float(a[0])))
        S, up = FE.TritonFlowEulerScheduler, np.array
    s = S({"num_train_timesteps": 1000, "shift": 3.0, "invert_sigmas": inverted})
    s.set_timesteps(4)
    base = np.linspace(1.0, 0.0, 5)[:-1]
    sigmas = 3.0 * base / (1.0 + 2.0 * base)
    widths = np.diff(np.append(1.0 - sigmas if inverted else sigmas, terminal))
    assert len({round(float(w), 4) for w in widths}) == 4
    latent = np.array([2.0, -1.0])
    for i, t in enumerate(s.timesteps):
        velocity = np.array([1.0, -3.0]) * (i + 1)
        moved = np.asarray(s.step(up(velocity), t, up(latent))["prev_sample"])
        np.testing.assert_allclose(moved, latent + velocity * widths[i], rtol=1e-5)
        latent = moved
    assert s._step_index == 4


def test_the_rectified_flow_step_advances_by_its_own_two_sigmas():
    """Its schedule is even, so each step moves the latent by the same width; a step that reads the first sigma every
    time, or the raw timesteps, moves it by more."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import RectifiedFlowScheduler
    s = RectifiedFlowScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    s.set_timesteps(4)
    np.testing.assert_allclose(s.timesteps.tolist(), [1000.0, 750.0, 500.0, 250.0])
    latent = torch.zeros(1, dtype=torch.float64)
    for i, t in enumerate(s.timesteps):
        moved = s.step(torch.full((1,), float(i + 1), dtype=torch.float64), t, latent)["prev_sample"]
        assert float(moved - latent) == pytest.approx(-0.25 * (i + 1))
        latent = moved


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
