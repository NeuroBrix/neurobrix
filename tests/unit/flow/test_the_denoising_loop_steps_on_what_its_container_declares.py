"""The denoising loop in both branches, the real handler and the real stepper over a toy denoiser
(`tests.unit.flow.denoising_loop`); every expected value is computed here in plain numpy.

What this file does if the code is wrong: the latents leave the loop in the dtype of the noise instead of the declared
`latents_dtype`; a denoiser that predicts a variance after its noise is stepped on both halves, on the wrong half, or a
width nobody declared is cut in silence; the wrong expert runs a step, the retired one keeps its weights, or two
denoisers are recognised by anything but the container's roles and boundary; a resumed render starts again from the
initial noise."""
import importlib

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.flow.denoising_loop import (
    BRANCHES, NEGATED, PLAIN, FLOW, Loop, dtype_of, flow_sigmas, model_t, numbers, put_under_the_triton_flows, tensor)
from tests.unit.scheduler.scheduler_configs import config

START = np.random.default_rng(3).standard_normal((1, 4, 2, 2)).astype(np.float32)


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", [request.param])
    put_under_the_triton_flows(monkeypatch)
    return request.param


def _half(name, latents, t):
    return {"output_0": latents * 0.5}


def _profile(conv=PLAIN, out_channels=4):
    return {**conv, "out_channels": out_channels, "latent_packing": None}


def _stepped(steps=4, factor=0.5, latent=START):
    latent, sigmas = latent.astype(np.float64), flow_sigmas(steps)
    for now, following in zip(sigmas, sigmas[1:]):
        latent = latent + factor * latent * (following - now)
    return latent


@pytest.mark.parametrize("conv", [NEGATED, PLAIN], ids=["negated", "plain"])
def test_each_step_feeds_the_declared_timestep_and_signs_the_declared_prediction(branch, tmp_path, conv):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=_profile(conv))
    got = loop.run()
    np.testing.assert_allclose([t for _, t, _ in loop.calls],
                               [model_t(1000.0 * s, conv) for s in flow_sigmas(4)[:-1]], atol=1e-6)
    np.testing.assert_allclose(numbers(got), _stepped(factor=0.5 * conv["output_sign"]), rtol=1e-5)


@pytest.mark.parametrize("noise, latents", [("float32", "bfloat16"), ("bfloat16", "float32"), ("float16", "float16")])
def test_the_latents_are_held_in_their_declared_dtype(branch, tmp_path, noise, latents):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START, noise), profile=_profile(),
                scheduler={**FLOW, "noise_dtype": noise, "latents_dtype": latents})
    got = loop.run()
    assert dtype_of(got) == latents and {held for _, _, held in loop.calls} == {latents}


@pytest.mark.parametrize("packed", [False, True])
def test_a_variance_predicted_after_the_noise_is_left_out(branch, tmp_path, packed):
    start = START.reshape(1, 4, 4).transpose(0, 2, 1) if packed else START
    axis = 2 if packed else 1

    def with_variance(name, latents, t):
        array = numbers(latents).astype(np.float32)
        return {"output_0": tensor(branch, np.concatenate([array * 0.5, array * 0.0 + 77.0], axis))}

    loop = Loop(branch, tmp_path, with_variance, start=tensor(branch, start), profile=_profile(out_channels=8))
    np.testing.assert_allclose(numbers(loop.run()), _stepped(latent=start), rtol=1e-5)


@pytest.mark.parametrize("declared, given", [(4, 8), (8, 4), (6, 6), (12, 12)])
def test_a_prediction_of_another_width_than_declared_is_refused(branch, tmp_path, declared, given):
    loop = Loop(branch, tmp_path, lambda *_: {"output_0": tensor(branch, np.ones((1, given, 2, 2), np.float32))},
                start=tensor(branch, START), profile=_profile(out_channels=declared))
    with pytest.raises(ContractRefusal, match=f"out_channels = {declared} and returns {given}"):
        loop.run()


def test_a_denoiser_that_does_not_declare_its_width_is_refused(branch, tmp_path):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=PLAIN)
    with pytest.raises(ContractRefusal, match="out_channels"):
        loop.run()


# the topology lists the low-noise expert first: its order says nothing
EXPERTS = {"b_low": "denoiser_low_noise", "a_high": "denoiser"}


def test_each_step_runs_the_expert_of_its_side_of_the_boundary(branch, tmp_path):
    above_the_boundary = round(float(flow_sigmas(4)[1]), 6)          # the second step falls just above it
    loop = Loop(branch, tmp_path, lambda name, x, t: {"output_0": x * (0.5 if name == "a_high" else -0.25)},
                start=tensor(branch, START), profile=_profile(), experts=EXPERTS,
                defaults={"boundary_ratio": above_the_boundary - 1e-6})
    got = loop.run()
    assert [name for name, _, _ in loop.calls] == ["a_high", "a_high", "b_low", "b_low"]
    assert loop.unloaded == ["a_high"]
    latent, sigmas = START.astype(np.float64), flow_sigmas(4)
    for i, factor in enumerate([0.5, 0.5, -0.25, -0.25]):
        latent = latent + factor * latent * (sigmas[i + 1] - sigmas[i])
    np.testing.assert_allclose(numbers(got), latent, rtol=1e-5)


def test_a_step_that_falls_on_the_boundary_is_the_high_noise_expert_s(branch, tmp_path):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=_profile(), experts=EXPERTS,
                defaults={"boundary_ratio": 0.75})                  # the third of the four timesteps is 750 exactly
    assert flow_sigmas(4)[2] == 0.75
    loop.run()
    assert [name for name, _, _ in loop.calls] == ["a_high", "a_high", "a_high", "b_low"]


@pytest.mark.parametrize("experts", [
    {"a": "denoiser", "b": "denoiser"}, {"a": "denoiser", "b": None}, {"a": "denoiser"}])
def test_a_boundary_without_its_two_roles_is_refused(branch, tmp_path, experts):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=_profile(), experts=experts,
                defaults={"boundary_ratio": 0.9})
    with pytest.raises(ContractRefusal, match="denoiser_low_noise"):
        loop.run()


def test_a_container_that_does_not_say_how_many_denoisers_it_has_is_refused(branch, tmp_path):
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=_profile())
    del loop.handler.ctx.pkg.defaults["boundary_ratio"]
    with pytest.raises(ContractRefusal, match="boundary_ratio"):
        loop.run()


class _Cut(Exception):
    pass


class _Checkpoint:
    """The render checkpoint's interface over memory: a run cut after `cut` steps, or the one that resumes it."""

    path = property(lambda self: self)

    def __init__(self, cut=None, saved=None):
        self.cut, self.saved, self.cleared = cut, saved, False

    def exists(self):
        return self.saved is not None

    def should_save(self, step, steps):
        return self.cut is not None and step + 1 == self.cut

    def save(self, step, latent, state):
        self.saved = (step + 1, latent, state)

    def load(self):
        return self.saved

    def clear(self):
        self.cleared = True


@pytest.mark.parametrize("name", ["FlowMatchEulerDiscreteScheduler", "UniPCMultistepScheduler",
                                  "DPMSolverMultistepScheduler"])
@pytest.mark.parametrize("latents", ["float32", "bfloat16"])
def test_a_resumed_render_ends_on_the_bits_of_the_uncut_one(branch, tmp_path, monkeypatch, name, latents):
    monkeypatch.setenv("NBX_RENDER_RESUME", "1")
    facts = config(name, noise_dtype=latents, latents_dtype=latents)

    def made(predict=_half, start=START):
        return Loop(branch, tmp_path, predict, start=tensor(branch, start, latents), profile=_profile(),
                    scheduler=facts, steps=6)

    whole = numbers(made().run())
    cut = made()
    cut.checkpoint = _Checkpoint(cut=3)

    def stops(name, x, t):
        if len(cut.calls) == 4:
            raise _Cut
        return _half(name, x, t)

    cut.predict = stops
    with pytest.raises(_Cut):
        cut.run()
    resumed = made(start=START * 0.0 + 9.0)                         # its own noise must play no part
    resumed.checkpoint = _Checkpoint(saved=cut.checkpoint.saved)
    np.testing.assert_array_equal(numbers(resumed.run()), whole)
    assert len(resumed.calls) == 3 and resumed.checkpoint.cleared


def test_a_solver_that_draws_at_each_step_saves_no_resume_point(branch, tmp_path):
    """Its next draw is a value of the run's one stream, which a resumed process would start again from the seed."""
    loop = Loop(branch, tmp_path, _half, start=tensor(branch, START), profile=_profile(),
                scheduler=config("CogVideoXDPMScheduler"), steps=6)
    loop.checkpoint = _Checkpoint(cut=3)
    saved = []
    loop.checkpoint.save = lambda *point: saved.append(point)
    run_stream = importlib.import_module("neurobrix.pytorch.run_stream" if branch == "pytorch" else "nbxtensor.random")
    run_stream.set_run_seed(3)
    try:
        loop.run()
    finally:
        run_stream.set_run_seed(None)
    assert len(loop.calls) == 6 and not saved


@pytest.mark.parametrize("conv", [NEGATED, PLAIN], ids=["negated", "plain"])
def test_a_list_batched_denoiser_is_fed_its_slots(branch, tmp_path, conv):
    names = ["x.0", "x.1", "cap_feats.0", "cap_feats.1", "t"]
    shapes = [[4, 1, 2, 2]] * 2 + [[3, 8]] * 2 + [[2]]
    dag = {"tensors": {**{f"input::{n}": {"input_name": n, "shape": s} for n, s in zip(names, shapes)},
                       "o0": {"output_name": "output_0", "shape": shapes[0]},
                       "o1": {"output_name": "output_1", "shape": shapes[0]}},
           "input_tensor_ids": [f"input::{n}" for n in names], "output_tensor_ids": ["o0", "o1"]}
    caption, mask = np.arange(48, dtype=np.float32).reshape(1, 6, 8), np.array([[1, 1, 1, 0, 0, 0]])
    fed = []

    def predict(name, latents, t):
        fed.append((tuple(latents.shape), numbers(t).tolist(),
                    numbers(loop.resolver.resolved["transformer.cap_feats.0"]).tolist()))
        return {"output_0": latents * 2.0, "output_1": latents * 2.0}

    loop = Loop(branch, tmp_path, predict, start=tensor(branch, START), profile=_profile(conv), dag=dag,
                resolved={"text_encoder.last_hidden_state": tensor(branch, caption),
                          "global.attention_mask": tensor(branch, mask, "int64")})
    topology = loop.handler.ctx.pkg.topology
    topology["components"]["text_encoder"] = {"type": "neural", "interface": {"outputs": ["last_hidden_state"]}}
    topology["flow"]["pre_loop"] = ["text_encoder"]
    np.testing.assert_allclose(numbers(loop.run()), _stepped(factor=2.0 * conv["output_sign"]), rtol=1e-5)
    for (shape, t, caps), sigma in zip(fed, flow_sigmas(4)):
        assert shape == (4, 1, 2, 2) and caps == caption[0, :3].tolist()
        np.testing.assert_allclose(t, [model_t(1000.0 * sigma, conv)] * 2, atol=1e-6)
    assert len(fed) == 4
