"""img2img and v2v: the loop starts from the encoded image or clip, normalised by the VAE's declared statistics and noised
to the step `strength` starts from, in both branches (`latent_conditioning`), through the real stepper of each solver.

What this file does if the code is wrong: the noise is blended by another sigma than the one the first step reads, or
the steps before `strength` still run; the clip's axes, batch or statistics are taken otherwise than declared; an
ambiguous layout, a shape that does not fit, a missing encoder output is served."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.flow.denoising_loop import BRANCHES, FLOW, numbers, put_under_the_triton_flows, stepper, tensor
from tests.unit.run_draws import Stream, unarmed  # noqa: F401
from tests.unit.scheduler.scheduler_configs import CONFIGS, config

SCALED = {"mode": "scale_shift", "scaling_factor": 0.5, "shift_factor": 0.25, "latent_channels": 4}


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch, unarmed):  # noqa: F811
    put_under_the_triton_flows(monkeypatch)
    Stream(request.param).arm(0)
    return request.param


def _condition(branch, clean, noise, scheduler, strength, spec):
    if branch == "triton":
        from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder as condition
    else:
        from neurobrix.pytorch.core.flow.latent_conditioning import condition_latents_from_vae_encoder as condition
    return condition(tensor(branch, np.asarray(clean, dtype=np.float32)),
                     tensor(branch, np.asarray(noise, dtype=np.float32)), scheduler, strength, vae_spec=spec)


def _scheduler(branch, facts=FLOW, steps=10):
    made = stepper(branch, facts)
    made.set_timesteps(steps)
    return made


@pytest.mark.parametrize("name", [n for n in CONFIGS if not n.startswith("CogVideoX")])
def test_the_clean_latents_are_noised_to_the_step_the_run_starts_from(branch, name):
    scheduler = _scheduler(branch, config(name))
    kept_from = list(scheduler.timesteps)[4:]
    noise = np.full((1, 4, 2, 2), -1.0)
    got = _condition(branch, np.full((1, 4, 2, 2), 2.0), noise, scheduler, 0.6, SCALED)
    assert list(scheduler.timesteps) == kept_from
    clean, noised = scheduler.noise_blend()
    np.testing.assert_allclose(numbers(got), (2.0 - 0.25) * 0.5 * clean - noised, rtol=1e-5)
    assert scheduler.step(tensor(branch, noise.astype(np.float32)), got).shape == got.shape


def test_a_flow_model_starts_on_the_line_between_its_image_and_its_noise(branch):
    scheduler = _scheduler(branch, {**FLOW, "shift": 1.0}, steps=8)
    got = _condition(branch, np.full((1, 4, 2, 2), 2.0), np.full((1, 4, 2, 2), -1.0), scheduler, 0.75,
                     {**SCALED, "shift_factor": 0.0, "scaling_factor": 1.0})
    np.testing.assert_allclose(numbers(got), 0.25 * 2.0 + 0.75 * -1.0, rtol=1e-6)


def test_the_channels_are_normalised_by_their_declared_statistics(branch):
    clean = np.stack([np.full((2, 2), 3.0), np.full((2, 2), 9.0)])[None]
    spec = {"mode": "channel_stats", "latents_mean": [1.0, 5.0], "latents_std": [2.0, 8.0], "latent_channels": 2}
    scheduler = _scheduler(branch, {**FLOW, "shift": 1.0}, steps=4)
    got = numbers(_condition(branch, clean, np.zeros((1, 2, 2, 2)), scheduler, 0.5, spec))
    np.testing.assert_allclose(got[0, :, 0, 0], [1.0 * 0.5, 0.5 * 0.5], rtol=1e-6)


def test_a_clip_given_frames_first_is_put_channels_first(branch):
    clean = np.arange(2 * 5 * 16 * 4, dtype=np.float32).reshape(2, 5, 16, 2, 2)
    spec = {"mode": "scale_shift", "scaling_factor": 1.0, "shift_factor": 0.0, "latent_channels": 16}
    scheduler = _scheduler(branch, {**FLOW, "shift": 1.0}, steps=6)
    got = numbers(_condition(branch, clean, np.zeros((1, 16, 5, 2, 2)), scheduler, 0.5, spec))
    np.testing.assert_allclose(got, clean[:1].transpose(0, 2, 1, 3, 4) * 0.5, rtol=1e-6)


def test_a_clip_with_as_many_frames_as_channels_says_which_comes_first(branch):
    clean, noise = np.zeros((1, 4, 4, 2, 2)), np.ones((1, 4, 4, 2, 2))
    with pytest.raises(RuntimeError, match="ambiguous 5D"):
        _condition(branch, clean, noise, _scheduler(branch), 0.5, SCALED)
    got = _condition(branch, clean, noise, _scheduler(branch), 0.5, {**SCALED, "output_layout": "channels_first"})
    assert tuple(got.shape) == noise.shape


def test_latents_of_another_shape_are_refused(branch):
    noise = np.ones((1, 4, 4, 4))
    with pytest.raises(RuntimeError, match="does not match"):
        _condition(branch, np.zeros((1, 4, 8, 8)), noise, _scheduler(branch), 0.5, SCALED)


def test_a_mode_that_starts_from_an_image_refuses_a_run_without_its_latent(branch):
    if branch == "triton":
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
    else:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    handler = object.__new__(Handler)
    handler.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(
            resolved={}, get=lambda k, default=None: "img2img" if k == "global.mode" else default),
        pkg=SimpleNamespace(topology={"components": {"vae_encoder": {}}}, manifest={}, defaults={}, cache_path=None))
    with pytest.raises(RuntimeError, match="requires a resolved vae_encoder latent"):
        handler._maybe_condition_vae_latents(tensor(branch, np.ones((1, 4, 2, 2), np.float32)), "global.latents",
                                             _scheduler(branch), 4)
