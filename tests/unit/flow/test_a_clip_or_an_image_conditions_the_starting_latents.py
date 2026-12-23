"""img2img and v2v: the loop starts from the encoded image or clip, normalised by the VAE's declared statistics and noised
to the step `strength` starts from, in both branches (`latent_conditioning`), through the real stepper of each solver.

What this file does if the code is wrong: the noise is blended by another sigma than the one the first step reads, or
the steps before `strength` still run; the clip's axes, batch or statistics are taken otherwise than declared; an
ambiguous layout, a shape that does not fit, a missing encoder output is served."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.latent_conditioning import strength_start_step
from neurobrix.core.runtime.resolution.latent_statistics import LatentScale
from tests.unit.flow.denoising_loop import BRANCHES, FLOW, numbers, put_under_the_triton_flows, stepper, tensor
from tests.unit.run_draws import Stream, unarmed  # noqa: F401
from tests.unit.scheduler.scheduler_configs import CONFIGS, config

SCALED = LatentScale(channels=4, scale=0.5, shift=0.25, mean=None, std=None)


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
                     tensor(branch, np.asarray(noise, dtype=np.float32)), scheduler,
                     strength_start_step(len(scheduler.timesteps), strength)[0], spec)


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
                     SCALED._replace(scale=1.0, shift=None))
    np.testing.assert_allclose(numbers(got), 0.25 * 2.0 + 0.75 * -1.0, rtol=1e-6)


def test_the_channels_are_normalised_by_their_declared_statistics(branch):
    clean = np.stack([np.full((2, 2), 3.0), np.full((2, 2), 9.0)])[None]
    spec = LatentScale(2, 1.0, None, [1.0, 5.0], [2.0, 8.0])
    scheduler = _scheduler(branch, {**FLOW, "shift": 1.0}, steps=4)
    got = numbers(_condition(branch, clean, np.zeros((1, 2, 2, 2)), scheduler, 0.5, spec))
    np.testing.assert_allclose(got[0, :, 0, 0], [1.0 * 0.5, 0.5 * 0.5], rtol=1e-6)


def test_a_clip_given_frames_first_is_put_channels_first(branch):
    clean = np.arange(2 * 5 * 16 * 4, dtype=np.float32).reshape(2, 5, 16, 2, 2)
    spec = LatentScale(16, 1.0, None, None, None)
    scheduler = _scheduler(branch, {**FLOW, "shift": 1.0}, steps=6)
    got = numbers(_condition(branch, clean, np.zeros((1, 16, 5, 2, 2)), scheduler, 0.5, spec))
    np.testing.assert_allclose(got, clean[:1].transpose(0, 2, 1, 3, 4) * 0.5, rtol=1e-6)


def test_a_clip_with_as_many_frames_as_channels_is_refused(branch):
    clean, noise = np.zeros((1, 4, 4, 2, 2)), np.ones((1, 4, 4, 2, 2))
    with pytest.raises(RuntimeError, match="as many frames as its 4 channels"):
        _condition(branch, clean, noise, _scheduler(branch), 0.5, SCALED)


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
        modules={},
        variable_resolver=SimpleNamespace(
            resolved={}, get=lambda k, default=None: "img2img" if k == "global.mode" else default),
        pkg=SimpleNamespace(topology={"flow": {}, "components": {"vae_encoder": {}}}, manifest={"model_name": "m"}, defaults={}, cache_path=None))
    with pytest.raises(RuntimeError, match="requires a resolved vae_encoder latent"):
        handler._maybe_condition_vae_latents(tensor(branch, np.ones((1, 4, 2, 2), np.float32)), "global.latents",
                                             _scheduler(branch), 4)


def test_a_run_reads_its_encoder_s_facts_and_the_latent_it_gave(branch, tmp_path):
    """The encoder whose graph scales already (`scaling_applied_by`) is not scaled again; the decoder's facts are not
    read in its place."""
    if branch == "triton":
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
    else:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    facts = {"scaling_factor": 0.5, "shift_factor": None, "latent_channels": 4, "vae_scale_factor": 8,
             "latents_mean": None, "latents_std": None}
    for name, by in (("vae", "engine"), ("vae_encoder", "graph")):
        (tmp_path / "components" / name).mkdir(parents=True)
        (tmp_path / "components" / name / "profile.json").write_text(json.dumps({"config": {**facts, "scaling_applied_by": by}}))
    held = {"vae_encoder.output_0": tensor(branch, np.full((1, 4, 2, 2), 2.0, np.float32))}
    asked = {"global.mode": "img2img", "global.strength": 0.75}
    handler = object.__new__(Handler)
    handler.ctx = SimpleNamespace(
        modules={},
        variable_resolver=SimpleNamespace(resolved=held, set=held.__setitem__, get=lambda k, default=None: asked.get(k, default)),
        pkg=SimpleNamespace(topology={"flow": {}, "components": {"vae_encoder": {}}}, manifest={"model_name": "m"}, defaults={}, cache_path=tmp_path))
    state, left = handler._maybe_condition_vae_latents(tensor(branch, np.full((1, 4, 2, 2), -1.0, np.float32)),
                                                       "global.latents", _scheduler(branch, {**FLOW, "shift": 1.0}, 8), 8)
    np.testing.assert_allclose(numbers(state), 0.25 * 2.0 + 0.75 * -1.0, rtol=1e-6)
    assert left == 6 and held["global.latents"] is state
    del asked["global.strength"]
    handler.ctx.pkg.defaults = {"strength": None}
    with pytest.raises(RuntimeError, match="given no strength"):
        handler._maybe_condition_vae_latents(state, "global.latents", _scheduler(branch, {**FLOW, "shift": 1.0}, 8), 8)


def test_a_strength_of_nothing_starts_nowhere():
    from neurobrix.core.flow.latent_conditioning import strength_start_step
    assert strength_start_step(10, 0.5) == (5, 5)
    with pytest.raises((ValueError, RuntimeError), match="strength"):
        strength_start_step(10, 0.0)
