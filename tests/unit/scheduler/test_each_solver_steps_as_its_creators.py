"""Every solver the containers declare steps as its creator's class does: the same timesteps, the same first latents'
scale and, from the same latents and the same predictions, the same latents after every step. The reference is
diffusers' own class, run on the CPU; the engine imports none of it.

The noise of a stochastic solver is the run's stream on one side and the creator's one generator, seeded alike, on the
other: a class that draws once more or once less than its creator's parts from it at the next step (CogVideoX's DPM
draws twice a step from the second on and keeps the second draw alone).

The Triton stepper then takes every one of these runs again, on a numpy stand-in for its tensor, and gives the PyTorch
stepper's latents."""
import numpy as np
import pytest
import torch

import diffusers  # no skip without it: this comparison is the proof (the `dev` extra installs it)
from diffusers.schedulers.scheduling_dpm_cogvideox import CogVideoXDPMScheduler

from nbxtensor import random as triton_stream  # noqa: E402

from neurobrix.pytorch import run_stream  # noqa: E402
from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory  # noqa: E402
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory  # noqa: E402
from tests.unit.host_tensor import HostTensor, put_under_the_triton_stepper  # noqa: E402
from tests.unit.run_draws import assert_the_library_s_draw  # noqa: E402
from tests.unit.scheduler.scheduler_configs import config  # noqa: E402

SHAPE = (1, 4, 6, 6)
#: facts of the container that are no argument of the creator's class
OURS = {"_class_name", "scheduler_state_dtype", "noise_dtype", "latents_dtype", "eta"}


@pytest.fixture(autouse=True)
def _streams(monkeypatch):
    monkeypatch.delenv("NBX_FORCE_RAND_SEED", raising=False)
    put_under_the_triton_stepper(monkeypatch)
    yield
    run_stream.set_run_seed(None)
    triton_stream.set_run_seed(None)


def _creator(cfg):
    name = cfg["_class_name"]
    cls = CogVideoXDPMScheduler if name == "CogVideoXDPMScheduler" else getattr(diffusers, name)
    known = cls.__init__.__wrapped__.__code__.co_varnames
    return cls(**{k: v for k, v in cfg.items() if k in known and k not in OURS})


def _prediction(step, shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(900 + step))


def _creator_step(theirs, cfg, i, t, out, latents, old, noise):
    """One step of the creator's class: (its latents, what CogVideoX's DPM keeps for the next)."""
    if isinstance(theirs, CogVideoXDPMScheduler):
        back = theirs.timesteps[i - 1] if i else None
        return theirs.step(out, old, t, back, latents, generator=noise, return_dict=False)
    if cfg["_class_name"] in ("UniPCMultistepScheduler", "CogVideoXDDIMScheduler"):
        return theirs.step(out, t, latents, return_dict=False)[0], None
    if cfg["_class_name"] == "DDIMScheduler":
        return theirs.step(out, t, latents, eta=cfg["eta"], generator=noise, return_dict=False)[0], None
    return theirs.step(out, t, latents, generator=noise, return_dict=False)[0], None


def _compare(cfg, steps, tol=2e-4, ready=None, **length):
    """`ready(theirs, steps)` draws the creator's schedule when it takes more than a step count."""
    ours, theirs, twin = SchedulerFactory.create(cfg, "toy"), _creator(cfg), TritonSchedulerFactory.create(cfg, "toy")
    ours.set_timesteps(steps, **length)
    twin.set_timesteps(steps, **length)
    (ready or type(theirs).set_timesteps)(theirs, steps)
    assert twin.timesteps == ours.timesteps
    assert np.allclose(ours.timesteps, theirs.timesteps.numpy(), rtol=0, atol=1e-3)
    if hasattr(theirs, "init_noise_sigma"):
        assert ours.init_noise_sigma == pytest.approx(float(theirs.init_noise_sigma), rel=1e-5)
    start = torch.randn(SHAPE, generator=torch.Generator().manual_seed(7)) * ours.init_noise_sigma
    a, b, c, old = start, start.clone(), HostTensor(start.numpy()), None
    noise = torch.Generator().manual_seed(3)
    run_stream.set_run_seed(3)
    triton_stream.set_run_seed(3)
    for i, t in enumerate(theirs.timesteps):
        if hasattr(theirs, "scale_model_input"):
            assert torch.allclose(ours.scale_model_input(a), theirs.scale_model_input(b, t), rtol=1e-4, atol=1e-4)
        assert np.array_equal(ours.scale_model_input(a).numpy(), twin.scale_model_input(HostTensor(a.numpy())).numpy())
        out = _prediction(i, SHAPE)
        mine, its = out.clone(), HostTensor(out.numpy().copy())
        a, c = ours.step(mine, a), twin.step(its, c)
        mine.fill_(float("nan"))                                        # the denoiser's next run writes over its output
        its.array[...] = np.nan
        b, old = _creator_step(theirs, cfg, i, t, out, b, old, noise)
        scale = max(1.0, float(b.abs().max()))
        assert float((a - b).abs().max()) <= tol * scale, (i, float((a - b).abs().max()), scale)
        assert float(np.abs(a.numpy() - c.numpy()).max()) <= 1e-5 * scale, i
    after = torch.randn(16, generator=noise)                                                    # as many draws
    assert torch.equal(run_stream.next_normal((16,)), after)
    assert_the_library_s_draw(np.asarray(triton_stream.next_normal((16,))), after.numpy())


SPACINGS = ("linspace", "leading", "trailing")


@pytest.mark.parametrize("steps", (4, 10, 20))
@pytest.mark.parametrize("spacing", SPACINGS)
@pytest.mark.parametrize("changes", (
    {}, {"solver_order": 1}, {"solver_order": 3}, {"solver_type": "heun"}, {"prediction_type": "v_prediction"},
    {"prediction_type": "sample"}, {"final_sigmas_type": "sigma_min"},
    {"final_sigmas_type": "sigma_min", "lower_order_final": False, "solver_order": 3},
    {"final_sigmas_type": "sigma_min", "lower_order_final": False, "euler_at_final": True},
    {"algorithm_type": "dpmsolver", "final_sigmas_type": "sigma_min"},
    {"algorithm_type": "dpmsolver", "final_sigmas_type": "sigma_min", "solver_type": "heun"},
    {"algorithm_type": "dpmsolver", "final_sigmas_type": "sigma_min", "solver_order": 3},
    {"beta_schedule": "squaredcos_cap_v2", "prediction_type": "v_prediction"},
    {"beta_schedule": "squaredcos_cap_v2", "lambda_min_clipped": -5.1}, {"rescale_betas_zero_snr": True},
    {"steps_offset": 1}, {"trained_betas": [0.0001 + 1e-5 * i for i in range(1000)]},
), ids=lambda c: "-".join(f"{k}={str(v)[:12]}" for k, v in c.items()) or "plain")
def test_dpm_multistep(steps, spacing, changes):
    _compare(config("DPMSolverMultistepScheduler", timestep_spacing=spacing, **changes), steps)


@pytest.mark.parametrize("steps", (4, 10, 20))
@pytest.mark.parametrize("spacing", SPACINGS)
@pytest.mark.parametrize("changes", (
    {}, {"solver_order": 1}, {"solver_order": 3}, {"solver_type": "bh1", "final_sigmas_type": "sigma_min"},
    {"predict_x0": False, "final_sigmas_type": "sigma_min"},
    {"solver_type": "bh1", "solver_order": 3, "final_sigmas_type": "sigma_min"}, {"disable_corrector": [0, 2]}, {"prediction_type": "v_prediction"},
    {"steps_offset": 1},
    {"final_sigmas_type": "sigma_min", "lower_order_final": False, "solver_order": 3},
), ids=lambda c: "-".join(f"{k}={str(v)[:12]}" for k, v in c.items()) or "plain")
def test_unipc(steps, spacing, changes):
    _compare(config("UniPCMultistepScheduler", timestep_spacing=spacing, **changes), steps)


@pytest.mark.parametrize("steps", (4, 20))
@pytest.mark.parametrize("spacing", SPACINGS)
@pytest.mark.parametrize("changes", ({}, {"prediction_type": "v_prediction"}, {"steps_offset": 1}),
                         ids=("plain", "v_prediction", "offset"))
def test_euler_ancestral(steps, spacing, changes):
    _compare(config("EulerAncestralDiscreteScheduler", timestep_spacing=spacing, **changes), steps)


@pytest.mark.parametrize("steps", (4, 20))
@pytest.mark.parametrize("spacing", SPACINGS)
@pytest.mark.parametrize("changes", (
    {}, {"set_alpha_to_one": False}, {"eta": 0.7}, {"clip_sample": True}, {"prediction_type": "v_prediction"},
    {"prediction_type": "sample"}, {"steps_offset": 1},
), ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()) or "plain")
def test_ddim(steps, spacing, changes):
    _compare(config("DDIMScheduler", timestep_spacing=spacing, **changes), steps)


@pytest.mark.parametrize("name", ("CogVideoXDDIMScheduler", "CogVideoXDPMScheduler"))
@pytest.mark.parametrize("steps", (4, 50))
@pytest.mark.parametrize("changes", (
    {}, {"timestep_spacing": "linspace", "rescale_betas_zero_snr": False},
    {"timestep_spacing": "leading", "rescale_betas_zero_snr": False, "set_alpha_to_one": False,
     "prediction_type": "epsilon"},
), ids=("container", "linspace", "leading"))
def test_cogvideox(name, steps, changes):
    _compare(config(name, **changes), steps)


# -- the flows -------------------------------------------------------------------------------------------------------

def _wan_schedule(steps, shift):
    """Wan 2.1 `wan/utils/fm_solvers_unipc.py`: the sigmas its constructor keeps the ends of, spread over the steps,
    then shifted; its integer timesteps."""
    total = 1000
    kept = 1.0 - np.linspace(1, 1 / total, total)[::-1]
    sigmas = np.linspace(kept[0], kept[-1], steps + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return np.append(sigmas, 0.0).astype(np.float32), (sigmas * total).astype(np.int64)


def _on_wan_schedule(shift):
    def ready(theirs, steps):
        theirs.set_timesteps(steps)                      # resets the class's own state
        sigmas, timesteps = _wan_schedule(steps, shift)
        theirs.sigmas, theirs.timesteps = torch.from_numpy(sigmas), torch.from_numpy(timesteps)
    return ready


@pytest.mark.parametrize("steps", (4, 20, 50))
@pytest.mark.parametrize("shift", (3.0, 5.0, 8.0))
@pytest.mark.parametrize("order", (2, 3))
@pytest.mark.parametrize("name", ("UniPCMultistepScheduler", "DPMSolverMultistepScheduler"))
def test_a_multistep_solver_on_flow_sigmas(name, order, shift, steps):
    _compare(config(name, use_flow_sigmas=True, flow_shift=shift, flow_sigma_start="last_train_step", prediction_type="flow_prediction",
                    solver_order=order), steps, ready=_on_wan_schedule(shift))


@pytest.mark.parametrize("steps", (4, 20))
def test_the_flow_sigmas_of_dpm_are_its_creators_own(steps):
    """The creator's class draws the same schedule by itself."""
    _compare(config("DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=3.0, flow_sigma_start="last_train_step",
                    prediction_type="flow_prediction"), steps)


def _linear_quadratic(steps):
    from diffusers.pipelines.mochi.pipeline_mochi import linear_quadratic_schedule
    return linear_quadratic_schedule(steps, 0.025)


@pytest.mark.parametrize("steps", (4, 20))
@pytest.mark.parametrize("family,given,changes", (
    ({"family": "linspace"}, lambda n: np.linspace(1.0, 0.0, n + 1)[:-1], {}),
    ({"family": "linspace"}, lambda n: np.linspace(1.0, 0.0, n + 1)[:-1], {"shift": 1.0, "invert_sigmas": True}),
    ({"family": "linspace_inclusive"}, lambda n: np.linspace(1.0, 0.0, n), {}),
    ({"family": "linspace_to_sigma_min"}, None, {}),
    ({"family": "linear_quadratic", "threshold_noise": 0.025, "linear_steps": None}, _linear_quadratic,
     {"shift": 1.0, "invert_sigmas": True}),
), ids=("linspace", "inverted", "inclusive", "to_sigma_min", "linear_quadratic"))
def test_a_flow_euler_run_on_its_pipelines_sigmas(family, given, changes, steps):
    def ready(theirs, n):
        theirs.set_timesteps(n) if given is None else theirs.set_timesteps(sigmas=list(given(n)))
    _compare(config("FlowMatchEulerDiscreteScheduler", sigma_schedule=family, **changes), steps, ready=ready)


DYNAMIC = {"use_dynamic_shifting": True, "base_shift": 0.5, "max_shift": 1.15, "base_image_seq_len": 256,
           "max_image_seq_len": 4096, "dynamic_shift_length": {"family": "total"}}


@pytest.mark.parametrize("form", ("exponential", "linear"))
def test_a_flow_euler_run_shifted_by_its_length(form):
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift
    _compare(config("FlowMatchEulerDiscreteScheduler", time_shift_type=form, **DYNAMIC), 20, image_seq_len=1024,
             ready=lambda theirs, n: theirs.set_timesteps(sigmas=list(np.linspace(1.0, 0.0, n + 1)[:-1]),
                                                          mu=calculate_shift(1024)))


def test_a_flow_euler_run_shifted_by_its_frames():
    """Open-Sora v2 at 13 latent frames of 252 tokens: the sigmas its own `get_schedule` gave."""
    ours = SchedulerFactory.create(config("FlowMatchEulerDiscreteScheduler", time_shift_type="linear", **{
        **DYNAMIC, "base_shift": 1.0, "max_shift": 3.0,
        "dynamic_shift_length": {"family": "per_frame_sqrt_frames", "frames": "runtime.latent_frames"}}), "toy")
    assert ours.shift_frames_pointer == "runtime.latent_frames"
    ours.set_timesteps(4, image_seq_len=13 * 252, frames=13)
    np.testing.assert_allclose(ours.timesteps, [1000.0, 915.2119755744934, 782.5160026550293, 545.3194975852966],
                               atol=1e-3)
    ours.set_timesteps(4, image_seq_len=33 * 252, frames=33)                       # a second request's length
    alpha = (1.0 + 2.0 / (4096 - 256) * (252 - 256)) * np.sqrt(33)
    raw = np.linspace(1, 0, 5)[:-1]
    np.testing.assert_allclose(ours.timesteps, 1000 * alpha * raw / (1 + (alpha - 1) * raw), rtol=1e-6)


def test_a_flow_solver_cuts_its_steps_and_the_euler_run_keeps_them():
    unipc = SchedulerFactory.create(config("UniPCMultistepScheduler", use_flow_sigmas=True, flow_shift=3.0, flow_sigma_start="last_train_step",
                                           prediction_type="flow_prediction"), "toy")
    euler = SchedulerFactory.create(config("FlowMatchEulerDiscreteScheduler"), "toy")
    for scheduler in (unipc, euler):
        scheduler.set_timesteps(7)
    assert all(t == int(t) for t in unipc.timesteps)
    assert any(t != int(t) for t in euler.timesteps)
