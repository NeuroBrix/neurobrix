"""What a stepper does beyond its creator's equations, in both branches: the noise of a step is drawn in the latents'
own dtype, from the run's stream or from the pin; the latents keep their dtype; a cut run continues bit for bit, or says
it cannot; clean latents are noised to the step they start from."""
import json

import numpy as np
import pytest
import torch

from nbxtensor import random as triton_stream
from nbxtensor.random import rng_pin as triton_pin
from neurobrix.pytorch import rng_pin, run_stream
from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from tests.unit.host_tensor import HostTensor, put_under_the_triton_stepper
from tests.unit.run_draws import assert_the_library_s_draw
from tests.unit.scheduler.scheduler_configs import CONFIGS, config

SHAPE = (1, 4, 5, 5)             # 100 values: a tail of 4 past the blocks of 16 a generator draws
DRAWS = ("CogVideoXDPMScheduler", "EulerAncestralDiscreteScheduler")


class Branch:

    def __init__(self, name):
        self.triton = name == "triton"
        self.create = (TritonSchedulerFactory if self.triton else SchedulerFactory).create

    def tensor(self, array, dtype="float32"):
        return HostTensor(array, dtype) if self.triton else torch.from_numpy(array).to(getattr(torch, dtype))

    @staticmethod
    def host(tensor):
        return tensor.numpy() if isinstance(tensor, HostTensor) else tensor.float().numpy()

    def dtype(self, tensor):
        return str(tensor.dtype).replace("torch.", "")

    def seed(self, seed):
        (triton_stream if self.triton else run_stream).set_run_seed(seed)


@pytest.fixture(params=("pytorch", "triton"))
def branch(request, monkeypatch):
    monkeypatch.delenv("NBX_FORCE_RAND_SEED", raising=False)
    put_under_the_triton_stepper(monkeypatch)
    made = Branch(request.param)
    yield made
    made.seed(None)


def _normal(seed, shape=SHAPE):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _run(branch, scheduler, latents, dtype, steps):
    for i in steps:
        latents = scheduler.step(branch.tensor(_normal(100 + i), dtype), latents)
    return latents


@pytest.mark.parametrize("dtype", ("float32", "bfloat16", "float16"))
@pytest.mark.parametrize("name", DRAWS)
def test_a_steps_noise_is_the_streams_in_the_latents_dtype(branch, name, dtype):
    """The run's draws are read off: the same step with no noise, then what the noise added."""
    scheduler = branch.create(config(name, latents_dtype=dtype, noise_dtype=dtype), "toy")
    scheduler.set_timesteps(4)
    weight = scheduler.solver.plan().prev["noise"]
    draws = scheduler.solver.plan().draws
    generator = torch.Generator().manual_seed(11)
    kept = [torch.randn(SHAPE, generator=generator, dtype=getattr(torch, dtype)) for _ in range(draws)][-1]
    zero = np.zeros(SHAPE, np.float32)
    branch.seed(11)
    stepped = scheduler.step(branch.tensor(zero, dtype), branch.tensor(zero, dtype))
    assert branch.dtype(stepped) == dtype
    expected = (kept.float() * weight).to(getattr(torch, dtype)).float().numpy()
    after = torch.randn(16, generator=generator).numpy()
    following = np.asarray((triton_stream if branch.triton else run_stream).next_normal((16,)))
    if branch.triton:
        assert_the_library_s_draw(branch.host(stepped), expected, dtype, float(weight))
        assert_the_library_s_draw(following, after)
    else:
        assert np.array_equal(branch.host(stepped), expected) and np.array_equal(following, after)


@pytest.mark.parametrize("name", DRAWS)
def test_a_step_that_draws_without_a_seed_is_refused(branch, name):
    scheduler = branch.create(config(name), "toy")
    scheduler.set_timesteps(4)
    branch.seed(None)
    with pytest.raises(RuntimeError, match="seed"):
        scheduler.step(branch.tensor(_normal(1)), branch.tensor(_normal(2)))


def test_the_pin_gives_both_branches_one_noise(branch, monkeypatch):
    monkeypatch.setenv("NBX_FORCE_RAND_SEED", "7")
    for pin in (rng_pin, triton_pin):
        monkeypatch.setattr(pin, "_STATE", None)
    scheduler = branch.create(config("EulerAncestralDiscreteScheduler"), "toy")
    scheduler.set_timesteps(4)
    weight, zero = scheduler.solver.plan().prev["noise"], np.zeros(SHAPE, np.float32)
    stepped = scheduler.step(branch.tensor(zero), branch.tensor(zero))
    pinned = np.random.RandomState(7).standard_normal(SHAPE).astype(np.float32)
    assert np.array_equal(branch.host(stepped), pinned * np.float32(weight))


@pytest.mark.parametrize("dtype", ("float32", "bfloat16"))
@pytest.mark.parametrize("name", sorted(set(CONFIGS) - set(DRAWS) - {"IDDPMScheduler", "SASolverScheduler"}))
def test_a_cut_run_continues_bit_for_bit(branch, name, dtype):
    cfg = config(name, latents_dtype=dtype, noise_dtype=dtype, **(
        {"solver_order": 3} if "solver_order" in CONFIGS[name] else {}))
    whole, cut = branch.create(cfg, "toy"), branch.create(cfg, "toy")
    for scheduler in (whole, cut):
        scheduler.set_timesteps(20)
    start = branch.tensor(_normal(0), dtype)
    end = _run(branch, whole, start, dtype, range(20))
    middle = _run(branch, cut, start, dtype, range(9))
    state = cut.checkpoint_state()
    arrays = [state.pop(key) for key in ("history", "last_sample") if key in state]
    json.dumps(state)                                       # the rest is plain numbers, the tensors are numpy arrays
    assert all(isinstance(a, np.ndarray) for a in arrays[0] + arrays[1:])
    state = {**state, **dict(zip(("history", "last_sample"), arrays))}
    fresh = branch.create(cfg, "toy")
    fresh.set_timesteps(20)
    fresh.restore_state(state, like=middle)
    assert np.array_equal(branch.host(_run(branch, fresh, middle, dtype, range(9, 20))), branch.host(end))


@pytest.mark.parametrize("name", ("UniPCMultistepScheduler", "DPMSolverMultistepScheduler"))
def test_a_multistep_run_holds_no_more_than_its_order_and_a_new_schedule_starts_from_nothing(branch, name):
    scheduler = branch.create(config(name, solver_order=2), "toy")
    scheduler.set_timesteps(8)
    _run(branch, scheduler, branch.tensor(_normal(0)), "float32", range(5))
    assert len(scheduler.checkpoint_state()["history"]) == scheduler.solver.history <= 2
    scheduler.set_timesteps(8)
    assert scheduler.checkpoint_state() == {"step": 0, "history": []}


@pytest.mark.parametrize("step", (1, 9))
def test_a_checkpoint_outside_the_schedule_is_refused(branch, step):
    scheduler = branch.create(config("FlowMatchEulerDiscreteScheduler"), "toy")
    scheduler.set_timesteps(8)
    scheduler.set_begin_index(2)
    with pytest.raises(ValueError, match=f"at step {step} of a schedule of 8"):
        scheduler.restore_state({"step": step, "history": []}, like=branch.tensor(_normal(0)))
    scheduler.restore_state({"step": 8, "history": []}, like=branch.tensor(_normal(0)))


@pytest.mark.parametrize("name,changes", ((DRAWS[0], {}), (DRAWS[1], {}), ("DDIMScheduler", {"eta": 0.5})))
def test_a_run_that_draws_at_each_step_cannot_be_cut(branch, name, changes):
    scheduler = branch.create(config(name, **changes), "toy")
    scheduler.set_timesteps(4)
    assert scheduler.checkpoint_state() is None


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_clean_latents_are_noised_to_the_step_they_start_from(branch, name):
    scheduler = branch.create(config(name), "toy")
    scheduler.set_timesteps(10)
    whole = scheduler.timesteps
    scheduler.set_begin_index(4)
    assert scheduler.timesteps == whole[4:]
    clean, noise = _normal(1), _normal(2)
    kept, noised = scheduler.noise_blend()
    assert 0 < noised and 0 <= kept
    blended = branch.host(scheduler.add_noise(branch.tensor(clean), branch.tensor(noise)))
    np.testing.assert_allclose(blended, clean * kept + noise * noised, rtol=1e-5, atol=1e-5)
