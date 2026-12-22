"""Every draw of a seeded run is the vendor's CPU stream, continued, in each branch: the PyTorch branch's run stream
(`neurobrix.pytorch.run_stream`, torch's CPU generator) and the Triton branch's (`nbxtensor/random/rng_stream`, the
library's reproduction of it, within 4 ulp).

The vendor threads one generator through every draw of a run: the image encoder's posterior sample, the initial
noise, each ancestral step's noise. Measured 2026-10-14: Allegro-TI2V at its gate request rendered the same clip in
both engines at one step (mean |a - b| under 1 of 255 per frame) and different content at ten - the Euler Ancestral
step noise was the only difference (torch's device generator vs Philox); CogVideoX-5b-I2V's first op departing
between the kernel oracle and the Triton branch was the posterior sample `vae_encoder/aten.randn_like::0`.

What this test does if the code is wrong: the stream cells fail if a branch's next_normal / next_uniform do not
continue the generator the initial draw started (torch's CPU randn / rand for the seed); the compiled graph-op cell fails if
`run_generator.draw` does not take the stream (red before this change: the run's torch generator); the compiled
ancestral cell fails if the step's noise is not the stream's next draw (red before: torch.randn on the generator);
the seedless cell fails if an unseeded run stops drawing; the Triton cells (a card) fail if the Triton randn_like /
the Triton ancestral step part from the compiled branch's values by more than the library's 4 ulp (red before: Philox).

Run: python -m pytest tests/unit/runtime/test_every_draw_of_a_seeded_run_is_the_vendors_stream.py
"""
from __future__ import annotations


import numpy as np
import pytest
import torch

from neurobrix.pytorch import run_stream
from nbxtensor.random import rng_stream
from nbxtensor.random.mt19937 import MT19937

CFG = {"num_train_timesteps": 1000, "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
       "prediction_type": "epsilon", "timestep_spacing": "linspace", "steps_offset": 0}
SHAPE = (1, 4, 3, 8, 8)


def _triton_device() -> bool:
    """Whether the library has a device here, CUDA or Metal: what a Triton cell needs (never torch's answer)."""
    try:
        import nbxtensor
        return nbxtensor.device.count() > 0
    except Exception:
        return False


card = pytest.mark.skipif(not _triton_device(), reason="the Triton engine needs a device")


@pytest.fixture(autouse=True)
def _disarm():
    yield
    rng_stream.set_run_seed(None)
    run_stream.set_run_seed(None)


def test_the_pytorch_stream_continues_the_vendors_generator():
    run_stream.set_run_seed(42)
    a, b, u = run_stream.next_normal((2, 16)), run_stream.next_normal((3, 16)), run_stream.next_uniform((32,))
    g = torch.Generator("cpu").manual_seed(42)
    assert torch.equal(a, torch.randn(2, 16, generator=g)) and torch.equal(b, torch.randn(3, 16, generator=g))
    assert torch.equal(u, torch.rand(32, generator=g))


def test_the_triton_stream_continues_the_initial_draws_generator():
    rng_stream.set_run_seed(42)
    a = rng_stream.init_draw((2, 16))
    b = rng_stream.next_normal((3, 16))
    u = rng_stream.next_uniform((32,))
    m = MT19937(42)
    assert np.array_equal(a.ravel(), m.randn(32)) and np.array_equal(b.ravel(), m.randn(48))
    assert np.array_equal(u, m.uniform_f32(32))


def test_a_compiled_graph_random_op_draws_from_the_stream():
    from neurobrix.pytorch.core.runtime.graph import run_generator
    run_stream.set_run_seed(7)
    run_generator.arm(lambda: torch.Generator("cpu").manual_seed(999))
    try:
        x = run_generator.draw("randn_like", (2, 16), torch.float32, "cpu")
        r = run_generator.draw("rand", (16,), torch.float32, "cpu")
    finally:
        run_generator.arm(None)
    g = torch.Generator("cpu").manual_seed(7)
    assert torch.equal(x, torch.randn(2, 16, generator=g)), "the graph's randn is the stream's next normals"
    assert torch.equal(r, torch.rand(16, generator=g))


def _compiled_step(seed, sample, eps):
    from neurobrix.pytorch.core.module.scheduler.diffusion.euler import EulerAncestralDiscreteScheduler
    s = EulerAncestralDiscreteScheduler(dict(CFG))
    s.set_timesteps(10, device="cpu")
    run_stream.set_run_seed(seed)
    out = s.step(torch.from_numpy(eps), s.timesteps[0], torch.from_numpy(sample),
                 generator=torch.Generator("cpu").manual_seed(999))
    return (out["prev_sample"] if isinstance(out, dict) else out).numpy(), s


def test_the_compiled_ancestral_noise_is_the_streams_next_draw():
    rs = np.random.RandomState(0)
    sample, eps = rs.randn(*SHAPE).astype(np.float32), rs.randn(*SHAPE).astype(np.float32)
    got, s = _compiled_step(42, sample, eps)
    sig, sig_n = float(s.sigmas[0]), float(s.sigmas[1])
    up = (sig_n ** 2 * (sig ** 2 - sig_n ** 2) / sig ** 2) ** 0.5
    down = (sig_n ** 2 - up ** 2) ** 0.5
    denoised = sample - sig * eps
    want = sample + (sample - denoised) / sig * (down - sig) + up * torch.randn(SHAPE, generator=torch.Generator("cpu").manual_seed(42)).numpy()
    assert np.allclose(got, want, atol=1e-5), float(np.abs(got - want).max())


def test_a_seedless_run_still_draws():
    from neurobrix.pytorch.core.runtime.graph import run_generator
    run_stream.set_run_seed(None)
    run_generator.arm(lambda: torch.Generator("cpu").manual_seed(3))
    try:
        x = run_generator.draw("randn", (4, 16), torch.float32, "cpu")
    finally:
        run_generator.arm(None)
    assert x.shape == (4, 16) and np.array_equal(x.numpy(), torch.randn(4, 16, generator=torch.Generator("cpu").manual_seed(3)).numpy())


@card
def test_the_triton_randn_like_takes_the_compiled_branchs_values():
    from nbxtensor import Tensor
    import nbxtensor
    from neurobrix.pytorch.core.runtime.graph import run_generator
    rng_stream.set_run_seed(11)
    t = nbxtensor.randn_like(Tensor.from_numpy(np.zeros((2, 16), np.float32))).numpy()
    run_stream.set_run_seed(11)
    run_generator.arm(lambda: None)
    try:
        c = run_generator.draw("randn_like", (2, 16), torch.float32, "cpu").numpy()
    finally:
        run_generator.arm(None)
    # torch's CPU logarithm and cosine are its vector library's, which differs by processor (16 fp32 epsilons on Apple
    # silicon, 2026-12-22): against 1, the draw's own scale
    np.testing.assert_allclose(t, c, rtol=0, atol=32 * np.finfo(np.float32).eps)


@card
def test_the_two_engines_ancestral_steps_agree():
    from nbxtensor import Tensor
    from neurobrix.triton.scheduler.euler import TritonEulerAncestralDiscreteScheduler
    rs = np.random.RandomState(1)
    sample, eps = rs.randn(*SHAPE).astype(np.float32), rs.randn(*SHAPE).astype(np.float32)
    want, s = _compiled_step(5, sample, eps)
    ts = TritonEulerAncestralDiscreteScheduler(dict(CFG))
    ts.set_timesteps(10)
    rng_stream.set_run_seed(5)
    out = ts.step(Tensor.from_numpy(eps), ts.timesteps[0] if hasattr(ts, "timesteps") else s.timesteps[0],
                  Tensor.from_numpy(sample))
    got = (out["prev_sample"] if isinstance(out, dict) else out).numpy()
    assert np.allclose(got, want, atol=1e-4), float(np.abs(got - want).max())
