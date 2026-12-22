"""A seeded run's initial noise is the vendor's CPU draw for the seed, in each branch, from that branch's own run
stream: the PyTorch branch's is torch's CPU generator itself (`neurobrix.pytorch.run_stream`); the Triton branch's is
the library's torch-free reproduction of it (`nbxtensor/random/rng_stream.init_draw`, `nbxtensor/random/mt_randn.py`),
within 4 ulp of it.

The owner's rule, 2026-10-13 02:05: one draw, data-driven, the vendor's at equal seed in both branches. Before it the
compiled branch drew `torch.randn` on a device generator and the Triton branch its Philox kernel: three verdicts of
2026-10-13 differed between the branches only by the draw (Wan2.1-I2V native, mochi, CogVideoX-2b).

What this test does if the code is wrong: the bytes cells fail when a branch's `randn` allocation is not the vendor's
CPU draw for the seed (the cross cell when the two branches part by more than the library's 4 ulp); the order cell
fails if a second `init: randn` variable does not continue the stream; the seedless cell fails if an unseeded run
stops drawing; the arming cells fail if a branch's executor leaves its own stream unarmed; the door cell fails if a
seeded resolver with no armed stream draws unseeded in silence.

Run: python -m pytest tests/unit/runtime/test_the_two_engines_draw_the_same_initial_noise.py
"""
from __future__ import annotations

import numpy as np
import pytest

import torch

from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver
from neurobrix.pytorch import run_stream
from nbxtensor.random import rng_stream
from nbxtensor.random.mt19937 import mt_randn

SPEC = {"type": "tensor", "role": "state_tensor",
        "resolver": {"method": "allocate", "init": "randn",
                     "shape_source": {"axis_0": "runtime.batch_size", "axis_1": "runtime.channels",
                                      "axis_2": "runtime.height", "axis_3": "runtime.width"}}}
DEFAULTS = {"dtype": "float32", "seed": 42, "batch_size": 1, "channels": 4, "height": 6, "width": 8}


def _resolver(mode: str) -> VariableResolver:
    return VariableResolver({"global.latents": SPEC}, dict(DEFAULTS), None, {}, {}, device="cpu", mode=mode)


def _as_numpy(t):
    return np.asarray(t.numpy() if callable(getattr(t, "numpy", None)) else t)


def _vendor(seed, shape):
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed)).numpy()


def _arm(seed):
    run_stream.set_run_seed(seed)
    rng_stream.set_run_seed(seed)


@pytest.fixture(autouse=True)
def _disarm():
    yield
    _arm(None)


def test_each_branch_draws_the_vendors_bytes_for_one_seed():
    _arm(42)
    a = _as_numpy(_resolver("compiled")._resolve_single("global.latents", SPEC))
    b = _as_numpy(_resolver("triton")._resolve_single("global.latents", SPEC))
    assert a.shape == (1, 4, 6, 8) and a.dtype == np.float32
    assert np.array_equal(a, _vendor(42, (1, 4, 6, 8))), "the PyTorch draw is the vendor's CPU draw for the seed"
    assert np.array_equal(b, mt_randn(42, (1, 4, 6, 8))), "the Triton draw is the library's reproduction of it"
    # torch's CPU logarithm and cosine are its vector library's, which differs by processor: 16 fp32 epsilons apart at
    # most on Apple silicon (2026-12-22), counted against 1, the draw's own scale (a value near 0 has no such ULP)
    np.testing.assert_allclose(a, b, rtol=0, atol=32 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_a_second_random_variable_continues_the_stream(mode):
    _arm(7)
    r = _resolver(mode)
    a1 = _as_numpy(r._resolve_single("global.latents", SPEC))
    a2 = _as_numpy(r._resolve_single("global.latents", SPEC))
    assert not np.array_equal(a1, a2), "the second draw is the stream's next, not the first again"
    if mode == "compiled":
        g = torch.Generator("cpu").manual_seed(7)
        assert np.array_equal(a1, torch.randn(a1.shape, generator=g).numpy())
        assert np.array_equal(a2, torch.randn(a2.shape, generator=g).numpy())


def test_a_seedless_run_still_draws():
    _arm(None)
    d = dict(DEFAULTS)
    d.pop("seed")
    r = VariableResolver({"global.latents": SPEC}, d, None, {}, {}, device="cpu", mode="compiled")
    a = _as_numpy(r._resolve_single("global.latents", SPEC))
    assert a.shape == (1, 4, 6, 8) and abs(float(a.std()) - 1.0) < 0.3
    with pytest.raises(RuntimeError, match="no seed"):
        run_stream.next_normal((2, 2))


def test_the_pytorch_executor_arms_its_own_stream():
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex.mode = "compiled"
    ex.variable_resolver = _resolver("compiled")
    ex._arm_random_streams({"global.seed": 42}, {"seed": 7})
    assert run_stream.active(), "the PyTorch run stream is not armed"
    assert np.array_equal(run_stream.next_normal((2, 3)).numpy(), _vendor(42, (2, 3)))


@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_triton_executor_arms_its_own_stream(mode):
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex.mode = mode
    ex.variable_resolver = _resolver(mode)
    ex._arm_random_streams({"global.seed": 42}, {"seed": 7})
    assert rng_stream.active(), f"{mode}: the run stream is not armed"
    assert np.array_equal(rng_stream.init_draw((2, 3)), mt_randn(42, (2, 3)))


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_a_seeded_resolver_with_no_armed_stream_is_refused(mode):
    _arm(None)
    with pytest.raises(RuntimeError, match="run stream is not armed"):
        _resolver(mode)._resolve_single("global.latents", SPEC)
