"""The PyTorch branch's noise pin draws the library's stream, array for array (`NBX_FORCE_RAND_SEED`).

Under the pin both engines draw every `rand` / `randn` / `*_like` op and the Euler ancestral noise from one sequential
numpy `RandomState`, so `--compiled` and `--triton` add the same noise and stay comparable byte for byte past the first
stochastic op. The PyTorch branch never reaches the library (red line R34): it draws from its own pin
(`neurobrix/pytorch/rng_pin.py`), the Triton branch from `nbxtensor.random.rng_pin`. A test may import both: this one
holds them equal.

What each test would do if the twin drifted:
  1. a public function of one side the other lacks is named;
  2. for each seed (unset, empty, a non-integer, several integers) the seed read differs, or one array of a
     sequence of normal and uniform draws of several shapes (empty and scalar included) differs in a byte or a
     dtype: the seed, the draw index and the shape are named;
  3. a seed changed in the middle of a sequence restarts one side's stream and not the other's: named the same way.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from nbxtensor.random import rng_pin as LIB

from neurobrix.pytorch import rng_pin as PT

DRAWS = [("normal", (2, 3)), ("uniform", (4,)), ("normal", ()), ("uniform", (1, 0, 5)), ("normal", [3, 1, 2]),
         ("normal", (np.int64(2), np.int32(2))), ("uniform", (7, 3)), ("normal", (1, 2, 4, 4))]


def _reset(monkeypatch, seed):
    if seed is None:
        monkeypatch.delenv("NBX_FORCE_RAND_SEED", raising=False)
    else:
        monkeypatch.setenv("NBX_FORCE_RAND_SEED", seed)
    for side in (LIB, PT):
        monkeypatch.setattr(side, "_STATE", None)
        monkeypatch.setattr(side, "_SEED_USED", "<unset>")


def _draw(side, kind, shape):
    return side.pinned_normal(shape) if kind == "normal" else side.pinned_uniform(shape)


def _public(module) -> set:
    return {n for n, f in vars(module).items()
            if inspect.isfunction(f) and f.__module__ == module.__name__ and not n.startswith("_")}


def test_both_pins_offer_the_same_functions():
    assert _public(PT) == _public(LIB), sorted(_public(PT) ^ _public(LIB))


@pytest.mark.parametrize("seed", [None, "", "not-an-int", "0", "7", "1234", "2147483647"])
def test_each_draw_of_a_sequence_is_the_librarys(monkeypatch, seed):
    _reset(monkeypatch, seed)
    assert PT.pinned_seed() == LIB.pinned_seed()
    lib = [_draw(LIB, k, s) for k, s in DRAWS]                 # the library's whole sequence first, then the twin's:
    pt = [_draw(PT, k, s) for k, s in DRAWS]                   # each side walks its own stream
    for i, ((kind, shape), a, b) in enumerate(zip(DRAWS, lib, pt)):
        assert a.dtype == b.dtype == np.float32 and a.shape == b.shape, (seed, i, kind, shape, a.dtype, b.dtype)
        assert a.tobytes() == b.tobytes(), (seed, i, kind, shape)


def test_a_seed_changed_mid_sequence_restarts_both_streams_alike(monkeypatch):
    _reset(monkeypatch, "5")
    lib, pt = [], []
    for seed in ("5", "11", "11", "5"):
        monkeypatch.setenv("NBX_FORCE_RAND_SEED", seed)
        lib += [_draw(LIB, k, s) for k, s in DRAWS[:3]]
        pt += [_draw(PT, k, s) for k, s in DRAWS[:3]]
    for i, (a, b) in enumerate(zip(lib, pt)):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), i
