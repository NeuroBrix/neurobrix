"""The PyTorch branch's embedding pooling pools as the Triton branch's does (`neurobrix/pytorch/embedding_pool.py`
beside `nbxtensor.ops.embedding_pool`).

An embedding model's run hands its last hidden state to the host, and the container's declared pooling reduces it to
one vector per sequence. The PyTorch branch never reaches the tensor library (red line R34): it pools with its own
torch brick, the Triton branch with the library's. A test may import both: this one holds them equal.

What each test would do if the twin drifted:
  1. a pooling kind or a public function one side has and the other lacks is named;
  2. for each kind, padding side and shape, the pooled vectors differ: cls and last in a byte, mean and the L2
     normalisation beyond the rounding of a float32 sum over the sequence (each side sums in its own order);
  3. an input one side refuses and the other accepts, or refuses with another message, is named.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from nbxtensor.nn import functional as LIB

torch = pytest.importorskip("torch")
from neurobrix.pytorch import embedding_pool as PT  # noqa: E402

SHAPES = [(1, 1, 3), (1, 4, 3), (2, 7, 5), (3, 33, 384), (4, 128, 768), (8, 512, 1024)]
EPS32 = float(np.finfo(np.float32).eps)


def _public(module) -> set:
    return {n for n, f in vars(module).items()
            if inspect.isfunction(f) and f.__module__ == module.__name__ and not n.startswith("_")}


def _case(shape, padding, seed):
    b, t, h = shape
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal(shape).astype(np.float32)
    mask = np.ones((b, t), dtype=np.int64)
    for i in range(b):
        drop = int(rng.integers(0, t))              # each sequence keeps at least one position
        if padding == "right" and drop:
            mask[i, t - drop:] = 0
        elif padding == "left" and drop:
            mask[i, :drop] = 0
    return hidden, mask


def _both(fn, *arrays):
    return getattr(LIB, fn)(*arrays), getattr(PT, fn)(*[torch.from_numpy(a) if isinstance(a, np.ndarray) else a
                                                       for a in arrays]).numpy()


def test_both_poolings_offer_the_same_kinds_and_functions():
    assert PT.POOLING_KINDS == ("mean", "cls", "last")
    assert _public(PT).issubset(_public(LIB)), sorted(_public(PT) - _public(LIB))


@pytest.mark.parametrize("kind", ["cls", "last"])
@pytest.mark.parametrize("padding", ["none", "right", "left"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_picked_position_is_the_triton_branchs_bit_for_bit(kind, padding, shape):
    hidden, mask = _case(shape, padding, seed=sum(shape))
    lib, pt = _both("pool_hidden", hidden, mask, kind)
    assert pt.dtype == lib.dtype == np.float32 and pt.shape == lib.shape
    assert np.array_equal(pt, lib), f"{kind} {padding} {shape}: {np.flatnonzero((pt != lib).any(axis=1)).tolist()}"


@pytest.mark.parametrize("padding", ["none", "right", "left"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_mean_and_its_normalisation_are_the_triton_branchs(padding, shape):
    hidden, mask = _case(shape, padding, seed=sum(shape) + 1)
    lib, pt = _both("pool_hidden", hidden, mask, "mean")
    assert pt.dtype == lib.dtype == np.float32 and pt.shape == lib.shape
    # a float32 sum of T terms, each side in its own order: at most T roundings of the largest term, over the count
    counts = mask.astype(bool).sum(axis=1)[:, None]
    bound = shape[1] * EPS32 * np.abs(hidden).max() / counts
    assert (np.abs(pt - lib) <= bound).all(), f"mean {padding} {shape}: {np.abs(pt - lib).max()} over {bound.min()}"
    lib_n, pt_n = _both("l2_normalize", lib)
    assert pt_n.dtype == lib_n.dtype and np.allclose(pt_n, lib_n, rtol=0, atol=shape[2] * EPS32)


@pytest.mark.parametrize("call, args, match", [
    ("pool_hidden", (np.zeros((1, 2, 3), np.float32), np.ones((1, 2), np.int64), "max"), "is not one of"),
    ("pool_hidden", (np.zeros((2, 3), np.float32), np.ones((2,), np.int64), "mean"), "are not \\[B, T, H\\]"),
    ("pool_hidden", (np.zeros((1, 2, 3), np.float32), np.ones((1, 3), np.int64), "cls"), "are not \\[B, T, H\\]"),
    ("pool_hidden", (np.zeros((2, 2, 3), np.float32), np.array([[1, 1], [0, 0]]), "mean"), "keep no position"),
    ("l2_normalize", (np.array([[1.0, 0.0], [0.0, 0.0]], np.float32),), "zero vector"),
])
def test_both_refuse_the_same_inputs_with_the_same_words(call, args, match):
    with pytest.raises(ValueError, match=match) as lib:
        getattr(LIB, call)(*args)
    with pytest.raises(ValueError, match=match) as pt:
        getattr(PT, call)(*[torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in args])
    assert str(pt.value) == str(lib.value)
