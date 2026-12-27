"""Some extents are learned only from VALUES, and a shadow has none: the number of speech
tokens a vocoder receives is what survived a filter on the tokens sampled, so one census run
records the keys of ONE length and a directory certified from it misses every other speech
(chatterbox's vocoder: 1 716 tokens and 1 856 tokens gave two full sets of convolution keys,
2026-09-21). `census.walk_extent` runs the stage at every KEY CLASS of the extent instead:
the ends, then the midpoint of any pair whose recorded key sets differ, until the differing
pair is adjacent.

A key is a step function of the extent, so a pair with one key set brackets a range with that key
set, except on a ladder that sets the multiples of a size apart (`apart`): each of its steps holds
two classes that alternate. Two multiples of 16
then have one key and the lengths between them another, which the bisection alone never asked for: refused at the run,
"no certified setting". Within each range it closed, the walk therefore also runs one extent of every side.

What this test would do if the code were wrong: a walk that only sampled the ends would meet
2 classes of the 191 and the assertion on the missed set fails; a walk that swallowed a
refusing extent silently would pass the "every extent refused" case instead of raising; a walk
blind to the sides misses classes on the split ladders, and `stands` names an extent of other keys.

Shapes: the synthetic extent runs 1..2048 (chatterbox's speech-token bound) through three
derived dimensions - n+204 (a context with a fixed conditioning), 2n (a mel at two frames a
token) and 256n (a waveform at the vocoder's rate) - on the profile's own ladders, so the
class count is the real one, not a toy. 191 classes is what those three ladders produce
there; the test asserts the walk meets all of them, never a number it chose.
"""
from __future__ import annotations

import contextlib

import pytest

from neurobrix.kernels import census
from neurobrix.triton import census as triton_census
from nbxtensor.ops.autotune_bucket import bucket_of
from nbxtensor.tuning import autotune_bucket
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

PROFILE = None


def _profile():
    global PROFILE
    if PROFILE is None:
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        PROFILE = vendor_file((root / "src/neurobrix/config/vendors/nvidia/volta.yml"))
    return PROFILE


def _classes_of(n: int):
    p = _profile()
    return (bucket_of("M", n + 204, p), bucket_of("M", 2 * n, p), bucket_of("W", 256 * n, p))


@pytest.fixture
def shadow(monkeypatch):
    monkeypatch.setitem(census._ACTIVE, "census", True)
    monkeypatch.setenv("NBX_CENSUS_EXTENTS", "1")
    yield
    monkeypatch.setitem(census._ACTIVE, "census", False)


@pytest.fixture
def bind():
    """Bind the profile whose ladders the walk reads: the test's own, never the one of the machine it runs on."""
    from nbxtensor import tuning
    with contextlib.ExitStack() as bound:
        yield lambda profile: bound.enter_context(tuning.bind_hardware_file(profile))


def _split_classes_of(n: int):
    AB, p = autotune_bucket(), _profile()
    return (bucket_of(AB.BATCHED_COLUMNS, n + 204, p), bucket_of(AB.BATCHED_DEPTH, 2 * n, p),
            bucket_of(AB.CONV_OUT_WIDTH, 256 * n, p))


def _walked(classes_of, hi):
    ran = []

    def run(n):
        ran.append(n)
        for obs in triton_census._OBSERVERS:
            for i, v in enumerate(classes_of(n)):
                obs.add(f"k{i}::({v},)")
        return n
    triton_census.walk_extent(1, hi, run, name="synthetic")
    return ran


def test_the_walk_meets_the_classes_that_alternate(shadow, bind, monkeypatch):
    bind(_profile())
    assert triton_census.split_sizes() == (16,)
    last = 1716                                   # the speech tokens of a real chatterbox run
    ran = _walked(_split_classes_of, last)
    truth = {_split_classes_of(n) for n in range(1, last + 1)}
    assert truth == {_split_classes_of(n) for n in ran}
    assert len(ran) == len(set(ran)) < last, "an extent ran twice, or the walk ran the whole range"
    monkeypatch.setattr(triton_census, "split_sizes", tuple)
    blind = {_split_classes_of(n) for n in _walked(_split_classes_of, last)}
    assert blind < truth, "the case shows nothing: the bisection alone meets every class here"


def test_a_profile_whose_steps_are_one_class_splits_nothing(bind):
    bind({"autotune": {"buckets": {"default": [[None, 16]]}}})
    assert triton_census.split_sizes() == ()


@pytest.mark.parametrize("dim", ["M", "N", "K", "batch", "gemm_rows", "softmax_rows", "layer_norm_rows",
                                 "rms_norm_rows", "reduce_rows", "batched_columns", "batched_depth",
                                 "one_deep_columns", "attention_rows", "attention_keys", "splits", "conv_out_width",
                                 "conv_patches"])
def test_a_step_split_on_any_one_ladder_is_read(bind, dim):
    """Red if `split_sizes` leaves out a ladder: its alternating classes would go unasked."""
    whole = [[None, 16]]
    bind({"autotune": {"buckets": {"default": whole, "M": whole, "N": whole, "K": whole,
                                   dim: [[64, 1], {"up_to": None, "per_octave": 8, "apart": 32}]}}})
    assert triton_census.split_sizes() == (32,)


@pytest.mark.parametrize("lo, hi", [(1, 1), (1, 2), (5, 700), (16, 512), (17, 31)])
@pytest.mark.parametrize("split", [True, False])
def test_the_extent_that_stands_for_another_has_its_keys(lo, hi, split):
    """`bisect_extent` on a step of 64 lengths, its multiples of 16 apart or not: every extent is asked for once, and
    each one's stand-in was asked for and has its keys."""
    def keys_at(n):
        return (-(-n // 64), split and n % 16 == 0)
    asked = []
    stands = census.bisect_extent(lo, hi, lambda n: asked.append(n) or keys_at(n),
                                  sides=(lambda n: n % 16 == 0) if split else None)
    assert sorted(stands) == list(range(lo, hi + 1))
    assert len(asked) == len(set(asked)) and set(stands.values()) <= set(asked)
    assert all(keys_at(m) == keys_at(n) for n, m in stands.items())


def test_the_walk_meets_every_class_of_the_extent(shadow, bind):
    bind({"autotune": {"buckets": {"default": [[None, 16]]}}})      # `M` and `W` split no step
    ran = []

    def run(n):
        ran.append(n)
        for obs in triton_census._OBSERVERS:
            for i, v in enumerate(_classes_of(n)):
                obs.add(f"k{i}::({v},)")
        return n

    assert census.walks_extents()
    last = triton_census.walk_extent(1, 2048, run, name="synthetic")
    truth = {_classes_of(n) for n in range(1, 2049)}
    met = {_classes_of(n) for n in ran}
    assert truth - met == set(), sorted(truth - met)[:5]
    # bounded as the walk promises - one run per class and a log of the class's width: at most both ends plus, for each
    # boundary between two adjacent extents whose classes differ, ceil(log2(range)) probes; and far below the range
    # (the bound was "4 runs per class", which held at 191 classes and broke when volta's M ladder went to classes of
    # eight below 64 on 2026-10-19: 119 classes, 490 runs - the walk was unchanged, the arbitrary bound was not)
    import math
    boundaries = sum(_classes_of(n) != _classes_of(n + 1) for n in range(1, 2048))
    assert len(ran) <= 2 + boundaries * math.ceil(math.log2(2048)), (len(ran), boundaries)
    assert len(ran) < 2048 // 3, (len(ran), "a walk, never the whole range")
    assert last == ran[-1]


def test_an_extent_the_graph_refuses_is_its_own_class(shadow):
    def run(n):
        if n < 4:
            raise RuntimeError("integer division or modulo by zero")
        for obs in triton_census._OBSERVERS:
            obs.add(f"k::({bucket_of('M', n, _profile())},)")
        return n

    triton_census.walk_extent(1, 256, run, name="partly refused")     # returns; the refusal is a class


def test_a_walk_that_refuses_everywhere_fails_instead_of_reading_as_censused(shadow):
    def run(n):
        raise RuntimeError("integer division or modulo by zero")

    with pytest.raises(RuntimeError, match="every extent refused"):
        triton_census.walk_extent(1, 256, run, name="all refused")


def test_outside_the_shadow_the_door_is_shut(monkeypatch):
    monkeypatch.setitem(census._ACTIVE, "census", True)
    monkeypatch.delenv("NBX_CENSUS_EXTENTS", raising=False)
    assert census.walks_extents() is False
