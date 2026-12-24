"""On unified memory a padded-row class is drawn at the first size its phase price fits, in the order a discrete card
follows (`nbxtensor.ops.autotune_harness.Room.row_shape`): the class's top, its shortest row at the same rows, that row at
the fewest rows of their class. The unified certifier stopped at the second: a one-row `amax` of 2**31 values, keyed at
the 8 rows of its class, was refused at 8 rows. What this test does if the code were wrong: the floor left out, read on
another ladder or taken before the shorter row -> a drawn size below is another one, red."""
from __future__ import annotations

import pytest

from nbxtensor import kernel_names
from nbxtensor.ops import autotune_bucket as B
from nbxtensor.ops import autotune_harness as H
from neurobrix.triton.kernels import autotune_certify as A

GiB = 1024 ** 3
FP32 = ("fp32",) * 6
ROWS, TOP, SHORT = 64, 1 << 20, (1 << 19) + 1
FLOORS = {B.REDUCE_ROWS: 57, B.SOFTMAX_ROWS: 49, B.LAYER_NORM_ROWS: 33, B.RMS_NORM_ROWS: 61, "M": 63}
QUALS = sorted(A._ROW_LADDERS)


@pytest.fixture
def ladders(monkeypatch):
    """Each row ladder its own step, so the floor of 64 rows names the ladder read; no profile is."""
    steps = {dim: [(None, ROWS - floor + 1)] for dim, floor in FLOORS.items()} | {"elements": [(None, 8)]}
    real = B.ladder_for
    monkeypatch.setattr(B, "ladder_for", lambda dim, profile=None: steps.get(dim) or real(dim, profile))
    monkeypatch.setattr(A.C, "output_dtype", lambda tuner, key: "fp32")


def _key(qual, rows=ROWS, feat=TOP):
    flags = {"softmax.forward": 1, "softmax.forward_looped": 1, "layernorm.forward": 3, "rmsnorm.forward": 2,
             "rmsnorm.residual_fused": 2, "groupnorm.forward": 3}.get(qual, 0)
    return (rows, feat) + (False,) * flags + FP32


def test_a_one_row_reduction_is_drawn_at_one_row(monkeypatch):
    real = B.ladder_for
    monkeypatch.setattr(B, "ladder_for", lambda dim, profile=None: [(None, 8)] if dim == B.REDUCE_ROWS else real(dim, profile))
    monkeypatch.setattr(A.C, "output_dtype", lambda tuner, key: "fp32")
    key, card = (8, 1 << 31, "fp32", "fp32"), 64 * GiB      # 48.25 GiB at one row of the shorter length, 84.25 at 8
    drawn = A._unified_padded_row("amax.forward", None, key, card)
    assert drawn == (1, (1 << 30) + 1, "fp32", "fp32")
    A._refuse_unified("amax.forward", None, drawn, card)                    # held
    with pytest.raises(H.KeyTooLargeForClass):
        A._refuse_unified("amax.forward", None, (8,) + drawn[1:], card)     # at 8 rows: refused


@pytest.mark.parametrize("qual", [q for q in QUALS if q != "rmsnorm.residual_fused"])
def test_each_size_is_tried_in_the_order_of_a_discrete_card(ladders, monkeypatch, qual):
    key, floor = _key(qual), FLOORS[A._ROW_LADDERS[qual]]
    order = [(ROWS, TOP), (ROWS, SHORT), (floor, SHORT)]
    prices = [A.price_key(qual, None, size + key[2:])["peak"] for size in order]
    assert prices == sorted(prices, reverse=True) and len(set(prices)) == 3, prices
    for size, price in zip(order, prices):
        assert A._unified_padded_row(qual, None, key, price) == size + key[2:]
    nothing = A._unified_padded_row(qual, None, key, prices[-1] - 1)        # no size fits: the smallest, refused
    assert nothing == order[-1] + key[2:]
    with pytest.raises(H.KeyTooLargeForClass):
        A._refuse_unified(qual, None, nothing, prices[-1] - 1)


@pytest.mark.parametrize("qual", QUALS)
def test_the_ladder_is_the_one_the_library_draws_the_family_on(ladders, qual):
    class Seen(Exception):
        pass

    class Spy(H.Room):
        def row_shape(self, *_a, ladder=None, **_k):
            raise Seen(ladder)
    with pytest.raises(Seen) as seen:
        H.synthesize(qual, None, _key(qual), None, room=Spy(GiB, GiB), out_dt="fp32")
    assert seen.value.args == (A._ROW_LADDERS[qual],)


def test_every_padded_row_kernel_has_its_ladder():
    padded = {q for q in H._FAMILIES if kernel_names.traits(q).padded_row}
    assert padded and padded <= set(A._ROW_LADDERS)


def test_a_row_no_shorter_row_forms_keeps_its_rows(ladders, monkeypatch):
    monkeypatch.setattr(H, "shortest_row", lambda feat: None)
    key = _key("amax.forward")
    assert A._unified_padded_row("amax.forward", None, key, 1) == key


def test_a_kernel_with_no_price_is_drawn_at_its_top(ladders):
    key = _key("rmsnorm.residual_fused")
    assert A.price_key("rmsnorm.residual_fused", None, key) is None
    assert A._unified_padded_row("rmsnorm.residual_fused", None, key, 1) == key


def test_a_kernel_with_no_class_to_shrink_is_drawn_as_filed(ladders):
    key = (4096, 4096, 4096, True, True, "fp32", "fp32", "fp32")
    assert A._unified_padded_row("matmul", None, key, 1) == key
    assert A._unified_padded_row("amax.forward", None, _key("amax.forward"), None) == _key("amax.forward")
