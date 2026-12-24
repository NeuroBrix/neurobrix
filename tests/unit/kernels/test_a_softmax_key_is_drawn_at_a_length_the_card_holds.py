"""A softmax key carries its row length's CLASS (the padded row): it is certified at the class's top when the card
holds it in and out within the capacity Prism plans against, else at the longest row of the class that does - a
length that forms the same key - and refused by name when none does. HAT-L at 2048 px on 16 GB forms 2 097 152 rows
of 576 (class 1 024): drawn at 1 024 the key asked the class's whole 16 GiB and its certification failed at malloc
(2026-10-22).

Injection (seen red, then restored green, 2026-10-22): `_softmax_shape` returning the key unchanged -> red."""
from __future__ import annotations

import pytest

from neurobrix.triton.kernels import autotune_certify as A
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.launch_keys import softmax_feat_bucket

CARD = 16 * 1024 ** 3


def test_a_key_the_card_holds_is_drawn_at_its_class_top():
    assert A._room(CARD).row_shape(1024, 256, "fp32", "fp32", "softmax") == (1024, 256)


def test_a_key_over_the_card_is_drawn_at_the_shortest_row_of_its_class():
    rows, feat = A._room(CARD).row_shape(2097152, 1024, "fp32", "fp32", "softmax")
    assert rows == 2097152 and feat == 513 and softmax_feat_bucket(feat) == 1024, (rows, feat)


def test_a_key_no_row_of_its_class_fits_is_refused_by_name():
    with pytest.raises(H.KeyTooLargeForClass):
        A._room(CARD).row_shape(25165824, 1024, "fp32", "fp32", "softmax")


# On a UNIFIED-memory device the bound is the key's phase price (`_refuse_unified`) and `_softmax_shape` was called
# with no card, so every padded-row key was drawn and priced at its class's top: the Mac's census on 00e31765 refused
# HAT-L's 1 572 864 - 2 621 440 rows of 1 024 at 21-27 GB of a 19 GB card (2026-10-24 07:18). Injection: the unified
# branch without `_unified_padded_row` -> the second case is refused, red.
SOFTMAX = "softmax.forward"
UNIFIED = 19 * 1024 ** 3


@pytest.fixture
def fp32_out(monkeypatch):
    monkeypatch.setattr(A.C, "output_dtype", lambda tuner, key: "fp32")


def test_on_unified_memory_a_key_whose_top_fits_is_drawn_at_its_top(fp32_out):
    key = (4096, 1024, False, "fp32", "fp32")
    assert A._unified_padded_row(SOFTMAX, None, key, UNIFIED) == key


def test_on_unified_memory_a_key_over_the_card_is_drawn_at_the_shortest_row(fp32_out):
    # 2 621 440 rows (since the host keeps only the oracle's windows, 1 572 864 x 1 024 holds at its top: 2026-11-07)
    key = (2621440, 1024, False, "fp32", "fp32")
    assert A.price_key(SOFTMAX, None, key)["peak"] > UNIFIED                       # its top: over the card
    drawn = A._unified_padded_row(SOFTMAX, None, key, UNIFIED)
    assert drawn[0] == 2621440 and drawn[1] == 513 and softmax_feat_bucket(drawn[1]) == 1024, drawn
    A._refuse_unified(SOFTMAX, None, drawn, UNIFIED)                               # the shortest row: held


def test_on_unified_memory_a_key_no_row_of_its_class_holds_is_still_refused(fp32_out, monkeypatch):
    from nbxtensor.ops import autotune_bucket as B
    monkeypatch.setattr(B, "ladder_for", lambda dim, profile=None: [(None, 1)])     # exact rows: none fewer in the class
    key = (25165824, 1024, False, "fp32", "fp32")
    drawn = A._unified_padded_row(SOFTMAX, None, key, UNIFIED)
    with pytest.raises(H.KeyTooLargeForClass):
        A._refuse_unified(SOFTMAX, None, drawn, UNIFIED)
