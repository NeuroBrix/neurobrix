"""The zero3 window (`zero3_window.zero3_window_mb`, both Prism twins) charges each block once: the ratchet holds the
block it computes and prefetches a LATER one (a block already on the card is never copied again), so its bound is the
two largest distinct blocks — one block when the component has one. Two equal blocks keep their charge, and a non-block
weight crossing beside a block keeps its own bound.

What each test would do if the code were wrong: a one-block component charged twice its block, and forced zero3 then
refused on a card that holds it (red); two unequal blocks charged as twice the larger (red)."""
from __future__ import annotations

import importlib

import pytest

MB = 1024 * 1024
TWINS = ("neurobrix.pytorch.prism.zero3_window", "neurobrix.triton.prism.zero3_window")


def _blocks(block_mbs, tables_mb=()):
    sizes = {f"blocks.{i}.w": int(b * MB) for i, b in enumerate(block_mbs)}
    sizes.update({f"table{i}": int(t * MB) for i, t in enumerate(tables_mb)})
    return {"blocks": {i: [f"blocks.{i}.w"] for i in range(len(block_mbs))},
            "block_sizes": {i: float(b) for i, b in enumerate(block_mbs)},
            "non_block_keys": [f"table{i}" for i in range(len(tables_mb))],
            "key_sizes": sizes}


@pytest.mark.parametrize("twin", TWINS)
def test_the_only_block_is_charged_once(twin):
    zw = importlib.import_module(twin)
    assert zw.zero3_window_mb(_blocks([300.0]), None) == pytest.approx(300.0)


@pytest.mark.parametrize("twin", TWINS)
def test_two_unequal_blocks_are_charged_each_once(twin):
    zw = importlib.import_module(twin)
    assert zw.zero3_window_mb(_blocks([300.0, 100.0, 100.0]), None) == pytest.approx(400.0)


@pytest.mark.parametrize("twin", TWINS)
def test_two_equal_blocks_keep_their_charge(twin):
    zw = importlib.import_module(twin)
    assert zw.zero3_window_mb(_blocks([100.0] * 10), None) == pytest.approx(200.0)


@pytest.mark.parametrize("twin", TWINS)
def test_a_non_block_weight_beside_a_block_keeps_its_bound(twin):
    zw = importlib.import_module(twin)
    blocks = _blocks([300.0], tables_mb=(500.0,))
    assert zw.zero3_window_mb(blocks, 0.0) == pytest.approx(800.0)      # the table crosses beside the block
    assert zw.zero3_window_mb(blocks, 500.0) == pytest.approx(300.0)    # the grant holds it: the block alone
