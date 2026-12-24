"""A decoder streamed piece by piece holds pieces of itself between runs in what the card leaves. Its KV cache lives in
the same room: with no length named by the request, holding pieces to the last byte left a gemma-31B plan 278 positions
on a 16 GB card. The cut now leaves the cache the room of an ordinary answer first, half or a quarter of it where no cut
fits beside it all, and never refuses a plan for it; a request that names its length is reserved exactly that. No card."""
from __future__ import annotations

import importlib

import pytest

from neurobrix.core.state.price import UNNAMED_ANSWER_TOKENS, kv_min_tokens

MB = 1024 * 1024
BRANCHES = ("pytorch", "triton")


def _chain(n_blocks: int, weight_mb: int, act_mb: int) -> dict:
    """`n_blocks` repeated blocks, each one weighted op (bfloat16), no module names."""
    w_elems, a_elems = weight_mb * MB // 2, act_mb * MB // 2
    tensors = {"x0": {"shape": [a_elems], "dtype": "bfloat16", "is_parameter": False}}
    ops, order, prev = {}, [], "x0"
    for i in range(n_blocks):
        tensors[f"p{i}"] = {"shape": [w_elems], "dtype": "bfloat16", "is_parameter": True, "weight_name": f"w{i}"}
        tensors[f"x{i + 1}"] = {"shape": [a_elems], "dtype": "bfloat16", "is_parameter": False}
        ops[f"o{i}"] = {"input_tensor_ids": [prev, f"p{i}"], "output_tensor_ids": [f"x{i + 1}"]}
        order.append(f"o{i}")
        prev = f"x{i + 1}"
    return {"tensors": tensors, "ops": ops, "execution_order": order}


def _cut(branch, wanted_mb, room_mb=40):
    """(the cut, the rooms `hybrid` was asked for in MB) of a 60 MB decoder in `room_mb` with `wanted_mb` for its cache."""
    layers = importlib.import_module(f"neurobrix.{branch}.prism.layer_partition")
    rule = importlib.import_module(f"neurobrix.{branch}.prism.per_card_kv").cut_beside_the_cache
    cutter, rooms = layers.LayerPartitioner(_chain(12, weight_mb=5, act_mb=2)), []

    def hybrid(room):
        rooms.append(room // MB)
        return cutter.hybrid(room)

    return rule(hybrid, room_mb * MB, wanted_mb * MB), rooms


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_cache_keeps_its_room_and_pieces_are_held_in_the_rest(branch):
    """The cut that gives the cache 10 of 40 MB holds fewer pieces than the greedy one, and stays within the other 30."""
    greedy, _ = _cut(branch, 0)
    part, rooms = _cut(branch, 10)
    assert rooms == [30]
    assert part.fits and part.resident
    assert part.peak_resident_bytes <= 30 * MB < greedy.peak_resident_bytes


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_room_too_small_for_all_of_it_gives_the_cache_half_then_a_quarter(branch):
    """38 of 40 MB leave no window, 19 do; 76 MB is more than the card and so is its half, a quarter is not."""
    part, rooms = _cut(branch, 38)
    assert rooms == [2, 21] and part.fits and part.peak_resident_bytes <= 21 * MB
    part, rooms = _cut(branch, 76)
    assert rooms == [2, 21] and part.fits


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_cache_no_cut_fits_beside_never_refuses_the_plan(branch):
    """A cache far beyond the card is given up, not the plan: the cut is the one made with nothing kept."""
    greedy, _ = _cut(branch, 0)
    part, rooms = _cut(branch, 4000)
    assert rooms == [40]
    assert part.peak_resident_bytes == greedy.peak_resident_bytes and part.resident == greedy.resident


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("wanted_mb", [0, -5])
def test_a_named_length_already_reserved_changes_nothing(branch, wanted_mb):
    """The window already carries the length the request named: nothing more is kept."""
    assert _cut(branch, wanted_mb)[1] == [40]


def test_the_answer_kept_counts_only_when_no_length_is_named():
    assert kv_min_tokens(0, 32, False, 300) == 301
    assert kv_min_tokens(0, 32, False, 300, UNNAMED_ANSWER_TOKENS) == 300 + UNNAMED_ANSWER_TOKENS
    assert kv_min_tokens(120, 32, False, 300, UNNAMED_ANSWER_TOKENS) == kv_min_tokens(120, 32, False, 300) == 152
