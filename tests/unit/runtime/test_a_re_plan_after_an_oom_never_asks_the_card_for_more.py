"""The plan given after a device out-of-memory in a sliced stretch takes strictly less there, never as much or more.

The case: a video decoder's stretch failed in slices of 8; the re-plan, under a larger budget, gave slices of 9. The
two plans differ, so the run took the second and failed again. No card: `RuntimeExecutor._replanned_plan` of both
branches, Prism's answers given."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.core.memory import observed_demand as od
from neurobrix.core.runtime.replan import Replan

COMP, OTHER = "decoder", "encoder"
MODES = pytest.mark.parametrize("mode", ["compiled", "triton"])


ORDER = ["a::0", "a::1", "b::4", "c::0", "c::1"]


def _chunk(slice_, first="a::0"):
    return {"first_op": first, "last_op": "b::4", "symbol": "s1", "unit": 1, "slice": slice_, "host_reads": False}


def _plan(**slices):
    """A streamed plan, `slices`: {component: the slice of its one stretch}."""
    return SimpleNamespace(
        strategy="layer_streaming", cfg_split_components=(),
        components={c: SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], dtype="float16") for c in slices},
        layer_stream_chunks={c: [_chunk(s)] for c, s in slices.items()},
        layer_stream_sizes={c: {"s1": 128} for c in slices},
        layer_stream_graph={c: "9f2c41d07be3" for c in slices})          # the fingerprint of the graph, never the graph


def _staged(slice_len, first="a::0", last="b::4", axis=2):
    """A plan whose decoder is cut from host memory in one chain."""
    plan = _plan(decoder=8)
    plan.layer_stream_chunks = {}
    plan.layer_stream_host_staged = {COMP: [{"first_op": first, "last_op": last, "split_axis": axis,
                                             "slice_len": slice_len}]}
    return plan


def _asked(mode, before, after, failed=COMP, live=None, asked=None):
    """`live`: what the release found the run's own tensors still hold, {device: MB}; `asked`: the solve's kwargs."""
    E = branch_door.module("core.runtime.executor", mode=mode).RuntimeExecutor
    rt = E.__new__(E)
    rt.plan, rt.executors = before, {c: SimpleNamespace() for c in before.components}
    cut = before.layer_stream_chunks or {c: [{k: s[k] for k in ("first_op", "last_op")} for s in staged]
                                         for c, staged in before.layer_stream_host_staged.items()}
    piece = cut[failed][0]
    rt.strategy = SimpleNamespace(failed_pieces={failed: {**piece, "order": ORDER, "weight_bytes": 0}})
    rt._completed, rt._oom_strategies, rt._oom_observed = set(), set(), {}
    if live is not None:
        rt._live_left = live
    rt.replan = Replan(is_device_oom=lambda e: True, record_growth=lambda: None,
                       solve=lambda **k: (asked if asked is not None else []).append(k) or after)
    return rt._replanned_plan(failed, f"{failed} ran out of device memory", {})


@MODES
def test_a_coarser_slice_of_the_failed_stretch_is_refused_by_name(mode):
    with pytest.raises(RuntimeError, match=r"a::0.*slices? of 9.*8"):
        _asked(mode, _plan(decoder=8), _plan(decoder=9))


@MODES
def test_the_same_slice_is_refused_though_another_component_changes(mode):
    with pytest.raises(RuntimeError, match=r"a::0"):
        _asked(mode, _plan(decoder=8, encoder=4), _plan(decoder=8, encoder=3))


@MODES
def test_a_finer_slice_is_taken_and_a_second_failure_asks_for_less_again(mode):
    second, _ = _asked(mode, _plan(decoder=8), _plan(decoder=7))
    third, changed = _asked(mode, second, _plan(decoder=6))
    assert changed == [COMP] and third.layer_stream_chunks[COMP][0]["slice"] == 6


@MODES
def test_the_rule_is_the_failed_component_s_alone(mode):
    """The encoder failed: its slice falls; the decoder, which refused nothing, may take a coarser one."""
    plan, changed = _asked(mode, _plan(decoder=8, encoder=4), _plan(decoder=9, encoder=3), failed=OTHER)
    assert sorted(changed) == [COMP, OTHER] and plan.layer_stream_chunks[OTHER][0]["slice"] == 3


@MODES
def test_two_names_of_the_same_real_slice_are_the_same_slice(mode):
    """128 rows in slices of 63 and of 50 both run 3 passes of 43 at most: the second asks the card nothing less."""
    with pytest.raises(RuntimeError, match=r"slices of 43 s1, no finer than the 43"):
        _asked(mode, _plan(decoder=63), _plan(decoder=50))


@MODES
def test_a_stretch_drawn_otherwise_over_the_same_ops_is_compared_too(mode):
    after = _plan(decoder=8)
    after.layer_stream_chunks[COMP] = [_chunk(8, first="a::1")]
    with pytest.raises(RuntimeError, match=r"'a::1'"):
        _asked(mode, _plan(decoder=8), after)
    elsewhere = {**_chunk(64, first="c::0"), "last_op": "c::1"}
    after.layer_stream_chunks[COMP] = [_chunk(7), elsewhere]             # another stretch may run as coarse as it fits
    assert _asked(mode, _plan(decoder=8), after)[1] == [COMP]


@MODES
def test_a_chain_cut_from_host_memory_is_compared_by_its_axis_and_slice(mode):
    for again in (_staged(96), _staged(64, first="a::1")):
        with pytest.raises(RuntimeError, match=r"cut from host memory in slices of \d+, no finer than the 64"):
            _asked(mode, _staged(64), again)
    for other in (_staged(32), _staged(64, axis=1), _staged(64, first="c::0", last="c::1")):
        assert _asked(mode, _staged(64), other)[1] == [COMP]


@MODES
def test_another_request_is_another_measure(mode):
    after = _plan(decoder=9)
    after.layer_stream_sizes = {COMP: {"s1": 64}}
    assert _asked(mode, _plan(decoder=8), after)[1] == [COMP]


@MODES
def test_prism_is_told_what_the_run_still_holds_and_only_then(mode):
    for live, given in (({"cuda:0": 700.0}, {"live_before": {"cuda:0": 700.0}}), ({}, {}), (None, {})):
        asked = []
        _asked(mode, _plan(decoder=8), _plan(decoder=7), live=live, asked=asked)
        assert [{k: v for k, v in kw.items() if k == "live_before"} for kw in asked] == [given]


def test_a_larger_card_keeps_the_need_and_not_the_slice_of_a_smaller_one():
    observed = {COMP: {"stretches": [{**_chunk(8), "sizes": {"s1": 128}, "split": False, "activation_mb": 900.0,
                                      "budget_mb": 1000.0, "card_mb": 16151.0}]}}
    marks = lambda card: [bool(s.get("smaller_card")) for s in od.stretches_of(observed, COMP, False, card)]
    assert marks(32768.0) == [True] and marks(16151.0) == [False] and marks(8192.0) == [False]
    assert "smaller_card" not in observed[COMP]["stretches"][0]          # said to the cut that asks, never recorded


def test_the_same_stretch_refused_by_two_cards_is_two_measures():
    """What the 16 GB card refused forbids nothing on the 32 GB one: merged, one of the two would answer for both."""
    small = {**_chunk(8), "sizes": {"s1": 128}, "split": False, "activation_mb": 900.0, "budget_mb": 1000.0,
             "card_mb": 16151.0}
    large = {**small, "budget_mb": 2000.0, "card_mb": 32768.0}
    assert od.merged_stretches([small], [large]) == [small, large]


def test_the_triton_memory_line_counts_the_pool_s_free_blocks_once(monkeypatch):
    """The driver door hands out 5 MB, 2 of them free in the pool: 3 are live."""
    streaming = branch_door.module("strategies.layer_streaming", mode="triton")
    monkeypatch.setattr(streaming, "_nbx_memory", SimpleNamespace(bytes_in_use=lambda i: 5 << 20,
                                                                  pool_cached_bytes=lambda i: 2 << 20))
    assert streaming._device_line(SimpleNamespace(device="")) == "device live 3 MB, pool cached 2 MB"


def test_the_triton_failure_says_the_memory_held_outside_the_run_and_never_counts_it():
    """16 GiB of card, 1 GiB free, 13 GiB live: 2 GiB are not this run's. Said, and absent from the need recorded."""
    outside_mb = branch_door.module("core.runtime.card_memory", mode="triton").outside_mb
    gib = 1024 ** 3

    class Oom(RuntimeError):
        driver_total, driver_free, live, requested = 16 * gib, 1 * gib, 13 * gib, 4 * gib
    try:
        raise RuntimeError("Failed at op b::4") from Oom("out of memory")
    except RuntimeError as exc:
        assert outside_mb(exc) == 2048.0
    assert outside_mb(RuntimeError("no figures")) is None
