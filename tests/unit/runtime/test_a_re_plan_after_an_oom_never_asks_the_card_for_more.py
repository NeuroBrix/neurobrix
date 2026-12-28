"""The plan given after a device out-of-memory in a sliced stretch takes strictly less there, never as much or more.

The case: a video decoder's stretch failed in slices of 8; the re-plan, under a larger budget, gave slices of 9. The
two plans differ, so the run took the second and failed again. No card: `RuntimeExecutor._replanned_plan` of both
branches, Prism's answers given."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.core.runtime.replan import Replan

COMP, OTHER = "decoder", "encoder"
MODES = pytest.mark.parametrize("mode", ["compiled", "triton"])


def _chunk(slice_, first="a::0"):
    return {"first_op": first, "last_op": "b::4", "symbol": "s1", "unit": 1, "slice": slice_, "host_reads": False}


def _plan(**slices):
    """A streamed plan, `slices`: {component: the slice of its one stretch}."""
    return SimpleNamespace(
        strategy="layer_streaming", cfg_split_components=(),
        components={c: SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], dtype="float16") for c in slices},
        layer_stream_chunks={c: [_chunk(s)] for c, s in slices.items()},
        layer_stream_sizes={c: {"s1": 128} for c in slices})


def _asked(mode, before, after, failed=COMP):
    E = branch_door.module("core.runtime.executor", mode=mode).RuntimeExecutor
    rt = E.__new__(E)
    rt.plan, rt.executors = before, {c: SimpleNamespace() for c in before.components}
    piece = before.layer_stream_chunks[failed][0]
    rt.strategy = SimpleNamespace(failed_pieces={failed: {**piece, "weight_bytes": 0}})
    rt._completed, rt._oom_strategies, rt._oom_observed = set(), set(), {}
    rt.replan = Replan(is_device_oom=lambda e: True, record_growth=lambda: None, solve=lambda **k: after)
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
