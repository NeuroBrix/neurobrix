"""A device out-of-memory inside a piece of a streamed component is a measure of that stretch, given to Prism and kept on
disk (`core/memory/observed_demand.py stretches`). A stretch that fails for the first time in a run is new to Prism, which
cuts it finer at the same strategy; the same stretch failing twice goes below it, so a run never asks the same thing
without end. The two guidance origins stay apart, and the next launch reads the file alone.

No card: `RuntimeExecutor._replan_after_oom` of the Triton branch, its strategy's word and its plan given."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.memory import observed_demand as od
from neurobrix.core.runtime.replan import Replan
from neurobrix.triton.core.runtime.executor import RuntimeExecutor

COMP, KEY = "decoder", ("Sana", "triton", "volta")
SIZES = {"s0": 1, "s1": 128}


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.dtype.calibration.STORE_ROOT", str(tmp_path / "store"))
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))


def _piece(slice_=65, weight_mb=20, **changed):
    return {"first_op": "a::0", "last_op": "b::4", "symbol": "s1", "unit": 1, "slice": slice_, "host_reads": False,
            "weight_bytes": weight_mb * od.MB, **changed}


def _runtime(split=False, sizes=SIZES):
    """The executor, and what each of its re-plans asked: (`again`, the demands observed so far)."""
    rt, asked = object.__new__(RuntimeExecutor), []
    rt.plan = SimpleNamespace(
        strategy="layer_streaming", components={COMP: SimpleNamespace(strategy="layer_streaming")},
        component_memory={COMP: SimpleNamespace(weight_mb=600.0, overhead_bytes=5 * od.MB)},
        cfg_split_components=(COMP,) if split else (), layer_stream_sizes={COMP: sizes} if sizes else {})
    rt.strategy = SimpleNamespace(failed_pieces={})
    rt.executors, rt._completed, rt._replanned = {}, set(), set()
    rt._oom_strategies, rt._oom_observed = set(), {}
    rt.replan = Replan(
        is_device_oom=lambda e: True, record_growth=lambda: None, solve=lambda **k: None,
        record_observed=lambda c, mb, split=False, stretch=None: od.record_persisted(*KEY, c, mb, split=split,
                                                                                    stretch=stretch))
    rt._release_for_a_new_plan = lambda: False
    rt._take_plan = lambda *a: None
    rt._held_beside_after_replan = lambda *a: []

    def replanned(comp, said, held, again=False):
        asked.append((again, od.stretches_of(rt._oom_observed, comp, split)))
        return rt.plan, []
    rt._replanned_plan = replanned
    return rt, asked


def _fail(rt, piece, demand_mb):
    rt.strategy.failed_pieces = {COMP: piece} if piece else {}
    rt._replan_after_oom(COMP, "GPU malloc failed", demand_mb=demand_mb)


def _record(piece, mb, split=False):
    return {**{k: v for k, v in piece.items() if k != "weight_bytes"}, "sizes": SIZES, "split": split,
            "activation_mb": mb}


def test_the_measure_is_the_demand_less_the_weights_of_the_pieces_on_the_card():
    rt, asked = _runtime()
    _fail(rt, _piece(), 14_025.0)
    want = _record(_piece(), 14_000.0)                 # 14025 - 20 on the card - 5, not less the component's 600
    assert asked == [(False, [want])]
    # the next launch has the file alone
    assert od.load_persisted(*KEY) == {COMP: {"activation_mb": 14_000.0, "stretches": [want]}}


def test_a_new_stretch_is_asked_again_at_the_same_strategy_and_the_same_one_below_it():
    rt, asked = _runtime()
    _fail(rt, _piece(65), 14_025.0)
    _fail(rt, _piece(61), 13_925.0)                    # cut finer, refused too: a second measure
    _fail(rt, _piece(61), 14_225.0)                    # that same stretch again: nothing new to cut by
    assert [again for again, _ in asked] == [False, False, True]
    assert [(s["slice"], s["activation_mb"]) for s in asked[-1][1]] == [(61, 14_200.0), (65, 14_000.0)]
    assert od.load_persisted(*KEY)[COMP]["stretches"] == asked[-1][1]


@pytest.mark.parametrize("piece,sizes", [(None, SIZES), (_piece(), None), ({"weight_bytes": 20 * od.MB}, SIZES)],
                         ids=["outside-any-piece", "no-priced-sizes", "no-order"])
def test_a_failure_that_measures_no_stretch_descends_as_before(piece, sizes):
    rt, asked = _runtime(sizes=sizes)
    _fail(rt, piece, 14_025.0)
    _fail(rt, piece, 14_025.0)
    assert asked == [(False, []), (True, [])]
    assert COMP in od.load_persisted(*KEY) and not isinstance(od.load_persisted(*KEY)[COMP], dict)


def test_a_split_measure_and_a_batch_measure_of_one_stretch_stay_apart():
    for split, demand in ((True, 7_025.0), (False, 14_025.0)):
        rt, asked = _runtime(split=split)
        _fail(rt, _piece(), demand)
        assert asked == [(False, [_record(_piece(), demand - 25.0, split)])]
    kept = od.load_persisted(*KEY)
    assert od.stretches_of(kept, COMP, True) == [_record(_piece(), 7_000.0, True)]
    assert od.stretches_of(kept, COMP, False) == [_record(_piece(), 14_000.0)]
    assert (kept[COMP]["split_activation_mb"], kept[COMP]["activation_mb"]) == (7_000.0, 14_000.0)


def test_the_file_and_the_run_merge_to_the_larger_measure_of_each_stretch():
    low, high, other = _record(_piece(), 100.0), _record(_piece(), 300.0), _record(_piece(61), 200.0)
    merged = od.merge_observed({COMP: {"activation_mb": 300.0, "stretches": [high]}},
                               {COMP: {"activation_mb": 200.0, "stretches": [low, other]}})
    assert od.stretches_of(merged, COMP, False) == [other, high]
    assert merged[COMP]["activation_mb"] == 300.0


def test_a_lower_measure_of_another_stretch_is_kept_beside_the_floor():
    od.record_persisted(*KEY, COMP, 300.0, stretch=_record(_piece(), 300.0))
    assert od.record_persisted(*KEY, COMP, 200.0, stretch=_record(_piece(61), 200.0)) == 300.0
    entry = od.load_persisted(*KEY)[COMP]
    assert entry["activation_mb"] == 300.0 and [s["slice"] for s in entry["stretches"]] == [61, 65]
