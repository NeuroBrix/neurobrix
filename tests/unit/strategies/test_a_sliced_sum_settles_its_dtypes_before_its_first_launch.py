"""A pass that sums a contraction over its slices decides, before its first launch, the dtype each sum is made in and the
one it is stored in, and pins the producer whose partial the engine would store narrower (`ChunkedPiece._settle_sums`).
The two branches hold one rule (R30), played here on both without a card: a stand-in executor answers the widths.

What this would do if the code were wrong: the unpinned op launched once before the pin is a kernel key no plan and no
census names; the widths asked at the whole length instead of a slice's read a product of 4 rows or fewer (always stored
in 32 bits) for a longer one, and the pass meets a partial of a dtype it did not decide; a partial of another dtype
summed in silence would round once a slice."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from nbxtensor import DType

SUM, OTHER = "aten.bmm::0::out_0", "aten.add::0::out_0"


@pytest.fixture(params=["pytorch", "triton"])
def side(request):
    if request.param == "pytorch":
        from neurobrix.pytorch.strategies import chunked_piece as module
        return SimpleNamespace(module=module, stitch=module, dtype=lambda name: getattr(torch, name))
    from neurobrix.triton.strategies import chunked_piece as module
    return SimpleNamespace(module=module, stitch=module._axis_slices, dtype=lambda name: getattr(DType, name))


class _Executor:
    """What the piece asks of a pass's executor: the widths, the accumulator, the pin. `log` keeps the order."""

    def __init__(self, side, stored, log):
        self._dag = {"ops": {"aten.bmm::0": {"output_tensor_ids": [SUM]}, "aten.add::0": {"output_tensor_ids": [OTHER]}},
                     "segment_input_names": ["x"], "tensors": {}}
        self._side, self._stored, self.log = side, stored, log
        self.device = None

    def stored_dtypes(self, shape_of, seams):
        self.log.append(("widths", shape_of(SUM), seams))
        return {SUM: self._side.dtype(self._stored)}

    def accumulation_dtype(self, dtype):
        assert dtype == self._side.dtype(self._stored)
        return self._side.dtype("float32")

    def pin_fp32_ops(self, uids):
        self.log.append(("pin", set(uids)))

    def load_weights(self, nbx_path, component):
        self.log.append(("load", component))

    def unload_weights(self):
        self.log.append(("unload",))


def _symbol(sid):
    return {"type": "symbol", "symbol_id": sid, "id": sid}


def _piece(side, **plan):
    piece = side.module.ChunkedPiece.__new__(side.module.ChunkedPiece)
    piece._plan = SimpleNamespace(**{"contractions": {SUM}, "layouts": {}, "norms": {}, "inputs": [], "outputs": [],
                                     "margin": 0, "cyclic": False, "passes": [], **plan})
    piece._axis = SimpleNamespace(dims=lambda tid: [2, _symbol("s_rows"), _symbol("s_other")], tensors={"x": {}}, ops={})
    piece._sym, piece._sums = "s_rows", {}
    return piece


def _settle(side, piece, cp, ex, rows=6):
    fed = SimpleNamespace(dtype=side.dtype("float16"))
    piece._settle_sums(cp, ex, ["x"], {"x": fed}.__getitem__, {"s_rows": 100, "s_other": 77}.__getitem__, rows)


CHUNKED = SimpleNamespace(chunked=True, targets=[OTHER, SUM])


def test_a_narrower_partial_is_pinned_once_and_its_widths_are_asked_at_the_slice_s_own_length(side):
    ex = _Executor(side, "float16", [])
    piece = _piece(side)
    _settle(side, piece, CHUNKED, ex)
    assert ex.log == [("widths", [2, 6, 77], {"x": "float16"}), ("pin", {"aten.bmm::0"})]
    assert piece._sums == {SUM: (side.dtype("float32"), side.dtype("float16"))}      # the sum alone, not the other target
    _settle(side, piece, CHUNKED, ex)
    assert len(ex.log) == 2                                                          # settled once for the piece


def test_a_partial_stored_at_the_accumulator_s_width_is_not_pinned(side):
    ex = _Executor(side, "float32", [])
    piece = _piece(side)
    _settle(side, piece, CHUNKED, ex)
    assert [step[0] for step in ex.log] == ["widths"]
    assert piece._sums == {SUM: (side.dtype("float32"),) * 2}


def test_a_pass_that_runs_whole_sums_nothing_and_asks_nothing(side):
    ex = _Executor(side, "float16", [])
    piece = _piece(side)
    _settle(side, piece, SimpleNamespace(chunked=False, targets=[SUM]), ex)
    assert ex.log == [] and piece._sums == {}


@pytest.fixture
def running(side):
    """A piece of two passes over 10 units of 3 rows in slices of 4 with a halo of 1: the first sliced, the second
    whole. `running.log`: what `run` asks, in order; a pass's launch is a stand-in that reads its inputs."""
    log = []
    sliced, whole = SimpleNamespace(chunked=True, targets=[]), SimpleNamespace(chunked=False, targets=[])
    piece = _piece(side, passes=[sliced, whole], margin=1)
    piece._passes, piece._loaded, piece._nbx = [_Executor(side, "float16", log) for _ in range(2)], True, (None, "part")
    piece._unit, piece._slice = 3, 4
    piece._holder = SimpleNamespace(_dag={"output_tensor_ids": [], "tensors": {}})
    piece._symbols = lambda feed: {"s_rows": 30}.__getitem__
    piece._settle_sums = lambda cp, ex, names, given, value, rows: log.append(("settle", rows))
    piece._run_pass = lambda cp, ex, names, given, reads, *rest: log.append(("launch", list(reads), given("x")))
    return SimpleNamespace(piece=piece, log=log)


def test_each_pass_settles_its_sums_at_its_own_slice_s_rows_before_it_loads_and_launches(running):
    running.piece.run({"x": "fed"})
    # the first slice reads its 4 units and one of halo: 5 units of 3 rows; the whole pass reads its 30 rows
    assert running.log == [
        ("settle", 15), ("load", "part"), ("launch", [(0, 4, 0, 5), (4, 4, 3, 6), (8, 2, 7, 3)], "fed"), ("unload",),
        ("settle", 30), ("load", "part"), ("launch", [(0, 10, 0, 10)], "fed"), ("unload",)]


def test_a_pass_input_nobody_makes_is_named(running):
    running.piece._run_pass = lambda cp, ex, names, given, *rest: given("nowhere")
    with pytest.raises(RuntimeError, match="pass input 'nowhere' is neither fed nor made"):
        running.piece.run({"x": "fed"})
    assert running.log[-1] == ("unload",)


@pytest.mark.parametrize("came, refused", [("float32", False), ("float16", True)])
def test_a_partial_of_another_dtype_than_the_one_settled_is_refused_by_name(side, monkeypatch, came, refused):
    ex = _Executor(side, "float16", [])
    ex._dag["segment_input_names"] = []
    part = SimpleNamespace(dtype=side.dtype(came))
    ex.run = lambda feed: {SUM: part}
    monkeypatch.setattr(side.module, "output_key", lambda meta, tid: tid)
    monkeypatch.setattr(side.stitch, "accumulate", lambda total, piece_part, dtype: (total or 0) + 1)
    monkeypatch.setattr(side.stitch, "store", lambda total, dtype: (total, dtype))
    piece = _piece(side)
    piece._sums = {SUM: (side.dtype("float32"), side.dtype("float16"))}
    done = {}
    launch = lambda: piece._run_pass(SimpleNamespace(chunked=True, targets=[SUM]), ex, [], None,
                                     [(0, 4, 0, 4), (4, 4, 4, 4)], done, 8, {}, set(), (), {})
    if refused:
        with pytest.raises(RuntimeError, match=f"partial of {SUM} came float16, not the float32"):
            launch()
    else:
        launch()
        assert done == {SUM: (2, side.dtype("float16"))}
