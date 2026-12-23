"""The census derives a stretch the plan runs in slices of a token axis at each length its slices
take - the runtime's own split (`chunk_extents` over the slice count, `ChunkedPiece.run`) - for the
ops of its sliced passes only. Without it a certified-only run of SANA-Video at 16 GB missed every
key of its sliced linear-attention blocks: they launch at 4 of the 11 latent frames, not 11.

Injection (seen red, then restored green): the lengths taken from the planned slice instead of
`chunk_extents` -> 11 frames in slices of 5 derive 5 and 1, where the runtime runs 4, 4 and 3."""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "prism"))
import derived_census as D  # noqa: E402
import test_a_stretch_of_local_ops_runs_in_slices_with_its_halo as HALO  # noqa: E402
import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as G  # noqa: E402


def _plan(slice_, passes=2, first=G.FIRST, last=G.LAST):
    return {"layer_stream_chunks": {"c": [{"first_op": first, "last_op": last, "symbol": "s1",
                                           "slice": slice_, "count": 0, "passes": passes,
                                           "peak_bytes": 0}]}}


def test_a_sliced_stretch_is_keyed_at_each_length_its_slices_take(monkeypatch):
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: G._graph())
    miss = collections.Counter()
    got = D.sliced_bindings("M", "c", {"s0": 2, "s1": 11}, _plan(5), miss)
    assert not miss, miss
    assert sorted(b["s1"] for _ops, b in got) == [3, 4], got       # 11 in 3 slices: 4, 4, 3
    for ops, b in got:
        assert b["s0"] == 2
        assert "aten.bmm::0" in ops and "aten.bmm::1" in ops      # both passes touch the axis
        assert "aten.mul::0" not in ops                           # the piece before the stretch


def test_an_even_split_gives_one_length_and_no_stretch_none(monkeypatch):
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: G._graph())
    assert [b["s1"] for _o, b in D.sliced_bindings("M", "c", {"s0": 2, "s1": 12}, _plan(4),
                                                   collections.Counter())] == [4]
    # one slice reads the whole axis: the stretch is listed at that length, its ops derived nowhere else
    assert [b["s1"] for _o, b in D.sliced_bindings("M", "c", {"s0": 2, "s1": 3}, _plan(3),
                                                   collections.Counter())] == [3]
    assert D.sliced_bindings("M", "c", {"s0": 2, "s1": 3}, {}, collections.Counter()) == []


def test_a_stretch_the_executed_graph_plans_otherwise_is_named(monkeypatch):
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: G._graph())
    miss = collections.Counter()
    assert D.sliced_bindings("M", "c", {"s0": 2, "s1": 11}, _plan(5, passes=3), miss) == []
    assert any("plans 2 passes" in k and "the plan 3" in k for k in miss), miss
    miss = collections.Counter()
    D.sliced_bindings("M", "c", {"s0": 2, "s1": 11}, _plan(5, first="aten.nothing::0"), miss)
    assert any("not in the graph the executor runs" in k for k in miss), miss


def test_a_contraction_s_producer_is_derived_pinned_on_its_sliced_pass(monkeypatch):
    """The runtime computes a contraction's partial at the accumulator's width on its sliced pass
    (`ChunkedPiece._settle_sums` -> `GraphExecutor.pin_fp32_ops`), so the census derives that op's launch
    as an island; its reader, fed the sum stored back in the op's own dtype, is derived as it is.

    Injection (seen red, then restored green, 2026-10-21): `producers` emptied -> K^T V derived
    unpinned, the key a certified-only run of a half stretch would miss."""
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: G._graph())
    got = D.sliced_bindings("M", "c", {"s0": 2, "s1": 11}, _plan(5), collections.Counter())
    assert got
    for ops, _b in got:
        assert ops["aten.bmm::0"] is True, ops       # K^T V: the contraction over the tokens
        assert ops["aten.bmm::1"] is False, ops      # q @ kv reads the stored sum
        assert not any(p for u, p in ops.items() if u != "aten.bmm::0"), ops


def _launches(asked):
    """Stand-in deriver: one launch per op of the component, named by the length and the pin it is derived at."""
    def launches(comp, b, pins=frozenset()):
        asked.append((comp, b["s1"]))
        return [(u, "k", (comp, b["s1"], u in pins)) for u in ("before", "sum", "read", "after")]
    return launches


def test_an_op_run_in_slices_has_no_key_at_the_request_s_length():
    """`ChunkedPiece` never launches a sliced pass at the whole axis: a key there is certified for nothing, and on a
    large picture its sweep does not even fit the card (SANA 4K's decoder at 3328x4608)."""
    ops = {"sum": True, "read": False}
    sliced = [(ops, {"s1": 4}), (ops, {"s1": 3})]
    got = list(D.launched_whole_or_sliced(_launches([]), "c", "c", {"s1": 11}, sliced))
    assert sorted(k for u, _q, k in got if u in ops) == [
        ("c", 3, False), ("c", 3, True), ("c", 4, False), ("c", 4, True)], got
    assert [(u, k) for u, _q, k in got if u not in ops] == [
        ("before", ("c", 11, False)), ("after", ("c", 11, False))], got
    assert {(u, k[2]) for u, _q, k in got if u in ops} == {("sum", True), ("read", False)}


def test_a_component_without_a_sliced_stretch_is_derived_whole_once():
    asked = []
    got = list(D.launched_whole_or_sliced(_launches(asked), "c", "c", {"s1": 11}, []))
    assert [u for u, _q, _k in got] == ["before", "sum", "read", "after"] and asked == [("c", 11)]


def test_a_temporal_stream_s_piece_keeps_every_op_whole():
    """A stream's chunk graph runs on its own piece executors, which slice nothing."""
    got = list(D.launched_whole_or_sliced(_launches([]), "c", "c#stream_next", {"s1": 2}, [({"sum": True}, {"s1": 1})]))
    assert [(u, k[1]) for u, _q, k in got if k[0] == "c#stream_next"] == [
        ("before", 2), ("sum", 2), ("read", 2), ("after", 2)]


def test_an_axis_in_units_is_split_in_units_and_bound_in_the_symbol(monkeypatch):
    """A window's rows: the axis counts units of 2, the plan's slice too, and the graph's symbol is bound at the slice
    times the unit - 22 rows are 11 units, in 4, 4 and 3."""
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: G._graph())
    plan = _plan(5)
    plan["layer_stream_chunks"]["c"][0]["unit"] = 2
    miss = collections.Counter()
    got = D.sliced_bindings("M", "c", {"s0": 2, "s1": 22}, plan, miss)
    assert not miss, miss
    assert [b["s1"] for _ops, b in got] == [6, 8], got


def test_a_halo_stretch_is_keyed_at_the_rows_its_slices_read(monkeypatch):
    """12 rows in slices of 4 under a halo of 2: the ends read 6 rows, the middle 8, and no slice ever reads 4."""
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: HALO._graph())
    miss = collections.Counter()
    got = D.sliced_bindings("M", "c", {"s1": 12}, _plan(4, passes=1, first="conv1", last="conv3"), miss)
    assert not miss, miss
    assert [b["s1"] for _ops, b in got] == [6, 8], got
    assert all(ops == dict.fromkeys(("conv1", "silu", "up", "conv2", "conv3"), False) for ops, _b in got), got


def test_two_stretches_of_one_length_share_one_binding(monkeypatch):
    """The component is derived once per length, over the ops of every stretch that takes it."""
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: HALO._graph())
    plan = _plan(6, passes=1, first="conv1", last="silu")
    plan["layer_stream_chunks"]["c"] += _plan(6, passes=1, first="conv2", last="conv3")["layer_stream_chunks"]["c"]
    miss = collections.Counter()
    got = D.sliced_bindings("M", "c", {"s1": 12}, plan, miss)
    assert not miss, miss
    lengths = [b["s1"] for _ops, b in got]
    assert len(set(lengths)) == len(lengths), lengths
    shared = [set(ops) for ops, b in got if b["s1"] == 7]
    assert shared == [{"conv1", "silu", "conv2", "conv3"}], got


def test_a_key_owed_by_two_lengths_is_listed_once():
    """An op of the stretch whose key does not read the axis is formed at every slice: one key, one certificate."""
    ops = {"sum": True, "read": False}
    launches = lambda comp, b, pins=frozenset(): [(u, "k", "same") for u in ("before", "sum", "read")]
    listed = set(D.launched_whole_or_sliced(launches, "c", "c", {"s1": 11}, [(ops, {"s1": 4}), (ops, {"s1": 3})]))
    assert listed == {("before", "k", "same"), ("sum", "k", "same"), ("read", "k", "same")}
