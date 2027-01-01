"""A stretch the card refused comes back in strictly finer slices, and its output is stitched where the plan prices it.

The case: a video decoder streamed in pieces on a 16 GB card. Its stretch, cut at slice 8, ran out of device memory
below its price: the measure refuted nothing, the next budget was larger, and the plan came back at slice 9. Its whole
output was made on the card although the next piece finds it on the host.

Held here, no card, in both branches' partitioners and in the PyTorch pieces on the CPU:
  * a measure at the same sizes, even under the price, forbids the slice that failed and every larger one;
  * the budget a stretch failed under is kept with its measure: a larger one at the next plan, or the next launch, buys
    nothing at those sizes;
  * a stretch that failed in slices of one is refused by name;
  * `host_outputs`: a stretch whose whole output does not fit beside its slices stitches it on the host. Asked for by the
    solver, taken only where the card cannot hold the output, never for an output the component declares."""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from neurobrix.core.memory import observed_demand as od
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner as PyTorchPartitioner
from neurobrix.triton.prism.layer_partition import LayerPartitioner as TritonPartitioner
from tests._no_device import triton_device
from tests.unit.prism._cut_graphs import B, COMPONENT, D, S0, S1, T_BUILD, X, _op, _ref, _t, token_axis_graph

SEQ = 4096
SIZES = {"s0": B, "s1": SEQ}
MAP = B * SEQ * D * 4                      # one value over the whole axis
BUDGET = MAP * 5 // 2                      # under the sum's two inputs and output, over any other op
WEIGHTS = {"wp": D * 4, "wq": D * 4}
BRANCHES = pytest.mark.parametrize("cutter", [PyTorchPartitioner, TritonPartitioner], ids=["pytorch", "triton"])


def _mean(g, tid):
    """`g` ending in a mean of `tid` over the tokens, its one declared output: `tid` is read by a later piece."""
    uid = "aten.mean::0"
    g["ops"][uid] = _op(uid, "aten::mean", [_ref(tid), {"type": "list", "value": [1]}])
    g["tensors"][uid + "::out_0"] = _t(uid + "::out_0", [B, D], [S0, D], output_name="sample")
    g["tensors"][tid]["output_name"] = None
    g["execution_order"], g["output_tensor_ids"] = list(g["ops"]), [uid + "::out_0"]
    return g


def _graph(tail=True):
    """a = x*wp; b = a*wq; c = a + b; y = c*wp (; mean of y): the sum alone is over the budget."""
    g = token_axis_graph()
    g["tensors"] = {k: v for k, v in g["tensors"].items() if k in (X, "param::wp", "param::wq")}
    g["ops"] = {}
    for uid, typ, args in (("aten.mul::0", "aten::mul", (X, "param::wp")),
                           ("aten.mul::1", "aten::mul", ("aten.mul::0::out_0", "param::wq")),
                           ("aten.add::0", "aten::add", ("aten.mul::0::out_0", "aten.mul::1::out_0")),
                           ("aten.mul::2", "aten::mul", ("aten.add::0::out_0", "param::wp"))):
        g["ops"][uid] = _op(uid, typ, [_ref(a) for a in args])
        g["tensors"][uid + "::out_0"] = _t(uid + "::out_0", [B, T_BUILD, D], [S0, S1, D])
    if tail:
        return _mean(g, "aten.mul::2::out_0")
    g["tensors"]["aten.mul::2::out_0"]["output_name"] = "sample"
    g["execution_order"], g["output_tensor_ids"] = list(g["ops"]), ["aten.mul::2::out_0"]
    return g


def _cut(cutter, budget=BUDGET, graph=None, **kw):
    return cutter(graph or _graph(), WEIGHTS, symbol_map=dict(SIZES), compute_dtype_bytes=4, token_split=True,
                  swap_values=True, **kw).partition(budget)


def _measure(chunk, over_bytes, **changed):
    """The record of `chunk` failing at `over_bytes` above (below: negative) its price."""
    return {**{k: chunk[k] for k in ("first_op", "last_op", "symbol", "slice")}, "unit": int(chunk.get("unit", 1)),
            "host_reads": bool(chunk.get("host_reads")), "sizes": dict(SIZES), "split": False,
            "activation_mb": (chunk["peak_bytes"] + over_bytes) / od.MB, **changed}


def _only(part):
    assert part.fits and len(part.chunks) == 1, part.refusal
    return part.chunks[0]


# ---- what the card refused is never asked again at that slice or above -------------------------------------------------

@BRANCHES
def test_a_failure_under_its_price_is_cut_strictly_finer(cutter):
    first = _only(_cut(cutter))
    again = _only(_cut(cutter, seen=[_measure(first, -MAP // 100)]))
    assert (again["first_op"], again["last_op"]) == (first["first_op"], first["last_op"])
    assert again["slice"] < first["slice"] and again["peak_bytes"] <= BUDGET


@BRANCHES
def test_a_larger_budget_does_not_bring_the_refused_slice_back(cutter):
    first = _only(_cut(cutter))
    more = BUDGET + MAP // 20
    assert _only(_cut(cutter, more))["slice"] > first["slice"]                    # without the measure
    assert _only(_cut(cutter, more, seen=[_measure(first, -MAP // 100)]))["slice"] < first["slice"]


@BRANCHES
def test_a_second_failure_is_cut_finer_than_both(cutter):
    first = _only(_cut(cutter))
    one = _measure(first, -MAP // 100)
    second = _only(_cut(cutter, seen=[one]))
    third = _only(_cut(cutter, seen=[one, _measure(second, -MAP // 100)]))
    assert third["slice"] < second["slice"] < first["slice"]


@BRANCHES
def test_a_stretch_refused_in_slices_of_one_is_refused_by_name(cutter):
    first = _only(_cut(cutter))
    part = _cut(cutter, seen=[_measure(first, -MAP // 100, slice=1)])
    assert not part.fits
    # every stretch over those ops is one, however its ends are drawn
    assert re.search(rf"{first['last_op']}\.\.\S+ ran out of device memory in slices of one s1", part.refusal), part.refusal


@BRANCHES
@pytest.mark.parametrize("changed", [{"sizes": {"s0": B, "s1": 2 * SEQ}}, {"first_op": "gone::0"}, {"last_op": "gone::1"}],
                         ids=["other-request", "first-op-gone", "last-op-gone"])
def test_a_measure_of_another_request_or_graph_changes_no_cut(cutter, changed):
    first = _cut(cutter)
    assert _cut(cutter, seen=[_measure(_only(first), -MAP // 100, **changed)]).chunks == first.chunks


# ---- the budget it failed under stays with the measure --------------------------------------------------------------

@BRANCHES
def test_the_cut_at_the_same_sizes_is_made_under_the_budget_the_card_refused(cutter):
    first = _only(_cut(cutter))
    seen = [_measure(first, MAP // 10, budget_mb=BUDGET / od.MB)]
    same, more = _only(_cut(cutter, seen=seen)), _only(_cut(cutter, BUDGET + MAP // 4, seen=seen))
    assert more == same and more["peak_bytes"] <= BUDGET


@BRANCHES
def test_a_smaller_card_s_refusal_forbids_neither_its_slice_nor_its_budget(cutter):
    """Marked `smaller_card` (`observed_demand.stretches_of`), under the price: the larger card is cut as if unmeasured."""
    one = _measure(_only(_cut(cutter)), -MAP // 100, budget_mb=BUDGET / od.MB)
    more = BUDGET + MAP // 4
    free = _only(_cut(cutter, more))
    assert _only(_cut(cutter, more, seen=[{**one, "smaller_card": True}])) == free
    assert _only(_cut(cutter, more, seen=[one]))["slice"] < free["slice"]


def _failed(slice_, activation_mb, budget_mb, observed=None):
    piece = {"first_op": "a::0", "last_op": "b::4", "symbol": "s1", "unit": 1, "slice": slice_, "host_reads": False,
             "weight_bytes": 0}
    plan = SimpleNamespace(layer_stream_sizes={COMPONENT: SIZES},
                           layer_stream_limits={COMPONENT: (budget_mb, 0.0)} if budget_mb else {})
    return od.failed_stretch(SimpleNamespace(failed_pieces={COMPONENT: piece}), plan, COMPONENT, False, activation_mb,
                             observed or {})


def test_the_failed_stretch_says_the_budget_its_plan_was_cut_under():
    assert _failed(8, 900.0, 1000.0)[0]["stretch"]["budget_mb"] == 1000.0
    assert "budget_mb" not in _failed(8, 900.0, None)[0]["stretch"]


def test_a_stretch_that_fails_under_another_budget_is_the_same_stretch():
    low, high = (_failed(8, *v)[0]["stretch"] for v in ((900.0, 1000.0), (950.0, 1100.0)))
    for order in ((low, high), (high, low)):
        kept, = od.merged_stretches(order)
        assert (kept["activation_mb"], kept["budget_mb"]) == (950.0, 1000.0)     # the worse need, the smaller budget
    assert _failed(8, 950.0, 1100.0, {COMPONENT: {"stretches": [low]}})[1] is False


@BRANCHES
def test_the_next_launch_reads_it_from_the_file_alone(cutter, tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.dtype.calibration.STORE_ROOT", str(tmp_path / "store"))
    key = ("a-model", "compiled" if cutter is PyTorchPartitioner else "triton", "volta")
    first = _only(_cut(cutter))
    one = _measure(first, -MAP // 100, budget_mb=BUDGET / od.MB)
    od.record_persisted(*key, COMPONENT, 1.0, stretch=one)
    seen = od.stretches_of(od.load_persisted(*key), COMPONENT, False)
    assert seen == [one]
    assert _only(_cut(cutter, BUDGET + MAP // 4, seen=seen))["slice"] < first["slice"]


# ---- the output of a sliced stretch, stitched on the host -------------------------------------------------------------

def _refuted(cutter, graph=None):
    """A measure that leaves no slice beside the whole output, and leaves some without it."""
    return [_measure(_only(_cut(cutter, graph=graph)), MAP * 9 // 5)]


@BRANCHES
def test_an_output_the_card_cannot_hold_is_stitched_on_the_host(cutter):
    seen = _refuted(cutter)
    assert not _cut(cutter, seen=seen, beyond_walls=True).fits                    # not asked for: the refusal of before
    part = _cut(cutter, seen=seen, beyond_walls=True, host_outputs=True)
    chunk = _only(part)
    assert chunk["host_outputs"] is True and part.swapped
    assert chunk["peak_bytes"] <= BUDGET and part.peak_resident_bytes <= BUDGET
    assert chunk["host_moved_bytes"] >= MAP                                       # the output's way to the host is counted


@BRANCHES
def test_a_plan_whose_output_fits_the_card_is_the_one_it_was(cutter):
    before, asked = _cut(cutter, beyond_walls=True), _cut(cutter, beyond_walls=True, host_outputs=True)
    assert not _only(asked).get("host_outputs")
    drop = lambda c: {k: v for k, v in c.items() if k != "host_outputs"}
    assert drop(_only(asked)) == drop(_only(before)) and asked.peak_resident_bytes == before.peak_resident_bytes


@BRANCHES
def test_an_output_the_component_declares_stays_on_the_card(cutter):
    graph = _graph(tail=False)
    chunk = _only(_cut(cutter, graph=graph))
    assert chunk["last_op"] == "aten.mul::2"                                      # the stretch makes the declared output
    part = _cut(cutter, graph=graph, seen=_refuted(cutter, graph), beyond_walls=True, host_outputs=True)
    assert not any(c["last_op"] == "aten.mul::2" and c.get("host_outputs") for c in part.chunks)


def _streamed(mode, chunk, graph, *, device="cpu", dtype="float32"):
    """(the strategy over the pieces of `graph`, the whole run's executor), its values parked between the pieces."""
    from neurobrix import branch_door
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    from tests.unit.prism import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as rung

    def executor():
        ex = rung._CpuExecutor(family="image", vendor="nvidia", arch="volta", device=device, dtype=dtype, mode=mode)
        ex.load_graph_from_dict(graph)
        return ex
    base = executor()
    cut = branch_door.module("core.optim.passes", "normalize", mode=mode).normalize_for_branch(
        base._dag, base.mode, base.family, declared_moe=None)
    order = cut["execution_order"]
    ctx = SimpleNamespace(
        get_device=lambda _c: "cpu", component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[order[0], order[0]], [chunk["first_op"], chunk["last_op"]], [order[-1], order[-1]]]},
        layer_graphs={COMPONENT: graph_fingerprint(cut)}, layer_moe={}, layer_chunks={COMPONENT: [chunk]},
        layer_swapped=frozenset({COMPONENT}))
    whole = executor()
    whole.load_weights(None, COMPONENT)
    return rung._strategy(mode)(ctx, "layer_streaming"), whole


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_the_host_stitch_answers_as_the_whole_run_and_makes_no_whole_output_on_the_device(mode, monkeypatch):
    """The stretch holds a contraction over the tokens: summed as before, only the sliced output is stitched there."""
    import torch
    from neurobrix.pytorch.prism.chunked_region import TokenAxis, plan_region
    graph = _mean(token_axis_graph(), "aten.mul::2::out_0")
    ax = TokenAxis(graph, "s1")
    first, last = "aten.mul::1", "aten.mul::2"
    passes = len(plan_region(ax, ax.index[first], ax.index[last])[0].passes)
    strategy, whole = _streamed(mode, {"first_op": first, "last_op": last, "symbol": "s1", "slice": 2, "count": 3,
                                       "passes": passes, "peak_bytes": 0, "host_outputs": True}, graph)
    made, real = [], torch.Tensor.new_empty
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda t, *a, **k: made.append(a) or real(t, *a, **k))
    x = torch.randn(B, 4 * T_BUILD + 1, D)                                        # a short last slice
    got = strategy.execute_component(COMPONENT, "loop", {"hidden_states": x})["sample"]
    torch.testing.assert_close(got, whole.run({"hidden_states": x})["sample"], rtol=1e-5, atol=1e-5)
    assert not made, f"the whole output made on the pass's device: {made}"


@pytest.mark.skipif(not triton_device(), reason="the Triton modes live on a card")
@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("on_host", [True, False], ids=["on_the_host", "on_the_card"])
@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_triton_stitch_makes_the_whole_output_where_the_plan_says(mode, on_host, monkeypatch, declared_profile):
    """The same stretch in the Triton modes: `host_outputs` makes the whole output once, in the host's pinned memory, and
    the next piece answers what the whole run answers; without it nothing is made there."""
    import numpy as np
    import torch
    from nbxtensor import Tensor
    from neurobrix.pytorch.prism.chunked_region import TokenAxis, plan_region
    from neurobrix.triton.strategies import chunked_piece
    from tests.unit.prism import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as rung
    _, card = rung._on_card(monkeypatch, "float16")
    graph = rung._half_graph_of(lambda: _mean(token_axis_graph(), "aten.mul::2::out_0"), "float16")
    ax = TokenAxis(graph, "s1")
    first, last = "aten.mul::1", "aten.mul::2"
    passes = len(plan_region(ax, ax.index[first], ax.index[last])[0].passes)
    strategy, whole = _streamed(mode, {"first_op": first, "last_op": last, "symbol": "s1", "slice": 2, "count": 3,
                                       "passes": passes, "peak_bytes": 0, "host_outputs": on_host}, graph,
                                device="cuda:0", dtype="float16")
    made, real = [], Tensor.empty_host

    class _Spied(Tensor):
        @staticmethod
        def empty_host(shape, *a, **k):
            made.append((tuple(shape), k.get("pinned")))
            return real(shape, *a, **k)
    monkeypatch.setattr(chunked_piece, "Tensor", _Spied)
    rows = 4 * T_BUILD + 1                                                        # a short last slice
    x = torch.randn(B, rows, D)
    want = whole.run({"hidden_states": card(x)})["sample"].numpy().astype("float64")
    got = strategy.execute_component(COMPONENT, "loop", {"hidden_states": card(x)})["sample"].numpy().astype("float64")
    np.testing.assert_allclose(got, want, rtol=5e-2, atol=5e-2)
    assert made == ([((B, rows, D), True)] if on_host else [])


@BRANCHES
def test_a_halo_s_rows_are_priced_in_the_slice_whether_or_not_the_host_takes_the_output(cutter):
    """conv, silu, upsample, conv, conv: a margin of 2 rows a side. On the host, the price loses the whole output and
    nothing else: the slice keeps its margin."""
    from neurobrix.triton.prism import chunked_region as CR
    from tests.unit.prism import test_a_stretch_of_local_ops_runs_in_slices_with_its_halo as halo
    graph = halo._graph()
    p = cutter(graph, {}, symbol_map={"s1": 4096}, compute_dtype_bytes=4, token_split=True, swap_values=True,
               host_outputs=True)
    ax = p._axis("s1", 1)
    plan, why = CR.plan_region(ax, 0, 3)                                 # its output is read by the last conv
    assert plan is not None and plan.margin == 2, why
    out = 4 * (2 * 4096) * 16 * 4
    for c in (1, 8, 64):
        assert p._region_peak(ax, plan, c) - p._region_peak(ax, plan, c, False, True) == out
    # one more margin row a side costs what two more rows of the slice cost
    wide = SimpleNamespace(**{**vars(plan), "margin": plan.margin + 1})
    assert p._region_peak(ax, wide, 8, False, True) == p._region_peak(ax, plan, 10, False, True) \
        > p._region_peak(ax, plan, 8, False, True)


def test_the_measured_hold_applies_to_one_pass_and_not_to_the_buffers_beside_it():
    """Triton alone: the factor is what its allocator was measured to hold over what it hands out."""
    graph = _graph()
    one, more = (TritonPartitioner(graph, WEIGHTS, symbol_map=dict(SIZES), compute_dtype_bytes=4, token_split=True,
                                   swap_values=True, activation_factor=f) for f in (1.0, 1.5))
    from neurobrix.triton.prism.chunked_region import plan_region
    ax = one._axis("s1", 1)
    plan, _ = plan_region(ax, 0, 2)
    small, large = (more._region_peak(ax, plan, c) - one._region_peak(ax, plan, c) for c in (8, 16))
    assert 0 < small and large == 2 * small                              # half of the pass's work, at each slice
    assert large < MAP // 10                                             # nothing of the whole buffers


def test_a_failed_sliced_piece_is_kept_for_the_re_plan_and_a_whole_one_is_not(monkeypatch):
    import neurobrix.pytorch.strategies.layer_streaming as LS
    from tests.unit.prism import test_a_sliced_stretch_reads_its_slice_only_inputs_from_the_host as host
    monkeypatch.setattr(LS, "_segment_memory_line", lambda seg: "")
    monkeypatch.setattr(LS, "_reset_segment_peak", lambda seg: None)

    def failed(chunk):
        piece = host._Piece(0, ["x"], ["z"])
        piece._chunk, piece._weights, piece._weights_loaded = chunk, {}, True

        def run(*a, **k):
            raise RuntimeError("out of memory")
        piece.run = run
        base = SimpleNamespace(_dag={"tensors": {}, "output_tensor_ids": ["z"]}, _persistent_tensor_ids=set(), _weights={})
        ctx = SimpleNamespace(component_executors={}, layer_segments={}, layer_graphs={}, layer_moe={}, layer_chunks={},
                              get_device=lambda _c: "cuda:0", layer_swapped=frozenset({COMPONENT}))
        strategy = host._Strategy(ctx, "layer_streaming")
        with pytest.raises(RuntimeError, match="out of memory"):
            strategy._run_pieces(COMPONENT, base, [piece], {"x": host._T("x")})
        return strategy.failed_pieces
    chunk = {"first_op": "a::0", "last_op": "b::4", "symbol": "s1", "slice": 8, "host_outputs": True}
    assert failed(chunk) == {COMPONENT: {**chunk, "unit": 1, "host_reads": False, "weight_bytes": 0}}
    assert failed(None) == {COMPONENT: {"weight_bytes": 0}}


# ---- where the solver asks for it ---------------------------------------------------------------------------------------

def _solver(monkeypatch, mode, spec):
    from neurobrix import branch_door
    from tests.unit.prism import _pinned_machine as pm
    from neurobrix.nbx import NBXContainer
    container = NBXContainer.load(str(pm.container_root("TinyLlama-1.1B-Chat-v1.0")))
    pm.pin_no_calibration(monkeypatch)
    pm.no_door(monkeypatch)
    pm.pin_host(monkeypatch, 64000, 48000, "a calm host")
    pm.pin_dedicated_card(monkeypatch, 16151, 300, "an idle 16 GB card")
    prism = branch_door.module("prism.solver", mode=mode)
    loader = branch_door.module("prism.loader", mode=mode)
    return prism, container, pm.profile(getattr(pm, spec), loader)


@pytest.mark.parametrize("mode", ["compiled", "triton"])
@pytest.mark.parametrize("spec, last", [("V100_16GB", True), ("APPLE_M4_PRO", False)], ids=["discrete", "unified"])
def test_the_host_stitch_is_the_last_rung_and_never_asked_on_unified_memory(monkeypatch, mode, spec, last):
    prism, container, machine = _solver(monkeypatch, mode, spec)
    asked = []
    monkeypatch.setattr(prism.PrismSolver, "_park_values_between_pieces", lambda *a, **k: asked.append(k))
    prism.PrismSolver().solve_smart(container, machine, prism.InputConfig(batch_size=1), mode=mode)
    assert asked[:2] == [{}, {"beyond_walls": True}]
    assert asked[2:3] == ([{"beyond_walls": True, "host_outputs": True}] if last else [])


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_what_the_run_holds_already_is_taken_from_the_streamed_plan_s_room(monkeypatch, mode):
    prism, container, machine = _solver(monkeypatch, mode, "V100_16GB")
    monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")
    ask = lambda **k: prism.PrismSolver().solve_smart(container, machine, prism.InputConfig(batch_size=1), mode=mode, **k)
    assert ask().strategy == "layer_streaming"
    with pytest.raises(RuntimeError, match=r"values the run already holds 16000 MB"):
        ask(live_before={"cuda:0": 16000.0})
