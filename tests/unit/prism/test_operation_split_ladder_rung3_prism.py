"""Rung 3 of the ladder in Prism (#4150): a chain of ops no earlier cut holds reads its inputs from system RAM in slices.

On both branches (the PyTorch one where torch is installed), with the real `PrismSolver.solve_smart` on a synthetic
component whose first value is 6 GB, nothing priced or detected by a stand-in:
1. Inert: no chain is cut where an earlier rung holds the request, nor on a unified memory, and the partitioner keeps the
   cut it had where its pieces already fit.
2. Taken on an 8 GB card: the plan streams on the accelerator, says its chains, and records whether their pages are locked
   (`cpu_config.pinned_cap_mb`).
3. The values parked are counted in the host ledger; a machine without the room refuses with both figures.
4. An op that has no correct cut (`cumsum`, `sort`, `topk`, `fft`) is named with its bytes; PyTorch then computes on the
   processor and Triton names the engine that does.
5. The vendor's own tile is kept, its graph run in pieces, when one tile is over the rung.
6. The price of the link: each way at its own measured rate, and the processor ahead only when timed faster.
7. A weight stored by another component (canary's head) is no load of the streamed one."""
from __future__ import annotations

import contextlib
import importlib
import copy
import dataclasses
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

import tests.unit.prism.test_operation_split_ladder_rung1_parity as rung1
import tests.unit.prism.test_operation_split_ladder_rung2_zero3 as rung2
import tests.unit.prism.test_streamed_pieces_stay_in_host_ram_when_it_fits as held
from tests.unit.prism._cut_graphs import _reads, _row, skip_chain_graph

pytestmark = pytest.mark.parametrize("branch", rung2._BRANCHES)
KB, MIB = 1 << 10, 1 << 20
_MODE = {"pytorch": "compiled", "triton": "triton"}


def _of(branch, name):
    return importlib.import_module(f"neurobrix.{branch}.prism.{name}")


def _tensor(tid):
    return {"type": "tensor", "tensor_id": tid}


def _scalar(value):
    return {"type": "scalar", "value": value}


def _chain_of_silus(channels=48, uncut=None, op_uids=True, alone=False):
    """x [1, channels, 8192, 8192] fp16 (6 GB at 48) -> silu -> [`uncut`, an op with no cut] -> silu -> mean, beside two
    small blocks of weights; `alone`: the weights are factors of the chain itself, the component's only ops."""
    graph, index, blocks = rung2._synth_zero3_upsample_conv_graph(num_blocks=2, block_mb=8, in_c=8, out_c=8, in_hw=8, up_hw=16)
    for uid in ("up", "conv"):
        graph["ops"].pop(uid)
        graph["execution_order"].remove(uid)
    for tid in ("up::out_0", "param::conv.weight", "param::conv.bias", "conv::out_0"):
        graph["tensors"].pop(tid)
    for name in ("conv.weight", "conv.bias"):
        for table in (index["tensors"], blocks["key_sizes"], blocks["key_dtypes"]):
            table.pop(name)
    shape = [1, channels, 8192, 8192]
    graph["tensors"]["input::x"]["shape"] = shape

    def add(uid, op, tid, out_shape, *args):
        out = uid + "::out_0"
        graph["tensors"][out] = {"dtype": "float16", "shape": out_shape}
        graph["ops"][uid] = {"op_uid": uid, "op_type": f"aten::{op}", "input_tensor_ids": [tid], "output_tensor_ids": [out],
                             "input_shapes": [shape], "attributes": {"args": [_tensor(tid), *map(_scalar, args)], "kwargs": {}}}
        graph["execution_order"].append(uid)
        return out
    out = add("silu::0", "silu", "input::x", shape)
    if uncut:
        out = add("uncut::0", uncut[0], out, shape, *uncut[1:])
    out = add("mean::0", "mean", add("silu::1", "silu", out, shape), [1, channels], [2, 3], False)
    outputs = [out, [u for u in graph["execution_order"] if u.startswith("blk")][-1] + "::out_0"]
    if alone:
        for i in "01":
            graph["ops"].pop(f"blk_{i}")
            graph["execution_order"].remove(f"blk_{i}")
            graph["tensors"].pop(f"blk_{i}::out_0")
            factor, op = f"param::blocks.{i}.weight", graph["ops"][f"silu::{i}"]
            graph["tensors"][factor]["shape"] = [1]
            op["op_type"] = "aten::mul"
            op["input_tensor_ids"].append(factor)
            op["input_shapes"].append([1])
            op["attributes"]["args"].append(_tensor(factor))
        outputs = [out]
    for tid, t in graph["tensors"].items():
        if t.get("is_parameter"):
            t["weight_name"] = tid[len("param::"):]
    if not op_uids:
        for op in graph["ops"].values():
            op.pop("op_uid", None)
    graph["output_tensor_ids"] = outputs
    return graph, index, blocks


def _solved(branch, monkeypatch, *, profile=None, vram_mb=8192, host_mb=131072, **graph):
    solver_class, load_profile, InputConfig, _, _ = rung2._branch_mods(branch)
    graph, index, blocks = _chain_of_silus(**graph)
    container, _ = rung2._make_synth_container(graph=graph, weights_index=index, num_blocks=2)
    prof = profile(load_profile) if profile else rung2._discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=host_mb)
    rung2._pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=host_mb)
    solver = rung2._wire_solver(solver_class(), blocks)
    return solver, solver.solve_smart(container, prof, InputConfig(batch_size=1), mode=_MODE[branch])


def test_an_op_no_earlier_cut_holds_is_read_from_the_host_in_slices(branch, monkeypatch):
    solver, plan = _solved(branch, monkeypatch)
    assert str(plan.components["decoder"].device) == "cuda:0" and plan.strategy == "layer_streaming"
    assert "decoder" in plan.layer_stream_swapped
    chain, = plan.layer_stream_host_staged["decoder"]
    assert chain["op_uids"][0] == "silu::0" and chain["num_slices"] >= 2 and chain["pinned"] is True
    assert chain["in_host_bytes"] == 6144 * MIB
    part = solver._layer_stream_partitions["decoder"]
    assert part.peak_resident_bytes <= 8192 * MIB
    assert part.peak_host_parked_bytes >= 6144 * MIB
    said = plan.selection_reason
    assert "decoder run 1 chain(s) of ops in slices read from the host: no cut on the card held them" in said
    assert "decoder: the values between pieces wait on the host" in said
    assert "1 chain of ops cut from system RAM" in _of(branch, "slow_plan").plan_strategy_label(plan, plan.strategy)


def test_a_component_that_is_one_chain_streams_in_one_piece(branch, monkeypatch):
    _, plan = _solved(branch, monkeypatch, alone=True)
    chain, = plan.layer_stream_host_staged["decoder"]
    assert plan.layer_stream_plan == {"decoder": [["silu::0", "mean::0"]]} and chain["weight_bytes"] == 16 * MIB
    assert str(plan.components["decoder"].device) == "cuda:0"


def _rungs_asked(branch, monkeypatch):
    """Whether each call of `_park_values_between_pieces` asked for the host-staged rung, filled as a solve runs."""
    solver_class = rung2._branch_mods(branch)[0]
    asked, park = [], solver_class._park_values_between_pieces
    monkeypatch.setattr(solver_class, "_park_values_between_pieces",
                        lambda self, *a, **kw: asked.append(kw.get("host_staged", False)) or park(self, *a, **kw))
    return asked


def test_a_strategy_the_user_forces_is_not_answered_by_this_rung(branch, monkeypatch):
    asked = _rungs_asked(branch, monkeypatch)
    _solved(branch, monkeypatch)
    assert asked[-1] is True and True not in asked[:-1]        # the last one asked
    asked.clear()
    pin = rung2._pin_env
    monkeypatch.setattr(rung2, "_pin_env", lambda *a, **kw: (pin(*a, **kw), monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")))
    with pytest.raises(Exception):
        _solved(branch, monkeypatch)
    assert True not in asked


def _by_length(branch, holds, asked, awaited=True):
    """`_plan_by_length` of a request of 8 units of a length born as it runs: `holds(units, slices)` -> the device its
    plan is on, None where Prism refuses. `asked`: each (units, slices) planned, in order."""
    solver = _of(branch, "solver").PrismSolver()
    asked_of = SimpleNamespace(shares_of_a_length=lambda config: [2, 4] if awaited else [],
                               lengths_awaited=lambda config, share: {"voice": {"s1": 8 // share}},
                               at_lengths=lambda known: SimpleNamespace(units=known["voice"]["s1"]))
    asked_of.units = 8

    def solve(config, again):
        units, slices = config.flow.units, not getattr(solver, "_host_staged_waits", False)
        asked.append((units, slices))
        device = holds(units, slices)
        if device is None:
            raise RuntimeError(f"{units} units do not hold")
        return SimpleNamespace(execution_door=None, on=(units, slices, device), components={"voice": SimpleNamespace(devices=[device])})
    config = dataclasses.make_dataclass("Asked", ["flow"])(asked_of)
    return lambda replan=True, lengths=None: solver._plan_by_length(solve, config, replan, lengths)


def test_a_shorter_length_the_card_holds_runs_before_the_longest_in_slices(branch):
    """Kokoro-82M, triton, 6 GB free: half its longest sound held on the card; the longest in slices is 17 times slower."""
    asked = []
    plan = _by_length(branch, lambda units, slices: "cuda:0" if slices or units <= 4 else None, asked)()
    assert plan.on == (4, False, "cuda:0") and asked == [(8, False), (4, False)]


@pytest.mark.parametrize("before", [None, "cpu"], ids=["refused", "on the processor"])
def test_the_slices_are_asked_once_no_length_holds_on_the_card(branch, before):
    asked = []
    plan = _by_length(branch, lambda units, slices: "cuda:0" if slices else before, asked)()
    assert plan.on == (8, True, "cuda:0") and asked[0] == (8, False) and asked[-1] == (8, True)
    with pytest.raises(RuntimeError, match="8 units do not hold"):
        _by_length(branch, lambda units, slices: None, [])()


@pytest.mark.parametrize("awaited, said", [(False, {}), (True, {"replan": False}), (True, {"lengths": {"voice": {"s1": 6}}})],
                         ids=["no length awaited", "a dry plan", "a length known"])
def test_a_request_of_one_length_is_planned_once_with_the_slices(branch, awaited, said):
    asked = []
    _by_length(branch, lambda units, slices: "cuda:0", asked, awaited)(**said)
    assert asked == [(6 if "lengths" in said else 8, True)]


def test_the_slices_wait_while_shorter_lengths_are_tried(branch, monkeypatch):
    monkeypatch.setattr(_of(branch, "solver").PrismSolver, "_host_staged_waits", True, raising=False)
    asked = _rungs_asked(branch, monkeypatch)
    with contextlib.suppress(RuntimeError):
        _solved(branch, monkeypatch)
    assert asked and not any(asked)


def test_a_component_decoded_in_chunks_of_time_has_no_chain(branch, monkeypatch):
    LayerPartitioner = _of(branch, "layer_partition").LayerPartitioner
    allowed, init = [], LayerPartitioner.__init__
    monkeypatch.setattr(LayerPartitioner, "__init__", lambda self, *a, **kw: (
        allowed.append(kw.get("allow_host_staged_ops", False)), init(self, *a, **kw))[1])
    _solved(branch, monkeypatch)
    assert True in allowed
    allowed.clear()
    solver_class = rung2._branch_mods(branch)[0]
    # declared to this rung only: what the earlier ones make of such a stream is their own tests'
    monkeypatch.setattr(solver_class, "_stream_declaration",
                        lambda self, *a: {"vendor_chunks": {"frames": 9}} if self.__dict__.get("_host_staged_ops") else None)
    monkeypatch.setattr(solver_class, "_temporal_stream", lambda self, *a, **kw: None)
    try:
        _solved(branch, monkeypatch)
    except RuntimeError as refused:
        assert branch == "triton", refused                      # no rung is left on the card
    assert allowed and True not in allowed


def test_a_graph_whose_ops_carry_no_uid_of_their_own_gets_the_same_chain(branch, monkeypatch):
    with monkeypatch.context() as mp:
        chains = _solved(branch, mp)[1].layer_stream_host_staged
    assert _solved(branch, monkeypatch, op_uids=False)[1].layer_stream_host_staged == chains


def test_a_request_an_earlier_rung_holds_gets_no_chain(branch, monkeypatch):
    for kw in ({"channels": 8}, {"vram_mb": 32768}):
        with monkeypatch.context() as mp:
            solver, plan = _solved(branch, mp, **kw)
        assert not plan.layer_stream_host_staged and not solver._host_staged_ops, kw
        assert str(plan.components["decoder"].device) == "cuda:0", kw


def test_a_unified_memory_never_reads_an_op_from_the_host(branch, monkeypatch):
    asked = _rungs_asked(branch, monkeypatch)
    try:
        _, plan = _solved(branch, monkeypatch, profile=rung2._unified_mac_profile, vram_mb=24576, host_mb=24576, channels=128)
    except RuntimeError:
        plan = None                                    # 32 GB of activations on a 24 GB machine: refused, as before
    assert plan is None or not plan.layer_stream_host_staged
    assert True not in asked


def test_the_pages_are_locked_only_within_the_profiles_cap(branch, monkeypatch):
    cap = _of(branch, "cpu_config").pinned_cap_mb
    for host_mb in (131072, 8192):
        with monkeypatch.context() as mp:
            solver, plan = _solved(branch, mp, host_mb=host_mb)
        parked = solver._layer_stream_partitions["decoder"].peak_host_parked_bytes
        locked = parked <= cap(host_mb) * MIB
        assert locked is (host_mb == 131072)           # one of each
        assert plan.layer_stream_swapped_pinned == {"decoder": locked}
        assert [c["pinned"] for c in plan.layer_stream_host_staged["decoder"]] == [locked]


def test_a_machine_without_the_room_refuses_with_both_figures(branch, monkeypatch):
    with pytest.raises(RuntimeError) as refused:
        _solved(branch, monkeypatch, host_mb=4096)
    said = str(refused.value)
    assert "6144 MB exceeds host budget 4096 MB" in said and "6144 MB of it values parked between pieces" in said


@pytest.mark.parametrize("uncut", [("cumsum", -1), ("sort", -1, False), ("topk", 48, 1), ("fft_fft",)], ids=lambda u: u[0])
def test_an_op_without_a_correct_cut_is_named_and_the_processor_is_the_last_rung(branch, uncut, monkeypatch):
    solver_class = rung2._branch_mods(branch)[0]
    asked, park = [], solver_class._park_values_between_pieces
    monkeypatch.setattr(solver_class, "_park_values_between_pieces", lambda self, *a, **kw: asked.append(self) or park(self, *a, **kw))
    if branch == "triton":
        from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
        with pytest.raises(CpuPlanUnderPyTorch) as refused:
            _solved(branch, monkeypatch, uncut=uncut)
        said = str(refused.value)
    else:
        solver, plan = _solved(branch, monkeypatch, uncut=uncut)
        assert str(plan.components["decoder"].device) == "cpu" and not plan.layer_stream_host_staged
        said = str(solver._later_rung_refusals)
    # a rung declined leaves nothing of itself behind
    assert not (asked[-1]._host_staged_ops or asked[-1]._swap_values or asked[-1]._outputs_on_host)
    assert f"uncut::0 (aten::{uncut[0]})" in said and "required=" in said and "budget=" in said, said


def test_the_host_ledger_counts_the_most_one_phase_parks(branch):
    parked = _of(branch, "host_ram_ledger").swapped_parked_mb
    ops = {"phase_peak": lambda container, held, holding=None: max(held.values())}
    parts = {"a": SimpleNamespace(peak_host_parked_bytes=3 * MIB), "b": SimpleNamespace(peak_host_parked_bytes=5 * MIB),
             "c": SimpleNamespace(peak_host_parked_bytes=0), "gone": SimpleNamespace(peak_host_parked_bytes=9 * MIB)}
    placed = dict.fromkeys("abc", "cuda:0")
    assert parked(parts, placed, None, ops=ops) == {"swapped_parked:a,b": 5.0}
    assert parked(parts, placed, None, ops=ops, exclude="b") == {"swapped_parked:a": 3.0}
    assert parked({"c": parts["c"]}, placed, None, ops=ops) == {} == parked(None, placed, None, ops=ops)


def _cut(branch, graph, kb, sizes=(), staged=True, **kw):
    """`graph` cut at `kb` KB, its values of 4 bytes parked between the pieces."""
    return _of(branch, "layer_partition").LayerPartitioner(
        graph, dict(sizes), {}, 4, swap_values=True, allow_host_staged_ops=staged, **kw).partition(kb * KB)


def _ops_of(part):
    return [(s.index, s.first_op, s.last_op) for s in part.segments]


def test_the_partitioner_reads_from_the_host_only_what_no_piece_holds(branch):
    for staged in (False, True):                       # room for the graph whole: one piece, nothing waits
        whole = _cut(branch, skip_chain_graph(), 64, staged=staged)
        assert whole.fits and not whole.swapped and _ops_of(whole) == [(0, "neg::0", "mul::0")]
        assert (whole.peak_resident_bytes, whole.peak_host_parked_bytes, whole.swapped_moved_bytes) == (20 * KB, 0, (0, 0))
    pieces = [(0, "neg::0", "neg::1"), (1, "neg::2", "neg::2"), (2, "neg::3", "neg::3"), (3, "mul::0", "mul::0")]
    before, after = (_cut(branch, skip_chain_graph(), 18, staged=staged) for staged in (False, True))
    assert before.fits and _ops_of(before) == _ops_of(after) == pieces and not before.host_staged and not after.host_staged
    # what crosses the link is counted for this rung alone: x, then `a` parked for the last piece
    assert (before.peak_host_parked_bytes, before.swapped_moved_bytes) == (0, (0, 0))
    assert (after.peak_host_parked_bytes, after.swapped_moved_bytes) == (4 * KB, (4 * KB + 64, 4 * KB))
    refused = _cut(branch, skip_chain_graph(), 15, staged=False)
    assert not refused.fits and "'neg::2'" in refused.refusal
    part = _cut(branch, skip_chain_graph(), 15)
    chain, = part.host_staged
    assert part.fits and _ops_of(part) == pieces and list(chain["op_uids"]) == ["neg::2"] and chain["num_slices"] == 2
    assert chain["h2d_bytes"] == chain["d2h_bytes"] == 8 * KB and list(chain["sliced_input_tids"]) == ["b"]
    # b goes up in slices and is counted by its chain, c comes down by it: neither is moved a second time by a piece
    assert part.swapped_moved_bytes == (12 * KB + 64, 12 * KB)
    assert (part.peak_resident_bytes, part.peak_host_parked_bytes) == (12 * KB + 64, 20 * KB)
    assert not _cut(branch, skip_chain_graph(), 9).fits


def _chain_with_a_weight():
    """x -> neg -> mul by the weight `w.k` -> neg -> neg, every value 8 KB."""
    tensors = {"input::x": _row(2048, is_input=True), "w": _row(1, is_parameter=True, weight_name="w.k"),
               **{t: _row(2048) for t in "abcd"}}
    ops = [_reads("neg::0", "aten::neg", ["input::x"], ["a"]), _reads("mul::0", "aten::mul", ["a", "w"], ["b"]),
           _reads("neg::1", "aten::neg", ["b"], ["c"]), _reads("neg::2", "aten::neg", ["c"], ["d"])]
    return {"tensors": tensors, "ops": {o["op_uid"]: o for o in ops}, "execution_order": [o["op_uid"] for o in ops],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["d"], "torch_dtype": "float32"}


def test_a_chain_carries_its_weights_and_its_own_peak(branch):
    part = _cut(branch, _chain_with_a_weight(), 15, {"w.k": 4})
    piece, = part.segments
    chain, = part.host_staged
    assert (piece.first_op, piece.last_op, piece.weight_names, piece.weight_bytes) == ("neg::0", "neg::2", {"w.k"}, 4)
    assert part.fits and part.peak_resident_bytes == chain["peak_device_bytes"] + 4 == 12 * KB + 4


def test_the_values_the_component_returns_are_counted_together_after_a_chain(branch):
    def returning(*outputs, kb=15):
        return _cut(branch, {**_chain_with_a_weight(), "output_tensor_ids": list(outputs)}, kb, {"w.k": 4})
    assert returning("d").peak_resident_bytes == 12 * KB + 4 and returning("d").host_staged
    both = returning("c", "d")                                 # 8 KB each, whole on the card at the end
    assert not both.fits and "the values the component returns hold 0.0 MB together" in both.refusal
    held = returning("c", "d", kb=16)
    assert held.fits and held.host_staged and held.peak_resident_bytes == held.peak_live_bytes == 16 * KB
    graph = {**_chain_with_a_weight(), "output_tensor_ids": ["b", "c"]}
    graph["tensors"]["d"] = _row(1)                            # nothing after the chain holds as much as the two
    end = _cut(branch, graph, 16, {"w.k": 4})
    chain, = end.host_staged
    assert chain["peak_device_bytes"] + 4 < end.peak_resident_bytes == end.peak_live_bytes == 16 * KB


def test_the_returned_values_are_the_peak_where_no_piece_holds_as_much(branch):
    """A one-row input spread over `b`, then an operation whose own work keeps it off the card whole: the pieces stay under
    what the two returned values hold together at the end."""
    tensors = {"input::x": _row(1, is_input=True), "b": _row(2048), "c": _row(2048)}
    ops = [_reads("neg::0", "aten::neg", ["input::x"], ["b"]), _reads("neg::1", "aten::neg", ["b"], ["c"])]
    graph = {"tensors": tensors, "ops": {o["op_uid"]: o for o in ops}, "execution_order": [o["op_uid"] for o in ops],
             "input_tensor_ids": ["input::x"], "output_tensor_ids": ["b", "c"], "torch_dtype": "float32"}
    part = _cut(branch, graph, 16, {}, op_extra={"neg::1": 8 * KB})
    assert part.fits, part.refusal
    chain, = part.host_staged
    assert chain["peak_device_bytes"] < part.peak_resident_bytes == part.peak_live_bytes == 16 * KB


def test_a_chain_is_cut_with_the_casts_of_its_operands(branch):
    plain = _cut(branch, _chain_with_a_weight(), 15, {"w.k": 4})
    held = _cut(branch, _chain_with_a_weight(), 15, {"w.k": 4}, op_extra={"neg::1": 8 * KB})
    (chain,), (finer,) = plain.host_staged, held.host_staged
    assert chain["op_uids"] == finer["op_uids"] and finer["num_slices"] > chain["num_slices"]
    row = chain["peak_device_bytes"] // chain["slice_len"]
    assert finer["peak_device_bytes"] == finer["slice_len"] * (row + 4) <= 15 * KB


def test_a_chain_holds_the_cast_of_an_operand_it_reads_whole(branch):
    """The cast of the weight does not shrink with the slice; what is not the cast of an operand does."""
    def cut(casts):
        part = _of(branch, "layer_partition").LayerPartitioner(
            _chain_with_a_weight(), {"w.k": 4}, {}, 4, swap_values=True, allow_host_staged_ops=True, op_extra={"mul::0": 4 * KB})
        part._casts = casts
        return part.partition(15 * KB).host_staged[0]
    whole, rest = cut({"mul::0": {"w": 4 * KB}}), cut({})
    assert whole["peak_device_bytes"] == whole["slice_len"] * 12 + 4 * KB <= 15 * KB
    assert rest["peak_device_bytes"] == rest["slice_len"] * (12 + 2) <= 15 * KB


def test_a_view_a_chain_hands_out_has_its_own_buffer_on_the_host(branch):
    graph = _chain_with_a_weight()
    graph["ops"]["neg::1"].update(op_type="aten::view")        # c is b, seen again
    graph["ops"]["neg::1"]["attributes"]["args"].append({"type": "list", "value": [2048]})
    part = _of(branch, "layer_partition").LayerPartitioner(
        graph, {"w.k": 4}, {}, 4, swap_values=True, allow_host_staged_ops=True)
    pieces = [SimpleNamespace(first_op="neg::0", op_count=3), SimpleNamespace(first_op="neg::2", op_count=1)]

    def parked(*written):
        return part._host_traffic(pieces, [dict(first_op="neg::0", sliced_input_tids=[], host_output_tids=list(written),
                                                out_host_bytes=0)])[0]
    graph["ops"]["neg::2"]["input_tensor_ids"] = ["x"]
    graph["output_tensor_ids"] = ["b", "c"]
    assert parked("b") == 8 * KB and parked("b", "c") == 16 * KB


def _ran_out(chain, held_kb, **more):
    """The measure of `chain`, refused by the card while it held `held_kb` KB beside its weights."""
    return {"first_op": chain["first_op"], "last_op": chain["last_op"], "priced_bytes": chain["peak_device_bytes"],
            "sizes": {}, "activation_mb": held_kb / 1024, **more}


def test_a_chain_the_card_refused_comes_back_finer_and_leaves_room_for_what_its_price_missed(branch):
    cut = lambda kb, seen=(): _cut(branch, _chain_with_a_weight(), kb, {"w.k": 4}, seen=list(seen))
    first, = cut(15).host_staged
    assert (first["num_slices"], first["peak_device_bytes"]) == (2, 12 * KB)
    # its price covers what it held: the same slices would be refused again, the next ones are finer
    covered, = cut(15, [_ran_out(first, 12)]).host_staged
    assert covered["num_slices"] > 2 and covered["peak_device_bytes"] < 12 * KB
    # it held 8 KB its price does not see: the next chain leaves them free
    missed, = cut(15, [_ran_out(first, 20)]).host_staged
    assert missed["num_slices"] > 2 and missed["peak_device_bytes"] + 4 + 8 * KB <= 15 * KB
    assert missed["num_slices"] > covered["num_slices"]
    # a smaller card's measure forbids no slice, and says all the same what the price misses
    same, = cut(15, [_ran_out(first, 12, smaller_card=True)]).host_staged
    assert same["num_slices"] == 2
    small, = cut(15, [_ran_out(first, 20, smaller_card=True)]).host_staged
    assert small["num_slices"] == missed["num_slices"]
    # a chain that ran over some of these ops speaks for them, whatever op it started or stopped at
    for end in ("first_op", "last_op"):
        inside = {**_ran_out(first, 12), end: first["op_uids"][1 if end == "first_op" else 0]}
        assert cut(15, [inside]).host_staged == [covered]
    # another request, or ops this graph does not run, says nothing here
    for other in (_ran_out(first, 20, sizes={"s0": 3}), {**_ran_out(first, 20), "first_op": "gone::0"}):
        assert cut(15, [other]).host_staged == [first]
    # nothing is left once what the price misses fills the budget
    assert not cut(15, [_ran_out(first, 40)]).fits


@pytest.mark.parametrize("graph, taken", [(skip_chain_graph, "neg::2"), (_chain_with_a_weight, "neg::1")], ids=["alone", "in_a_chain"])
def test_an_op_the_cache_or_state_runs_is_never_cut(branch, graph, taken):
    part = _cut(branch, graph(), 15, {"w.k": 4}, intercepted_op_uids=[taken])
    assert not part.fits and f"'{taken}'" in part.refusal
    assert "is run by the component's cache or state, which reads its inputs whole" in part.refusal


def test_the_pages_of_the_parked_values_are_taken_from_the_streamed_pieces(branch):
    lp, _, cc, _ = held._branch(branch)
    profile, room = held._profile(cc), held._rung_mb(55 * 1024)
    cap = cc.pinned_cap_mb(profile.cpu.ram_mb) * MIB

    def locked(**parked):
        plan, part = held._plan(), held._partition(lp)
        for name, value in parked.items():
            setattr(part, name, value)
        assert lp.hold_on_host(plan, {"model": part}, lambda: {"model"}, room, profile)
        return plan.layer_stream_host_held["model"]["pinned_bytes"]
    parked = int(cap * 0.75)
    assert locked() == locked(swapped_pinned=False, peak_host_parked_bytes=parked) > cap - parked
    assert 0 < locked(swapped_pinned=True, peak_host_parked_bytes=parked) <= cap - parked


# ---- the vendor's tile

def _tiled_container(root, channels):
    """z [1, 1, t, h, w] -> conv (1 -> channels) -> silu -> replication pad -> silu -> conv (channels -> 1), decoded by the vendor in 32 x 32 tiles."""
    path = rung1._write_synth_tiled_container(root)
    graph = rung1._synth_conv3d_graph(1)
    tensors, dims = graph["tensors"], graph["tensors"]["input::z"]["symbolic_shape"]["dims"]
    tensors.clear()
    tensors["input::z"] = {"input_name": "z", "dtype": "float16", "shape": [1, 1, 1, 14, 22], "symbolic_shape": {"dims": dims}}
    attributes = dict(graph["ops"].pop("conv")["attributes"], padding=[0, 0, 0])
    index = {}

    def add(uid, op, ins, chans, grow=0, **attrs):
        shape = [1, chans, 1 + grow, 14 + grow, 22 + grow]
        extents = [{"type": "add", "left": d, "right": grow, "trace": n + grow} if grow else d
                   for d, n in zip(dims[2:], (1, 14, 22))]
        tensors[uid + "::out_0"] = {"dtype": "float16", "shape": shape, "symbolic_shape": {"dims": [dims[0], chans, *extents]}}
        graph["ops"][uid] = {"op_uid": uid, "op_type": f"aten::{op}", "input_tensor_ids": ins, "output_tensor_ids": [uid + "::out_0"],
                             "input_shapes": [tensors[t]["shape"] for t in ins],
                             "attributes": {"args": [_tensor(t) for t in ins], "kwargs": {}, **attrs}}
        return uid + "::out_0"

    def weight(name, shape):
        tensors["param::" + name] = {"dtype": "float16", "shape": shape, "is_parameter": True, "weight_name": name,
                                     "symbolic_shape": {"dims": shape}}
        index[name] = {"shape": shape, "dtype": "float16", "size_bytes": 2 * shape[0] * shape[1]}
        return "param::" + name
    out = add("conv::0", "convolution", ["input::z", weight("w0", [channels, 1, 1, 1, 1])], channels, **attributes)
    out = add("silu::0", "silu", [out], channels)
    # the wall no earlier rung slices across: each axis reads its own edges
    out = add("replication_pad3d::0", "replication_pad3d", [out], channels, grow=2)
    graph["ops"]["replication_pad3d::0"]["attributes"]["args"].append({"type": "list", "value": [1, 1, 1, 1, 1, 1]})
    out = add("silu::1", "silu", [out], channels, grow=2)
    out = add("conv::1", "convolution", [out, weight("w1", [1, channels, 1, 1, 1])], 1, grow=2, **attributes)
    graph.update(execution_order=list(graph["ops"]), output_tensor_ids=[out])
    vae = path / "components" / "vae"
    (vae / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (vae / "weights_index.json").write_text(json.dumps({"tensors": index}), encoding="utf-8")
    tiling = json.loads((vae / "vendor_tiling.json").read_text(encoding="utf-8"))
    tiling["clip_graph_sha256"] = hashlib.sha256((vae / "graph.json").read_bytes()).hexdigest()
    (vae / "vendor_tiling.json").write_text(json.dumps(tiling), encoding="utf-8")
    return path


def _tiled_plan(branch, vram_mb, host_gbps, tmp_path, monkeypatch):
    """The plan of a VAE whose creator's tile holds one value of 0.55 of the card, on a host whose memory moves
    `host_gbps`: two such values are over the card together, each alone within it."""
    from neurobrix.nbx import NBXContainer
    solver_class, load_profile, InputConfig, _, _ = rung2._branch_mods(branch)
    channels = int(vram_mb * 0.55 * MIB / (2 * 16 * 32 * 32))
    container = NBXContainer.load(str(_tiled_container(tmp_path / "Synth-Tiled", channels)))
    rung2._pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=131072)
    solver = solver_class()
    solver.container_of_the_test = container
    solver._host_budget_mb = lambda profile: float(profile.cpu.ram_mb)
    profile = rung2._discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=131072)
    profile.host_measured = {"host_memory_gbps": host_gbps, "host_matmul_gflops": 100.0, "host_slab_gbps": 2.0,
                             "weight_reload_gbps": {_MODE[branch]: {"F16": 1.0, "F32": 1.0, "BF16": 1.0}}}
    request = InputConfig(batch_size=1, height=64, width=64, num_frames=16, vae_scale=1, temporal_compression=1)
    return solver, solver.solve_smart(container, profile, request, mode=_MODE[branch])


@pytest.mark.parametrize("vram_mb", [6144, 4096])
def test_a_vendor_tile_over_the_rung_is_kept_and_runs_in_pieces(branch, vram_mb, tmp_path, monkeypatch):
    solver, plan = _tiled_plan(branch, vram_mb, 1.0, tmp_path, monkeypatch)
    assert str(plan.components["vae"].device) == "cuda:0"
    tiling = plan.component_tiling["vae"]
    assert tiling["tile_extent"] == {"height": 32, "width": 32}
    assert plan.layer_stream_host_staged["vae"] and "vae" in plan.layer_stream_swapped
    # what a tile holds at once is what its pieces hold, not the two values an op reads and makes
    # beside the ends of the clip and the tiles kept
    part, beside = solver._layer_stream_partitions["vae"], solver._layer_stream_tiles["vae"]["reserve"]
    assert beside > 0 and tiling["tiled_activation_bytes"] == part.peak_resident_bytes + beside <= vram_mb * MIB
    assert solver._sizing_in_pieces("vae", vram_mb * MIB)[1] == vram_mb * MIB - beside


def test_a_vendor_tile_in_pieces_states_the_ops_after_its_last_tile(branch, tmp_path, monkeypatch):
    """They hold more than its pieces and the kept tiles: the plan's tiling is theirs."""
    most = (2900 if branch == "triton" else 5000) * MIB        # Triton tries half the card first
    monkeypatch.setattr(rung2._branch_mods(branch)[0], "_tail_bytes", lambda self, *a: most)
    solver, plan = _tiled_plan(branch, 6144, 1.0, tmp_path, monkeypatch)
    tile, part = solver._layer_stream_tiles["vae"], solver._layer_stream_partitions["vae"]
    assert part.peak_resident_bytes + tile["reserve"] < most == tile["beside"]
    assert plan.component_tiling["vae"]["tiled_activation_bytes"] == most


def test_a_vendor_tile_is_not_cut_in_pieces_where_pieces_cannot_serve_it(branch, tmp_path, monkeypatch):
    solver, _ = _tiled_plan(branch, 6144, 1.0, tmp_path, monkeypatch)
    container, beside = solver.__dict__["container_of_the_test"], solver._layer_stream_tiles["vae"]["reserve"]

    def declined(room=6144 * MIB):
        solver.__dict__.setdefault("_tiling_declined", {}).pop("vae", None)
        return solver._tile_in_pieces(container, "vae", room), solver._tiling_declined.get("vae", "")
    assert declined()[0]["reserve"] == beside
    tile, why = declined(beside)
    assert tile is None and "what stays beside its vendor's tile needs" in why
    with monkeypatch.context() as mp:
        mp.setattr(solver, "_stream_declaration", lambda *a: {"vendor_chunks": {"frames": 9}})
        tile, why = declined()
    assert tile is None and "its vendor's tile runs in chunks of time, which pieces cannot cut" in why
    solver._host_staged_ops = False
    assert declined() == (None, "")


def test_every_tile_of_the_request_pays_its_slices(branch, tmp_path, monkeypatch):
    solver_class, TE = rung2._branch_mods(branch)[0], _of(branch, "time_estimate")

    def seconds(name, *patch):
        with monkeypatch.context() as mp:
            if patch:
                mp.setattr(*patch)
            solver, _ = _tiled_plan(branch, 6144, 1000.0, tmp_path / name, mp)
            return solver._time_estimates["layer_streaming"], solver._tiles_in_pieces("vae"), solver
    whole, tiles, solver = seconds("whole")
    extents = solver._tiled_extents("vae", decl := solver._vendor_tiling_declaration("vae")).values()
    # a ramp's tiles start at every stride of the clip, the last ones short of a whole tile
    assert decl["method"] == "ramp_crop" and tiles == math.prod(len(range(0, n, s)) for n, s in zip(extents, decl["stride"])) > 1
    with monkeypatch.context() as mp:       # the other methods walk whole tiles only
        mp.setattr(solver, "_vendor_tiling_declaration", lambda name: {"method": "blend", "tile_in": [4, 8, 8], "stride_in": [2, 6, 6]})
        mp.setattr(solver, "_tiled_extents", lambda name, decl: {"t": 8, "h": 20, "w": 8})
        assert solver._tiles_in_pieces("vae") == 3 * 3 * 1
    one = seconds("one", solver_class, "_tiles_in_pieces", lambda self, name: 1)[0]
    free = seconds("free", TE, "host_staged_seconds", lambda *a: 0.0)[0]
    slices = []
    real = TE.host_staged_seconds
    seconds("spy", TE, "host_staged_seconds", lambda *a: slices.append(real(*a)) or slices[-1])
    assert whole - free == pytest.approx(slices[-1] * tiles) and slices[-1] > 0
    assert one < whole and solver._tiles_in_pieces("another") == 1
    # and loads the weights of its pieces again: the tiles after the first, at the measured rate of a reload
    moved = sum(s.weight_bytes for s in solver._layer_stream_partitions["vae"].segments)
    alone = seconds("alone", TE, "reload_bps", lambda *a: math.inf)[0]
    assert whole - alone == pytest.approx((tiles - 1) * moved / 1e9) and moved > 0


def test_the_processor_is_weighed_against_the_slices_it_would_replace(branch, tmp_path, monkeypatch):
    if branch == "triton":
        pytest.skip("the Triton branch computes on the card in every plan")
    TE = _of(branch, "time_estimate")
    first = TE.cpu_first_when_faster
    # the lazy placement on the processor stands in the streamed plan's own rank; without it the arbitration decides
    monkeypatch.setattr(TE, "cpu_first_when_faster", lambda ranked, times: first(
        [c for c in ranked if c[1] != "lazy_sequential"], times))
    _, plan = _tiled_plan(branch, 6144, 1000.0, tmp_path, monkeypatch)
    assert plan.strategy == "cpu_execution" and str(plan.components["vae"].device) == "cpu"


def test_the_processor_computes_the_tiles_where_it_is_timed_faster(branch, tmp_path, monkeypatch):
    if branch == "triton":
        pytest.skip("the Triton branch computes on the card in every plan")
    solver, plan = _tiled_plan(branch, 6144, 1000.0, tmp_path, monkeypatch)
    times = solver._time_estimates
    assert solver._host_staged_ops and times["cpu_execution"] < times["layer_streaming"]
    assert str(plan.components["vae"].device) == "cpu" and not plan.layer_stream_host_staged


# ---- the price

def _part(**kw):
    chain = {"h2d_bytes": 8 * MIB, "d2h_bytes": 4 * MIB, "in_host_bytes": 8 * MIB, "out_host_bytes": 4 * MIB,
             "dense_slices": True, "op_class": "one_pass", "op_uids": ("a",), **kw.pop("chain", {})}
    return SimpleNamespace(**{"swapped_pinned": True, "swapped_moved_bytes": (MIB, 2 * MIB), "host_staged": [chain], **kw})


def test_each_way_of_the_link_costs_its_own_measured_rate(branch):
    TE = _of(branch, "time_estimate")
    device = TE.DeviceFacts({}, 1.0, h2d_bps=9 * MIB, h2d_pageable_bps=3 * MIB, d2h_bps=6 * MIB)
    host = SimpleNamespace(slab_bps=12 * MIB)

    def seconds(part, d=device, h=host):
        return TE.host_staged_seconds("vae", part, d, h, lambda uids: 10.0 * len(uids))
    assert seconds(_part()) == pytest.approx(9 / 9 + 6 / 6)
    assert seconds(_part(swapped_pinned=False)) == pytest.approx(9 / 3 + 6 / 3)
    assert seconds(_part(chain={"dense_slices": False})) == pytest.approx(2 + 12 / 12)
    # slices that overlap by half as much again read, and compute, that share twice
    assert seconds(_part(chain={"op_class": "windows", "h2d_bytes": 12 * MIB})) == pytest.approx(13 / 9 + 1 + 0.5 * 10)
    assert seconds(_part(chain={"op_class": "two_pass", "h2d_bytes": 16 * MIB})) == pytest.approx(17 / 9 + 1 + 10)
    for missing, part, d, h in (
            ("d2h_gbps", _part(), TE.DeviceFacts({}, 1.0, h2d_bps=1.0), host),
            ("h2d_pageable_gbps", _part(swapped_pinned=False), TE.DeviceFacts({}, 1.0, h2d_bps=1.0, d2h_bps=1.0), host),
            ("host_slab_gbps", _part(chain={"dense_slices": False}), device, None)):
        with pytest.raises(TE.MissingFact, match=f"`{missing}`"):
            seconds(part, d, h)


def test_the_processor_goes_first_only_when_it_is_timed_faster(branch):
    if branch == "triton":
        pytest.skip("the Triton branch computes on the card in every plan")
    first = _of(branch, "time_estimate").cpu_first_when_faster
    ranked = [(9.0, "layer_streaming", {}, []), (1.0, "cpu_streaming", {}, [])]
    turned = ranked[::-1]
    assert first(ranked, {"layer_streaming": 5.0, "cpu_streaming": 4.0}) == turned
    for kept in ({"layer_streaming": 4.0, "cpu_streaming": 4.0}, {"layer_streaming": 3.0, "cpu_streaming": 4.0},
                 {"layer_streaming": "no rate", "cpu_streaming": 4.0}, {"layer_streaming": 5.0, "cpu_streaming": "no rate"}, {}):
        assert first(ranked, kept) == ranked, kept
    assert first(ranked[1:], {"cpu_streaming": 1.0}) == ranked[1:]
    # a faster plan ahead of the slices may still be turned down: the processor waits behind it, never behind the slices
    lazy = (0.5, "lazy_sequential", {}, [])
    times = {"lazy_sequential": 3.0, "layer_streaming": 5.0, "cpu_streaming": 4.0}
    order = first([lazy, *ranked], times)
    assert order == [lazy, *turned]
    assert first([lazy, *ranked], {**times, "lazy_sequential": "no rate"}) == [lazy, *turned]
    reached = _of(branch, "owed_facts").each_rank_priced(order, lambda group: {}, times)
    assert list(reached) == order


def test_a_plan_names_the_pages_of_the_components_that_park_and_of_no_other(branch):
    lp = _of(branch, "layer_partition")
    parts = {}
    for name, pinned in {"locked": True, "pageable": False, "whole": None}.items():
        parts[name] = held._partition(lp)
        parts[name].swapped_pinned = pinned
    plan = held._plan()
    if branch == "triton":
        from neurobrix.triton.disk_stream_specs import attach_disk_stream_to_plan
        attach_disk_stream_to_plan(plan, parts, None, None, None)
    else:
        lp.record_partitions(plan, parts)
    assert plan.layer_stream_swapped_pinned == {"locked": True, "pageable": False}


def test_components_of_one_size_are_placed_in_the_order_of_their_names(branch, monkeypatch):
    class Placed(Exception):
        pass
    solver_class = rung2._branch_mods(branch)[0]
    compute, placed = solver_class._compute_memory, []

    def twice(self, *a, **kw):
        memory = compute(self, *a, **kw)
        return {"decoder": memory["decoder"], "a_twin": copy.deepcopy(memory["decoder"])}

    def place(self, strategies, ranked, *a, **kw):
        placed.append([name for name, _ in ranked])
        raise Placed
    monkeypatch.setattr(solver_class, "_compute_memory", twice)
    monkeypatch.setattr(solver_class, "_declared_streams", lambda *a: None)
    monkeypatch.setattr(solver_class, "_evaluate_all_strategies", place)
    with pytest.raises(Placed):
        _solved(branch, monkeypatch)
    assert placed == [["a_twin", "decoder"]]


def test_the_way_down_is_read_from_its_own_measure(branch):
    rates = {"matmul_tflops": {"float16": 14.0}, "memory_gbps": 800.0, "h2d_gbps": 8.0, "h2d_pageable_gbps": 5.0, "d2h_gbps": 3.0}
    device = _of(branch, "time_estimate").device_facts(rates, "cuda:0")
    assert (device.h2d_bps, device.h2d_pageable_bps, device.d2h_bps) == (8e9, 5e9, 3e9)


# ---- a tied weight

def test_a_weight_another_component_stores_is_no_load_of_the_streamed_one(branch):
    streamed_loads = _of(branch, "host_footprint").streamed_loads
    tie = {"components": {"llm": {"tied_weights": [
        {"param": "head.weight", "source_component": "embed_tokens", "source_weight": "weight"}]}}}
    plan = SimpleNamespace(layer_stream_plan=["llm"])
    parts = {"llm": SimpleNamespace(segments=[SimpleNamespace(weight_names=["blk.0"]),
                                              SimpleNamespace(weight_names=["blk.1", "head.weight"])])}
    llm = [SimpleNamespace(name="llm", graph={"tensors": {}})]
    assert streamed_loads(plan, parts, llm, tie)["streamed_loads"] == {"llm": [{"blk.0"}, {"blk.1"}]}
    # a name no tie explains is still handed to the footprint, which refuses it
    assert streamed_loads(plan, parts, llm, {})["streamed_loads"]["llm"][1] == {"blk.1", "head.weight"}
    # tied to a weight of its own, the load reads that weight
    own = {"components": {"llm": {"tied_weights": [
        {"param": "head.weight", "source_component": "llm", "source_weight": "embed.weight"}]}}}
    assert streamed_loads(plan, parts, llm, own)["streamed_loads"]["llm"][1] == {"blk.1", "embed.weight"}
