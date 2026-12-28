"""A piece of a streamed component that ran out of device memory is priced, at the next cut, at what it was seen to need
(`LayerPartitioner(seen=...)`, `observed_demand.stretches_of`): the partitioner takes a finer cut of that stretch. A
component's one figure cannot say it: Sana 4K's decoder on a V100-16GB was cut again at the very slice that had failed,
or refused. A measure made at other sizes or on ops the graph no longer has changes nothing.

No card: the stretch of `token_axis_graph` (a slice of a linear-attention
block at T = 4096) and `skip_chain_graph`, cut by the Triton partitioner."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.triton.prism.layer_partition import LayerPartitioner
from tests.unit.prism._cut_graphs import B, D, skip_chain_graph as _chain, token_axis_graph

KB, MB, SEQ = 1024, 1024 * 1024, 4096
SIZES = {"s0": B, "s1": SEQ}
WEIGHTS = ("wp", "wq", "wo")


def _cut(seen=(), swap=False):
    def part(token_split):
        return LayerPartitioner(token_axis_graph(), {w: D * 4 for w in WEIGHTS}, symbol_map=dict(SIZES),
                                compute_dtype_bytes=4, token_split=token_split, seen=seen, swap_values=swap)
    budget = max(part(False).live_activation_curve()) * 3 // 4 + 3 * D * 4
    return part(True).partition(budget), budget


def _measure(chunk, over_bytes, **changed):
    """The record of `chunk` failing at `over_bytes` above its price."""
    one = {k: chunk[k] for k in ("first_op", "last_op", "symbol", "slice")}
    return {**one, "unit": int(chunk.get("unit", 1)), "host_reads": bool(chunk.get("host_reads")), "sizes": dict(SIZES),
            "split": False, "activation_mb": (chunk["peak_bytes"] + over_bytes) / MB, **changed}


def test_the_refused_slice_is_cut_finer_and_its_price_holds_the_excess():
    first, budget = _cut()
    chunk = first.chunks[0]
    assert first.fits and first.sizes == SIZES
    over = budget - chunk["peak_bytes"] + 8 * KB            # what the card refused: over the budget
    again, _ = _cut([_measure(chunk, over)])
    assert again.fits, again.refusal
    finer = again.chunks[0]
    assert (finer["first_op"], finer["last_op"]) == (chunk["first_op"], chunk["last_op"])
    assert finer["slice"] < chunk["slice"] and finer["peak_bytes"] <= budget
    more, _ = _cut([_measure(chunk, over + 128 * KB)])
    assert more.fits and more.chunks[0]["slice"] < finer["slice"], more.refusal


def test_two_measures_of_one_stretch_hold_the_worse_excess():
    first, budget = _cut()
    chunk = first.chunks[0]
    small, large = (_measure(chunk, budget - chunk["peak_bytes"] + k * KB) for k in (8, 24))
    assert _cut([small, large])[0].chunks == _cut([large])[0].chunks == _cut([large, small])[0].chunks


@pytest.mark.parametrize("changed", [
    {"sizes": {"s0": 2, "s1": 2 * SEQ}}, {"sizes": {}}, {"first_op": "gone::0"}, {"last_op": "gone::1"},
], ids=["other-request", "no-sizes", "first-op-gone", "last-op-gone"])
def test_a_measure_that_says_nothing_here_changes_no_cut(changed):
    first, _ = _cut()
    again, _ = _cut([_measure(first.chunks[0], 10 * MB, **changed)])
    assert again.chunks == first.chunks and again.peak_resident_bytes == first.peak_resident_bytes


def _spans(seen=(), budget=18 * KB):
    part = LayerPartitioner(_chain(), {}, swap_values=True, seen=seen).partition(budget)
    return part, [(s.first_op, s.last_op) for s in part.segments]


def test_a_piece_refused_whole_is_priced_at_what_it_held():
    part, spans = _spans()
    assert part.fits and part.peak_resident_bytes == 16 * KB
    first, last = next(s for s in spans if s[0] != s[1])             # a piece of several ops
    one = {"first_op": first, "last_op": last, "sizes": {}, "split": False, "activation_mb": 17 / 1024}
    part, _ = _spans([one])
    assert part.fits and part.peak_resident_bytes == 17 * KB         # fits still, at what was seen
    reordered = {**one, "first_op": last, "last_op": first, "activation_mb": 19 / 1024}
    assert _spans([reordered])[0].peak_resident_bytes == 16 * KB     # no stretch of this graph
    part, _ = _spans([{**one, "activation_mb": 19 / 1024}])
    assert not part.fits and "on its own" in part.refusal, part.refusal


def test_a_refused_piece_held_on_the_device_is_priced_in_its_own_scale():
    """Values kept on the device: the walk is scaled by the activation factor after, so the measure is brought to it."""
    def peak(seen=()):
        return LayerPartitioner(_chain(), {}, activation_factor=2.0, seen=seen).partition(1000 * KB)
    plain = peak()
    order = _chain()["execution_order"]
    one = {"first_op": order[0], "last_op": order[-1], "sizes": {}, "split": False}
    assert plain.fits and len(plain.segments) == 1
    base = plain.peak_resident_bytes
    assert peak([{**one, "activation_mb": base / MB}]).peak_resident_bytes == base
    assert peak([{**one, "activation_mb": (base + 10 * KB) / MB}]).peak_resident_bytes == base + 10 * KB


HEAVY = 32 * KB        # a weight that weighs in the budget: the arena holds the activations, not the weights


def _held(factor, budget=None, swap=False):
    part = LayerPartitioner(token_axis_graph(), {w: HEAVY for w in WEIGHTS}, symbol_map=dict(SIZES),
                            compute_dtype_bytes=4, token_split=True, swap_values=swap, activation_factor=factor)
    floor = sum(part._bytes_for(w) for w in WEIGHTS)       # the stretch reads them all: one piece
    budget = max(part.live_activation_curve()) * 3 // 4 + floor if budget is None else budget
    return part.partition(budget), budget, floor


def test_a_stretch_is_sliced_to_what_the_arena_leaves_of_the_budget():
    """The cut that keeps its values on the device is held to `factor` times its walk (`_greedy_on`): the slices are
    sized against the same figure, so the plan is the one a factor of 1 makes in that much less room, not a refusal."""
    plain, budget, floor = _held(1.0)
    held, _, _ = _held(1.35, budget)
    assert plain.fits and held.fits, held.refusal
    assert held.peak_resident_bytes <= budget and held.chunks[0]["slice"] < plain.chunks[0]["slice"]
    assert held.chunks == _held(1.0, floor + int((budget - floor) / 1.35))[0].chunks


def test_the_arena_factor_holds_the_work_of_a_parked_slice_and_not_the_whole_buffers_beside_it():
    """The values between pieces wait on the host, but a pass still allocates and frees its slices on the card: the
    allocator holds the factor over that work (a video decoder's stretch ran out 1.5 GB over its price), and nothing
    over the inputs and outputs the stretch keeps whole. A factor of 1 is the price of before."""
    plain, budget, _ = _held(1.0, swap=True)
    held, _, _ = _held(1.35, budget, swap=True)
    assert plain.fits and held.fits and plain.chunks, held.refusal
    a, b = plain.chunks[0], held.chunks[0]
    assert (a["first_op"], a["last_op"]) == (b["first_op"], b["last_op"])
    assert a["slice"] > b["slice"] > a["slice"] / 1.45 and b["peak_bytes"] <= budget


@pytest.mark.parametrize("guided", [False, True], ids=["plain", "split"])
def test_the_solver_hands_its_cut_the_measures_of_this_component_and_guidance(monkeypatch, guided):
    from neurobrix import branch_door
    from neurobrix.triton.prism import layer_partition, profiler, solver as S, structure
    from tests.unit.prism.test_normalized_graph_cut_memo import _build_chain_graph
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    name, handed = "model", []
    graph, sizes = _build_chain_graph([17] * 10)

    class _Spy(LayerPartitioner):
        def __init__(self, *a, seen=(), **k):
            handed.append(list(seen))
            super().__init__(*a, seen=seen, **k)
    monkeypatch.setattr(layer_partition, "LayerPartitioner", _Spy)
    s = S.PrismSolver.__new__(S.PrismSolver)
    for attr, value in {
            "_needs_kv_cache": False, "ssd_stream_budget_mb": 0, "_mode": "triton",
            "_input_config": profiler.InputConfig(batch_size=1, seq_len=16), "_request_sizing": {name: ({}, 2, None)},
            "_component_graphs": lambda c: {name: graph}, "_reentered_components": lambda c: {name},
            "_flow_topology": lambda c: {"flow": {"type": "llm"}, "components": {name: {}}},
            "_resident_beside_streamed": lambda *a, **k: 0, "_constants_store_fp64": lambda t: False,
            "_run_dtype": lambda n: "float16", "_attention_scratch": lambda *a, **k: None,
            "_kv_min_bytes": lambda *a, **k: 0, "_resolve_component_dtypes": lambda *a, **k: {name: "float16"},
            "_moe_topology": lambda *a, **k: None, "_moe_declaration": lambda g, c: None,
            "_whole_component_mb": lambda c, n, mm, d: mm.total_bytes / MB}.items():
        setattr(s, attr, value)
    order = graph["execution_order"]
    whole, split = ({"first_op": order[0], "last_op": order[1], "sizes": {}, "split": f, "activation_mb": 1.0}
                    for f in (False, True))
    s._oom_observed = {name: {"stretches": [whole, split]}, "another": {"stretches": [{**whole, "activation_mb": 9.0}]}}
    s._cfg_split = {name} if guided else set()
    card = structure.DeviceSpec(index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501, compute_capability="7.0",
                                supports_dtypes=["float32", "float16"], architecture="volta",
                                brand=structure.DeviceBrand.NVIDIA)
    memory = {name: S.ComponentMemory(component_name=name, weight_bytes=sum(sizes.values()),
                                      activation_bytes=12 * MB, overhead_bytes=0)}
    container = SimpleNamespace(
        get_manifest=lambda: {"model_name": "fake", "family": "llm", "components": {name: {}}},
        get_shard_sizes=lambda: {name: sizes}, cache_path=None,
        get_neural_components=lambda: [SimpleNamespace(name=name, graph=graph)])
    assert s._try_layer_streaming_against(
        [(name, memory[name])], memory, [S.DeviceState(spec=card, device_string="cuda:0", capacity_mb=90.0, budget_mb=90.0)],
        {name: sizes}, SimpleNamespace(devices=[card]), container, usable_mb=90.0) is not None, s._layer_streaming_declined
    assert handed and all(h == [split if guided else whole] for h in handed)


def test_the_plan_and_its_record_say_the_sizes_the_cut_was_made_at():
    """What a later refusal is measured against (`sizes` of a stretch): they travel from the cut to the plan file."""
    from neurobrix.triton.disk_stream_specs import attach_disk_stream_to_plan
    from neurobrix.triton.prism import solver as S
    from tests.unit.prism.test_streamed_pieces_stay_in_host_ram_when_it_fits import _exec_plan
    plan = _exec_plan(S)
    assert "layer_stream_sizes" not in S.plan_record(plan)
    cut, _ = _cut()
    attach_disk_stream_to_plan(plan, {"model": cut}, None, None, None)
    record = S.plan_record(plan)
    assert record["layer_stream_sizes"] == {"model": SIZES}
    assert plan.layer_stream_sizes["model"] is not cut.sizes
