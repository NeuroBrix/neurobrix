"""The one host-RAM ledger counts the graph constants a streamed plan's pieces keep decoded on the host - both twins.

A streamed piece decodes its graph constants once and keeps the decoded form on the host between its loads
(`core/runtime/host_held.decoded_constant`), every piece, held in host RAM or not, until the plan's host tier is given
back. Prism prices them from the graph (`layer_partition.piece_constant_bytes`) into the plan's ONE host-RAM ledger
(`host_ram_ledger.decoded_constants_mb`, its `extra_mb` slot): once per streamed component, at that figure, and only
for a plan that streams. Admission reads them: a candidate whose host RAM fits only without them is declined by the
ledger's own rule (`settle_candidate_host_budget`), and the pieces held in host RAM (`layer_partition.hold_on_host`)
are chosen within the budget less them. The pieces are priced on the graph their rung cut them on (the branch's
normalized graph, whose fused ops they name), never on the container's raw graph, which has none of those ops: priced
there, a streamed plan of a model with a fused op stopped on a KeyError (`custom.swiglu_fused::3`, TinyLlama).

Unit scope: a synthetic streamed component on a stubbed card and host, no container, no card.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace as NS

import pytest

MB = 1 << 20
PIECES = 4
ROPE = 262144                         # one float32 rotary table per piece: 1 MB decoded
BRANCHES = ["pytorch", "triton"]


def _mods(branch):
    def mod(m):
        return importlib.import_module(f"neurobrix.{branch}.prism.{m}")
    return mod("solver"), mod("layer_partition"), mod("host_ram_ledger")


def _graph(op="op"):
    """A chain of `PIECES` ops (`<op><i>`), one per piece, each reading its weight and its own 1 MB rotary table."""
    t = {f"x{i}": {"shape": [1], "dtype": "float32"} for i in range(PIECES + 1)}
    for i in range(PIECES):
        t[f"param::w{i}"] = {"is_parameter": True, "weight_name": f"model.layers.{i}.w", "shape": [1],
                             "dtype": "float32"}
        t[f"param::rope{i}"] = {"is_parameter": True, "constant": True, "constant_data": "eA==",
                                "weight_name": f"model.layers.{i}.rope", "shape": [ROPE], "dtype": "float32"}
    ops = {f"{op}{i}": {"op_type": "aten::add", "input_tensor_ids": [f"x{i}", f"param::w{i}", f"param::rope{i}"],
                      "output_tensor_ids": [f"x{i + 1}"], "attributes": {}} for i in range(PIECES)}
    return {"tensors": t, "ops": ops, "execution_order": list(ops), "output_tensor_ids": [f"x{PIECES}"]}


def _partition(lp, op="op"):
    segs = [lp.Segment(index=i, first_op=f"{op}{i}", last_op=f"{op}{i}", op_count=1,
                       weight_names={f"model.layers.{i}.w", f"model.layers.{i}.rope"}) for i in range(PIECES)]
    return lp.Partition(segments=segs, total_weight_bytes=0, peak_resident_bytes=0, peak_live_bytes=0)


def _solver(branch, host_mb, streamed=True):
    sv, lp, _led = _mods(branch)
    s = sv.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._host_budget_mb = lambda profile: float(host_mb)
    s._loads_on_demand = lambda strat: False
    s._constants_store_fp64 = lambda dev: True
    s._run_dtype = lambda name: "float32"
    s._layer_stream_partitions = {"lm": _partition(lp)} if streamed else {}
    graph = _graph()
    s._layer_stream_cut_graphs = {"lm": graph} if streamed else {}
    container = NS(get_neural_components=lambda: [NS(name="lm", graph=graph)])
    profile = NS(devices=[NS(index=0, has_unified_memory=False)], cpu=NS(ram_mb=64_000))
    dev = NS(device_string="cuda:0")
    return s, container, profile, [dev], graph


def _mem(sv):
    return sv.ComponentMemory(component_name="lm", weight_bytes=40 * MB, activation_bytes=MB, overhead_bytes=0)


def _decoded_mb(branch, graph):
    """The reader's own figure for the component (`piece_constant_bytes`), in MB: what the ledger must hold."""
    sv, lp, _led = _mods(branch)
    extra = ("float32",) if branch == "triton" else ()
    return lp.piece_constant_bytes(graph, _partition(lp), lambda g: sv._graph_constant_bytes(g, True), *extra) / MB


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_streamed_plan_counts_its_decoded_constants_once_at_the_readers_figure(branch):
    sv, _lp, _led = _mods(branch)
    s, container, profile, devs, graph = _solver(branch, host_mb=64_000)
    want = _decoded_mb(branch, graph)
    assert want == PIECES                                       # one 1 MB table per piece
    held = {"lm": {"bytes": 3 * MB, "pieces": {}}}
    led = s._host_ram_ledger({"lm": ("cuda:0", {})}, {"lm": _mem(sv)}, devs, profile, container,
                             strategy="layer_streaming", layer_stream_host_held=held)
    assert led.extra_mb == {"decoded_constants:lm": want}       # once, under its own entry
    assert led.host_held_mb == {"lm": 3.0}                      # the held pieces beside them, not merged
    assert led.total_mb == want + 3.0                           # the component itself holds nothing on the host


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_decoded_constants_leave_the_ledger_with_their_holder(branch):
    """Counted only while a streamed plan holds them: not for a plan of another strategy, not for the component a
    ledger prices apart (`exclude`), not once a re-plan's rung cut no partition (its host tier given back)."""
    sv, _lp, _led = _mods(branch)
    s, container, profile, devs, _g = _solver(branch, host_mb=64_000)
    args = ({"lm": ("cuda:0", {})}, {"lm": _mem(sv)}, devs, profile, container)
    assert s._host_ram_ledger(*args, strategy="layer_streaming").extra_mb
    assert s._host_ram_ledger(*args, strategy="single_gpu").extra_mb == {}
    assert s._host_ram_ledger(*args, strategy="layer_streaming", exclude="lm").extra_mb == {}
    s._layer_stream_partitions = {}
    assert s._host_ram_ledger(*args, strategy="layer_streaming").extra_mb == {}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_candidate_that_fits_only_without_them_is_declined(branch):
    sv, _lp, led_mod = _mods(branch)

    def settle(host_mb):
        s, container, profile, devs, _g = _solver(branch, host_mb=host_mb)
        plan = NS(strategy="layer_streaming", components={"lm": NS(device="cuda:0", strategy="layer_streaming")},
                  component_memory={"lm": _mem(sv)})
        build = lambda allocs, mem, devices, dtypes, prof, name: plan          # noqa: E731
        return led_mod.settle_candidate_host_budget(
            build, lambda *a: None, s._host_ram_ledger, s.__dict__, container, "layer_streaming",
            {"lm": ("cuda:0", {})}, devs, {"lm": _mem(sv)}, {"lm": "float32"}, None, profile, None)
    got, _mem_, why = settle(PIECES - 1)                        # 3 MB: fits without the 4 MB, not with them
    assert got is None and "exceeds host budget" in why, why
    got, _mem_, why = settle(PIECES + 1)
    assert got is not None and why is None


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_pieces_held_in_host_ram_are_chosen_within_the_budget_less_them(branch, monkeypatch):
    sv, lp, _led = _mods(branch)
    s, container, profile, devs, graph = _solver(branch, host_mb=1_000)
    profile.cpu.runtime_base_mb = {}
    seen = {}

    def hold(plan, partitions, reentered, host_budget_mb, prof):
        seen["budget"] = host_budget_mb
        return False
    monkeypatch.setattr(lp, "hold_on_host", hold)
    monkeypatch.setattr(sv.load_ceiling, "settle", lambda *a, **k: None)
    monkeypatch.setattr(sv, "unified_device_bytes", lambda *a, **k: 0)
    # the footprint's own readers: their own tests (the price is never taken here, `load_ceiling.settle` is stubbed)
    for name in ("_weight_sizes_by_component", "_stored_dtypes_by_component", "_file_backed_experts", "_streamed_loads"):
        monkeypatch.setattr(s, name, lambda *a, **k: {})
    # what a Triton load sits beside on a unified device (`_peak_loaded_weight_bytes`): the Triton Prism's alone
    for name in ("_output_bytes", "_peak_loaded_bytes") + (("_peak_loaded_weight_bytes",) if branch == "triton" else ()):
        monkeypatch.setattr(s, name, lambda *a, **k: 0)
    container.get_shard_sizes = lambda: {}
    plan = NS(strategy="layer_streaming", components={"lm": NS(device="cuda:0", strategy="layer_streaming")},
              component_memory={"lm": _mem(sv)})
    s._price_host_footprint(plan, profile, container, devs)
    assert seen["budget"] == 1_000 - _decoded_mb(branch, graph)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_pieces_are_priced_on_the_graph_they_were_cut_on(branch):
    """A rung cuts its pieces on the branch's normalized graph, so they name its fused ops (`custom.swiglu_fused::3`);
    the container's raw graph has none of them. The ledger prices them on the graph they were cut on."""
    sv, lp, _led = _mods(branch)
    s, container, profile, devs, raw = _solver(branch, host_mb=64_000)
    fused = "custom.swiglu_fused::"
    s._layer_stream_partitions = {"lm": _partition(lp, fused)}
    s._layer_stream_cut_graphs = {"lm": _graph(fused)}
    assert not set(raw["ops"]) & set(s._layer_stream_cut_graphs["lm"]["ops"])
    led = s._host_ram_ledger({"lm": ("cuda:0", {})}, {"lm": _mem(sv)}, devs, profile, container,
                             strategy="layer_streaming")
    assert led.extra_mb == {"decoded_constants:lm": float(PIECES)}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_partition_without_the_graph_it_was_cut_on_is_refused(branch):
    sv, _lp, _led = _mods(branch)
    s, container, profile, devs, _g = _solver(branch, host_mb=64_000)
    s._layer_stream_cut_graphs = {}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*not the graph it was cut on"):
        s._host_ram_ledger({"lm": ("cuda:0", {})}, {"lm": _mem(sv)}, devs, profile, container,
                           strategy="layer_streaming")
