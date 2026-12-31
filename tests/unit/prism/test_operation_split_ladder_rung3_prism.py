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

import importlib
import hashlib
import json
from types import SimpleNamespace

import pytest

import tests.unit.prism.test_operation_split_ladder_rung1_parity as rung1
import tests.unit.prism.test_operation_split_ladder_rung2_zero3 as rung2
from tests.unit.prism._cut_graphs import skip_chain_graph

pytestmark = pytest.mark.parametrize("branch", rung2._BRANCHES)
KB, MIB = 1 << 10, 1 << 20
_MODE = {"pytorch": "compiled", "triton": "triton"}


def _of(branch, name):
    return importlib.import_module(f"neurobrix.{branch}.prism.{name}")


def _tensor(tid):
    return {"type": "tensor", "tensor_id": tid}


def _scalar(value):
    return {"type": "scalar", "value": value}


def _chain_of_silus(channels=48, uncut=None, op_uids=True):
    """x [1, channels, 8192, 8192] fp16 (6 GB at 48) -> silu -> [`uncut`, an op with no cut] -> silu -> mean, beside two
    small blocks of weights."""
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
    for tid, t in graph["tensors"].items():
        if t.get("is_parameter"):
            t["weight_name"] = tid[len("param::"):]
    if not op_uids:
        for op in graph["ops"].values():
            op.pop("op_uid", None)
    graph["output_tensor_ids"] = [out, [u for u in graph["execution_order"] if u.startswith("blk")][-1] + "::out_0"]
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
    assert part.peak_host_parked_bytes >= 6144 * MIB and part.swapped_moved_bytes[0] >= 0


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
    solver_class = rung2._branch_mods(branch)[0]
    asked, park = [], solver_class._park_values_between_pieces
    monkeypatch.setattr(solver_class, "_park_values_between_pieces",
                        lambda self, *a, **kw: asked.append(kw.get("host_staged", False)) or park(self, *a, **kw))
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
    if branch == "triton":
        from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
        with pytest.raises(CpuPlanUnderPyTorch) as refused:
            _solved(branch, monkeypatch, uncut=uncut)
        said = str(refused.value)
    else:
        solver, plan = _solved(branch, monkeypatch, uncut=uncut)
        assert str(plan.components["decoder"].device) == "cpu" and not plan.layer_stream_host_staged
        said = str(solver._later_rung_refusals)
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


def test_the_partitioner_reads_from_the_host_only_what_no_piece_holds(branch):
    LayerPartitioner = _of(branch, "layer_partition").LayerPartitioner
    graph, sizing = skip_chain_graph(), dict(swap_values=True)
    whole = LayerPartitioner(graph, {}, **sizing).partition(18 * KB)
    same = LayerPartitioner(graph, {}, allow_host_staged_ops=True, **sizing).partition(18 * KB)
    assert whole.fits and [(s.first_op, s.last_op) for s in same.segments] == [(s.first_op, s.last_op) for s in whole.segments]
    assert not same.host_staged and not whole.host_staged
    refused = LayerPartitioner(graph, {}, **sizing).partition(15 * KB)
    assert not refused.fits and "'neg::2'" in refused.refusal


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
    solver._host_budget_mb = lambda profile: float(profile.cpu.ram_mb)
    profile = rung2._discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=131072)
    profile.host_measured = {"host_memory_gbps": host_gbps, "host_matmul_gflops": 100.0}
    request = InputConfig(batch_size=1, height=64, width=64, num_frames=16, vae_scale=1, temporal_compression=1)
    return solver, solver.solve_smart(container, profile, request, mode=_MODE[branch])


@pytest.mark.parametrize("vram_mb", [6144, 4096])
def test_a_vendor_tile_over_the_rung_is_kept_and_runs_in_pieces(branch, vram_mb, tmp_path, monkeypatch):
    _, plan = _tiled_plan(branch, vram_mb, 1.0, tmp_path, monkeypatch)
    assert str(plan.components["vae"].device) == "cuda:0"
    tiling = plan.component_tiling["vae"]
    assert tiling["tile_extent"] == {"height": 32, "width": 32}
    assert plan.layer_stream_host_staged["vae"] and "vae" in plan.layer_stream_swapped
    # what a tile holds at once is what its pieces hold, not the two values an op reads and makes
    assert 0 < tiling["tiled_activation_bytes"] <= vram_mb * MIB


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
