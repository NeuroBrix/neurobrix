"""Unit tests for #4018 Point 2: PyTorch layer_streaming held pieces replayed through
caching_pool_replay (multi-pass, real liveness events including views and op_extra,
deterministic weight load order, and lazy vendorless mode lookup)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

pytest.importorskip("torch")

from neurobrix.pytorch.prism.caching_pool_replay import CachingPool
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
from neurobrix.pytorch.prism.profiler import InputConfig
from neurobrix.pytorch.prism.structure import DeviceBrand, DeviceSpec

MIB = 1024 * 1024


def _build_chain_graph(layer_weights_mb, act_mb: int = 6, seam_mb: int = 3):
    """Linear chain of layers with per-layer weight sizes, transient activations, and seam tensors."""
    tensors = {
        "x_in": {"shape": [1, seam_mb * MIB // 2], "dtype": "float16"},
    }
    ops = {}
    order = []
    weight_sizes = {}
    prev = "x_in"
    for i, w_mb in enumerate(layer_weights_mb):
        wn = f"layers.{i}.proj.weight"
        wid = f"w_{i}"
        tid_tmp = f"tmp_{i}"
        tid_out = f"h_{i}"
        tensors[wid] = {
            "is_parameter": True,
            "weight_name": wn,
            "shape": [1, w_mb * MIB // 2],
            "dtype": "float16",
        }
        weight_sizes[wn] = w_mb * MIB
        tensors[tid_tmp] = {"shape": [1, act_mb * MIB // 2], "dtype": "float16"}
        tensors[tid_out] = {"shape": [1, seam_mb * MIB // 2], "dtype": "float16"}
        op_tmp = f"op_tmp_{i}"
        op_out = f"op_out_{i}"
        ops[op_tmp] = {
            "op_type": "aten::mm",
            "input_tensor_ids": [prev, wid],
            "output_tensor_ids": [tid_tmp],
            "attributes": {"args": [{"type": "tensor", "tensor_id": prev}, {"type": "tensor", "tensor_id": wid}]},
        }
        ops[op_out] = {
            "op_type": "aten::add",
            "input_tensor_ids": [tid_tmp, prev],
            "output_tensor_ids": [tid_out],
            "attributes": {"args": [{"type": "tensor", "tensor_id": tid_tmp}, {"type": "tensor", "tensor_id": prev}], "kwargs": {"alpha": 1}},
        }
        order.extend([op_tmp, op_out])
        prev = tid_out
    graph = {
        "component_name": "model.language_model",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": [prev],
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
    }
    return graph, weight_sizes


def test_hybrid_replays_caching_pool_drops_held_and_reports_reserved_peak():
    """Verify multi-pass CachingPool replay:
    - drops held pieces when reserved > budget (expandable and fixed)
    - frees streamed pieces so held pieces stay non-empty on large models
    - records peak_resident_bytes >= reserved (> alloc_peak when tail rounds up)."""
    graph, ws = _build_chain_graph([17] * 10, act_mb=6, seam_mb=3)

    # At budget=96 MB: alloc-only holds 4 pieces (91 MB), expandable reserves 100 MB -> drops to 3 held (and >0, killing streamed-never-freed!)
    budget = 98 * MIB
    lp_none = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=None)
    p_none = lp_none.hybrid(budget)
    assert p_none.fits and len(p_none.resident) == 4

    lp_exp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    p_exp = lp_exp.hybrid(budget)
    assert p_exp.fits and 1 <= len(p_exp.resident) < len(p_none.resident)
    assert p_exp.peak_resident_bytes <= budget

    # At budget=100 MB: 4 held pieces have alloc_peak=91 MB but expandable reserved=100 MB -> peak_resident_bytes must reflect reserved (100 MB > 91 MB)
    p_exp_100 = lp_exp.hybrid(100 * MIB)
    assert p_exp_100.fits and len(p_exp_100.resident) == 4
    assert p_exp_100.peak_resident_bytes == 100 * MIB > p_none.peak_resident_bytes

    lp_fix = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=False)
    p_fix = lp_fix.hybrid(budget)
    assert p_fix.fits and len(p_fix.resident) <= len(p_exp.resident)
    assert p_fix.peak_resident_bytes <= budget


def test_hybrid_two_pass_replay_catches_pass2_fragmentation_oom():
    """Pass 1 (cold) fits in CachingPool(expandable=True) while pass 2 (all held pieces already resident
    in the fragmented pool) overflows budget. Multi-pass replay drops a held piece so steady-state fits."""
    # seg 0 (18 MB, streamed) is freed before held seg 1..3 (25 MB) load; held seg 4 (10 MB) then splits
    # seg 0's 18 MB hole leaving an 8 MB gap. On pass 2, seg 0 (18 MB) cannot fit in the 8 MB gap and
    # grows the pool by +20 MiB past budget=115 MB.
    graph, ws = _build_chain_graph([18, 18, 25, 25, 25, 10], act_mb=2, seam_mb=1)
    budget = 101 * MIB
    lp0 = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=None)
    p0 = lp0.hybrid(budget)
    assert p0.fits and len(p0.resident) == 2
    lp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    segs = p0.segments
    evs = lp._segment_op_events(segs)
    order_rank = {k: i for i, k in enumerate(lp.weight_sizes)}
    sw = [[(wn, sz) for wn in sorted(s.weight_names, key=lambda n: (order_rank.get(n, len(order_rank)), n)) if (sz := lp._bytes_for(wn)) > 0] for s in segs]
    # Verify 1-pass fits <= budget while multi-pass exceeds budget
    pool1 = CachingPool(True)
    for idx, wlist in enumerate(sw):
        for wn, sz in wlist:
            pool1.alloc(("w", idx, wn), sz)
        for ev in evs[idx]:
            if ev[0] == "alloc":
                pool1.alloc(ev[1], ev[2])
            else:
                pool1.free(ev[1])
        if idx not in set(p0.resident):
            for wn, _sz in wlist:
                pool1.free(("w", idx, wn))
    r1 = pool1.reserved
    r_multi = lp._replay_held_reserved(sw, evs, set(p0.resident), 1, True, None)
    assert r1 <= budget < r_multi, f"expected 1-pass ({r1//MIB} MB) <= {budget//MIB} MB < multi-pass ({r_multi//MIB} MB)"
    p_real = lp.hybrid(budget)
    assert p_real.fits and len(p_real.resident) < len(p0.resident) and p_real.peak_resident_bytes <= budget


def test_hybrid_drops_smallest_held_piece_first_and_respects_op_extra_and_depth():
    """Verify:
    - dropping removes the smallest held piece first (keeping larger pieces resident)
    - op_extra is priced in the pool replay
    - prefetch_depth > 1 preloads the window at pass start."""
    # 1. Smallest dropped first: weights [30, 12, 30, 12, 30, 12]
    graph_u, ws_u = _build_chain_graph([30, 12, 30, 12, 30, 12, 30, 12], act_mb=4, seam_mb=2)
    lp_u0 = LayerPartitioner(graph_u, ws_u, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=None)
    lp_u = LayerPartitioner(graph_u, ws_u, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    # Budget where alloc-only holds all 3x30 MB + 1x12 MB (total held 102 + 12 + 8 = 122 MB), expandable reserves 140 MB
    p_u0 = lp_u0.hybrid(155 * MIB)
    p_u = lp_u.hybrid(155 * MIB)
    assert len(p_u.resident) < len(p_u0.resident)
    # Every 30 MB piece (even indices 0, 2, 4) must remain held while the 12 MB piece is dropped!
    held_weights = sorted(p_u.segments[i].weight_bytes // MIB for i in p_u.resident)
    assert held_weights and all(w == 30 for w in held_weights), f"expected only 30 MB pieces kept (12 MB dropped), got {held_weights}"

    # 2. op_extra priced in pool replay: adding op_extra pushes reserved over budget
    graph_x, ws_x = _build_chain_graph([17] * 8, act_mb=4, seam_mb=2)
    lp_no_x = LayerPartitioner(graph_x, ws_x, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    lp_with_x = LayerPartitioner(
        graph_x, ws_x, compute_dtype_bytes=2, prefetch_depth=1,
        op_extra={"op_tmp_5": 18 * MIB}, allocator_expandable=True,
    )
    # At 100 MB, without extra holds more pieces than with 18 MB op_extra
    p_no_x = lp_no_x.hybrid(100 * MIB)
    p_with_x = lp_with_x.hybrid(100 * MIB)
    assert len(p_with_x.resident) < len(p_no_x.resident)
    # Also verify op_extra directly raises _replay_held_reserved on the exact same partition!
    sw_x = [[(wn, sz) for wn in sorted(s.weight_names) if (sz := lp_no_x._bytes_for(wn)) > 0] for s in p_no_x.segments]
    r_no_x = lp_no_x._replay_held_reserved(sw_x, lp_no_x._segment_op_events(p_no_x.segments), set(p_no_x.resident), 1, True, None)
    r_with_x = lp_with_x._replay_held_reserved(sw_x, lp_with_x._segment_op_events(p_no_x.segments), set(p_no_x.resident), 1, True, None)
    assert r_with_x > r_no_x, f"expected op_extra to raise pool reserved ({r_with_x} vs {r_no_x})" 

    # 3. prefetch_depth=2 preloads seg 0 and seg 1 before pass 0
    graph_d, ws_d = _build_chain_graph([17] * 8, act_mb=4, seam_mb=2)
    lp_d = LayerPartitioner(graph_d, ws_d, compute_dtype_bytes=2, prefetch_depth=2, allocator_expandable=True)
    p_d = lp_d.hybrid(100 * MIB)
    segs = p_d.segments
    evs = lp_d._segment_op_events(segs)
    sw = [[(wn, sz) for wn in sorted(s.weight_names) if (sz := lp_d._bytes_for(wn)) > 0] for s in segs]
    # With depth=2 and empty held set (all streamed), preload holds 2 segments at once (34+ MB) vs 1 segment (17+ MB)
    r_d1 = lp_d._replay_held_reserved(sw, evs, set(), 1, True, None)
    r_d2 = lp_d._replay_held_reserved(sw, evs, set(), 2, True, None)
    assert r_d2 > r_d1, f"expected depth=2 > depth=1 ({r_d2} vs {r_d1})"


def test_liveness_events_share_view_storage_until_view_dies():
    """A view op (aten::view) must NOT emit a new pool alloc and must keep its root buffer
    alive in the pool events until the view itself is dead."""
    tensors = {
        "x_in": {"shape": [1, 2 * MIB // 2], "dtype": "float16"},
        "w0": {"is_parameter": True, "weight_name": "w0", "shape": [1, 10 * MIB // 2], "dtype": "float16"},
        "t_root": {"shape": [1, 12 * MIB // 2], "dtype": "float16"},
        "t_view": {"shape": [1, 12 * MIB // 2], "dtype": "float16"},
        "t_out": {"shape": [1, 2 * MIB // 2], "dtype": "float16"},
    }
    ops = {
        "op0": {"op_type": "aten::mm", "input_tensor_ids": ["x_in", "w0"], "output_tensor_ids": ["t_root"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_in"}, {"type": "tensor", "tensor_id": "w0"}]}},
        "op1": {"op_type": "aten::view", "input_tensor_ids": ["t_root"], "output_tensor_ids": ["t_view"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_root"}]}},
        "op2": {"op_type": "aten::relu", "input_tensor_ids": ["t_view"], "output_tensor_ids": ["t_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_view"}]}},
    }
    graph = {
        "component_name": "m",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": ["t_out"],
        "tensors": tensors,
        "ops": ops,
        "execution_order": ["op0", "op1", "op2"],
    }
    lp = LayerPartitioner(graph, {"w0": 10 * MIB}, compute_dtype_bytes=2, allocator_expandable=True)
    lp._walk_liveness()
    ev0, ev1, ev2 = lp._op_events_memo
    assert ("alloc", ("a", "t_root"), 12 * MIB) in ev0
    # View op1 allocates nothing and does NOT free t_root yet (t_view still reads it!)
    assert not any(e[0] == "alloc" and e[1] == ("a", "t_view") for e in ev1)
    assert ("free", ("a", "t_root")) not in ev1
    # op2 is last use of t_view -> frees root storage t_root here
    assert ("free", ("a", "t_root")) in ev2


def test_hybrid_plain_fallback_and_no_refusal_under_unmodeled_allocator_conf(monkeypatch):
    """When no held piece fits, hybrid() returns plain; and when a plain cut has no held pieces,
    unmodeled PYTORCH_CUDA_ALLOC_CONF settings (e.g. max_split_size_mb) must NOT raise."""
    from neurobrix import branch_door

    monkeypatch.setattr(branch_door, "_chosen", "pytorch", raising=False)
    if branch_door.chosen() is None:
        branch_door.choose("compiled")

    volta = DeviceSpec(
        index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501,
        compute_capability="7.0", supports_dtypes=["float32", "float16"],
        architecture="volta", brand=DeviceBrand.NVIDIA,
    )
    mps = DeviceSpec(
        index=0, name="Apple M4 Pro", memory_mb=24576,
        compute_capability="metal", supports_dtypes=["float32", "float16"],
        architecture="apple_m4", brand=DeviceBrand.APPLE,
    )
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    assert LayerPartitioner.expandable_segments_for(volta) is True
    assert LayerPartitioner.expandable_segments_for(mps) is None
    assert LayerPartitioner.expandable_segments_for(None) is None

    # Plain cut with unmodeled setting: lazy callable is never invoked when best.resident is empty!
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    graph, ws = _build_chain_graph([17] * 6, act_mb=6, seam_mb=3)
    lp_plain = LayerPartitioner(
        graph, ws, compute_dtype_bytes=2, prefetch_depth=1,
        allocator_expandable=lambda: LayerPartitioner.expandable_segments_for(volta),
    )
    # Budget 30 MB fits plain (17 + 12 = 29 MB) with 0 held pieces -> must NOT raise ValueError!
    part_plain = lp_plain.hybrid(30 * MIB)
    assert part_plain.fits and part_plain.resident == []

    # Plain fallback when allocator replay drops all held pieces
    lp_fix = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=False)
    plain = lp_fix.partition(48 * MIB)
    part_fb = lp_fix.hybrid(48 * MIB)
    assert part_fb.fits and part_fb.resident == [] and len(part_fb.segments) == len(plain.segments)


def test_real_solver_layer_streaming_wires_expandable_segments_by_plan(monkeypatch):
    """Verify PrismSolver._try_layer_streaming_against wires LayerPartitioner.expandable_segments_for
    by running an actual solver plan under expandable_segments:True vs False (no source-text check)."""
    from neurobrix import branch_door
    from neurobrix.pytorch.prism import solver as solver_mod

    monkeypatch.setattr(branch_door, "_chosen", "pytorch", raising=False)
    if branch_door.chosen() is None:
        branch_door.choose("compiled")

    graph, ws = _build_chain_graph([17] * 10, act_mb=6, seam_mb=3)
    volta = DeviceSpec(
        index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501,
        compute_capability="7.0", supports_dtypes=["float32", "float16"],
        architecture="volta", brand=DeviceBrand.NVIDIA,
    )

    def _run_solver(alloc_conf: str):
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", alloc_conf)
        s = solver_mod.PrismSolver.__new__(solver_mod.PrismSolver)
        s._needs_kv_cache = False
        s.ssd_stream_budget_mb = 0
        s._mode = "compiled"
        s._input_config = InputConfig(batch_size=1, seq_len=16)
        s._request_sizing = {"model.language_model": ({}, 2, None)}
        s._component_graphs = lambda c: {"model.language_model": graph}
        s._flow_topology = lambda c: {"flow": {"type": "llm"}, "components": {"model.language_model": {}}}
        s._reentered_components = lambda c: {"model.language_model"}
        s._resident_beside_streamed = lambda *a, **kw: 0
        s._constants_store_fp64 = lambda t: False
        s._run_dtype = lambda n: "float16"
        s._attention_scratch = lambda *a, **kw: None
        s._kv_min_bytes = lambda *a, **kw: 0
        s._resolve_component_dtypes = lambda *a, **kw: {"model.language_model": "float16"}
        s._moe_topology = lambda *a, **kw: None
        s._whole_component_mb = lambda c, n, m, d: m.total_bytes / MIB

        comp_mem = {
            "model.language_model": solver_mod.ComponentMemory(
                component_name="model.language_model",
                weight_bytes=sum(ws.values()),
                activation_bytes=12 * MIB,
                overhead_bytes=0,
            )
        }
        dev = solver_mod.DeviceState(spec=volta, device_string="cuda:0", capacity_mb=90.0, budget_mb=90.0)
        container = SimpleNamespace(
            get_manifest=lambda: {"model_name": "fake", "family": "llm", "components": {"model.language_model": {}}},
            get_shard_sizes=lambda: {"model.language_model": ws},
            get_neural_components=lambda: [SimpleNamespace(name="model.language_model", graph=graph)],
            cache_path=None,
        )
        profile = SimpleNamespace(devices=[volta])
        res = s._try_layer_streaming_against(
            [("model.language_model", comp_mem["model.language_model"])],
            comp_mem, [dev], {"model.language_model": ws}, profile, container, usable_mb=90.0,
        )
        assert res is not None, f"expected layer_streaming plan for {alloc_conf}, declined: {s._layer_streaming_declined}"
        return s._layer_stream_partitions["model.language_model"]

    part_exp = _run_solver("expandable_segments:True")
    part_fix = _run_solver("expandable_segments:False")
    assert part_exp.fits and part_fix.fits
    assert part_exp.peak_resident_bytes <= 90 * MIB
    assert part_fix.peak_resident_bytes <= 90 * MIB
    # Fixed segments reserve more than expandable segments on the same 96 MB budget, so hold fewer pieces
    assert len(part_exp.resident) < 4
    assert len(part_fix.resident) < len(part_exp.resident)
