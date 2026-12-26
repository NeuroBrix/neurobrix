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


def test_liveness_events_layout_copies_and_is_copied_by():
    """Kills QA #4018 mutant (a): layout copies (`storage.layouts.copied` and `is_copied_by`) must be reflected
    in `_op_events_memo` (temp copy alloc/free for copy-first kernels, new buffer alloc when a view op copies)."""
    from neurobrix.core.runtime.operand_layout import Laid

    # 1. Real TorchRules: transpose makes a non-row-major view; softmax is _COPY_FIRST -> storage.layouts.copied > 0
    shape_a = [4, 8, 65536]   # 4 * 8 * 65536 * 2 bytes = 4 MiB
    shape_t = [8, 4, 65536]
    tensors = {
        "x_in": {"shape": shape_a, "dtype": "float16"},
        "w0": {"is_parameter": True, "weight_name": "w0", "shape": [1, 1024], "dtype": "float16"},
        "t0": {"shape": shape_a, "dtype": "float16"},
        "t_tr": {"shape": shape_t, "dtype": "float16"},
        "t_out": {"shape": shape_t, "dtype": "float16"},
    }
    ops = {
        "op0": {"op_type": "aten::add", "input_tensor_ids": ["x_in", "w0"], "output_tensor_ids": ["t0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_in"}, {"type": "tensor", "tensor_id": "w0"}]}},
        "op1": {"op_type": "aten::transpose", "input_tensor_ids": ["t0"], "output_tensor_ids": ["t_tr"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t0"}, 0, 1]}},
        "op2": {"op_type": "aten::softmax", "input_tensor_ids": ["t_tr"], "output_tensor_ids": ["t_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_tr"}, -1]}},
    }
    graph = {
        "component_name": "m",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": ["t_out"],
        "tensors": tensors,
        "ops": ops,
        "execution_order": ["op0", "op1", "op2"],
    }
    lp = LayerPartitioner(graph, {"w0": 2048}, compute_dtype_bytes=2, allocator_expandable=True)
    lp._walk_liveness()
    _ev0, _ev1, ev2 = lp._op_events_memo
    assert ("alloc", ("x", "op2"), 4 * MIB) in ev2, f"expected layout copy alloc in ev2, got {ev2}"
    assert ("free", ("x", "op2")) in ev2, f"expected layout copy free in ev2, got {ev2}"

    # 2. storage.layouts.is_copied_by: when a STORAGE_SHARERS op copies a non-contiguous input, it must allocate
    # a new output buffer instead of sharing storage with src0.
    class _CopyViewRules:
        def row_major(self, shape):
            return Laid(shape, tuple([1] * len(shape)))
        def result(self, uid, op, operands, shape):
            return Laid(shape, (1, 1, 1)) if op["op_type"] == "aten::transpose" else None
        def copies_a_row_major_one(self, op_type):
            return False
        def copied(self, op, operands, shape):
            return (0,) if op["op_type"] == "aten::view" else ()
        def writes_in_its_copy(self, op_type):
            return False

    tensors2 = {
        "x_in": {"shape": shape_a, "dtype": "float16"},
        "t0": {"shape": shape_a, "dtype": "float16"},
        "t_tr": {"shape": shape_t, "dtype": "float16"},
        "t_v": {"shape": [32, 65536], "dtype": "float16"},
    }
    ops2 = {
        "op0": {"op_type": "aten::relu", "input_tensor_ids": ["x_in"], "output_tensor_ids": ["t0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_in"}]}},
        "op1": {"op_type": "aten::transpose", "input_tensor_ids": ["t0"], "output_tensor_ids": ["t_tr"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t0"}, 0, 1]}},
        "op2": {"op_type": "aten::view", "input_tensor_ids": ["t_tr"], "output_tensor_ids": ["t_v"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_tr"}, [32, 65536]]}},
    }
    graph2 = {
        "component_name": "m",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": ["t_v"],
        "tensors": tensors2,
        "ops": ops2,
        "execution_order": ["op0", "op1", "op2"],
    }
    lp2 = LayerPartitioner(graph2, {}, compute_dtype_bytes=2, allocator_expandable=True)
    lp2._layout_rules = _CopyViewRules()
    lp2._walk_liveness()
    assert ("alloc", ("a", "t_v"), 4 * MIB) in lp2._op_events_memo[2]


def test_liveness_events_view_of_a_view_tracks_root_owner():
    """Kills QA #4018 mutant (b): view of a view must resolve to root owner via `owner.get(src0, src0)`."""
    tensors = {
        "x_in": {"shape": [1, 2 * MIB // 2], "dtype": "float16"},
        "w0": {"is_parameter": True, "weight_name": "w0", "shape": [1, 4 * MIB // 2], "dtype": "float16"},
        "t_root": {"shape": [1, 8 * MIB // 2], "dtype": "float16"},
        "t_v1": {"shape": [1, 8 * MIB // 2], "dtype": "float16"},
        "t_v2": {"shape": [1, 8 * MIB // 2], "dtype": "float16"},
        "t_out": {"shape": [1, 2 * MIB // 2], "dtype": "float16"},
    }
    ops = {
        "op0": {"op_type": "aten::mm", "input_tensor_ids": ["x_in", "w0"], "output_tensor_ids": ["t_root"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_in"}, {"type": "tensor", "tensor_id": "w0"}]}},
        "op1": {"op_type": "aten::view", "input_tensor_ids": ["t_root"], "output_tensor_ids": ["t_v1"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_root"}]}},
        "op2": {"op_type": "aten::view", "input_tensor_ids": ["t_v1"], "output_tensor_ids": ["t_v2"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_v1"}]}},
        "op3": {"op_type": "aten::relu", "input_tensor_ids": ["t_v2"], "output_tensor_ids": ["t_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_v2"}]}},
    }
    graph = {
        "component_name": "m",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": ["t_out"],
        "tensors": tensors,
        "ops": ops,
        "execution_order": ["op0", "op1", "op2", "op3"],
    }
    lp = LayerPartitioner(graph, {"w0": 4 * MIB}, compute_dtype_bytes=2, allocator_expandable=True)
    lp._walk_liveness()
    ev0, ev1, ev2, ev3 = lp._op_events_memo
    assert ("alloc", ("a", "t_root"), 8 * MIB) in ev0
    assert not any(e[0] == "alloc" and e[1] in {("a", "t_v1"), ("a", "t_v2")} for e in ev1 + ev2)
    # Neither op1 nor op2 may free t_root because t_v2 still aliases t_root until op3
    assert ("free", ("a", "t_root")) not in ev1
    assert ("free", ("a", "t_root")) not in ev2
    assert ("free", ("a", "t_root")) in ev3
    assert not any(e[0] == "free" and e[1] in {("a", "t_v1"), ("a", "t_v2")} for e in ev0 + ev1 + ev2 + ev3)


def test_fit_held_to_pool_preserves_weight_sizes_order_rank(monkeypatch):
    """Kills QA #4018 mutant (c): weights within a segment must follow `self.weight_sizes` order (`order_rank`),
    not alphabetical order."""
    tensors = {
        "x_in": {"shape": [1, 1 * MIB // 2], "dtype": "float16"},
        "wz": {"is_parameter": True, "weight_name": "z_first.weight", "shape": [1, 10 * MIB // 2], "dtype": "float16"},
        "wa": {"is_parameter": True, "weight_name": "a_second.weight", "shape": [1, 10 * MIB // 2], "dtype": "float16"},
        "h0": {"shape": [1, 1 * MIB // 2], "dtype": "float16"},
        "h1": {"shape": [1, 1 * MIB // 2], "dtype": "float16"},
    }
    ops = {
        "op0": {"op_type": "aten::mm", "input_tensor_ids": ["x_in", "wz"], "output_tensor_ids": ["h0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_in"}, {"type": "tensor", "tensor_id": "wz"}]}},
        "op1": {"op_type": "aten::mm", "input_tensor_ids": ["h0", "wa"], "output_tensor_ids": ["h1"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "h0"}, {"type": "tensor", "tensor_id": "wa"}]}},
    }
    graph = {
        "component_name": "m",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": ["h1"],
        "tensors": tensors,
        "ops": ops,
        "execution_order": ["op0", "op1"],
    }
    # Insertion order puts z_first.weight BEFORE a_second.weight (reverse of alphabetical order)
    ws = {"z_first.weight": 10 * MIB, "a_second.weight": 10 * MIB}
    lp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    part = lp.partition(30 * MIB)
    assert part.fits and len(part.segments) == 1
    part.resident = [0]

    seen_orders = []
    orig_replay = LayerPartitioner._replay_held_reserved

    def _spy(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None):
        seen_orders.append([wn for wn, _ in seg_weights[0]])
        return orig_replay(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes)

    monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_spy))
    lp._fit_held_to_pool(part, 30 * MIB, True)
    assert seen_orders and seen_orders[0] == ["z_first.weight", "a_second.weight"]


def test_liveness_events_extra_allocated_before_outputs_and_freed():
    """Kills QA #4018 mutants (d) and (e): op_extra must be allocated BEFORE op outputs and freed after the op."""
    graph, ws = _build_chain_graph([4, 4], act_mb=2, seam_mb=1)
    lp = LayerPartitioner(
        graph, ws, compute_dtype_bytes=2, prefetch_depth=1,
        op_extra={"op_tmp_0": 12 * MIB, "op_tmp_1": 12 * MIB},
        allocator_expandable=True,
    )
    lp._walk_liveness()
    ev0 = lp._op_events_memo[0]
    ev2 = lp._op_events_memo[2]

    # Mutant (e): extra allocated BEFORE new_allocs (outputs)
    idx_extra_alloc = ev0.index(("alloc", ("x", "op_tmp_0"), 12 * MIB))
    idx_out_alloc = ev0.index(("alloc", ("a", "tmp_0"), 2 * MIB))
    assert idx_extra_alloc < idx_out_alloc, f"extra must be allocated before outputs: {ev0}"

    # Mutant (d): extra is freed right after the op, so op_tmp_1 reuses op_tmp_0's block instead of doubling peak
    assert ("free", ("x", "op_tmp_0")) in ev0
    assert ("free", ("x", "op_tmp_1")) in ev2
    pool = CachingPool(True)
    for ev in ev0 + lp._op_events_memo[1] + ev2 + lp._op_events_memo[3]:
        if ev[0] == "alloc":
            pool.alloc(ev[1], ev[2])
        else:
            pool.free(ev[1])
    assert pool.reserved <= 24 * MIB, f"expected op_tmp_1 to reuse freed op_tmp_0 extra, got {pool.reserved // MIB} MiB"


def test_replay_held_reserved_continues_past_two_passes_until_stable():
    """Kills QA #4018 mutant (f): _replay_held_reserved must NOT stop unconditionally at pass_idx >= 1 when pass 2
    (3rd pass) still grows pool.reserved."""
    seg_weights = [
        [("w0_0", 5 * MIB)],
        [("w1_0", 16 * MIB), ("w1_1", 19 * MIB), ("w1_2", 2 * MIB)],
        [("w2_0", 16 * MIB)],
        [("w3_0", 21 * MIB), ("w3_1", 18 * MIB)],
        [("w4_0", 18 * MIB), ("w4_1", 8 * MIB), ("w4_2", 24 * MIB)],
        [("w5_0", 16 * MIB), ("w5_1", 18 * MIB)],
    ]
    seg_op_events = [
        [("alloc", "tmp0", 10 * MIB), ("alloc", "h0", 9 * MIB), ("free", "tmp0")],
        [("alloc", "tmp1", 10 * MIB), ("alloc", "h1", 5 * MIB), ("free", "tmp1"), ("free", "h0")],
        [("alloc", "tmp2", 13 * MIB), ("alloc", "h2", 10 * MIB), ("free", "tmp2"), ("free", "h1")],
        [("alloc", "tmp3", 16 * MIB), ("alloc", "h3", 6 * MIB), ("free", "tmp3"), ("free", "h2")],
        [("alloc", "tmp4", 16 * MIB), ("alloc", "h4", 10 * MIB), ("free", "tmp4"), ("free", "h3")],
        [("alloc", "tmp5", 16 * MIB), ("alloc", "h5", 5 * MIB), ("free", "tmp5"), ("free", "h4")],
    ]
    held_set = {0, 1, 3, 5}
    res = LayerPartitioner._replay_held_reserved(seg_weights, seg_op_events, held_set, depth=1, expandable=True, budget_bytes=None)
    # Pass 0 = 180 MiB, Pass 1 = 200 MiB, Pass 2 = 220 MiB, Pass 3 = 220 MiB (stable)
    assert res == 220 * MIB, f"expected 3rd-pass growth to 220 MiB (2-pass stop gives 200 MiB), got {res // MIB} MiB"


def test_fit_held_to_pool_exponential_binary_search_matches_linear_with_log_replays(monkeypatch):
    """Verify exponential + binary search in `_fit_held_to_pool` on N=64 segments needing m=37 drops:
    exact same `resident` and `peak_resident_bytes` as linear dropping, with <= 16 calls to `_replay_held_reserved`."""
    weights_mb = [10 + (i % 7) for i in range(64)]
    graph, ws = _build_chain_graph(weights_mb, act_mb=2, seam_mb=1)
    lp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    part = lp.partition(22 * MIB)
    assert part.fits and len(part.segments) == 64
    part.resident = list(range(64))

    drop_order = sorted(part.resident, key=lambda i: (part.segments[i].weight_bytes, -i))
    budget = 500 * MIB

    def _monotone_replay(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None):
        dropped = 64 - len(held_set)
        return (budget - (dropped - 37) * MIB) if dropped >= 37 else (budget + (37 - dropped) * MIB)

    calls = []

    def _counting_replay(*args, **kwargs):
        calls.append(len(args[2]))
        return _monotone_replay(*args, **kwargs)

    monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_counting_replay))
    lp._fit_held_to_pool(part, budget, True)

    expected_held = sorted(drop_order[37:])
    streamed = sorted((s.weight_bytes for i, s in enumerate(part.segments) if i not in set(expected_held)), reverse=True)
    expected_alloc_peak = sum(part.segments[i].weight_bytes for i in expected_held) + streamed[0] + part.peak_live_bytes
    assert part.resident == expected_held
    assert part.peak_resident_bytes == max(expected_alloc_peak, budget)
    assert len(calls) <= 16, f"expected <= 16 replays for N=64, m=37, got {len(calls)}: {calls}"

    # Edge cases: m=0 (1 call), m=1 (2 calls), all-dropped (resident=[], peak=0)
    for target_m, max_calls in ((0, 1), (1, 2), (64, 16)):
        p2 = lp.partition(22 * MIB)
        p2.resident = list(range(64))
        c2 = []

        def _r(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None, _tm=target_m):
            c2.append(len(held_set))
            dropped = 64 - len(held_set)
            return (budget - MIB) if dropped >= _tm else (budget + MIB)

        monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_r))
        lp._fit_held_to_pool(p2, budget, True)
        assert len(c2) <= max_calls, f"target_m={target_m}: got {len(c2)} calls > {max_calls}"
        if target_m == 64:
            assert p2.resident == [] and p2.peak_resident_bytes == 0
        else:
            assert p2.resident == sorted(drop_order[target_m:])


def test_solve_served_reuses_busy_readings_across_prefill_raise_rungs(monkeypatch):
    """On a partially busy card (`free_now < budget`), `served_prefill.solve_served` must only double-solve on
    the first rung where the execution door triggers, and reuse the measured busy caps for all subsequent
    `raise_while_the_plan_holds` rungs (1 `solve()` per rung) while preserving `busy_replan` and `selection_reason`."""
    from neurobrix.pytorch.prism import served_prefill
    from neurobrix.pytorch.prism.solver import PrismSolver

    solve_calls = []
    busy_reading_calls = []

    def _fake_solve(self, container, profile, input_config=None, serve_mode=False, mode="compiled"):
        caps = getattr(self, "_busy_caps", None)
        solve_calls.append((getattr(input_config, "seq_len", None), dict(caps) if caps else None))
        kv = SimpleNamespace(
            prefill_chunk=32,
            max_cache_len=256,
            dtype="float16",
            prefill_chunk_reason=served_prefill.UNTIMED,
        )
        comp = SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], resident_weight_mb=20000.0, expert_cards=None)
        if caps is None:
            return SimpleNamespace(
                strategy="single_gpu",
                loading_mode="eager",
                total_memory_mb=32195.0,
                estimated_s=None,
                execution_door="cuda:0 needs 32195 MB, 32192 MB free",
                execution_door_mb={"device": "cuda:0", "planned_mb": 32195.0, "free_mb": 32192.0},
                host_footprint={"resident_bytes": 0, "total_bytes": 0},
                kv_cache_plan=kv,
                components={"model": comp},
                selection_reason="fast plan",
            )
        return SimpleNamespace(
            strategy="layer_streaming",
            loading_mode="eager",
            total_memory_mb=31000.0,
            estimated_s=None,
            execution_door=None,
            execution_door_mb=None,
            host_footprint={"resident_bytes": 0, "total_bytes": 0},
            kv_cache_plan=kv,
            components={"model": comp},
            selection_reason="fits busy",
        )

    def _fake_busy_readings(self, profile):
        busy_reading_calls.append(1)
        return {"cuda:0": 32192.0}, None, 300.0

    monkeypatch.setattr(PrismSolver, "solve", _fake_solve)
    monkeypatch.setattr(PrismSolver, "_busy_readings", _fake_busy_readings)

    container = SimpleNamespace(cache_path=None)
    profile = SimpleNamespace(devices=[])
    cfg = InputConfig(batch_size=1, seq_len=1)

    plan, final_cfg = served_prefill.solve_served(container, profile, cfg, mode="compiled", replan=True)

    # Initial solve (seq_len=1): 2 solve() calls (door -> busy), 1 _busy_readings() call.
    # Subsequent rungs (rows = 32, 64, 128, 256): 1 solve() call EACH directly with caps={"cuda:0": 32192.0}!
    assert len(busy_reading_calls) == 1, f"expected 1 _busy_readings call, got {len(busy_reading_calls)}"
    assert solve_calls == [
        (1, None),
        (1, {"cuda:0": 32192.0}),
        (32, {"cuda:0": 32192.0}),
        (64, {"cuda:0": 32192.0}),
        (128, {"cuda:0": 32192.0}),
        (256, {"cuda:0": 32192.0}),
    ], f"unexpected solve_calls: {solve_calls}"
    assert final_cfg.seq_len == 256
    assert plan.busy_replan is not None and plan.busy_replan["free_now_mb"] == 32192.0
    assert "machine busy:" in plan.selection_reason

    # Outside solve_served (plain PrismSolver, reuse_busy_readings=False), each solve_smart still probes fresh
    solve_calls.clear()
    busy_reading_calls.clear()
    plain_solver = PrismSolver()
    plain_solver.solve_smart(container, profile, cfg, serve_mode=True, mode="compiled", replan=True)
    plain_solver.solve_smart(container, profile, cfg, serve_mode=True, mode="compiled", replan=True)
    assert len(busy_reading_calls) == 2
    assert len(solve_calls) == 4


def test_caching_pool_bit_exact_against_linear_oracle():
    """Bit-for-bit equivalence of O(log F) CachingPool against a simple linear reference oracle across
    240 randomized alloc/free sequences (expandable=False and expandable=True, mixing small/large blocks,
    held weights, and streamed/transient allocations)."""
    import random
    from neurobrix.pytorch.prism.caching_pool_replay import (
        LARGE_BUFFER, MIN_BLOCK, MIN_LARGE_ALLOC, ROUND_LARGE, SMALL_BUFFER, SMALL_SIZE, _up,
    )

    class _LinearOracle:
        def __init__(self, expandable: bool):
            self.expandable = expandable
            self.reserved = 0
            self.segments = {True: [], False: []}
            self.held = {}

        def alloc(self, key, nbytes: int) -> None:
            if int(nbytes) <= 0:
                return
            size = _up(max(int(nbytes), MIN_BLOCK), MIN_BLOCK)
            small = size <= SMALL_SIZE
            fits = [b for seg in self.segments[small] for b in seg if b[3] and b[2] >= size]
            if fits:
                blk = min(fits, key=lambda b: (b[2], b[1]))
            else:
                segs = self.segments[small]
                if not self.expandable:
                    grant = SMALL_BUFFER if small else (LARGE_BUFFER if size < MIN_LARGE_ALLOC else _up(size, ROUND_LARGE))
                    seg = []
                    blk = [seg, sum(s[-1][1] + s[-1][2] for s in segs), grant, True]
                    seg.append(blk)
                    segs.append(seg)
                    self.reserved += grant
                else:
                    if not segs:
                        segs.append([])
                    seg = segs[0]
                    last = seg[-1] if seg and seg[-1][3] else None
                    grant = _up(size - (last[2] if last else 0), SMALL_BUFFER if small else LARGE_BUFFER)
                    self.reserved += grant
                    if last is not None:
                        last[2] += grant
                        blk = last
                    else:
                        blk = [seg, seg[-1][1] + seg[-1][2] if seg else 0, grant, True]
                        seg.append(blk)
            rest = blk[2] - size
            if rest > SMALL_SIZE if not (small or self.expandable) else rest >= MIN_BLOCK:
                seg = blk[0]
                seg.insert(seg.index(blk) + 1, [seg, blk[1] + size, rest, True])
                blk[2] = size
            blk[3] = False
            self.held[key] = blk

        def free(self, key) -> None:
            blk = self.held.pop(key, None)
            if blk is None:
                return
            blk[3] = True
            seg = blk[0]
            i = seg.index(blk)
            if i + 1 < len(seg) and seg[i + 1][3]:
                blk[2] += seg.pop(i + 1)[2]
            if i > 0 and seg[i - 1][3]:
                seg[i - 1][2] += seg.pop(i)[2]

    for seed in range(240):
        expandable = (seed % 2 == 1)
        rng = random.Random(403300 + seed)
        pool = CachingPool(expandable)
        oracle = _LinearOracle(expandable)
        live_keys = []
        held_keys = set()
        next_id = 0
        n_steps = rng.randint(40, 120)
        for _ in range(n_steps):
            if not live_keys or rng.random() < 0.62:
                kind = rng.random()
                if kind < 0.03:
                    sz = 0
                elif kind < 0.38:
                    sz = rng.choice([128, 512, 1024, 65536, 512 * 1024, SMALL_SIZE - 512, SMALL_SIZE])
                elif kind < 0.72:
                    sz = rng.randint(SMALL_SIZE + 1, MIN_LARGE_ALLOC + 2 * MIB)
                else:
                    sz = rng.randint(MIN_LARGE_ALLOC, 36 * MIB)
                k = ("k", next_id)
                next_id += 1
                pool.alloc(k, sz)
                oracle.alloc(k, sz)
                if sz > 0:
                    if rng.random() < 0.25:
                        held_keys.add(k)
                    else:
                        live_keys.append(k)
            else:
                idx = rng.randrange(len(live_keys))
                k = live_keys.pop(idx)
                pool.free(k)
                oracle.free(k)
                if rng.random() < 0.05:
                    pool.free(k)
                    oracle.free(k)
            assert pool.reserved == oracle.reserved, f"seed={seed} expandable={expandable}: {pool.reserved} != {oracle.reserved}"
        for k in live_keys:
            pool.free(k)
            oracle.free(k)
            assert pool.reserved == oracle.reserved


def test_fit_held_to_pool_recovers_non_monotone_bumps(monkeypatch):
    """Non-monotone bumps in `_replay_held_reserved(m)` must not lose held segments:
    - n_held=4 with m=2 valid and m=3 bump > budget keeps 2 segments (not 0);
    - N=64 with m=12 valid, m=13 bump > budget, m>=14 valid retains m=12 with no duplicate replay."""
    budget = 900 * MIB

    # Case 1: n_held = 4, m = 2 valid, m = 3 bump > budget -> keeps 2 segments (not 0)
    g4, ws4 = _build_chain_graph([10, 11, 12, 13], act_mb=2, seam_mb=1)
    lp4 = LayerPartitioner(g4, ws4, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    p4 = lp4.partition(22 * MIB)
    assert p4.fits and len(p4.segments) == 4
    p4.resident = list(range(4))
    drop4 = sorted(p4.resident, key=lambda i: (p4.segments[i].weight_bytes, -i))
    seen4 = []

    def _bump4(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None):
        m = 4 - len(held_set)
        seen4.append(m)
        return (budget - 2 * MIB) if m == 2 else (budget + 4 * MIB)

    monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_bump4))
    lp4._fit_held_to_pool(p4, budget, True)
    assert p4.resident == sorted(drop4[2:]), f"expected 2 kept segments, got {p4.resident}"
    assert p4.peak_resident_bytes == budget - 2 * MIB
    assert len(seen4) == len(set(seen4)), f"duplicate m replayed: {seen4}"

    # Case 2: N = 64, m = 12 valid, m = 13 > budget, m >= 14 valid -> retains m = 12
    weights_mb = [10 + (i % 7) for i in range(64)]
    g64, ws64 = _build_chain_graph(weights_mb, act_mb=2, seam_mb=1)
    lp64 = LayerPartitioner(g64, ws64, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    p64 = lp64.partition(22 * MIB)
    assert p64.fits and len(p64.segments) == 64
    p64.resident = list(range(64))
    drop64 = sorted(p64.resident, key=lambda i: (p64.segments[i].weight_bytes, -i))
    seen64 = []

    def _bump64(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None):
        m = 64 - len(held_set)
        seen64.append(m)
        if m == 12:
            return budget - 3 * MIB
        if m >= 14:
            return budget - MIB
        return budget + 4 * MIB

    monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_bump64))
    lp64._fit_held_to_pool(p64, budget, True)
    assert p64.resident == sorted(drop64[12:]), f"expected m=12 kept segments, got {len(p64.resident)} held"
    assert p64.peak_resident_bytes == budget - 3 * MIB
    assert len(seen64) == len(set(seen64)), f"duplicate m replayed: {seen64}"


def test_fit_held_to_pool_monotone_m36_probe_sequence_kills_lo_mid_plus_1(monkeypatch):
    """Monotone N=64 with threshold m=36 (immediately after mid=35 fails):
    verifies exact resident set AND that the first 12 exponential+binary probes are
    [0, 1, 3, 7, 15, 31, 63, 47, 39, 35, 37, 36], deterministically killing mutant `lo = mid + 1`."""
    weights_mb = [10 + (i % 7) for i in range(64)]
    graph, ws = _build_chain_graph(weights_mb, act_mb=2, seam_mb=1)
    lp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    part = lp.partition(22 * MIB)
    assert part.fits and len(part.segments) == 64
    part.resident = list(range(64))
    drop_order = sorted(part.resident, key=lambda i: (part.segments[i].weight_bytes, -i))
    budget = 500 * MIB
    probes = []

    def _replay_m36(seg_weights, seg_op_events, held_set, depth, expandable, budget_bytes=None):
        m = 64 - len(held_set)
        probes.append(m)
        return (budget - (m - 36) * MIB) if m >= 36 else (budget + (36 - m) * MIB)

    monkeypatch.setattr(LayerPartitioner, "_replay_held_reserved", staticmethod(_replay_m36))
    lp._fit_held_to_pool(part, budget, True)
    assert part.resident == sorted(drop_order[36:])
    assert probes[:12] == [0, 1, 3, 7, 15, 31, 63, 47, 39, 35, 37, 36], f"unexpected probes: {probes}"
    assert len(probes) == len(set(probes)), f"duplicate probes: {probes}"


def test_caching_pool_grown_block_coalesces_with_previous_block_layout():
    """Freeing a grown expandable block AFTER its previous block must coalesce into one block
    matching the exact expected block layout (kills mutant setting grown block prev=None)."""
    from neurobrix.pytorch.prism.caching_pool_replay import CachingPool

    # (small, sz_a, sz_b, expected_coalesced_free_size)
    # small=True: SMALL_SEG=2MiB; a(1MiB)+b1(1MiB) fills seg, grown(1MiB) grows by 2MiB -> 3MiB free after freeing b1 then grown
    # small=False: LARGE_SEG=20MiB; a(10MiB)+b1(10MiB) fills seg, grown(20MiB) grows by 20MiB -> 30MiB free after freeing b1 then grown
    for small, sz_a, sz_b, expected_free in (
        (True, 1 * MIB, 1 * MIB, 3 * MIB),
        (False, 10 * MIB, 20 * MIB, 30 * MIB),
    ):
        pool = CachingPool(expandable=True)
        pool.alloc("a", sz_a)
        pool.alloc("b1", sz_a)
        pool.alloc("grown", sz_b)
        reserved_before = pool.reserved

        # Free the predecessor of the grown block first, then free the grown block itself
        pool.free("b1")
        pool.free("grown")

        # Walk backward from _tail to verify exact doubly-linked block layout
        layout = []
        cur = pool._tail[small]
        while cur is not None:
            layout.append((cur.start, cur.size, cur.free))
            cur = cur.prev
        layout.reverse()
        expected_layout = [(0, sz_a, False), (sz_a, expected_free, True)]
        assert layout == expected_layout, f"small={small}: layout mismatch {layout} != {expected_layout}"
        assert pool._free_keys[small] == [(expected_free, sz_a)]

        # Allocating across the former boundary (staying in the same pool class) must not grow reserved bytes
        reuse_sz = 1 * MIB if small else expected_free
        pool.alloc("combined", reuse_sz)
        assert pool.reserved == reserved_before
