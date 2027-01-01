"""Unit tests for #4297:
1. Observed OOM demand includes unallocatable allocator reserve (`reserved by PyTorch but unallocated`
   in PyTorch; `pool_cached` in Triton) while excluding captured SequenceGraph private pools once.
2. `LayerPartitioner._refuted_prices` (both branches) lifts `op_peak_curve` on `first..last` and
   records `(first, last, over)` in `_refuted` when an unsliced `layer_streaming` segment (`slice is None`)
   runs out of memory, producing strictly lighter segments or a token-sliced region on the hot op.
3. `observed_demand.not_finer` refuses an overlapping unsliced segment with `weight_bytes >= failed`
   and accepts strictly lighter, token-sliced, host-staged, or off-`layer_streaming` plans.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

from neurobrix.core.memory import observed_demand as od

MB = 1024 * 1024
GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# 1. PyTorch OOM demand: unallocatable reserve + captured graph pool exclusion
# ---------------------------------------------------------------------------

_ALLEGRO_OOM_CASES = [
    (
        "CUDA out of memory. Tried to allocate 2.72 GiB. GPU 0 has a total capacity of 15.77 GiB "
        "of which 24.00 MiB is free. Process 12345 has 8.00 GiB allowed; Of the allocated memory "
        "5.16 GiB is allocated by PyTorch, and 144.01 MiB is reserved by PyTorch but unallocated.",
        8213,
    ),
    (
        "CUDA out of memory. Tried to allocate 2.72 GiB. GPU 0 has a total capacity of 15.77 GiB "
        "of which 24.00 MiB is free. Process 12345 has 8.00 GiB allowed; Of the allocated memory "
        "5.22 GiB is allocated by PyTorch, and 103.24 MiB is reserved by PyTorch but unallocated.",
        8234,
    ),
    (
        "CUDA out of memory. Tried to allocate 2.72 GiB. GPU 0 has a total capacity of 15.77 GiB "
        "of which 24.00 MiB is free. Process 12345 has 8.00 GiB allowed; Of the allocated memory "
        "5.18 GiB is allocated by PyTorch, and 105.82 MiB is reserved by PyTorch but unallocated.",
        8195,
    ),
]


def _make_pt_executor():
    pytest.importorskip("torch")
    pytest.importorskip("neurobrix.pytorch")
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    ex = object.__new__(RuntimeExecutor)
    ex.executors = {"transformer": SimpleNamespace(device="cuda:0", _weights_loaded=True, _weights={})}
    ex.strategy = None
    return ex


@pytest.mark.parametrize("msg,expected_mb", _ALLEGRO_OOM_CASES)
def test_pytorch_oom_demand_includes_unallocated_reserve_on_allegro_messages(monkeypatch, msg, expected_mb):
    pytest.importorskip("torch")
    pytest.importorskip("neurobrix.pytorch")
    from neurobrix.pytorch.core import device_utils as du

    monkeypatch.setattr(du, "allocator_figures", lambda _dev, _kind: {"allocated_mb": 100.0, "reserved_mb": 120.0})
    monkeypatch.setattr(du, "graph_pool_bytes", lambda _dev, **_kw: 0)

    ex = _make_pt_executor()
    exc = RuntimeError(msg)

    demand_mb = ex._observed_demand_mb("transformer", exc)
    fig_demand_mb, tried_mb, cap_mb = ex._observed_oom_figures_mb("transformer", exc)

    assert demand_mb is not None
    assert demand_mb == pytest.approx(fig_demand_mb, abs=1e-6)
    assert demand_mb > 8192.0
    assert round(demand_mb) == expected_mb
    assert tried_mb == pytest.approx(2.72 * 1024, abs=0.5)
    assert cap_mb == pytest.approx(15.77 * 1024, abs=1.0)


def test_pytorch_oom_excludes_captured_graph_pool_reserved_once_without_double_subtraction(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("neurobrix.pytorch")
    from neurobrix.pytorch.core import device_utils as du

    # Default pool (0, 0) must NOT be subtracted; captured graph pool (0, 1) must be subtracted
    # by its total_size (512 MiB) once, not twice and not only allocated_size (400 MiB).
    snapshot = [
        {"device": 0, "segment_pool_id": (0, 0), "allocated_size": 4800 * MB, "total_size": 4944 * MB},
        {"device": 0, "segment_pool_id": (0, 1), "allocated_size": 400 * MB, "total_size": 512 * MB},
        {"device": 1, "segment_pool_id": (0, 2), "allocated_size": 999 * MB, "total_size": 999 * MB},
    ]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: snapshot)
    monkeypatch.setattr(du, "allocator_figures", lambda _dev, _kind: {"allocated_mb": 100.0, "reserved_mb": 120.0})

    msg, _ = _ALLEGRO_OOM_CASES[0]
    dev, live, req = du.oom_figures(RuntimeError(msg), "cuda:0")
    assert dev == "cuda:0"
    expected_total_reserved = int(5.16 * GIB + 144.01 * MB)
    assert live == expected_total_reserved - 512 * MB
    assert req == int(2.72 * GIB)
    assert du.graph_pool_bytes("cuda:0") == 400 * MB
    assert du.graph_pool_bytes("cuda:0", reserved=True) == 512 * MB


# ---------------------------------------------------------------------------
# 2. Triton OOM demand: real OutOfDeviceMemory, live already includes pool_cached
# ---------------------------------------------------------------------------

def test_triton_oom_demand_does_not_double_count_pool_cached(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from nbxtensor.errors import OutOfDeviceMemory
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    held = lambda card, mb: SimpleNamespace(device=SimpleNamespace(kind="cuda", index=card), bytes=int(mb * MB))
    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(t.bytes for tbl in tables for t in tbl.values()))

    ex = object.__new__(RuntimeExecutor)
    ex.strategy = None
    ex.executors = {
        "transformer": SimpleNamespace(_weights_loaded=True, _weights={"w": held(0, 1650)}),
        "text_encoder": SimpleNamespace(_weights_loaded=True, _weights={"t": held(0, 500)}),
    }

    # Real journal figures (refused.16g.jsonl: live=15682 MB already includes pool_cached=14070 MB)
    oom_real = OutOfDeviceMemory(
        "CUDA out of memory",
        live=15682 * MB,
        pool_cached=14070 * MB,
        requested=1000 * MB,
        device_idx=0,
        driver_total=16151 * MB,
    )
    demand_mb = ex._observed_demand_mb("transformer", oom_real)
    fig_demand, tried_mb, cap_mb = ex._observed_oom_figures_mb("transformer", oom_real)
    assert demand_mb == pytest.approx(15682.0 + 1000.0 - 500.0, abs=1e-6)
    assert fig_demand == pytest.approx(demand_mb, abs=1e-6)
    assert demand_mb <= (oom_real.driver_total + oom_real.requested) / MB
    assert tried_mb == pytest.approx(1000.0, abs=1e-6)
    assert cap_mb == pytest.approx(16151.0, abs=1e-6)

    # 8 GB budget case: live=6000 MB (incl. 3000 MB pool_cached) + requested=2785 MB - 500 MB beside = 8285 MB (never +3000)
    oom_8g = OutOfDeviceMemory(
        "CUDA out of memory",
        live=6000 * MB,
        pool_cached=3000 * MB,
        requested=2785 * MB,
        device_idx=0,
        driver_total=8192 * MB,
    )
    demand_8g = ex._observed_demand_mb("transformer", oom_8g)
    assert demand_8g == pytest.approx(6000.0 + 2785.0 - 500.0, abs=1e-6)
    assert demand_8g <= (oom_8g.driver_total + oom_8g.requested) / MB


# ---------------------------------------------------------------------------
# 3. LayerPartitioner (PyTorch + Triton): unsliced OOM replans finer or slices
# ---------------------------------------------------------------------------

def _multi_block_gelu_graph(n_blocks: int = 8, s0: int = 4096, hidden: int = 4096, ffn: int = 16384,
                            block_weight_mb: int = 200) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Build a symbolic multi-block graph: each block runs linear -> gelu (fp32) -> linear.
    At s0=4096, hidden=4096 (fp16=32 MB), ffn=16384 (fp32=256 MB), static gelu peak is ~512 MB,
    while 8 blocks weigh 8 * 200 = 1600 MB."""
    tensors: Dict[str, Any] = {
        "input::x_in": {"shape": [1, s0, hidden], "symbolic_shape": {"dims": [1, {"type": "symbol", "id": "s0", "trace": s0}, hidden]}, "dtype": "float16",
                 "is_input": True, "is_parameter": False},
    }
    ops: Dict[str, Any] = {}
    order: List[str] = []
    weight_sizes: Dict[str, int] = {}

    cur = "input::x_in"
    for b in range(n_blocks):
        w1 = f"blocks.{b}.fc1.weight"
        w2 = f"blocks.{b}.fc2.weight"
        tensors[f"param::{w1}"] = {"shape": [ffn, hidden], "dtype": "float16", "is_parameter": True, "weight_name": w1}
        tensors[f"param::{w2}"] = {"shape": [hidden, ffn], "dtype": "float16", "is_parameter": True, "weight_name": w2}
        weight_sizes[w1] = int(block_weight_mb * 0.5 * MB)
        weight_sizes[w2] = int(block_weight_mb * 0.5 * MB)

        h1 = f"b{b}_h1"
        h2 = f"b{b}_h2"
        out = f"b{b}_out"
        tensors[h1] = {"shape": [1, s0, ffn], "symbolic_shape": {"dims": [1, {"type": "symbol", "id": "s0", "trace": s0}, ffn]}, "dtype": "float32", "is_parameter": False}
        tensors[h2] = {"shape": [1, s0, ffn], "symbolic_shape": {"dims": [1, {"type": "symbol", "id": "s0", "trace": s0}, ffn]}, "dtype": "float32", "is_parameter": False}
        tensors[out] = {"shape": [1, s0, hidden], "symbolic_shape": {"dims": [1, {"type": "symbol", "id": "s0", "trace": s0}, hidden]}, "dtype": "float16", "is_parameter": False}

        u1, u2, u3 = f"aten.linear::{b * 2}", f"aten.gelu::{b}", f"aten.linear::{b * 2 + 1}"
        ops[u1] = {
            "op_type": "aten::linear",
            "input_tensor_ids": [cur, f"param::{w1}"],
            "output_tensor_ids": [h1],
            "attributes": {"args": [{"type": "tensor", "tensor_id": cur}, {"type": "tensor", "tensor_id": f"param::{w1}"}]},
        }
        ops[u2] = {
            "op_type": "aten::gelu",
            "input_tensor_ids": [h1],
            "output_tensor_ids": [h2],
            "attributes": {"args": [{"type": "tensor", "tensor_id": h1}]},
        }
        ops[u3] = {
            "op_type": "aten::linear",
            "input_tensor_ids": [h2, f"param::{w2}"],
            "output_tensor_ids": [out],
            "attributes": {"args": [{"type": "tensor", "tensor_id": h2}, {"type": "tensor", "tensor_id": f"param::{w2}"}]},
        }
        order.extend([u1, u2, u3])
        cur = out

    dag = {
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::x_in"],
        "output_tensor_ids": [cur],
        "symbolic_context": {"symbols": {"s0": {"source": "input::x_in::dim_1"}}},
    }
    return dag, weight_sizes


def _partitioner_cls(branch: str):
    if branch == "pytorch":
        pytest.importorskip("torch")
        pytest.importorskip("neurobrix.pytorch")
        from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
        return LayerPartitioner
    from neurobrix.triton.prism.layer_partition import LayerPartitioner
    return LayerPartitioner


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_unsliced_oom_lifts_peak_curve_and_produces_strictly_lighter_segments(branch):
    LP = _partitioner_cls(branch)
    s0 = 4096
    dag, w_sizes = _multi_block_gelu_graph(n_blocks=16, s0=s0, block_weight_mb=210)
    budget = 8192 * MB
    sym_map = {"s0": s0}

    # Initial cut without OOM history: fits in 1 segment of 3200 MB weights (or large multi-block pieces)
    base = LP(dag, w_sizes, symbol_map=sym_map, compute_dtype_bytes=2, token_split=True)
    # Simulate an initial failed segment covering blocks 0..7 (~1600 MB weights)
    failed_first = dag["execution_order"][0]
    failed_last = dag["execution_order"][8 * 3 - 1]
    failed_weight = sum(w_sizes[f"blocks.{b}.fc{k}.weight"] for b in range(8) for k in (1, 2))
    assert failed_weight == 1680 * MB

    base_peaks = base.op_peak_curve()
    static_peak_0_7 = max(base_peaks[:8 * 3])
    assert static_peak_0_7 < 6563 * MB

    seen = [{
        "first_op": failed_first,
        "last_op": failed_last,
        "sizes": {"s0": s0},
        "split": False,
        "activation_mb": 6563.0,
        "budget_mb": 8192.0,
    }]
    replanned = LP(dag, w_sizes, symbol_map=sym_map, compute_dtype_bytes=2,
                   token_split=True, seen=seen)

    lifted_peaks = replanned.op_peak_curve()
    assert max(lifted_peaks[:8 * 3]) >= int(6563.0 * MB) - 1024
    # Whole-pass OOM lifts op_peak_curve without injecting a constant floor into _refuted (#4299 Point A)
    assert replanned._refuted == []

    part = replanned.partition(budget)
    assert part.fits, part.refusal
    # Every segment overlapping blocks 0..7 must have weight strictly smaller than failed_weight (1600 MB)
    order_idx = {uid: i for i, uid in enumerate(dag["execution_order"])}
    overlapping = [
        seg for seg in part.segments
        if order_idx[seg.first_op] <= 8 * 3 - 1 and order_idx[seg.last_op] >= 0
    ]
    assert len(overlapping) >= 2
    assert max(seg.weight_bytes for seg in overlapping) < failed_weight


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_unsliced_oom_slices_hot_gelu_when_single_block_plus_observed_exceeds_budget(branch):
    LP = _partitioner_cls(branch)
    # 2 blocks, s0=8192, ffn=16384 at fp16 -> h1=256 MB, h2=256 MB (static gelu peak 512 MB, out=32 MB);
    # observed unsliced OOM at 560 MB (over ~48 MB) exceeds budget=550 MB -> must slice on s0!
    s0 = 8192
    dag, w_sizes = _multi_block_gelu_graph(n_blocks=2, s0=s0, hidden=2048, ffn=16384, block_weight_mb=200)
    sym_map = {"s0": s0}
    budget = 1000 * MB

    seen = [{
        "first_op": dag["execution_order"][0],
        "last_op": dag["execution_order"][2],
        "sizes": {"s0": s0},
        "split": False,
        "activation_mb": 1100.0,
        "budget_mb": 1000.0,
    }]
    replanned = LP(dag, w_sizes, symbol_map=sym_map, compute_dtype_bytes=2,
                   token_split=True, seen=seen)
    part = replanned.partition(budget)
    assert part.fits, part.refusal
    assert part.chunks, "expected a token-sliced region on the hot aten::gelu op"
    assert any(c.get("symbol") == "s0" and c.get("slice") is not None for c in part.chunks)


# ---------------------------------------------------------------------------
# 4. observed_demand.not_finer for unsliced segments (`symbol is None`)
# ---------------------------------------------------------------------------

def test_not_finer_refuses_unsliced_segment_with_non_smaller_weights_and_accepts_finer():
    order = [f"op::{i}" for i in range(12)]
    comp = "transformer"
    failed_piece = {
        "first_op": "op::0",
        "last_op": "op::5",
        "symbol": None,
        "slice": None,
        "order": order,
        "weight_bytes": 1650 * MB,
    }
    strategy = SimpleNamespace(failed_pieces={comp: failed_piece})

    def _plan(strategy_name="layer_streaming", chunks=None, staged=None):
        return SimpleNamespace(
            strategy=strategy_name,
            cfg_split_components=(),
            components={comp: SimpleNamespace(strategy=strategy_name)},
            layer_stream_sizes={comp: {"s0": 4096}},
            layer_stream_chunks={comp: chunks} if chunks is not None else {},
            layer_stream_host_staged={comp: staged} if staged is not None else {},
        )

    old_plan = _plan(chunks=[{"first_op": "op::0", "last_op": "op::5", "symbol": None, "weight_bytes": 1650 * MB}])

    # Heavier (1711 MB >= 1650 MB) overlapping unsliced segment -> REFUSED
    heavier = _plan(chunks=[{"first_op": "op::0", "last_op": "op::6", "symbol": None, "weight_bytes": 1711 * MB}])
    reason = od.not_finer(strategy, old_plan, heavier, comp)
    assert reason is not None
    assert "1711" in reason and "1650" in reason

    # Equal weight (1650 MB >= 1650 MB) overlapping unsliced segment -> REFUSED
    equal = _plan(chunks=[{"first_op": "op::2", "last_op": "op::7", "symbol": None, "weight_bytes": 1650 * MB}])
    assert od.not_finer(strategy, old_plan, equal, comp) is not None

    # Strictly lighter (1100 MB < 1650 MB) -> ACCEPTED
    lighter = _plan(chunks=[
        {"first_op": "op::0", "last_op": "op::2", "symbol": None, "weight_bytes": 825 * MB},
        {"first_op": "op::3", "last_op": "op::5", "symbol": None, "weight_bytes": 1100 * MB},
    ])
    assert od.not_finer(strategy, old_plan, lighter, comp) is None

    # Token-sliced chunk (`symbol` set) -> ACCEPTED
    sliced = _plan(chunks=[{"first_op": "op::0", "last_op": "op::5", "symbol": "s0", "slice": 1024, "weight_bytes": 1650 * MB}])
    assert od.not_finer(strategy, old_plan, sliced, comp) is None

    # Host-staged chain added on interval -> ACCEPTED
    host_staged = _plan(
        chunks=[{"first_op": "op::0", "last_op": "op::5", "symbol": None, "weight_bytes": 1650 * MB}],
        staged=[{"first_op": "op::1", "last_op": "op::3", "split_axis": 1, "slice_len": 512}],
    )
    assert od.not_finer(strategy, old_plan, host_staged, comp) is None

    # Moved off layer_streaming (e.g. zero3) -> ACCEPTED
    other_strat = _plan(strategy_name="zero3", chunks=[{"first_op": "op::0", "last_op": "op::5", "symbol": None, "weight_bytes": 1711 * MB}])
    assert od.not_finer(strategy, old_plan, other_strat, comp) is None


# ---------------------------------------------------------------------------
# 5. End-to-end chain (PyTorch + Triton):
#    _keep_failed (unsliced) -> _observed_activation_mb + failed_stretch
#    -> LayerPartitioner -> ExecutionPlan.layer_stream_segment_weights
#    -> plan_record (--json) -> not_finer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_end_to_end_unsliced_oom_chain_records_piece_replans_exports_and_guards(branch, monkeypatch):
    s0 = 4096
    dag, w_sizes = _multi_block_gelu_graph(n_blocks=16, s0=s0, block_weight_mb=210)
    order = dag["execution_order"]
    seg0_order = order[:8 * 3]
    failed_w = 1680 * MB
    total_w = 3360 * MB
    comp = "transformer"

    if branch == "pytorch":
        pytest.importorskip("torch")
        pytest.importorskip("neurobrix.pytorch")
        from neurobrix.pytorch.prism.layer_partition import LayerPartitioner, record_partitions
        from neurobrix.pytorch.prism.solver import ComponentAllocation, ExecutionPlan, plan_record
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
        from neurobrix.pytorch.strategies import layer_streaming as ls_mod

        monkeypatch.setattr(ls_mod, "tensor_bytes_on", lambda tensors, _dev: sum(t.nbytes for t in tensors))
        strat = object.__new__(ls_mod.LayerStreamingStrategy)
        strat.failed_pieces = {}
        base_exec = SimpleNamespace(_dag=dag, _weights={})
        seg_exec = SimpleNamespace(
            _chunk=None,
            _spec=None,
            device="cuda:0",
            _weights_loaded=True,
            _weights={"w0": SimpleNamespace(nbytes=failed_w)},
        )
        strat._keep_failed(comp, base_exec, [seg_exec], seg_exec, {"execution_order": seg0_order})
    else:
        from neurobrix.triton.prism.layer_partition import LayerPartitioner
        from neurobrix.triton.disk_stream_specs import attach_disk_stream_to_plan
        from neurobrix.triton.prism.solver import ComponentAllocation, ExecutionPlan, plan_record
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor
        from neurobrix.triton.strategies import layer_streaming as ls_mod

        monkeypatch.setattr(ls_mod, "_weights_bytes", lambda e: sum(t.nbytes for t in (getattr(e, "_weights", None) or {}).values()))
        strat = object.__new__(ls_mod.LayerStreamingStrategy)
        strat.failed_pieces = {}
        base_exec = SimpleNamespace(_dag=dag, _weights={})
        seg_exec = SimpleNamespace(
            _chunk=None,
            _spec=None,
            _weights_loaded=True,
            _weights={"w0": SimpleNamespace(nbytes=failed_w)},
        )
        strat._keep_failed(comp, base_exec, [seg_exec], seg_exec, {"execution_order": seg0_order})

    # (1) _keep_failed recorded the unsliced piece with its exact bounds, order, and weight_bytes
    piece = od.failed_piece(strat, comp)
    assert piece is not None
    assert piece["first_op"] == seg0_order[0] and piece["last_op"] == seg0_order[-1]
    assert piece.get("slice") is None and piece.get("symbol") is None
    assert piece["order"] == order
    assert piece["weight_bytes"] == failed_w

    # (2) _observed_activation_mb subtracts ONLY the failed piece's weights (1680 MB), not total_w (3360 MB)
    old_plan = ExecutionPlan(
        strategy="layer_streaming",
        target_dtype="float16",
        total_memory_mb=total_w / MB,
        components={comp: ComponentAllocation(name=comp, devices=["cuda:0"], strategy="layer_streaming", dtype="float16", memory_mb=total_w / MB, architecture="cuda", vendor="nvidia")},
        component_memory={comp: SimpleNamespace(weight_mb=total_w / MB, overhead_bytes=0)},
        layer_stream_plan={comp: [[seg0_order[0], seg0_order[-1]], [order[8 * 3], order[-1]]]},
        layer_stream_segment_weights={comp: [failed_w, failed_w]},
        layer_stream_sizes={comp: {"s0": s0}},
        layer_stream_limits={comp: (8192.0, 8192.0)},
    )
    rt = object.__new__(RuntimeExecutor)
    rt.plan = old_plan
    rt.strategy = strat
    obs_act_mb, is_streamed = rt._observed_activation_mb(comp, 8213.0)
    assert is_streamed is True
    assert obs_act_mb == pytest.approx(8213.0 - 1680.0, abs=1e-3)

    stretch, finer = od.failed_stretch(strat, old_plan, comp, False, obs_act_mb, {})
    assert finer is True and "stretch" in stretch
    assert stretch["stretch"].get("slice") is None

    # (3) LayerPartitioner replans strictly lighter segments and populates ExecutionPlan.layer_stream_segment_weights
    lp = LayerPartitioner(dag, w_sizes, symbol_map={"s0": s0}, compute_dtype_bytes=2,
                          token_split=True, seen=[stretch["stretch"]])
    part = lp.partition(8192 * MB)
    assert part.fits, part.refusal

    new_plan = ExecutionPlan(
        strategy="layer_streaming",
        target_dtype="float16",
        total_memory_mb=total_w / MB,
        components={comp: ComponentAllocation(name=comp, devices=["cuda:0"], strategy="layer_streaming", dtype="float16", memory_mb=total_w / MB, architecture="cuda", vendor="nvidia")},
        component_memory={},
    )
    if branch == "pytorch":
        record_partitions(new_plan, {comp: part})
    else:
        attach_disk_stream_to_plan(new_plan, {comp: part}, None, None, None)
    new_plan.layer_stream_sizes = {comp: {"s0": s0}}

    assert new_plan.layer_stream_segment_weights[comp] == [int(s.weight_bytes) for s in part.segments]
    assert max(new_plan.layer_stream_segment_weights[comp]) < failed_w

    # (4) plan_record (neurobrix plan --json) exports layer_stream_segment_weights
    rec = plan_record(new_plan)
    assert rec["layer_stream_segment_weights"][comp] == new_plan.layer_stream_segment_weights[comp]

    # (5) not_finer accepts the replanned lighter ExecutionPlan and refuses a heavier/equal ExecutionPlan
    assert od.not_finer(strat, old_plan, new_plan, comp) is None

    bad_plan = ExecutionPlan(
        strategy="layer_streaming",
        target_dtype="float16",
        total_memory_mb=total_w / MB,
        components={comp: ComponentAllocation(name=comp, devices=["cuda:0"], strategy="layer_streaming", dtype="float16", memory_mb=total_w / MB, architecture="cuda", vendor="nvidia")},
        component_memory={},
        layer_stream_plan={comp: [[seg0_order[0], seg0_order[-1]]]},
        layer_stream_segment_weights={comp: [1711 * MB]},
        layer_stream_sizes={comp: {"s0": s0}},
    )
    refused = od.not_finer(strat, old_plan, bad_plan, comp)
    assert refused is not None and "1711" in refused and "1680" in refused


# ---------------------------------------------------------------------------
# 6. QA mutant-killing tests: replan signature, _unsliced_not_finer edge cases,
#    _parked_piece_bytes run_peak, and _parked_walk _held_beside
# ---------------------------------------------------------------------------

def test_replan_signature_tracks_layer_stream_segment_weights():
    from neurobrix.core.runtime.replan import signature

    base_plan = SimpleNamespace(
        strategy="layer_streaming",
        components={"transformer": SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], dtype="float16")},
        layer_stream_plan={"transformer": [["op::0", "op::5"]]},
        layer_stream_segment_weights={"transformer": [1680 * MB]},
    )
    finer_weights_plan = SimpleNamespace(
        strategy="layer_streaming",
        components={"transformer": SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], dtype="float16")},
        layer_stream_plan={"transformer": [["op::0", "op::5"]]},
        layer_stream_segment_weights={"transformer": [1100 * MB]},
    )
    assert signature(base_plan, "transformer") != signature(finer_weights_plan, "transformer")


def test_unsliced_not_finer_segment_loop_rejects_equal_and_accepts_sliced_coverage():
    order = [f"op::{i}" for i in range(6)]
    comp = "transformer"
    failed_w = 1680 * MB
    strat = SimpleNamespace(failed_pieces={
        comp: {"first_op": "op::0", "last_op": "op::5", "order": order, "weight_bytes": failed_w}
    })
    old_plan = SimpleNamespace(
        strategy="layer_streaming",
        cfg_split_components=(),
        components={comp: SimpleNamespace(strategy="layer_streaming")},
        layer_stream_sizes={comp: {"s0": 4096}},
        layer_stream_plan={comp: [["op::0", "op::5"]]},
        layer_stream_segment_weights={comp: [failed_w]},
        layer_stream_chunks={},
        layer_stream_host_staged={},
    )
    # Exact equality (== failed_w) in layer_stream_segment_weights must be refused (kills >= -> > mutant)
    equal_plan = SimpleNamespace(
        strategy="layer_streaming",
        cfg_split_components=(),
        components={comp: SimpleNamespace(strategy="layer_streaming")},
        layer_stream_sizes={comp: {"s0": 4096}},
        layer_stream_plan={comp: [["op::0", "op::5"]]},
        layer_stream_segment_weights={comp: [failed_w]},
        layer_stream_chunks={},
        layer_stream_host_staged={},
    )
    assert od.not_finer(strat, old_plan, equal_plan, comp) is not None

    # Heavier segment covered by a token-sliced chunk must be accepted (kills missing sliced-coverage guard mutant)
    sliced_covered_plan = SimpleNamespace(
        strategy="layer_streaming",
        cfg_split_components=(),
        components={comp: SimpleNamespace(strategy="layer_streaming")},
        layer_stream_sizes={comp: {"s0": 4096}},
        layer_stream_plan={comp: [["op::0", "op::5"]]},
        layer_stream_segment_weights={comp: [1711 * MB]},
        layer_stream_chunks={comp: [{"first_op": "op::0", "last_op": "op::5", "symbol": "s0", "slice": 1024}]},
        layer_stream_host_staged={},
    )
    assert od.not_finer(strat, old_plan, sliced_covered_plan, comp) is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_parked_piece_bytes_includes_run_peak_and_held_beside(branch):
    LP = _partitioner_cls(branch)
    s0 = 4096
    dag, w_sizes = _multi_block_gelu_graph(n_blocks=2, s0=s0, hidden=2048, ffn=8192, block_weight_mb=200)
    extra_uid = dag["execution_order"][1]
    extra_bytes = 200 * MB

    plain = LP(dag, w_sizes, symbol_map={"s0": s0}, compute_dtype_bytes=2, swap_values=True)
    with_extra = LP(dag, w_sizes, symbol_map={"s0": s0}, compute_dtype_bytes=2, swap_values=True,
                    op_extra={extra_uid: extra_bytes})

    # For ops 0..2, in_bytes is 0 (x_in is a graph input not produced by an earlier op), while run_peak > 0
    plain_bytes = plain._parked_piece_bytes(0, 2)
    extra_piece_bytes = with_extra._parked_piece_bytes(0, 2)
    assert plain_bytes > 0
    # _parked_walk must add _held_beside (op_extra) to run_peak
    assert extra_piece_bytes == plain_bytes + extra_bytes


# ---------------------------------------------------------------------------
# 6. #4299 Point A: whole-pass OOM (slice is None, 2500 MB under 1000 MB budget)
#    must NOT inject constant whole-pass floor into self._refuted, so _chunk_regions
#    slices the hot op instead of refusing "activations alone peak at 2500.0 MB"
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("swap_values", [False, True])
def test_whole_oom_2500mb_under_1000mb_budget_slices_single_block_without_refuted_floor(branch, swap_values):
    LP = _partitioner_cls(branch)
    s0 = 8192
    dag, w_sizes = _multi_block_gelu_graph(n_blocks=1, s0=s0, hidden=2048, ffn=16384, block_weight_mb=200)
    sym_map = {"s0": s0}
    budget = 1000 * MB
    seen = [{
        "first_op": dag["execution_order"][0],
        "last_op": dag["execution_order"][-1],
        "sizes": {"s0": s0},
        "split": False,
        "activation_mb": 2500.0,
        "budget_mb": 1000.0,
    }]
    lp = LP(dag, w_sizes, symbol_map=sym_map, compute_dtype_bytes=2,
            token_split=True, swap_values=swap_values, seen=seen)
    assert lp._refuted == [], "whole-pass OOM (slice is None) must not inject a constant floor into self._refuted"
    part = lp.partition(budget)
    assert part.fits, f"expected sliced partition, got refusal: {part.refusal}"
    assert part.chunks, "expected at least one sliced _Region in part.chunks"
    assert any(c.get("symbol") == "s0" and c.get("slice") is not None for c in part.chunks)


# ---------------------------------------------------------------------------
# 7. #4299 Point B: _keep_failed with a resident piece beside the failing segment
#    keeps weight_bytes = base + on_card AND records segment_weight_bytes = seg_exec own weights;
#    not_finer compares against segment_weight_bytes (refuses 700 MB when 600 <= 700 < 1000)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_keep_failed_records_segment_weight_bytes_beside_resident_piece_and_not_finer_uses_it(branch):
    comp = "transformer"
    order = [f"op::{i}" for i in range(6)]
    base_dag = {"execution_order": order, "ops": {u: {} for u in order}, "tensors": {}}
    sub_dag = {"execution_order": order[:3], "ops": {u: {} for u in order[:3]}, "tensors": {}}
    res_w_bytes = 400 * MB
    seg_w_bytes = 600 * MB

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        pytest.importorskip("neurobrix.pytorch")
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

        dev = torch.device("cpu")
        base = SimpleNamespace(_dag=base_dag, _weights={}, device=dev)
        res_t = torch.empty((res_w_bytes,), dtype=torch.uint8, device=dev)
        seg_t = torch.empty((seg_w_bytes,), dtype=torch.uint8, device=dev)
        resident_piece = SimpleNamespace(_weights={"r": res_t}, _weights_loaded=True, device=dev)
        failing_piece = SimpleNamespace(_weights={"s": seg_t}, _weights_loaded=True, device=dev)
        strat = LayerStreamingStrategy.__new__(LayerStreamingStrategy)
        strat.failed_pieces = {}
        strat._keep_failed(comp, base, [resident_piece, failing_piece], failing_piece, sub_dag)
    else:
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

        class _FakeNbxTensor:
            def __init__(self, size: int):
                self._size = size
            def nbytes(self):
                return self._size

        base = SimpleNamespace(_dag=base_dag, _weights={})
        resident_piece = SimpleNamespace(_weights={"r": _FakeNbxTensor(res_w_bytes)}, _weights_loaded=True)
        failing_piece = SimpleNamespace(_weights={"s": _FakeNbxTensor(seg_w_bytes)}, _weights_loaded=True)
        strat = LayerStreamingStrategy.__new__(LayerStreamingStrategy)
        strat.failed_pieces = {}
        strat._keep_failed(comp, base, [resident_piece, failing_piece], failing_piece, sub_dag)

    piece = strat.failed_pieces[comp]
    assert piece["weight_bytes"] == res_w_bytes + seg_w_bytes == 1000 * MB
    assert piece["segment_weight_bytes"] == seg_w_bytes == 600 * MB

    def _plan(seg_w: int):
        return SimpleNamespace(
            strategy="layer_streaming",
            cfg_split_components=(),
            components={comp: SimpleNamespace(strategy="layer_streaming")},
            layer_stream_sizes={comp: {"s0": 4096}},
            layer_stream_plan={comp: [[order[0], order[2]]]},
            layer_stream_segment_weights={comp: [seg_w]},
            layer_stream_chunks={},
            layer_stream_host_staged={},
        )

    old_plan = _plan(600 * MB)
    # 700 MB is strictly below total weight_bytes (1000 MB) but >= segment_weight_bytes (600 MB) -> REFUSED
    refused = od.not_finer(strat, old_plan, _plan(700 * MB), comp)
    assert refused is not None, "not_finer must refuse 700 MB >= segment_weight_bytes (600 MB) even below 1000 MB total"
    assert "700" in refused and "600" in refused

    # 500 MB < segment_weight_bytes (600 MB) -> ACCEPTED
    assert od.not_finer(strat, old_plan, _plan(500 * MB), comp) is None
