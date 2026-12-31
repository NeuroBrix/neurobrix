"""Cascade Lot B (#4255) unit tests: L+1/L+2 lookahead router indexing via NeuroTax `weight_residency_tier`,
hardware-calibrated `LookaheadGate`, `routing_reuse` lookahead persistence, dynamic `HostRamPool` (SSD -> RAM -> VRAM),
unified multi-scale utility + predicted-demand eviction, and Apple Metal unified-memory zero double copy.

Pure CPU, zero Torch at import time: runs in both `nbx_t214` and `nbx_notorch` (without `pytorch/`).
"""
from __future__ import annotations

import pytest

from neurobrix.core.runtime.expert_residency import (
    FILE,
    FUSED_OP,
    ExpertResidency,
    HostRamPool,
    LookaheadGate,
    index_lookahead_routers,
)
from neurobrix.core.runtime import routing_reuse as RR


def _mock_moe_dag(n_blocks: int = 4, hidden: int = 16, n_experts: int = 8, top_k: int = 2,
                  with_bias: bool = True, stacked: bool = False) -> dict:
    """Synthetic multi-block MoE DAG with canonical NeuroTax keys (no model name)."""
    tensors = {}
    ops = {}
    for b in range(n_blocks):
        hs_tid = f"act::b{b}_ffn_in"
        out_tid = f"act::b{b}_moe_out"
        res_tid = f"act::b{b}_res"
        add_out = f"act::b{b}_post_add"
        tensors[hs_tid] = {"shape": [1, hidden], "dtype": "float16"}
        tensors[out_tid] = {"shape": [1, hidden], "dtype": "float16"}
        tensors[res_tid] = {"shape": [1, hidden], "dtype": "float16"}
        tensors[add_out] = {"shape": [1, hidden], "dtype": "float16"}
        # Norms (tier 0) + router (tier 0)
        tensors[f"param::block.{b}.norm1.weight"] = {"shape": [hidden], "dtype": "float16"}
        tensors[f"param::block.{b}.pre_ffn_norm.weight"] = {"shape": [hidden], "dtype": "float16"}
        tensors[f"param::block.{b}.ffn.router.weight"] = {"shape": [n_experts, hidden], "dtype": "float16"}
        if with_bias:
            tensors[f"param::block.{b}.ffn.router.e_score_correction_bias"] = {"shape": [n_experts], "dtype": "float32"}
        if stacked:
            in_tid = f"param::block.{b}.ffn.expert.up.weight"
            out_w_tid = f"param::block.{b}.ffn.expert.down.weight"
            tensors[in_tid] = {"shape": [n_experts, 32, hidden], "dtype": "float16"}
            tensors[out_w_tid] = {"shape": [n_experts, hidden, 16], "dtype": "float16"}
            attrs = {
                "top_k": top_k,
                "num_experts": n_experts,
                "hidden_states_tid": hs_tid,
                "stacked_experts": {"input_linear_tid": in_tid, "output_linear_tid": out_w_tid},
            }
        else:
            gates = []
            for e in range(n_experts):
                gt = f"param::block.{b}.ffn.expert.{e}.up.weight"
                tensors[gt] = {"shape": [16, hidden], "dtype": "float16"}
                gates.append(gt)
            attrs = {
                "top_k": top_k,
                "num_experts": n_experts,
                "hidden_states_tid": hs_tid,
                "expert_gate_weight_ids": gates,
            }
        ops[f"moe_{b}"] = {"op_type": FUSED_OP, "inputs": [hs_tid], "outputs": [out_tid], "attributes": attrs}
        ops[f"add_{b}"] = {"op_type": "aten::add", "inputs": [res_tid, out_tid], "outputs": [add_out], "attributes": {}}
    return {"tensors": tensors, "ops": ops}


def test_index_lookahead_routers_uses_weight_residency_tier_once_and_links_l1_l2():
    from neurobrix.triton.neurotax import weight_residency_tier

    calls = []

    def counting_tier(key: str):
        calls.append(key)
        return weight_residency_tier(key)

    dag = _mock_moe_dag(n_blocks=4, with_bias=True, stacked=False)
    idx = index_lookahead_routers(dag, counting_tier)
    # Indexed once per parameter key in the DAG
    n_params = sum(1 for k in dag["tensors"] if k.startswith("param::"))
    assert len(calls) == n_params

    l0 = "param::block.0.ffn.expert.0.up.weight"
    l1 = "param::block.1.ffn.expert.0.up.weight"
    l2 = "param::block.2.ffn.expert.0.up.weight"
    l3 = "param::block.3.ffn.expert.0.up.weight"
    assert [t.offset for t in idx[l0]] == [1, 2]
    assert idx[l0][0].target_layer == l1
    assert idx[l0][0].router_tid == "param::block.1.ffn.router.weight"
    assert idx[l0][0].bias_tid == "param::block.1.ffn.router.e_score_correction_bias"
    assert idx[l0][0].norm_tid == "param::block.1.pre_ffn_norm.weight"
    assert idx[l0][0].residual_tid == "act::b0_res"
    assert idx[l0][1].target_layer == l2
    assert [t.offset for t in idx[l2]] == [1]
    assert idx[l2][0].target_layer == l3
    assert l3 not in idx


def test_index_lookahead_routers_supports_stacked_experts_with_expert_idx_none():
    from neurobrix.triton.neurotax import weight_residency_tier

    dag = _mock_moe_dag(n_blocks=3, with_bias=False, stacked=True)
    idx = index_lookahead_routers(dag, weight_residency_tier)
    l0 = "param::block.0.ffn.expert.up.weight"
    assert len(idx[l0]) == 2
    assert idx[l0][0].target_layer == "param::block.1.ffn.expert.up.weight"
    assert idx[l0][0].bias_tid is None


def test_lookahead_gate_refuses_missing_or_nonpositive_bandwidths():
    with pytest.raises(ValueError, match="h2d_gbps"):
        LookaheadGate(h2d_gbps=0.0, host_memory_gbps=40.0)
    with pytest.raises(ValueError, match="host_memory_gbps"):
        LookaheadGate(h2d_gbps=12.0, host_memory_gbps=0.0)
    with pytest.raises(ValueError, match="storage_read_gbps"):
        LookaheadGate(h2d_gbps=12.0, host_memory_gbps=40.0, storage_read_gbps=-1.0)
    g = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=40.0, storage_read_gbps=None, min_samples=2)
    g.record_prediction("L1", [1, 2])
    g.record_actual("L1", [1, 2])
    with pytest.raises(ValueError, match="storage_read_gbps"):
        g.should_prefetch("L1", from_ssd=True)


def test_lookahead_gate_online_calibration_allows_profitable_and_blocks_wasteful():
    g = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, storage_read_gbps=4.0, min_samples=4)
    # Warmup window allows probing
    assert g.should_prefetch("L1") is True
    # High hit rate layer (75% hit, 25% waste) -> profitable (0.75 * 1/12 > 0.25 * (1/12 + 1/48))
    g.record_prediction("L1", [0, 1, 2, 3])
    g.record_actual("L1", [0, 1, 2, 9])
    assert g.should_prefetch("L1", from_ssd=False) is True
    assert g.should_prefetch("L1", from_ssd=True) is True
    # Low hit rate layer (25% hit, 75% waste) -> unprofitable, blocked
    g.record_prediction("L2", [0, 1, 2, 3])
    g.record_actual("L2", [0, 5, 6, 7])
    assert g.should_prefetch("L2", from_ssd=False) is False
    assert g.should_prefetch("L2", from_ssd=True) is False
    stats = g.stats()
    assert stats is not None
    assert stats["lookahead_hits"] == 4 and stats["lookahead_wasted"] == 4
    assert stats["lookahead_hit_rate"] == 0.5 and stats["lookahead_waste_rate"] == 0.5
    assert stats["by_layer"]["L1"]["hit_rate"] == 0.75
    assert stats["by_layer"]["L2"]["hit_rate"] == 0.25


def test_routing_reuse_persists_lookahead_rates_for_prism_lot_d(tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.dtype.calibration.store_dir", lambda m, b=None: tmp_path / (b or "triton") / m)
    assert RR.recorded_lookahead("m1", "lm", "triton") is None
    g = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, min_samples=2)
    g.record_prediction("L1", [1, 2])
    g.record_actual("L1", [1, 3])
    trace = RR.ExpertTrace("m1", "lm", "triton", top_k=2, n_experts=8)
    trace.note("L1", [1, 3])
    trace.note("L1", [1, 2])
    written = trace.write("unit test", lookahead=g.stats())
    assert written is not None
    loaded = RR.recorded_lookahead("m1", "lm", "triton")
    assert loaded is not None
    assert loaded["lookahead_hit_rate"] == 0.5
    assert loaded["lookahead_waste_rate"] == 0.5
    # Existing curve is preserved when updating lookahead rates later
    g.record_prediction("L1", [1, 2])
    g.record_actual("L1", [1, 2])
    RR.record_lookahead("m1", "lm", "triton", g.stats(), "second run")
    full = RR.load("m1", "lm", "triton")
    assert full["curve"] and full["lookahead"]["lookahead_hit_rate"] == 0.75


def test_dynamic_host_ram_pool_ssd_to_ram_promotion_unified_eviction_and_metal_zero_copy():
    # Discrete device: 2 pinned + 1 pageable
    r = ExpertResidency(4)
    pool = HostRamPool(pinned_cap=2, pageable_cap=1, unified=False)
    assert pool.get("L0", 0) is None
    assert pool.put("L0", 0, "e0", score_fn=r.utility_score) == "pinned"
    assert pool.put("L0", 1, "e1", score_fn=r.utility_score) == "pinned"
    # Mark (L0, 0) as predicted demand -> protects it over (L0, 1) when (L0, 2) arrives
    r.set_predicted_demand("L0", [0], boost=5.0)
    assert pool.put("L0", 2, "e2", score_fn=r.utility_score) == "pinned"
    assert pool.tier_of("L0", 0) == "pinned"
    assert pool.tier_of("L0", 1) == "pageable"   # demoted from pinned to pageable
    assert pool.tier_of("L0", 2) == "pinned"
    # Re-use hits RAM without SSD read
    assert pool.get("L0", 0) == "e0"
    assert pool.get("L0", 1) == "e1"
    assert pool.ram_hits == 2

    # Apple Metal unified memory: zero double copy (capacity 0, get=None, put=None)
    metal_pool = HostRamPool(pinned_cap=4, pageable_cap=4, unified=True)
    assert metal_pool.capacity == 0
    assert metal_pool.put("L0", 0, "e0") is None
    assert metal_pool.get("L0", 0) is None
    assert len(metal_pool) == 0


def test_residency_unified_eviction_protects_predicted_l1_l2_experts():
    r = ExpertResidency(3)
    r.assign("L0", [0, 1])
    r.assign("L1", [2])
    # Boost (L0, 0) as predicted demand: even though (L0, 0) is oldest, (L0, 1) must be evicted instead!
    r.set_predicted_demand("L0", [0], boost=5.0)
    r.assign("L2", [7])
    assert r.slot_of("L0", 0) is not None
    assert r.slot_of("L0", 1) is None
    assert r.slot_of("L2", 7) is not None


def test_triton_expert_store_dynamic_ram_pool_and_lookahead_gate_without_torch(monkeypatch):
    from types import SimpleNamespace
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from neurobrix.triton.expert_store import NBXExpertStore

    like = tuple(SimpleNamespace(nbx_dtype="float16") for _ in range(3))
    ssd_reads = []

    def fake_ssd(e):
        ssd_reads.append(e)
        return tuple(SimpleNamespace(nbx_dtype="float16", tag=f"e{e}_{i}") for i in range(3))

    prefetched_calls = []
    monkeypatch.setattr(ExpertSlotStore, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(ExpertSlotStore, "prefetch", lambda self, layer, experts, read, protect: (
        [read(e) for e in experts], prefetched_calls.append((layer, list(experts), set(protect)))
    ) and len(experts))
    monkeypatch.setattr(ExpertSlotStore, "release", lambda self: None)

    gate = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, storage_read_gbps=4.0, min_samples=2)
    r = ExpertResidency(4, gate=gate)
    pool = HostRamPool(pinned_cap=2, pageable_cap=0, unified=False)
    s = NBXExpertStore(r, 0, like, in_place=False, ram_pool=pool)
    s.residency, s.in_place = r, False
    s.hosts = {"L1": fake_ssd}
    s.host_homes = {"L1": {0: FILE, 1: FILE, 2: FILE}}

    # First prefetch reads L1 expert 1 from SSD and promotes it to RAM pool
    n = s.prefetch_lookahead("L0", [0], [("L1", [1])])
    assert n == 1 and ssd_reads == [1] and pool.tier_of("L1", 1) == "pinned"
    # Second fetch of L1 expert 1 hits RAM pool without reading SSD again!
    got = s._held("L1", fake_ssd)(1)
    assert got[0].tag == "e1_0" and ssd_reads == [1] and pool.ram_hits == 1
