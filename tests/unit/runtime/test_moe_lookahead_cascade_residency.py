"""Cascade Lot B (#4255) unit tests: L+1/L+2 lookahead router indexing via NeuroTax `weight_residency_tier`,
hardware-calibrated `LookaheadGate`, `routing_reuse` lookahead persistence, dynamic `HostRamPool` (SSD -> RAM -> VRAM),
unified multi-scale utility + predicted-demand eviction, and Apple Metal unified-memory zero double copy.

Pure CPU, zero Torch at import time: runs in both `nbx_t214` and `nbx_notorch` (without `pytorch/`).
"""
from __future__ import annotations

import dataclasses
import gc
import importlib
import importlib.util
import os
import threading
import time
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.expert_residency import (
    FILE,
    FUSED_OP,
    PINNED,
    ExpertResidency,
    HostRamPool,
    LookaheadGate,
    expert_host_homes,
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
                "expert_gate_weight_ids": [f"{in_tid}::stacked::gate::{e}" for e in range(n_experts)],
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
        def op(kind, inputs, output, **attributes):
            return {"op_type": kind, "input_tensor_ids": inputs, "output_tensor_ids": [output], "attributes": attributes}
        logits_tid = f"act::b{b}_logits"
        tensors[logits_tid] = {"shape": [1, n_experts], "dtype": "float16"}
        ops[f"norm_{b}"] = op("custom::rms_norm", [res_tid, f"param::block.{b}.pre_ffn_norm.weight"], hs_tid,
                              epsilon=1e-5 * (b + 1))
        ops[f"router_{b}"] = op("aten::linear", [hs_tid, f"param::block.{b}.ffn.router.weight"], logits_tid)
        ops[f"moe_{b}"] = op(FUSED_OP, [hs_tid], out_tid, **attrs)
        ops[f"view_{b}"] = op("aten::view", [out_tid], f"act::b{b}_view")
        ops[f"mul_{b}"] = op("aten::mul", [f"act::b{b}_view"], f"act::b{b}_mul",
                             args=[{"type": "tensor"}, {"type": "scalar", "value": 0.25}])
        ops[f"add_{b}"] = op("aten::add", [res_tid, f"act::b{b}_mul"], add_out)
    return {"tensors": tensors, "ops": ops, "execution_order": list(ops.keys())}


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
    assert idx[l0][0].residual_tid == "act::b0_res" and idx[l0][0].residual_scale == 0.25
    assert [t.norm_eps for t in idx[l0]] == pytest.approx([2e-5, 3e-5])       # each target's norm op states its own
    assert idx[l0][1].target_layer == l2
    assert [t.offset for t in idx[l2]] == [1]
    assert idx[l2][0].target_layer == l3
    assert l3 not in idx


def test_a_router_whose_input_the_graph_does_not_give_is_no_target():
    from neurobrix.triton.neurotax import weight_residency_tier
    l0 = "param::block.0.ffn.expert.0.up.weight"
    dag = _mock_moe_dag(n_blocks=2)
    del dag["ops"]["add_0"]                                     # the output reaches no residual sum
    assert l0 not in index_lookahead_routers(dag, weight_residency_tier)
    dag = _mock_moe_dag(n_blocks=2)
    dag["ops"]["norm_1"]["op_type"] = "aten::layer_norm"        # a norm that is not an RMS norm
    assert l0 not in index_lookahead_routers(dag, weight_residency_tier)
    dag = _mock_moe_dag(n_blocks=2)
    del dag["ops"]["norm_1"]["attributes"]["epsilon"]
    with pytest.raises(KeyError, match="epsilon"):
        index_lookahead_routers(dag, weight_residency_tier)


def test_the_gate_judges_what_both_routers_asked_for():
    g = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0)
    g.record_prediction("L2", [1, 2])                           # L+2 seen from L0, then L+1 seen from L1
    g.record_prediction("L2", [1, 3])
    assert g.record_actual("L2", [1, 3]) == (2, 1)
    assert g.record_actual("L2", [1, 3]) == (0, 0)


def test_lookahead_rates_recorded_first_do_not_stop_the_curve(tmp_path, monkeypatch):
    from neurobrix.core.runtime import routing_reuse as RR
    monkeypatch.setattr("neurobrix.core.dtype.calibration.store_dir", lambda m, b=None: tmp_path / (b or "triton") / m)
    RR.record_lookahead("m1", "lm", "triton", {"lookahead_hit_rate": 0.5}, "first")
    record = RR.ExpertTrace("m1", "lm", "triton", top_k=2, n_experts=8)
    record.note("L1", [1, 3])
    record.note("L1", [1, 2])
    assert record.write("second") is not None
    full = RR.load("m1", "lm", "triton")
    assert full["curve"] and full["lookahead"]["lookahead_hit_rate"] == 0.5
    again = RR.ExpertTrace("m1", "lm", "triton", top_k=2, n_experts=8)
    again.note("L1", [5, 6])
    assert again.write("third") is None and RR.load("m1", "lm", "triton") == full


def test_index_lookahead_routers_supports_stacked_experts_with_expert_idx_none():
    from neurobrix.triton.neurotax import weight_residency_tier

    dag = _mock_moe_dag(n_blocks=3, with_bias=False, stacked=True)
    idx = index_lookahead_routers(dag, weight_residency_tier)
    l0 = "param::block.0.ffn.expert.up.weight::stacked::gate::0"
    assert len(idx[l0]) == 2
    assert idx[l0][0].target_layer == "param::block.1.ffn.expert.up.weight::stacked::gate::0"
    assert idx[l0][0].bias_tid is None


@pytest.mark.parametrize("chain, residual, scale", [
    ([("custom::residual_rms_norm", ["res", "@", "param::n"], None)], "res", 1.0),
    ([("aten::view", ["@"], None), ("aten::mul", ["@"], 0.22), ("custom::residual_rms_norm_fused", ["res", "@"], None)],
     "res", 0.22),
    ([("aten::add", ["@", "shared"], None), ("aten::mul", ["@"], 0.5), ("aten::add.Tensor", ["res", "@"], None)],
     "res", 0.5),                                                       # a shared expert joins before the residual
    ([("aten::mul", ["@", "other"], None), ("aten::add", ["res", "@"], None)], None, 1.0),      # scaled by a tensor
    ([("aten::tanh", ["@"], None), ("aten::add", ["res", "@"], None)], None, 1.0),
    ([], None, 1.0),
])
def test_the_residual_of_a_fused_layer_is_the_last_sum_of_its_block(chain, residual, scale):
    from neurobrix.core.runtime.expert_residency import _ConstFoldResolver, _consumers_of, _post_steps_of, _summarize_residual
    ops, tid = {}, "out"
    for i, (kind, inputs, factor) in enumerate(chain):
        ops[i] = {"op_type": kind, "input_tensor_ids": [tid if t == "@" else t for t in inputs],
                  "output_tensor_ids": [f"t{i}"],
                  "attributes": {"args": [] if factor is None else [{"type": "scalar", "value": factor}]}}
        tid = f"t{i}"
    for i in (8, 9):                                                    # the block's output: the next norm, the next sum
        ops[i] = {"op_type": "aten::add", "input_tensor_ids": [tid, f"x{i}"], "output_tensor_ids": [f"y{i}"]}
    if not chain:
        ops = {}
    steps, ref = _post_steps_of("out", None, _consumers_of(ops), {}, {}, {}, _ConstFoldResolver({}, {}), None)
    got = (None, 1.0) if (ref is not None or not steps) else _summarize_residual(steps)
    assert got == (residual, scale)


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
    assert RR.load("m1", "lm", "triton") is None
    g = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, min_samples=2)
    g.record_prediction("L1", [1, 2])
    g.record_actual("L1", [1, 3])
    rec = RR.ExpertTrace("m1", "lm", "triton", top_k=2, n_experts=8)
    rec.note("L1", [1, 3])
    rec.note("L1", [1, 2])
    written = rec.write("unit test", lookahead=g.stats())
    assert written is not None
    loaded = (RR.load("m1", "lm", "triton") or {}).get("lookahead")
    assert loaded is not None
    assert loaded["lookahead_hit_rate"] == 0.5
    assert loaded["lookahead_waste_rate"] == 0.5
    # Existing curve is preserved when updating lookahead rates later
    g.record_prediction("L1", [1, 2])
    g.record_actual("L1", [1, 2])
    RR.record_lookahead("m1", "lm", "triton", g.stats(), "second run")
    full = RR.load("m1", "lm", "triton")
    assert full["curve"] and full["lookahead"]["lookahead_hit_rate"] == 0.75


class _Host:
    """Host experts as lists of values: `slots` for the pinned ones, `files` for every one, on Prism's own homes."""

    def __init__(self, layers, k, classes=None):
        self.homes = expert_host_homes(layers, 1, k)
        self.cls = classes or {}
        self.files = {(la, e): [f"{la}/{e}"] for la, of in self.homes.items() for e in of}
        self.slots = {key: list(self.files[key]) for key in self.files if self.homes[key[0]][key[1]] == PINNED}
        self.fills, self.released = [], []
        self.pool = HostRamPool(
            self.slots, file_hosts=self.files, geometry=self._class, held_geometry=self._class,
            fill=self._fill, serve=list, release_pages=lambda v: self.released.append(v[0]),
            address=lambda p: [id(p)])
        self.score = {}

    def _class(self, payload):
        return self.cls.get(payload[0], "fp16")

    def _fill(self, slot, views):
        self.fills.append((slot[0], views[0]))
        slot[:] = views

    def get(self, la, e, protect=()):
        return self.pool.get(la, e, score_fn=lambda key: self.score.get(key, 0.0), protect=protect)


def _pinned(h):
    return [key for key in h.files if h.homes[key[0]][key[1]] == PINNED]


def _filed(h):
    return [key for key in h.files if h.homes[key[0]][key[1]] == FILE]


def test_host_ram_pool_recycles_the_pinned_places_in_place_and_brings_a_pinned_expert_back():
    h = _Host({"L0": 4, "L1": 4}, 3)
    memory = {id(p) for p in h.slots.values()}
    assert h.pool.capacity == len(h.pool) == len(_pinned(h)) == 3
    cold, *others = _pinned(h)
    h.score = {key: 1.0 for key in others}
    new = _filed(h)[0]
    assert h.get(*cold)[0] == f"{cold[0]}/{cold[1]}" and (h.pool.ram_hits, h.pool.sync_ssd_reads) == (1, 0)
    got = h.get(*new)
    assert got == h.files[new] and id(got) in memory            # the coldest place, rewritten: no new memory
    assert h.fills == [(h.files[cold][0], h.files[new][0])] and h.released == h.files[new]
    assert h.get(*new) is got and (h.pool.ram_hits, h.pool.sync_ssd_reads, h.pool.evictions) == (2, 1, 1)
    h.score[new] = 2.0
    back = h.get(*cold)                                         # initially pinned, evicted: read from its file views
    assert back == h.files[cold] and id(back) in memory and h.pool.sync_ssd_reads == 2
    assert h.pool.capacity == len(h.pool) == 3


def test_host_ram_pool_is_inactive_without_slots():
    pool = HostRamPool()
    assert pool.capacity == len(pool) == 0 and not pool.holds("L0", 0)
    pool.check("L0", 0, ["anything"])
    pool.restore()


def test_host_ram_pool_refuses_a_slot_without_file_views_and_an_unknown_expert():
    calls = dict(geometry=len, held_geometry=len, fill=print, serve=list, release_pages=len, address=lambda p: [id(p)])
    with pytest.raises(ValueError, match="expert 0 of 'L0' is a host slot with no view"):
        HostRamPool({("L0", 0): [1]}, file_hosts={}, **calls)
    with pytest.raises(ValueError, match="needs fill"):
        HostRamPool({("L0", 0): [1]}, file_hosts={("L0", 0): [1]}, **{**calls, "fill": None})
    pool = HostRamPool({("L0", 0): [1]}, file_hosts={("L0", 0): [1]}, **calls)
    with pytest.raises(RuntimeError, match="expert 9 of 'L0' is in no host slot"):
        pool.get("L0", 9, score_fn=lambda k: 0.0)


def test_host_ram_pool_never_reuses_a_slot_an_unfinished_copy_reads():
    h = _Host({"L0": 4}, 2)
    a, b = _pinned(h)
    x, y = _filed(h)
    h.score = {a: 0.0, b: 5.0}
    finished = []
    h.pool.guard(*a, lambda: bool(finished))
    h.get(*x)                                                   # a is colder, but the card still reads it
    assert h.pool.holds(*a) and not h.pool.holds(*b)
    finished.append(1)
    h.get(*y)
    assert not h.pool.holds(*a) or not h.pool.holds(*x)         # the finished copy frees its place


def test_host_ram_pool_serves_from_the_files_when_every_slot_is_protected():
    h = _Host({"L0": 5}, 2)
    a, b = _pinned(h)
    x, y, _ = _filed(h)
    finished = []
    for key in (a, b):
        h.pool.guard(*key, lambda: bool(finished))
    got = h.get(*x)
    assert got == h.files[x] and id(got) not in {id(p) for p in h.slots.values()}
    assert h.pool.file_serves == 1 and not h.pool.holds(*x) and h.pool.holds(*a) and h.pool.holds(*b)
    h.pool.guard(*x, lambda: bool(finished))
    assert h.released == []                                     # the copy still reads the file pages
    with pytest.raises(RuntimeError, match="a copy still reads"):
        h.pool.restore()
    finished.append(1)
    h.pool.reap()
    assert h.released == h.files[x]
    h.get(*y, protect={a, b})                                   # routed now: protected without any copy
    assert h.pool.file_serves == 2 and h.pool.holds(*a) and h.pool.holds(*b)


def test_host_ram_pool_keeps_each_geometry_class_to_its_own_slots():
    h = _Host({"L0": 4}, 2, classes={"L0/3": "fp32"})
    assert _filed(h)[-1] == ("L0", 3)
    h.get("L0", 3)
    assert h.pool.file_serves == 1 and h.fills == [] and len(h.pool) == 2   # no fp32 slot: never an fp16 one
    h.get("L0", 2)
    assert h.pool.file_serves == 1 and h.pool.holds("L0", 2)


def test_host_ram_pool_names_both_experts_on_a_direct_read_of_a_recycled_slot():
    h = _Host({"L0": 3}, 1)
    (home,), new = _pinned(h), _filed(h)[0]
    place = h.slots[home]
    h.pool.check(*home, place)
    h.get(*new)
    h.pool.check(*new, place)
    with pytest.raises(RuntimeError, match=rf"expert {home[1]} of 'L0' was read directly.*now holds expert {new[1]} of 'L0'"):
        h.pool.check(*home, place)


def test_host_ram_pool_restore_gives_every_place_back_even_when_two_owners_swapped():
    h = _Host({"L0": 4}, 2)
    a, b = _pinned(h)
    x, _ = _filed(h)
    h.score = {a: 0.0, b: 1.0}
    h.get(*x)                       # x takes a's place
    h.score = {b: 0.0, x: 1.0}
    h.get(*a)                       # a takes b's place
    h.score = {x: 0.0, a: 1.0}
    h.get(*b)                       # b takes a's: the two are swapped
    assert h.slots[a] == h.files[b] and h.slots[b] == h.files[a]
    for _request in range(2):       # one `serve` request after another, then a replan
        h.pool.restore()
        assert h.slots == {key: h.files[key] for key in (a, b)}
        assert all(h.pool.holds(*key) for key in (a, b)) and len(h.pool) == 2
        h.pool.check(*a, h.slots[a])
        h.get(*x)


def test_host_ram_pool_failed_conversion_leaves_a_free_slot():
    h = _Host({"L0": 3}, 1)
    (home,), new = _pinned(h), _filed(h)[0]
    real, h.pool._fill = h.pool._fill, lambda s, v: (_ for _ in ()).throw(OSError("read"))
    with pytest.raises(OSError):
        h.get(*new)
    assert len(h.pool) == 0 and not h.pool.holds(*home) and not h.pool.holds(*new)
    h.pool._fill = real
    assert h.get(*home) == h.files[home]


def test_residency_unified_eviction_protects_predicted_l1_l2_experts():
    r = ExpertResidency(3)
    r.assign("L0", [0, 1])
    r.assign("L1", [2])
    # Boost (L0, 0) as predicted demand: even though (L0, 0) is oldest, (L0, 1) must be evicted instead!
    r.set_predicted_demand("L0", [0])
    r.assign("L2", [7])
    assert r.slot_of("L0", 0) is not None
    assert r.slot_of("L0", 1) is None
    assert r.slot_of("L2", 7) is not None


def test_triton_store_reads_the_recycled_places_and_protects_copies_until_the_host_knows_them_done(monkeypatch):
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from neurobrix.triton.expert_store import NBXExpertStore

    copied = []

    def copy(self, layer, experts, read, protect=()):
        for e in experts:
            copied.append((layer, e, read(e)[0]))
            self._inflight[(layer, e)] = "event"
        return len(experts)

    monkeypatch.setattr(ExpertSlotStore, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(ExpertSlotStore, "prefetch", copy)
    monkeypatch.setattr(ExpertSlotStore, "_acquire", lambda self, layer, routed, n, read: [
        read(e) for e in routed if self._inflight.pop((layer, e), None) is None])
    monkeypatch.setattr(ExpertSlotStore, "release", lambda self: None)

    h = _Host({"L0": 4, "L1": 4}, 2)
    a, b = _pinned(h)
    gate = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, storage_read_gbps=4.0, min_samples=2)
    r = ExpertResidency(8, gate=gate)
    like = tuple(SimpleNamespace(nbx_dtype="float16") for _ in range(3))
    s = NBXExpertStore(r, 0, like, in_place=False, ram_pool=h.pool)
    s.residency, s.in_place, s._inflight, s._stream = r, False, {}, 0

    def by_name(e):
        raise AssertionError("a routed expert was read by weight name")
    s.hosts = {"L0": by_name, "L1": by_name}
    s.host_homes = h.homes
    x, y, z = [key for key in _filed(h) if key[0] == "L1"][:3]

    assert s.should_lookahead("L1", set())
    assert s.prefetch_lookahead("L0", [], [("L1", [x[1], y[1]])]) == 0 and copied == []     # both are in the files
    _reads_over(h.pool)
    s.on_routed("L0", [], by_name)
    assert [c[2] for c in copied] == [h.files[x][0], h.files[y][0]] and h.pool.async_ssd_reads == 2
    assert h.pool.holds(*x) and h.pool.holds(*y)
    s._acquire(z[0], [z[1]], 4, by_name)                        # both places feed copies nobody has waited for
    assert h.pool.file_serves == 1 and h.pool.holds(*x) and h.pool.holds(*y)
    s.on_routed("L1", [x[1]], by_name)                          # proves z's copy, and the two queued before it
    s._acquire(a[0], [a[1]], 4, by_name)
    assert h.pool.holds(*a) and h.pool.file_serves == 1
    s.release()
    assert h.slots == {key: h.files[key] for key in (a, b)}     # the executor's weights are its own again


def test_triton_store_waits_for_a_prefetched_copy_before_it_calls_its_place_free(monkeypatch):
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from neurobrix.triton.expert_store import NBXExpertStore

    monkeypatch.setattr(ExpertSlotStore, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(ExpertSlotStore, "_acquire", lambda self, layer, routed, n, read: [
        read(e) for e in routed if self._inflight.pop((layer, e), None) is None])

    def ahead(self, layer, experts, read, protect=()):
        for e in experts:
            read(e)
            self._inflight[(layer, e)] = "event"
        return len(experts)
    monkeypatch.setattr(ExpertSlotStore, "prefetch", ahead)
    h = _Host({"L0": 4}, 1)
    s = NBXExpertStore(None, 0, tuple(SimpleNamespace(nbx_dtype="float16") for _ in range(3)), ram_pool=h.pool)
    s.residency, s.in_place, s._inflight = SimpleNamespace(utility_score=lambda k: 0.0), False, {}
    s.hosts = {"L0": None}
    x, y, z = _filed(h)
    s._copy_now("L0", [x[1]], set())
    s.on_routed("L0", [y[1]], None)                             # no call waited for x: nothing says it is done
    s._acquire("L0", [y[1]], 4, None)
    assert h.pool.holds(*x) and h.pool.file_serves == 1
    s.on_routed("L0", [z[1]], None)                             # y was waited for, and queued behind x
    s._acquire("L0", [z[1]], 4, None)
    assert h.pool.holds(*z) and h.pool.file_serves == 1


def _has_torch_branch():
    """Torch and the branch are both installed; an import that then fails is a failure, not a skip."""
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "neurobrix.pytorch"))


def _pool_builders():
    from neurobrix.triton.strategies import expert_store as tr
    yield "triton", tr
    if _has_torch_branch():
        from neurobrix.pytorch.strategies import expert_store as pt
        yield "pytorch", pt


def _tensors(branch, value, dtype, shape=(2, 3)):
    if branch == "pytorch":
        import torch
        return tuple(torch.full(shape, value, dtype=getattr(torch, dtype)) for _ in range(3))
    import numpy as np
    from nbxtensor import Tensor
    from nbxtensor.dtype import parse_dtype
    from nbxtensor.io import convert_into
    from neurobrix.triton.strategies.expert_store import _host_bytes_of
    dtype = parse_dtype(dtype)
    out = tuple(Tensor.empty_host(shape, dtype) for _ in range(3))
    src = np.full(shape, value, np.float32).reshape(-1).view(np.uint8)
    for t in out:
        convert_into(src, parse_dtype("float32"), dtype, _host_bytes_of(t))
    return out


def _values(branch, t):
    if branch == "pytorch":
        return t.float().reshape(-1).tolist()
    import numpy as np
    from nbxtensor.dtype import parse_dtype
    from nbxtensor.io import convert_into
    from neurobrix.triton.strategies.expert_store import _host_bytes_of
    out = np.empty(6, np.float32)
    convert_into(_host_bytes_of(t), t.nbx_dtype, parse_dtype("float32"), out.view(np.uint8))
    return out.tolist()


def _built(branch, mod, pinned_bytes, unified=False, file_hosts=True, shape=(2, 3)):
    """`_build_host_ram_pool` on the homes Prism's own `expert_host_homes` gives 2 layers of 4 experts, 36 bytes each;
    every expert is stored in BF16 and held in FP16."""
    keys = {f"L{i}": tuple([f"L{i}.{e}.{r}" for e in range(4)] for r in "gud") for i in range(2)}
    homes = expert_host_homes({k: 4 for k in keys}, 36, pinned_bytes)
    value = {(k, e): float(1 + 4 * i + e) for i, k in enumerate(keys) for e in range(4)}
    views = {key: _tensors(branch, v, "bfloat16", shape) for key, v in value.items()}
    held = {tid: t for (k, e), v in value.items() if homes[k][e] == PINNED
            for tid, t in zip([ids[e] for ids in keys[k]], _tensors(branch, v, "float16", shape))}
    freed = []
    ex = SimpleNamespace(release_mapped_expert_pages=freed.append, asked=[])
    ex.read_ahead_expert_pages = lambda t: ex.asked.append((threading.current_thread().name, t))
    if file_hosts:
        ex._expert_file_hosts = views
    if branch == "pytorch":
        import torch
        compute = torch.float16
    else:
        from nbxtensor.dtype import parse_dtype
        compute = parse_dtype("float16")
    pool = mod._build_host_ram_pool(lambda _ex, blocks: {t: held[t] for t in blocks[0]["weight_tensor_ids"]},
                                    ex, keys, homes, compute, unified, getattr(ex, "_expert_file_hosts", None))
    pool.asked = ex.asked
    return pool, homes, value, held, freed


def test_the_pool_is_exactly_the_places_prism_pinned():
    for branch, mod in _pool_builders():
        pool, homes, value, held, freed = _built(branch, mod, 3 * 36 + 35)
        pinned = [key for key in value if homes[key[0]][key[1]] == PINNED]
        assert pool.capacity == len(pool) == len(pinned) == 3, branch
        assert all(pool.holds(*key) for key in pinned)
        filed = next(key for key in value if homes[key[0]][key[1]] == FILE)
        got = pool.get(*filed, score_fn=lambda k: 0.0)
        assert any(got[0] is t for t in held.values()), branch  # one of the pinned places itself, not a new tensor
        assert [_values(branch, t) for t in got] == [[value[filed]] * 6] * 3    # BF16 in the file, FP16 in place
        assert len(freed) == 3
        pool.restore()
        for k, e in pinned:
            assert _values(branch, held[f"{k}.{e}.g"]) == [value[(k, e)]] * 6


def test_the_pool_is_inactive_without_file_experts_without_pinned_ones_and_on_unified_memory():
    for branch, mod in _pool_builders():
        assert _built(branch, mod, None)[0].capacity == 0               # Prism pinned them all
        assert _built(branch, mod, 8 * 36)[0].capacity == 0
        assert _built(branch, mod, 0)[0].capacity == 0                  # K == 0
        assert _built(branch, mod, 3 * 36, unified=True)[0].capacity == 0


def test_a_mixed_plan_without_the_executors_file_views_is_an_error():
    for _branch, mod in _pool_builders():
        with pytest.raises(RuntimeError, match="_expert_file_hosts"):
            _built(_branch, mod, 3 * 36, file_hosts=False)


def test_build_lookahead_gate_propagates_missing_fact_instead_of_returning_none(monkeypatch):
    from neurobrix.triton.strategies.expert_store import _build_lookahead_gate as triton_gate
    from neurobrix.triton.prism import autodetect as t_auto, loader as t_loader, time_estimate as t_te

    monkeypatch.setattr(t_auto, "ACTIVE_HARDWARE_ID", "test-missing-facts")
    # Profile with missing measured h2d_gbps / host_memory_gbps -> MUST raise MissingFact, never return None
    fake_profile = SimpleNamespace(
        devices=[SimpleNamespace(index=0, measured={}, memory_bandwidth_gbps=None)],
        host_measured=None,
        host_memory_bandwidth_gbps=None,
    )
    monkeypatch.setattr(t_loader, "load_profile", lambda hw: fake_profile)
    with pytest.raises(t_te.MissingFact):
        triton_gate(0)


def test_the_gate_prices_the_card_by_its_declared_index_and_refuses_what_is_not_stated(monkeypatch):
    for branch, mod in _pool_builders():
        auto, loader, te = (importlib.import_module(f"neurobrix.{branch}.prism.{m}")
                            for m in ("autodetect", "loader", "time_estimate"))
        cards = [SimpleNamespace(index=i, measured={"h2d_gbps": r, "matmul_tflops": {}}, memory_bandwidth_gbps=900.0)
                 for i, r in ((2, 6.0), (0, 12.0))]
        profile = SimpleNamespace(devices=cards, host_measured={"host_memory_gbps": 20.0, "storage_read_gbps": 0},
                                  host_memory_bandwidth_gbps=20.0)
        monkeypatch.setattr(loader, "load_profile", lambda hw: profile)
        monkeypatch.setattr(auto, "ACTIVE_HARDWARE_ID", None)
        with pytest.raises(te.MissingFact, match="no active hardware profile"):
            mod._build_lookahead_gate(0)
        monkeypatch.setattr(auto, "ACTIVE_HARDWARE_ID", "p")
        with pytest.raises(ValueError, match="storage_read_gbps"):           # a stated zero is no measured rate
            mod._build_lookahead_gate(0)
        profile.host_measured["storage_read_gbps"] = 2.0
        assert [mod._build_lookahead_gate(i).h2d_gbps for i in (0, 2)] == pytest.approx([12.0, 6.0])
        with pytest.raises(te.MissingFact, match="cuda:1.*no device of that index"):
            mod._build_lookahead_gate(1)
        monkeypatch.setattr(auto, "ACTIVE_HARDWARE_ID", None)
        assert mod._gated_residency(3, 0, None, {}, [], True, copies_ahead=False).gate is None      # nothing to price


def test_the_gate_reads_the_measured_cold_load_when_the_profile_states_no_storage_rate(monkeypatch):
    for branch, mod in _pool_builders():
        base = f"neurobrix.{branch}.prism"
        auto, loader, te = (importlib.import_module(f"{base}.{m}") for m in ("autodetect", "loader", "time_estimate"))
        engine = "triton" if branch == "triton" else "compiled"
        rates = {d: {"host": {"cold": c, "warm": 9.0}, "device": {"cold": 9.0, "warm": 9.0}}
                 for d, c in (("BF16", 0.4), ("F32", 0.3))}
        profile = SimpleNamespace(
            devices=[SimpleNamespace(index=0, measured={"h2d_gbps": 12.0, "matmul_tflops": {}, "weight_load_gbps": {engine: rates}},
                                     memory_bandwidth_gbps=900.0)],
            host_measured={"host_memory_gbps": 20.0}, host_memory_bandwidth_gbps=20.0)
        monkeypatch.setattr(auto, "ACTIVE_HARDWARE_ID", "auto-profile")
        monkeypatch.setattr(loader, "load_profile", lambda hw: profile)
        cold = te.loader_bps(te.device_facts(profile.devices[0].measured, "cuda:0", declared_memory_gbps=900.0),
                              engine, "bfloat16", "host", "cold", "cuda:0") / 1e9
        assert mod._build_lookahead_gate(0).storage_read_gbps is None               # no expert in the files: not asked
        assert mod._build_lookahead_gate(0, ["bfloat16"]).storage_read_gbps == pytest.approx(cold)
        assert mod._build_lookahead_gate(0, ["bfloat16", "float32"]).storage_read_gbps == pytest.approx(cold * 0.75)
        with pytest.raises(te.MissingFact, match="weight_load_gbps"):
            mod._build_lookahead_gate(0, ["float16"])
        profile.host_measured["storage_read_gbps"] = 2.0
        assert mod._build_lookahead_gate(0, ["float16"]).storage_read_gbps == pytest.approx(2.0)


def test_file_expert_dtypes_reads_the_experts_left_in_the_files_only():
    from neurobrix.core.runtime.expert_residency import file_expert_dtypes
    layers = {"A": (["g0", "g1"], [], []), "B": (["g0"], [], [])}
    homes = {"A": {0: PINNED, 1: FILE}, "B": {0: FILE}}
    views = ["f32"] * 3 + ["bf16", "bf16", "f16"] + ["bf16"] * 3
    assert file_expert_dtypes(layers, homes, views, str) == ["bf16", "f16"]
    # the pinned expert's place is recycled: it is read back from its own file, in its stored dtype
    files = {("A", 0): ["f64"] * 3, ("A", 1): ["bf16", "bf16", "f16"], ("B", 0): ["bf16"] * 3}
    assert file_expert_dtypes(layers, homes, views, str, files) == ["bf16", "f16", "f64"]


def test_a_triton_layer_without_targets_relays_the_previous_steps_experts(monkeypatch):
    from neurobrix.triton import moe as t_moe
    calls = []
    store = SimpleNamespace(in_place=False, device_decode=False, lookahead_index={}, lookahead_driven=False,
                            residency=SimpleNamespace(last_routed={"L": [3]}),
                            prefetch_next=lambda layer, routed: (calls.append((layer, routed)), 7)[1])
    assert t_moe._run_triton_lookahead(({"ops": {}}, {}, []), store, "L", None) == 7
    assert calls == [("L", [3])] and store.lookahead_driven


def test_triton_lookahead_prepare_arms_before_fused_moe_and_predict_uses_gpu_topk(monkeypatch):
    import numpy as np
    import nbxtensor as nt
    import nbxtensor.nn.functional as nbf
    from neurobrix.triton import moe as t_moe

    dag = _mock_moe_dag(n_blocks=3, hidden=4, n_experts=4, top_k=2, with_bias=True, stacked=False)
    l0 = "param::block.0.ffn.expert.0.up.weight"
    l1 = "param::block.1.ffn.expert.0.up.weight"
    l2 = "param::block.2.ffn.expert.0.up.weight"

    class _FakeTensor:
        def __init__(self, arr, kind="cuda", idx=0):
            self.arr = np.asarray(arr, dtype=np.float32)
            self.shape = self.arr.shape
            self.ndim = self.arr.ndim
            self.device = SimpleNamespace(kind=kind, index=idx)
            self.nbx_dtype = "float32"

        def __add__(self, other):
            return _FakeTensor(self.arr + other.arr, self.device.kind, self.device.index)

        def __mul__(self, factor):
            return _FakeTensor(self.arr * factor, self.device.kind, self.device.index)

        def reshape(self, shape):
            return _FakeTensor(self.arr.reshape(shape), self.device.kind, self.device.index)

        def to_device(self, idx):
            return _FakeTensor(self.arr, "cuda", idx)

        def to(self, *, dtype):
            cast = _FakeTensor(self.arr, self.device.kind, self.device.index)
            cast.nbx_dtype = dtype
            casts.append(dtype)
            return cast

    casts, epsilons = [], []
    # the double may only offer what the library's own Tensor offers: a method it lacks would hide a crash
    assert not [n for n in vars(_FakeTensor) if n not in ("__dict__", "__weakref__") and not hasattr(nt.Tensor, n)]
    monkeypatch.setattr(t_moe, "Tensor", _FakeTensor)
    monkeypatch.setattr(nbf, "rms_norm", lambda x, ns, weight=None, eps=None: (epsilons.append(eps), _FakeTensor(x.arr * weight.arr))[1])
    monkeypatch.setattr(nbf, "linear", lambda x, w: _FakeTensor(x.arr @ w.arr.T))
    topk_calls = []

    def fake_topk(logits, k, dim=-1):
        topk_calls.append((logits.shape, k))
        idx = np.argsort(-logits.arr, axis=dim, kind="stable")[:, :k]
        return None, _FakeTensor(idx)

    monkeypatch.setattr(nt, "topk", fake_topk)
    hv_shapes = []
    monkeypatch.setattr(t_moe, "host_values", lambda t: (hv_shapes.append(t.shape), t.arr)[1])

    # Router weights select experts 2 and 3 via bias boost
    router_w = _FakeTensor(np.zeros((4, 4), dtype=np.float32))
    router_w.nbx_dtype = "float16"                       # the block's output is float32: the prediction converts it
    bias_w = _FakeTensor(np.array([0.1, 0.2, 5.0, 4.0], dtype=np.float32))
    bias_w.nbx_dtype = "float16"
    norm_w = _FakeTensor(np.ones((4,), dtype=np.float32))
    out = _FakeTensor(np.ones((1, 4), dtype=np.float32))
    res = _FakeTensor(np.ones((1, 4), dtype=np.float32))

    tid_to_slot = {
        "act::b0_res": 0,
        "param::block.1.ffn.router.weight": 1,
        "param::block.1.ffn.router.e_score_correction_bias": 2,
        "param::block.1.pre_ffn_norm.weight": 3,
        "param::block.2.ffn.router.weight": 4,
        "param::block.2.ffn.router.e_score_correction_bias": 5,
        "param::block.2.pre_ffn_norm.weight": 6,
    }
    arena = [res, router_w, bias_w, norm_w, router_w, bias_w, norm_w]
    prefetched = []
    store = SimpleNamespace(
        in_place=False,
        device_decode=False,
        lookahead_index=None,
        lookahead_driven=False,
        residency=SimpleNamespace(last_routed={l0: [0, 1]}),
        should_lookahead=lambda tgt, prot: tgt in (l1, l2),
        prefetch_lookahead=lambda layer, routed, preds: (prefetched.append((layer, list(routed), list(preds))), len(preds))[1],
    )

    # 1. _prepare_triton_lookahead arms lookahead_driven BEFORE fused_moe runs on call 1
    assert store.lookahead_driven is False
    t_moe._prepare_triton_lookahead((dag, tid_to_slot, arena), store, l0)
    assert store.lookahead_driven is True

    # 2. _run_triton_lookahead computes bias + topk on GPU and brings back ONLY top_k indices (shape (1, 2), never (1, 4))
    n = t_moe._run_triton_lookahead((dag, tid_to_slot, arena), store, l0, out)
    assert n == 2
    assert prefetched == [(l0, [0, 1], [(l1, [2, 3]), (l2, [2, 3])])]
    assert all(sh == (1, 2) for sh in hv_shapes), f"expected only top_k indices on CPU, got {hv_shapes}"
    assert len(topk_calls) == 2
    cast_names = [getattr(c, "name", str(c)).replace("DType.", "") for c in casts]
    assert "float16" in cast_names and "float32" in cast_names
    assert epsilons == pytest.approx([2e-5, 3e-5])

    # 3. without the residual, the norm or the bias the graph declares, the next router's input is unknown: no guess
    target = store.lookahead_index[l0][0]
    for tid in (target.residual_tid, target.norm_tid, target.bias_tid):
        assert t_moe._predict_triton_lookahead({k: v for k, v in tid_to_slot.items() if k != tid}, arena, target, out) == []

    # 4. a choice-score router is evaluated by the routing the layer itself runs
    asked = []
    monkeypatch.setattr(t_moe, "choice_route_triton", lambda logits, k, norm, routing, bias: (
        asked.append((k, routing, bias)), (None, _FakeTensor([[1, 0]])))[1])
    chosen = dataclasses.replace(target, choice_routing={"score_func": "sigmoid"})
    assert t_moe._predict_triton_lookahead(tid_to_slot, arena, chosen, out) == [0, 1]
    assert asked == [(2, {"score_func": "sigmoid"}, bias_w)]


def test_pytorch_store_reads_every_host_expert_through_the_pool():
    if not _has_torch_branch():
        pytest.skip("the PyTorch branch is not installed")
    import torch
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
    from neurobrix.pytorch.strategies import expert_store as mod

    pool, homes, value, held, _freed = _built("pytorch", mod, 2 * 36)
    a, b = [key for key in value if homes[key[0]][key[1]] == PINNED]
    x, y, z = [key for key in value if homes[key[0]][key[1]] == FILE][:3]
    store = TorchExpertStore(ExpertResidency(4), torch.device("cpu"), held_like(held, a), host_compute_max_tokens=0,
                             ram_pool=pool)
    store.host_homes = homes

    def by_name(e):
        raise AssertionError("a routed expert was read by weight name")
    got = store.host_expert(*x, by_name)
    done = []
    store.host_read(*x, lambda: bool(done))
    assert _values("pytorch", got[0]) == [value[x]] * 6
    store.host_expert(*y, by_name, protect={k for k in (a, b) if pool.holds(*k)})   # x is being copied, the other routed
    assert pool.file_serves == 1 and pool.holds(*x)
    evicted = next(k for k in (a, b) if not pool.holds(*k))
    with pytest.raises(RuntimeError, match=f"expert {evicted[1]} of '{evicted[0]}' was read directly.*now holds expert {x[1]}"):
        store.checked(*evicted, held_like(held, evicted))
    with pytest.raises(RuntimeError, match="was read directly"):
        store._copy(*evicted, held_like(held, a), held_like(held, evicted))
    done.append(1)
    store.host_read(*y, lambda: True)
    store.trace = SimpleNamespace(write=_full_disk)
    with pytest.raises(OSError, match="No space left"):
        store.release()                                         # the record is lost, the pinned weights are not
    assert [_values("pytorch", held_like(held, k)[0]) for k in (a, b)] == [[value[k]] * 6 for k in (a, b)]

    inactive = TorchExpertStore(ExpertResidency(4), torch.device("cpu"), held_like(held, a), host_compute_max_tokens=0,
                                ram_pool=HostRamPool())
    assert inactive.host_expert("L0", 1, lambda e: ("named", e)) == ("named", 1)


def _full_disk(*_a, **_k):
    raise OSError("No space left on device")


def held_like(held, key):
    return tuple(held[f"{key[0]}.{key[1]}.{r}"] for r in "gud")


def test_should_lookahead_prices_the_files_as_soon_as_one_expert_is_in_them():
    from neurobrix.triton.expert_store import NBXExpertStore
    kinds = [NBXExpertStore]
    if _has_torch_branch():
        from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
        kinds.append(TorchExpertStore)
    for kind in kinds:
        for pinned, from_ssd in ((3, True), (8, False)):
            seen = []
            gate = SimpleNamespace(should_prefetch=lambda la, from_ssd: (seen.append(from_ssd), True)[1])
            s = object.__new__(kind)
            s.in_place, s._stream, s.hosts = False, object(), {"L1": None}
            s.host_homes = expert_host_homes({"L0": 4, "L1": 4}, 1, pinned)
            s.residency = SimpleNamespace(gate=gate, n_slots=4, prefetch_skipped={})
            assert s.should_lookahead("L1", {("L0", 0)}) and seen == [from_ssd], (kind, pinned)


def _card_tensor(torch):
    """CPU tensors that say they are on a card: `_predict_torch_lookahead` refuses a router left on the host."""
    class OnCard(torch.Tensor):
        device = property(lambda self: torch.device("cuda", 0))
    return lambda values: torch.tensor(values).as_subclass(OnCard)


def test_predict_torch_lookahead_applies_residual_norm_layout_and_bias():
    if not _has_torch_branch():
        pytest.skip("the PyTorch branch is not installed")
    import torch
    from neurobrix.pytorch.core.runtime.graph.expert_store import _predict_torch_lookahead
    on_card = _card_tensor(torch)

    def predict(router, out, residual=((0.0, 0.0),), norm=None, bias=None, top_k=1, card=True, scale=1.0, eps=1e-6,
                choice=None, without=(), transposed=False):
        arena, slots = [], {}
        if len(out) > 1 and residual == ((0.0, 0.0),):
            residual = [[0.0, 0.0]] * len(out)
        for name, v in (("router", router), ("res", residual), ("norm", norm), ("bias", bias)):
            if v is not None and name not in without:
                slots[name] = len(arena)
                arena.append(on_card(v) if card or name != "router" else torch.tensor(v))
        tgt = SimpleNamespace(router_tid="router", residual_tid="res", norm_tid="norm" if norm is not None else None,
                              bias_tid="bias" if bias is not None else None, top_k=top_k, target_layer="L1",
                              residual_scale=scale, norm_eps=eps if norm is not None else None, choice_routing=choice,
                              router_transposed=transposed)
        return _predict_torch_lookahead(slots, arena, tgt, on_card(out))

    eye = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.6]]                          # [E=3, H=2]
    turned = [list(c) for c in zip(*eye)]                               # [H=2, E=3]
    for router, tr in ((eye, False), (turned, True)):
        assert predict(router, [[3.0, 0.0]], transposed=tr) == [0]
        assert predict(router, [[0.0, 3.0]], transposed=tr) == [1]
        assert predict(router, [[3.0, 0.0], [0.0, 3.0]], transposed=tr) == [0, 1]      # every token's experts, once each
        assert predict(router, [[3.0, 0.0]], residual=[[0.0, 9.0]], transposed=tr) == [1]          # block output = residual + output
        for name in ("res", "norm", "bias"):                        # an input the graph declares is missing: no guess
            assert predict(router, [[3.0, 0.0]], norm=[1.0, 1.0], bias=[0.0] * 3, without=(name,), transposed=tr) == []
        # the norm's own epsilon: a large one keeps a small output small beside the bias
        assert predict(router, [[0.1, 0.0]], norm=[1.0, 1.0], bias=[0.0, 0.5, 0.0], transposed=tr) == [0]
        assert predict(router, [[0.1, 0.0]], norm=[1.0, 1.0], bias=[0.0, 0.5, 0.0], eps=1.0, transposed=tr) == [1]
        # the target's own choice routing: the bias is added to the sigmoid's score, not to the logit
        sigmoid = {"score_func": "sigmoid", "n_group": 1, "topk_group": 1, "routed_scaling_factor": 1.0}
        assert predict(router, [[9.0, 0.0]], bias=[0.0, 0.6, 0.0], transposed=tr) == [0]
        assert predict(router, [[9.0, 0.0]], bias=[0.0, 0.6, 0.0], choice=sigmoid, transposed=tr) == [1]
        assert predict(router, [[3.0, 0.0]], residual=[[[0.0, 2.0]]], transposed=tr) == [0]        # the graph's own leading axis
        assert predict(router, [[3.0, 0.0]], residual=[[[0.0, 2.0]]], scale=0.1, transposed=tr) == [1]
        assert predict(router, [[3.0, 1.0]], norm=[0.1, 5.0], transposed=tr) == [1]                # the norm's weight
        assert predict(router, [[3.0, 0.0]], bias=[0.0, 0.0, 9.0], transposed=tr) == [2]
        # RMSNorm scales a large output down to the bias's scale: without it, expert 0 wins by 300 to 60
        assert predict(router, [[300.0, 0.0]], norm=[1.0, 1.0], bias=[0.0, 60.0, 0.0], transposed=tr) == [1]
        assert predict(router, [[3.0, 0.0]], top_k=9, transposed=tr) == [0, 1, 2]
        assert predict(router, [[3.0, 0.0]], card=False, transposed=tr) == []          # a router on the host is never evaluated
    assert predict([[1.0, 0.0, 0.0]] * 5, [[3.0, 0.0]]) == []           # neither layout fits the hidden width


# --- the reads ahead: SSD -> RAM on the pool's reader thread, RAM -> card without the engine thread waiting ---

READER = "nbx-expert-ssd"


def _readers():
    return [t for t in threading.enumerate() if t.name.startswith(READER)]


def _reads_over(pool):
    """Wait for every read under way (what a decode does by computing its next layers)."""
    for future, _index in list(pool._fills.values()):
        future.exception()


class _HeldHost(_Host):
    """A host whose reader thread waits for `go` before each read, and whose reads say which thread made them."""

    def __init__(self, *a, **k):
        self.go, self.by, self.kernel = threading.Event(), [], []
        super().__init__(*a, **k)
        self.pool._read_ahead = lambda views: self.kernel.append((threading.current_thread().name, views[0]))

    def _fill(self, slot, views):
        name = threading.current_thread().name
        self.by.append((name.startswith(READER), views[0]))
        if name.startswith(READER):
            assert self.go.wait(20)
        super()._fill(slot, views)

    def ahead(self, key, protect=()):
        return self.pool.prefetch_to_ram(*key, score_fn=lambda k: self.score.get(k, 0.0), protect=protect)

    @property
    def engine_reads(self):
        return [v for reader, v in self.by if not reader]


@pytest.fixture
def held_host():
    made = []

    def make(*a, **k):
        made.append(_HeldHost(*a, **k))
        return made[-1]
    yield make
    for h in made:
        h.go.set()
        h.pool.close()
    assert not _readers()


def test_a_read_ahead_fills_a_pinned_place_without_the_engine_thread(held_host):
    h = held_host({"L0": 4}, 2)
    (a, b), (x, y) = _pinned(h), _filed(h)
    h.score = {b: 1.0}
    memory = {id(p) for p in h.slots.values()}
    assert not _readers()                                       # no thread before the first read ahead
    assert h.ahead(x) and h.ahead(x)                            # returns while the read is held; asked once
    assert h.pool.filling(*x) and not h.pool.holds(*x) and not h.pool.holds(*a) and len(_readers()) == 1
    h.go.set()
    _reads_over(h.pool)
    assert h.pool.holds(*x) and not h.pool.filling(*x) and h.engine_reads == []
    got = h.get(*x)
    assert got == h.files[x] and id(got) in memory and {id(p) for p in h.slots.values()} == memory
    assert (h.pool.async_ssd_reads, h.pool.sync_ssd_reads, h.pool.ram_hits) == (1, 0, 1)
    assert h.kernel == [(_readers()[0].name, h.files[x][0])] and h.released == h.files[x]
    assert h.ahead(x) and h.by == [(True, h.files[x][0])]       # already in RAM: nothing to read
    h.get(*y)
    assert h.engine_reads == h.files[y] and h.pool.sync_ssd_reads == 1     # nobody predicted it
    assert h.pool.async_ssd_reads == h.pool.sync_ssd_reads == 1


def test_a_call_waits_for_the_read_under_way_and_never_reads_twice(held_host):
    h = held_host({"L0": 4}, 2)
    x = _filed(h)[0]
    h.ahead(x)
    timer = threading.Timer(0.05, h.go.set)
    timer.start()
    assert h.get(*x) == h.files[x]
    timer.join()
    assert h.by == [(True, h.files[x][0])]
    assert (h.pool.waited_on_prefetch, h.pool.async_ssd_reads, h.pool.sync_ssd_reads, h.pool.ram_hits) == (1, 1, 0, 0)


def test_a_place_read_ahead_is_kept_until_its_copy_to_the_card(held_host):
    h = held_host({"L0": 5}, 2)
    (a, b), (x, y, z) = _pinned(h), _filed(h)
    h.score = {a: 1.0, b: 2.0}
    h.ahead(x)
    assert not h.ahead(y, protect={b}) and h.pool.holds(*b)     # x's place is being written, b is routed now
    h.go.set()
    _reads_over(h.pool)
    assert not h.ahead(y, protect={b}) and h.pool.holds(*x)     # x is in RAM, not copied yet
    finished = []
    h.get(*x)
    h.pool.guard(*x, lambda: bool(finished))
    assert not h.ahead(y, protect={b}) and h.pool.holds(*x)     # its copy to the card reads the place
    finished.append(1)
    assert h.ahead(y, protect={b}) and not h.pool.holds(*x)
    _reads_over(h.pool)
    h.pool.let_go(*y)                                           # no copy will follow
    assert h.ahead(z, protect={b}) and not h.pool.holds(*y)


def test_a_call_takes_a_promised_place_before_it_reads_outside_the_places(held_host):
    h = held_host({"L0": 5}, 1)
    x, y, z = _filed(h)[:3]
    h.ahead(x)
    timer = threading.Timer(0.05, h.go.set)
    timer.start()
    assert h.get(*y) == h.files[y]                              # the only place was being filled with x
    timer.join()
    assert h.pool.file_serves == 0 and h.pool.holds(*y)
    assert (h.pool.waited_on_slot, h.pool.waited_on_prefetch, h.pool.sync_ssd_reads) == (1, 0, 1)
    h.ahead(x)
    _reads_over(h.pool)
    h.get(*z)                                                   # x is promised, and a call goes first
    assert h.pool.file_serves == 0 and h.pool.holds(*z) and not h.pool.holds(*x)


def test_a_pool_without_a_place_has_no_thread_and_no_lock():
    pool = HostRamPool()
    assert not pool.prefetch_to_ram("L0", 0, score_fn=lambda k: 0.0)
    assert not _readers() and pool._reader is None and not isinstance(pool._lock, type(threading.Lock()))
    pool.close()
    for branch, mod in _pool_builders():
        for pinned, unified in ((3 * 36, True), (None, False), (8 * 36, False), (0, False)):    # Metal, all in RAM twice, K == 0
            idle = _built(branch, mod, pinned, unified=unified)[0]
            assert idle.capacity == 0 and not idle.prefetch_to_ram("L0", 0, score_fn=lambda k: 0.0), branch
            assert not _readers() and idle._reader is None and not isinstance(idle._lock, type(threading.Lock()))


def test_restore_waits_for_the_reads_under_way_and_ends_the_thread(held_host):
    h = held_host({"L0": 4}, 2)
    x, y = _filed(h)
    for _request in range(2):
        h.go.clear()
        h.ahead(x)
        h.ahead(y)
        timer = threading.Timer(0.05, h.go.set)
        timer.start()
        h.pool.restore()
        timer.join()
        assert not _readers() and h.pool._fills == {}
        assert h.slots == {key: h.files[key] for key in h.slots} and all(h.pool.holds(*key) for key in h.slots)


def test_wait_inflight_returns_once_no_place_is_written_any_more(held_host):
    h = held_host({"L0": 4}, 2)
    x, y = _filed(h)
    h.pool.wait_inflight()                                      # nothing under way: at once
    h.ahead(x)
    h.ahead(y)
    timer = threading.Timer(0.05, h.go.set)
    timer.start()
    h.pool.wait_inflight()
    assert h.pool.holds(*x) and h.pool.holds(*y) and h.pool.async_ssd_reads == 2
    timer.join()


def test_a_read_ahead_that_failed_is_told_once_and_the_places_come_back(held_host):
    h = held_host({"L0": 4}, 2)
    x, y = _filed(h)
    h.go.set()
    real = h.pool._fill

    def broken(slot, views):
        if threading.current_thread().name.startswith(READER):
            raise OSError("read")
        real(slot, views)
    h.pool._fill = broken
    h.ahead(x)
    _reads_over(h.pool)
    assert not h.pool.holds(*x)
    with pytest.raises(OSError, match="read"):
        h.get(*x)
    assert h.get(*x) == h.files[x]                              # told once; the next call reads it itself
    h.ahead(y)
    h.pool.close()
    with pytest.raises(OSError, match="read"):
        h.pool.restore()
    assert h.slots == {key: h.files[key] for key in h.slots}
    h.pool.restore()


def _chained_stores(monkeypatch, h, n_slots=8):
    """Both branches' stores on `h`, their copy to the card replaced by one that records what it read."""
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from neurobrix.triton.expert_store import NBXExpertStore

    def refuse(e):
        raise AssertionError("a routed expert was read by weight name")

    def ready(s, copied):
        s.residency = ExpertResidency(n_slots, gate=LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0,
                                                                  storage_read_gbps=4.0, min_samples=2))
        s.ram_pool, s.host_homes = h.pool, h.homes
        s.hosts = {la: refuse for la in h.homes}
        for la in h.homes:                      # the decode's layer order, which `prefetch_next` predicts from
            s.residency.assign(la, [])
        return s, copied

    def triton():
        copied = []

        def copy(self, layer, experts, read, protect=()):
            for e in self.residency.reserve(layer, experts, protect):
                copied.append((layer, e, read(e)[0]))
                self._inflight[(layer, e)] = "event"
            return len(experts)
        monkeypatch.setattr(ExpertSlotStore, "__init__", lambda self, *a, **k: None)
        monkeypatch.setattr(ExpertSlotStore, "prefetch", copy)
        monkeypatch.setattr(ExpertSlotStore, "release", lambda self: None)
        s = NBXExpertStore(None, 0, tuple(SimpleNamespace(nbx_dtype="float16") for _ in range(3)), ram_pool=h.pool)
        s.in_place, s._inflight, s._stream = False, {}, 0
        return ready(s, copied)

    def pytorch():
        from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
        copied = []
        s = store = object.__new__(TorchExpertStore)
        store.trace = None
        s._stream, s.device, s._inflight, s.slots = SimpleNamespace(synchronize=lambda: None), None, {}, []

        def copy(layer, experts, host, protect):
            for e in s.residency.reserve(layer, experts, protect):
                copied.append((layer, e, s.host_expert(layer, e, host, protect)[0]))
                s.host_read(layer, e, lambda: False)
            return len(experts)
        s.prefetch = copy
        return ready(s, copied)
    yield "triton", triton
    if _has_torch_branch():
        yield "pytorch", pytorch


def _chain(monkeypatch, held_host, layers, k, **kw):
    """(branch, host, store, copies made) for each branch, a fresh host each."""
    branches = ["triton"] + (["pytorch"] if _has_torch_branch() else [])
    for i, branch in enumerate(branches):
        h = held_host(layers, k)
        s, copied = dict(_chained_stores(monkeypatch, h, **kw))[branch]()
        yield branch, h, s, copied


def _begun(h, n):
    """The reader thread has begun its `n`-th read."""
    over = time.monotonic() + 20
    while sum(reader for reader, _v in h.by) < n:
        assert time.monotonic() < over
        time.sleep(0.001)


def test_a_read_no_call_wants_any_more_is_not_made_and_its_place_comes_back(held_host):
    h = held_host({"L0": 6}, 3)
    x, y, z = _filed(h)
    h.ahead(x)
    _begun(h, 1)
    h.ahead(y)
    h.ahead(z)
    for key in (x, y):
        h.pool.overtake(*key)                                   # x is being read, y is still in the queue
    h.go.set()
    _reads_over(h.pool)
    assert h.pool.holds(*x) and h.pool.holds(*z) and not h.pool.holds(*y) and not h.pool.filling(*y)
    assert h.by == [(True, h.files[x][0]), (True, h.files[z][0])]
    assert [v for _t, v in h.kernel] == [h.files[x][0], h.files[z][0]]                  # nor is the kernel asked
    assert (h.pool.overtaken, h.pool.async_ssd_reads, h.pool._overtaken) == (1, 2, set())
    free = [slot for slot in h.pool._slots if slot.owner is None]
    assert len(free) == 1 and free[0].filling is None and not free[0].promised
    assert h.get(*y) == h.files[y] and h.pool.sync_ssd_reads == 1 and h.pool.evictions == 3     # takes the free place
    h.pool.restore()
    assert h.slots == {key: h.files[key] for key in h.slots}


def test_restore_refills_the_place_of_a_read_that_was_not_made(held_host):
    h = held_host({"L0": 4}, 2)
    x, y = _filed(h)
    h.ahead(x)
    _begun(h, 1)
    h.ahead(y)
    h.pool.overtake(*y)
    timer = threading.Timer(0.05, h.go.set)
    timer.start()
    h.pool.restore()
    timer.join()
    assert h.pool.overtaken == 1 and h.pool._fills == {} and not _readers()
    assert h.slots == {key: h.files[key] for key in h.slots} and all(h.pool.holds(*key) for key in h.slots)


def test_a_read_a_call_waits_for_or_that_is_predicted_again_is_always_made(held_host):
    h = held_host({"L0": 6}, 3)
    x, y, z = _filed(h)
    h.ahead(x)
    _begun(h, 1)
    h.ahead(y)
    h.ahead(z)
    h.pool.overtake(*y)
    h.pool.overtake(*z)
    assert h.ahead(z) and h.pool._slots[h.pool._fills[z][1]].promised                   # predicted again
    timer = threading.Timer(0.05, h.go.set)
    timer.start()
    assert h.get(*y) == h.files[y]                              # a call wants it after all
    timer.join()
    _reads_over(h.pool)
    assert h.pool.holds(*z) and h.engine_reads == [] and h.pool.overtaken == 0
    assert (h.pool.waited_on_prefetch, h.pool.async_ssd_reads, h.pool.sync_ssd_reads) == (1, 3, 0)


def test_a_failed_read_is_still_told_when_its_call_routed_other_experts(held_host):
    h = held_host({"L0": 4}, 2)
    x = _filed(h)[0]

    def broken(views):
        raise OSError("read")
    h.pool._read_ahead = broken
    h.ahead(x)
    _reads_over(h.pool)
    h.pool.overtake(*x)
    assert h.pool._overtaken == set()
    with pytest.raises(OSError, match="read"):
        h.pool.restore()


def test_a_reached_layer_drops_the_reads_of_the_experts_it_did_not_route(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 6, "L1": 6}, 6):
        x, y, z = [key for key in _filed(h) if key[0] == "L1"][:3]
        assert s.send_ahead("L1", [x[1], y[1], z[1]], set()) == 0
        _begun(h, 1)
        if branch == "triton":
            s.on_routed("L1", [z[1]], None)
        else:
            s.prefetch_lookahead("L1", [z[1]], [])
        h.go.set()
        _reads_over(h.pool)
        assert h.pool.holds(*z), branch         # the routed one is read before any call waits for it
        assert h.get(*z) == h.files[z] and h.pool.sync_ssd_reads == 0
        assert h.pool.overtaken == 1 and not h.pool.holds(*y) and h.pool.holds(*x) and h.engine_reads == []


def test_a_predicted_expert_goes_from_the_files_to_the_card_without_the_engine_thread(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4, "L2": 4}, 4):
        in_ram = ("L1", 0)
        h.homes["L1"][0] == PINNED or h.get(*in_ram)
        reads = h.pool.sync_ssd_reads
        x, y = [key for key in _filed(h) if key[0] == "L2" and key != in_ram][:2]
        assert s.prefetch_lookahead("L0", [], [("L1", [0]), ("L2", [x[1], y[1]])]) == 1, branch
        assert [c[:2] for c in copied] == [in_ram]              # in RAM: copied now; in the files: read ahead
        assert s._pending_h2d == (x, y) and h.pool.filling(*x) and h.pool.filling(*y)
        assert s.prefetch_next("L0", []) == 0 and s.prefetch_lookahead("L0", [], []) == 0   # still read: no wait
        h.go.set()
        _reads_over(h.pool)
        assert s.prefetch_lookahead("L0", [], []) == 2, branch
        assert copied[1:] == [(*x, h.files[x][0]), (*y, h.files[y][0])] and s._pending_h2d == ()
        assert s.residency.slot_of(*x) is not None and s.residency.slot_of(*y) is not None
        assert h.pool.sync_ssd_reads == reads and h.pool.async_ssd_reads == 2 and h.pool.file_serves == 0
        assert s.prefetch_lookahead("L0", [], []) == 0 and len(copied) == 3                  # once only


def test_prefetch_next_reads_ahead_and_drains_too(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4}, 2):
        x = next(key for key in _filed(h) if key[0] == "L1")
        s.residency.plan_prefetch = lambda layer, protect: [x[1]] if not s._pending_h2d and not copied else []
        s.residency.gate = None
        assert s.prefetch_next("L0", []) == 0 and s._pending_h2d == (x,), branch
        h.go.set()
        _reads_over(h.pool)
        assert s.prefetch_next("L0", []) == 1 and copied == [(*x, h.files[x][0])] and h.engine_reads == []


def test_the_copy_that_follows_a_read_ahead_never_evicts_a_routed_expert(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4}, 2, n_slots=2):
        x = next(key for key in _filed(h) if key[0] == "L1")
        s.residency.assign("L0", [0, 1])
        assert s.send_ahead("L1", [x[1]], {("L0", 0)}) == 0
        h.go.set()
        _reads_over(h.pool)
        both = {("L0", 0), ("L0", 1)}
        assert s.drain_ahead(both) == 0 and copied == [], branch            # the card has no place but the routed ones
        assert all(s.residency.slot_of(*key) is not None for key in both) and s._pending_h2d == ()
        assert not h.pool._slots[h.pool._owner[x]].promised                 # and its host place can be reused
        assert s.send_ahead("L1", [x[1]], {("L0", 0)}) == 1                 # in RAM now: copied at once
        assert s.residency.slot_of("L0", 0) is not None and s.residency.slot_of(*x) is not None


def test_a_prediction_with_no_host_place_is_asked_again(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4}, 1):
        (home,), x = _pinned(h), next(key for key in _filed(h) if key[0] == "L1")
        assert s.send_ahead("L1", [x[1]], {home}) == 0 and not h.pool.filling(*x), branch
        assert s._pending_h2d == (x,) and h.pool.holds(*home)               # the only place holds a routed expert
        assert s.drain_ahead(set()) == 0 and h.pool.filling(*x)
        h.go.set()
        _reads_over(h.pool)
        assert s.drain_ahead(set()) == 1 and h.pool.file_serves == h.pool.sync_ssd_reads == 0


def test_the_pending_experts_of_a_reached_layer_belong_to_its_call(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4}, 2):
        x = next(key for key in _filed(h) if key[0] == "L1")
        s.residency.plan_prefetch = lambda layer, protect: []
        reached = [lambda: s.on_routed("L1", [0], None)] if branch == "triton" else [
            lambda: s.prefetch_lookahead("L1", [0], []), lambda: s.prefetch_next("L1", [0])]
        for call in reached:
            assert s.send_ahead("L1", [x[1]], set()) == 0 and s._pending_h2d == (x,)
            call()
            assert s._pending_h2d == () and copied == [], branch
            assert not any(slot.promised for slot in h.pool._slots)


def test_settle_and_release_end_the_reads_ahead(monkeypatch, held_host):
    for branch, h, s, copied in _chain(monkeypatch, held_host, {"L0": 4, "L1": 4}, 2):
        x = next(key for key in _filed(h) if key[0] == "L1")
        for end in ([s.settle] if branch == "triton" else []) + [s._free]:
            h.go.clear()
            s.hosts = {la: None for la in h.homes}
            s.prefetch_lookahead("L0", [], [("L1", [x[1]])])
            assert _readers() and s._pending_h2d == (x,)
            timer = threading.Timer(0.05, h.go.set)
            timer.start()
            if branch == "pytorch":
                import torch
                monkeypatch.setattr(torch.cuda, "current_stream",
                                    lambda device: SimpleNamespace(wait_stream=lambda stream: None))
            end()
            timer.join()
            assert not _readers() and s._pending_h2d == () and not h.pool._fills, (branch, end)
            h.pool.restore()
        assert h.slots == {key: h.files[key] for key in h.slots} and copied == []


def test_each_branch_converts_on_the_reader_thread_into_the_pinned_place():
    for branch, mod in _pool_builders():
        pool, homes, value, held, freed = _built(branch, mod, 3 * 36)
        x = next(key for key in value if homes[key[0]][key[1]] == FILE)
        places = {id(t) for t in held.values()}
        if branch == "pytorch":                                 # a weight that asks for a gradient refuses the write
            for t in held.values():                             # unless the reader thread is under `no_grad` itself
                t.requires_grad_(True)
        assert pool.prefetch_to_ram(*x, score_fn=lambda k: 0.0)
        _reads_over(pool)
        got = pool.get(*x, score_fn=lambda k: 0.0)
        assert all(id(t) in places for t in got) and pool.sync_ssd_reads == 0, branch
        assert [_values(branch, t.detach() if branch == "pytorch" else t) for t in got] == [[value[x]] * 6] * 3
        assert [name.startswith(READER) for name, _t in pool.asked] == [True] * 3 and len(freed) == 3
        pool.restore()
        assert not _readers()


def test_a_fill_imports_nothing(monkeypatch):
    """An import inside it would take the interpreter from the engine thread once for each expert."""
    import builtins
    for branch, mod in _pool_builders():
        pool, homes, value, held, freed = _built(branch, mod, 3 * 36)
        x = next(key for key in value if homes[key[0]][key[1]] == FILE)
        slot, views = pool._slots[0].payload, pool._views_of(x)
        pool._fill(slot, views)                                 # what the library itself loads at its first call
        asked, real = [], builtins.__import__
        with monkeypatch.context() as m:
            m.setattr(builtins, "__import__", lambda name, scope=None, *a, **k: (
                asked.append(name) if (scope or {}).get("__name__") == mod.__name__ else None, real(name, scope, *a, **k))[1])
            pool._fill(slot, views)
        assert asked == [], branch


def test_the_reader_thread_writes_places_loaded_in_inference_mode():
    """The loader's weights are inference tensors: a thread outside that mode is refused by torch."""
    if not _has_torch_branch():
        pytest.skip("the PyTorch branch is not installed")
    import torch
    mod = dict(_pool_builders())["pytorch"]
    with torch.inference_mode():
        pool, homes, value, _held, _freed = _built("pytorch", mod, 72)
        assert all(t.is_inference() for slot in pool._slots for t in slot.payload)
        key = next((k, e) for k in homes for e in homes[k] if homes[k][e] != PINNED)
        assert pool.prefetch_to_ram(*key, score_fn=lambda _k: 0.0)
        got = pool.get(*key, score_fn=lambda _k: 0.0)
        assert all(_values("pytorch", t) == [value[key]] * 6 for t in got)
        pool.restore()


@pytest.mark.parametrize("width, reader", [(3, 1), (16, 4), (40, 4)])
def test_the_reader_thread_converts_on_a_few_threads_and_the_engine_keeps_its_own(width, reader):
    """The engine thread computes the experts off the card on the host's cores: a reader converting with a team of the
    same width slowed the whole answer (granite, 96 MB of pinned experts: 32 s against 21 s)."""
    if not _has_torch_branch():
        pytest.skip("the PyTorch branch is not installed")
    import threading
    import torch
    mod = dict(_pool_builders())["pytorch"]
    before, seen, later = torch.get_num_threads(), [], []
    torch.set_num_threads(width)
    try:
        pool, homes, value, _held, _freed = _built("pytorch", mod, 72)
        fill = pool._fill

        def noted(slot, views):
            fill(slot, views)
            seen.append((threading.current_thread().name.split("_")[0], torch.get_num_threads()))
        pool._fill = noted
        filed = [(k, e) for k in homes for e in homes[k] if homes[k][e] != PINNED]
        for turn in range(2):               # `restore` ends the reader: the next one is set up as well
            for key in filed[:2]:
                assert pool.prefetch_to_ram(*key, score_fn=lambda _k: 0.0)
                got = pool.get(*key, score_fn=lambda _k: 0.0)
                assert all(_values("pytorch", t) == [value[key]] * 6 for t in got)
            assert torch.get_num_threads() == width
            other = threading.Thread(target=lambda: later.append(torch.get_num_threads()))
            other.start()
            other.join()
            assert [n for name, n in seen if name == "nbx-expert-ssd"] == [reader, reader] * (turn + 1)
            pool.restore()
        assert later == [width, width]
    finally:
        torch.set_num_threads(before)


def test_a_reader_setup_that_fails_is_told_by_the_get_and_tried_again():
    h, calls = _Host({"L0": 4, "L1": 4}, 3), []

    def setup():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no thread")
    h.pool._reader_setup = setup
    a, b = _filed(h)[:2]
    assert h.pool.prefetch_to_ram(*a, score_fn=lambda _k: 0.0)
    with pytest.raises(RuntimeError, match="no thread"):
        h.get(*a)
    for key in (a, b):
        assert h.pool.prefetch_to_ram(*key, score_fn=lambda _k: 0.0)
        assert h.get(*key) == h.files[key]
    assert len(calls) == 2
    h.pool.restore()


def _engine_share(start, over):
    """The share of the time from `start()` to `over()` in which this thread kept running Python: every pause of more
    than a millisecond (another thread kept the interpreter) is taken off."""
    t0 = last = time.perf_counter()
    start()
    lost = 0.0
    while not over():
        now = time.perf_counter()
        lost += now - last if now - last > 1e-3 else 0.0
        last = now
    end = time.perf_counter()
    lost += end - last if end - last > 1e-3 else 0.0
    return 1.0 - lost / (end - t0), end - t0


def test_the_engine_thread_keeps_running_while_an_expert_is_converted_behind_it():
    """BF16 files into FP16 places, 12 MiB an expert, through each branch's own conversion."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as keeper:       # the meter sees a thread that keeps the interpreter
        held = []
        share, _s = _engine_share(lambda: held.append(keeper.submit(sum, range(20_000_000))), lambda: held[0].done())
        assert share < 0.3, share
    for branch, mod in _pool_builders():
        shares = []
        for _attempt in range(4):               # a busy machine pauses a thread too: one quiet run is the proof
            pool, homes, _value, _held, _freed = _built(branch, mod, 144, shape=(1024, 2048))
            filed = [(k, e) for k in homes for e in homes[k] if homes[k][e] != PINNED]
            assert pool.capacity == len(filed) == 4
            share, seconds = _engine_share(
                lambda: [pool.prefetch_to_ram(*key, score_fn=lambda _k: 0.0) for key in filed],
                lambda: pool.async_ssd_reads == 4)
            assert pool.sync_ssd_reads == 0 and all(pool.holds(*key) for key in filed)
            pool.close()
            shares.append((round(share, 3), round(seconds, 4)))
            if share > 0.6:
                break
        print(branch, "engine share, seconds of conversion:", shares)
        assert shares[-1][0] > 0.6, (branch, shares)


def test_the_kernel_is_asked_for_exactly_the_bytes_of_the_span(tmp_path, monkeypatch):
    from neurobrix.core.runtime import expert_files

    class Maps:
        pass
    spans = []
    for name in ("a", "b"):
        shard = tmp_path / name
        shard.write_bytes(bytes(64))
        spans += [expert_files.ExpertFileSpan(str(shard), offset, 24, "BF16", (3, 4)) for offset in (16, 40)]
    asked, opened, closed = [], [], []
    real_open, real_close = os.open, os.close
    monkeypatch.setattr(expert_files.os, "posix_fadvise", lambda fd, *a: asked.append((fd, *a)), raising=False)
    monkeypatch.setattr(expert_files.os, "POSIX_FADV_WILLNEED", 3, raising=False)
    monkeypatch.setattr(expert_files.os, "open", lambda path, *a: opened.append((path, real_open(path, *a))) or opened[-1][1])
    monkeypatch.setattr(expert_files.os, "close", lambda fd: closed.append(fd) or real_close(fd))
    views, maps = [object() for _ in spans], Maps()
    ask = expert_files.read_ahead_of({id(v): s for v, s in zip(views, spans)}, maps)
    for _again in range(2):
        for view in views:
            ask(view)
    with pytest.raises(KeyError):
        ask(object())
    fds = dict(opened)
    assert len(opened) == 2 and closed == []                    # one descriptor for each shard, whatever is asked
    assert asked == 2 * [(fds[s.shard], s.offset, 24, 3) for s in spans]
    del maps
    gc.collect()
    assert sorted(closed) == sorted(fds.values())               # closed with the shard maps
    monkeypatch.delattr(expert_files.os, "posix_fadvise")
    maps = Maps()
    expert_files.read_ahead_of({id(views[0]): spans[0]}, maps)(views[0])     # macOS and Windows have none
    assert len(opened) == 2 and len(asked) == 8


def _softmax_after_topk_dag(tokens, n_experts=4, top_k=2, hidden=8, ffn=6):
    """One routed layer whose softmax follows its top-k over stacked experts, built at `tokens`, its token axis a symbol."""
    tok, routed = {"symbol": "s0", "trace_value": tokens}, tokens * top_k
    tensors, ops, order = {}, {}, []

    def tensor(tid, shape, dims=None, **extra):
        tensors[tid] = {"tensor_id": tid, "shape": list(shape), "dtype": "float32", "device": "cpu", **extra}
        if dims is not None:
            tensors[tid].update(symbolic_shape={"dims": dims}, dynamic_dims=[0])

    def op(uid, kind, ins, outs, *scalars, **attrs):
        for tid, shape in outs.items():
            tensor(tid, shape)
        ops[uid] = {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": list(outs),
                    "output_shapes": [list(s) for s in outs.values()],
                    "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]
                                   + [{"type": "scalar", "value": v} for v in scalars], "kwargs": {}, **attrs}}
        order.append(uid)

    w_in, w_out = "param::block.0.ffn.expert.ffn_gate_up", "param::block.0.ffn.expert.down"
    tensor("input::hidden", [tokens, hidden], [tok, hidden], is_input=True, input_name="hidden")
    tensor("input::router", [tokens, n_experts], [tok, n_experts], is_input=True, input_name="router")
    tensor(w_in, [n_experts, 2 * ffn, hidden], is_parameter=True, weight_name=w_in[7:])
    tensor(w_out, [n_experts, hidden, ffn], is_parameter=True, weight_name=w_out[7:])
    op("relu", "aten::relu", ["input::router"], {"logits": [tokens, n_experts]})
    tensors["logits"].update(symbolic_shape={"dims": [tok, n_experts]}, dynamic_dims=[0])
    op("topk", "aten::topk", ["logits"], {"scores": [tokens, top_k], "chosen": [tokens, top_k]}, top_k, -1, True, True)
    op("softmax", "aten::_softmax", ["scores"], {"gates": [tokens, top_k]}, -1, False)
    op("flat", "aten::view", ["chosen"], {"rows": [routed]}, routed)
    op("gather", "aten::index", ["input::hidden", "rows"], {"taken": [routed, hidden]})
    op("in.select", "aten::select", [w_in], {"wi": [2 * ffn, hidden]}, 0, 0)
    op("in.t", "aten::t", ["wi"], {"wi_t": [hidden, 2 * ffn]})
    op("in.mm", "aten::mm", ["taken", "wi_t"], {"projected": [routed, 2 * ffn]})
    op("halves", "aten::split", ["projected"], {"gate": [routed, ffn], "up": [routed, ffn]}, ffn, -1)
    op("act", "aten::silu", ["gate"], {"gate_a": [routed, ffn]})
    op("glu", "aten::mul", ["gate_a", "up"], {"inner": [routed, ffn]})
    op("out.select", "aten::select", [w_out], {"wo": [hidden, ffn]}, 0, 0)
    op("out.t", "aten::t", ["wo"], {"wo_t": [ffn, hidden]})
    op("out.mm", "aten::mm", ["inner", "wo_t"], {"expert_out": [routed, hidden]})
    op("weigh", "aten::mul", ["expert_out", "gates"], {"weighted": [routed, hidden]})
    op("zeros", "aten::zeros", [], {"seed": [tokens, hidden]})
    op("join", "aten::index_add", ["seed", "rows", "weighted"], {"moe_out": [tokens, hidden]})
    return {"component_name": "m", "format": "tensor_dag", "torch_dtype": "float32", "tensors": tensors, "ops": ops,
            "execution_order": order, "input_tensor_ids": ["input::hidden", "input::router"], "output_tensor_ids": ["moe_out"]}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("tokens", [5, 1, 11])
def test_a_graph_cut_between_the_softmax_and_the_fused_experts_runs_a_length_it_was_not_built_at(branch, tokens):
    from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
    from neurobrix.core.runtime.input_extents import refuse_other_extents
    from tests.unit.runtime.test_moe_grouped_mm_581_and_gelu import _MOE_TOKENS
    if importlib.util.find_spec(f"neurobrix.{branch}") is None:
        pytest.skip(f"the {branch} branch is not installed here")
    partition = pytest.importorskip(f"neurobrix.{branch}.prism.layer_partition")
    dag = _softmax_after_topk_dag(tokens=5)
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    order, tensors = dag["execution_order"], dag["tensors"]
    assert order == ["relu", "moe_softmax::topk", "moe_fused::topk"], order
    scores = "moe_softmax::topk::out_0"
    assert tensors[scores]["consumer_op_uids"] == ["moe_fused::topk"]
    assert tensors[scores]["dynamic_dims"] == [0]
    pieces = [partition.build_segment_graph(dag, partition.Segment(index=i, first_op=a, last_op=b, op_count=0))
              for i, (a, b) in enumerate([(order[0], order[1]), (order[2], order[2])])]
    assert f"input::{scores}" in pieces[1]["input_tensor_ids"]
    handed = {"hidden": SimpleNamespace(shape=(tokens, 8)), scores: SimpleNamespace(shape=(tokens, 4))}
    refuse_other_extents(pieces[1], handed)
    with pytest.raises(RuntimeError, match="axis 1"):           # the expert axis stays the number the graph declares
        refuse_other_extents(pieces[1], {**handed, scores: SimpleNamespace(shape=(tokens, 3))})


# --- Card #4295: const_fold closed-list resolution, exact upstream router resolution, graph-typed post_steps,
#     exhaustive skip counters, and LookaheadGate on emitted H2D copies + reset_request ---


def _triton_fake_tensor_cls(casts_log=None):
    """Pure-NumPy NBXTensor double for CPU unit tests (zero Torch, Red Line 2)."""
    import numpy as np

    _NP_DT = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float32,
        "float64": np.float64,
    }

    def _dt_name(dt):
        return getattr(dt, "name", str(dt)).replace("DType.", "")

    class _FakeNBXTensor:
        def __init__(self, arr, dtype="float32", kind="cuda", idx=0):
            name = _dt_name(dtype)
            self.arr = np.asarray(arr, dtype=_NP_DT.get(name, np.float32))
            self.shape = self.arr.shape
            self.ndim = self.arr.ndim
            self.device = SimpleNamespace(kind=kind, index=idx)
            self.nbx_dtype = name

        def __add__(self, other):
            rhs = other.arr if isinstance(other, _FakeNBXTensor) else other
            return _FakeNBXTensor(self.arr + rhs, self.nbx_dtype, self.device.kind, self.device.index)

        def __mul__(self, other):
            rhs = other.arr if isinstance(other, _FakeNBXTensor) else other
            return _FakeNBXTensor(self.arr * rhs, self.nbx_dtype, self.device.kind, self.device.index)

        def reshape(self, shape):
            return _FakeNBXTensor(self.arr.reshape(shape), self.nbx_dtype, self.device.kind, self.device.index)

        def to_device(self, idx):
            return _FakeNBXTensor(self.arr, self.nbx_dtype, "cuda", idx)

        def to(self, *, dtype):
            name = _dt_name(dtype)
            if casts_log is not None:
                casts_log.append(name)
            return _FakeNBXTensor(self.arr.astype(_NP_DT.get(name, np.float32)), name, self.device.kind, self.device.index)

    return _FakeNBXTensor


def _patch_triton_lookahead_ops(monkeypatch, FakeT):
    import numpy as np
    import nbxtensor as nt
    import nbxtensor.nn.functional as nbf
    from neurobrix.triton import moe as t_moe

    def fake_rms_norm(x, ns, weight=None, eps=None):
        a = x.arr
        inv = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + float(eps))
        y = a * inv
        if weight is not None:
            y = y * weight.arr
        return FakeT(y, x.nbx_dtype, x.device.kind, x.device.index)

    def fake_linear(x, w):
        return FakeT(x.arr @ w.arr.T, x.nbx_dtype, x.device.kind, x.device.index)

    def fake_matmul(x, w):
        return FakeT(x.arr @ w.arr, x.nbx_dtype, x.device.kind, x.device.index)

    def fake_topk(logits, k, dim=-1):
        idx = np.argsort(-logits.arr, axis=dim, kind="stable")[:, :k]
        return None, FakeT(idx, "float32", logits.device.kind, logits.device.index)

    monkeypatch.setattr(t_moe, "Tensor", FakeT)
    monkeypatch.setattr(nbf, "rms_norm", fake_rms_norm)
    monkeypatch.setattr(nbf, "linear", fake_linear)
    monkeypatch.setattr(nt, "matmul", fake_matmul)
    monkeypatch.setattr(nt, "topk", fake_topk)
    monkeypatch.setattr(t_moe, "host_values", lambda t: t.arr)


def test_const_fold_closed_list_resolves_frontiers_and_square_transpose_both_branches(monkeypatch):
    """(a) const_fold folding _to_copy (bf16->fp32) + transpose on router/bias/norm/scale, including E == H."""
    import numpy as np
    from neurobrix.core.optim.passes import const_fold
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    H = E = 4  # square E == H: shape alone cannot distinguish [E, H] from [H, E]
    tensors = {
        "act::b0_res": {"shape": [1, H], "dtype": "float32"},
        "act::b0_hs": {"shape": [1, H], "dtype": "float32"},
        "act::b0_out": {"shape": [1, H], "dtype": "float32"},
        "act::b0_xout": {"shape": [1, H], "dtype": "float32"},
        "act::b1_norm_out": {"shape": [1, H], "dtype": "float32"},
        "act::b1_logits": {"shape": [1, E], "dtype": "float32"},
        "act::b1_out": {"shape": [1, H], "dtype": "float32"},
        "act::b1_xout": {"shape": [1, H], "dtype": "float32"},
        "param::block.0.pre_ffn_norm.weight": {"shape": [H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.0.ffn.router.weight": {"shape": [E, H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.pre_ffn_norm.weight": {"shape": [H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.ffn.router.weight": {"shape": [E, H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.ffn.router.e_score_correction_bias": {"shape": [E], "dtype": "bfloat16", "is_parameter": True},
        # Folded frontier tensors
        "fold::b1_norm_fp32": {"shape": [H], "dtype": "float32"},
        "fold::b1_router_fp32": {"shape": [E, H], "dtype": "float32"},
        "fold::b1_router_t_fp32": {"shape": [H, E], "dtype": "float32"},
        "fold::b1_bias_fp32": {"shape": [E], "dtype": "float32"},
    }
    for b in (0, 1):
        for e in range(E):
            tensors[f"param::block.{b}.ffn.expert.{e}.up.weight"] = {"shape": [8, H], "dtype": "float16", "is_parameter": True}

    def op(kind, ins, out, **attrs):
        return {"op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out], "attributes": attrs}

    ops = {
        "moe_0": op(FUSED_OP, ["act::b0_hs"], "act::b0_out", top_k=2, num_experts=E, hidden_states_tid="act::b0_hs",
                    expert_gate_weight_ids=[f"param::block.0.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_0": op("aten::add", ["act::b0_res", "act::b0_out"], "act::b0_xout"),
        "norm_1": op("custom::rms_norm", ["act::b0_xout", "fold::b1_norm_fp32"], "act::b1_norm_out", epsilon=1e-6),
        "router_1": op("aten::matmul", ["act::b1_norm_out", "fold::b1_router_t_fp32"], "act::b1_logits"),
        "moe_1": op(FUSED_OP, ["act::b1_norm_out"], "act::b1_out", top_k=2, num_experts=E, hidden_states_tid="act::b1_norm_out",
                    expert_gate_weight_ids=[f"param::block.1.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_1": op("aten::add", ["act::b0_xout", "act::b1_out"], "act::b1_xout"),
    }
    fold_ops = {
        "f_norm": op("aten::_to_copy", ["param::block.1.pre_ffn_norm.weight"], "fold::b1_norm_fp32"),
        "f_rcast": op("aten::_to_copy", ["param::block.1.ffn.router.weight"], "fold::b1_router_fp32"),
        "f_rtrans": op("aten::transpose", ["fold::b1_router_fp32"], "fold::b1_router_t_fp32",
                       args=[{"type": "tensor"}, {"type": "scalar", "value": 0}, {"type": "scalar", "value": 1}]),
        "f_bcast": op("aten::_to_copy", ["param::block.1.ffn.router.e_score_correction_bias"], "fold::b1_bias_fp32"),
    }
    dag = {
        "tensors": tensors,
        "ops": ops,
        "execution_order": list(ops.keys()),
        const_fold.PLAN_KEY: {
            "pass": "const_fold",
            "op_uids": list(fold_ops.keys()),
            "hot_uids": [],
            "frontier_tids": ["fold::b1_norm_fp32", "fold::b1_router_t_fp32", "fold::b1_bias_fp32"],
            "ops": fold_ops,
        },
    }
    skips = {}
    idx = index_lookahead_routers(dag, weight_residency_tier, skips=skips)
    l0 = "param::block.0.ffn.expert.0.up.weight"
    assert l0 in idx and len(idx[l0]) == 1 and skips == {}
    tgt = idx[l0][0]
    assert tgt.router_tid == "fold::b1_router_t_fp32"
    assert tgt.norm_tid == "fold::b1_norm_fp32"
    assert tgt.bias_tid == "fold::b1_bias_fp32"
    assert tgt.router_transposed is True  # E == H = 4, matmul reads [H, E] -> True

    # Asymmetric router matrix W_raw [E, H] so W_raw vs W_raw.T select DIFFERENT experts!
    W_raw = np.array([
        [0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
        [5.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
    ], dtype=np.float32)
    W_t = W_raw.T  # [H, E] stored in frontier
    norm_w = np.ones((H,), dtype=np.float32)
    bias_w = np.array([0.1, 0.0, 0.2, 0.0], dtype=np.float32)
    res_np = np.array([[2.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    out_np = np.array([[1.0, 0.5, 0.0, 0.0]], dtype=np.float32)
    # Reference float32 routing: x_out = res + out = [3.0, 1.5, 0, 0], matmul with W_t -> logits = x_norm @ W_t + bias
    x_ref = res_np + out_np
    x_norm = x_ref / np.sqrt(np.mean(x_ref * x_ref, axis=-1, keepdims=True) + 1e-6) * norm_w
    logits_ref = x_norm @ W_t + bias_w
    expected = sorted(int(e) for e in np.argsort(-logits_ref, axis=-1)[0, :2].tolist())
    # Verify linear(x_norm, W_t) would have picked DIFFERENT experts (proves router_transposed=True matters for E == H)
    wrong = sorted(int(e) for e in np.argsort(-(x_norm @ W_t.T + bias_w), axis=-1)[0, :2].tolist())
    assert expected != wrong

    # Triton prediction
    FakeT = _triton_fake_tensor_cls()
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    t_slots = {"act::b0_res": 0, "fold::b1_norm_fp32": 1, "fold::b1_router_t_fp32": 2, "fold::b1_bias_fp32": 3}
    t_arena = [FakeT(res_np), FakeT(norm_w), FakeT(W_t), FakeT(bias_w)]
    assert t_moe._predict_triton_lookahead(t_slots, t_arena, tgt, FakeT(out_np)) == expected

    # PyTorch prediction
    if _has_torch_branch():
        import torch
        from neurobrix.pytorch.core.runtime.graph.expert_store import _predict_torch_lookahead
        on_card = _card_tensor(torch)
        p_arena = [on_card(res_np), on_card(norm_w), on_card(W_t), on_card(bias_w)]
        assert _predict_torch_lookahead(t_slots, p_arena, tgt, on_card(out_np)) == expected


def test_gemma4_and_qwen3_post_steps_numerical_equality_and_no_fp16_overflow(monkeypatch):
    """(b) Full Gemma-4-26B sandwich-norm + router.scale (with |y_moe| ~ 500 in fp16) AND Qwen3/GLM schema."""
    import numpy as np
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    H, E = 4, 6
    tensors = {
        "act::b0_post_attn": {"shape": [1, H], "dtype": "float16"},
        "act::b0_dense_ffn": {"shape": [1, H], "dtype": "float16"},
        "act::b0_hs": {"shape": [1, H], "dtype": "float16"},
        "act::b0_moe_out": {"shape": [1, H], "dtype": "float16"},
        # Unfused RMSNorm post_ffn_norm_2 (fp32 compute -> fp16 out)
        "act::b0_n2_fp32": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n2_sq": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n2_mean": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n2_eps": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n2_inv": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n2_norm": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n2_w": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n2_out": {"shape": [1, H], "dtype": "float16"},
        "act::b0_merge": {"shape": [1, H], "dtype": "float16"},
        # Unfused RMSNorm post_ffn_norm (fp32 compute -> fp16 out)
        "act::b0_pf_fp32": {"shape": [1, H], "dtype": "float32"},
        "act::b0_pf_sq": {"shape": [1, H], "dtype": "float32"},
        "act::b0_pf_mean": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_pf_eps": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_pf_inv": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_pf_norm": {"shape": [1, H], "dtype": "float32"},
        "act::b0_pf_w": {"shape": [1, H], "dtype": "float32"},
        "act::b0_pf_out": {"shape": [1, H], "dtype": "float16"},
        "act::b0_res_add": {"shape": [1, H], "dtype": "float16"},
        "act::b0_xout": {"shape": [1, H], "dtype": "float16"},
        # Block 1 router upstream: unweighted RMSNorm fp32 -> fp16 -> * router.scale -> * (1/sqrt(H)) -> linear
        "act::b1_rn_fp32": {"shape": [1, H], "dtype": "float32"},
        "act::b1_rn_sq": {"shape": [1, H], "dtype": "float32"},
        "act::b1_rn_mean": {"shape": [1, 1], "dtype": "float32"},
        "act::b1_rn_eps": {"shape": [1, 1], "dtype": "float32"},
        "act::b1_rn_inv": {"shape": [1, 1], "dtype": "float32"},
        "act::b1_rn_norm": {"shape": [1, H], "dtype": "float32"},
        "act::b1_rn_fp16": {"shape": [1, H], "dtype": "float16"},
        "act::b1_rscaled": {"shape": [1, H], "dtype": "float16"},
        "act::b1_rfin": {"shape": [1, H], "dtype": "float16"},
        "act::b1_logits": {"shape": [1, E], "dtype": "float16"},
        "act::b1_exp_in": {"shape": [1, H], "dtype": "float16"},
        "act::b1_moe_out": {"shape": [1, H], "dtype": "float16"},
        "act::b1_xout": {"shape": [1, H], "dtype": "float16"},
        # Parameters
        "param::block.0.post_ffn_norm_2.weight": {"shape": [H], "dtype": "float32", "is_parameter": True},
        "param::block.0.post_ffn_norm.weight": {"shape": [H], "dtype": "float32", "is_parameter": True},
        "param::block.0.layer_scale": {"shape": [1], "dtype": "float16", "is_parameter": True},
        "param::block.1.pre_ffn_norm_2.weight": {"shape": [H], "dtype": "float16", "is_parameter": True},  # decoy!
        "param::block.1.router.scale": {"shape": [H], "dtype": "float16", "is_parameter": True},
        "param::block.1.router.proj.weight": {"shape": [E, H], "dtype": "float16", "is_parameter": True},
    }
    for b in (0, 1):
        for e in range(E):
            tensors[f"param::block.{b}.ffn.expert.{e}.up.weight"] = {"shape": [8, H], "dtype": "float16", "is_parameter": True}

    def op(kind, ins, out, **attrs):
        return {"op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out], "attributes": attrs}

    inv_sqrt_h = float(1.0 / np.sqrt(H))
    ops = {
        # Parallel dense branch runs BEFORE moe_0 (rank 0 < rank 1)
        "dense_ffn_0": op("aten::add", ["act::b0_post_attn", "act::b0_hs"], "act::b0_dense_ffn"),
        "moe_0": op(FUSED_OP, ["act::b0_hs"], "act::b0_moe_out", top_k=2, num_experts=E, hidden_states_tid="act::b0_hs",
                    expert_gate_weight_ids=[f"param::block.0.ffn.expert.{e}.up.weight" for e in range(E)]),
        # post_ffn_norm_2 unfused fp32 -> fp16
        "n2_cast": op("aten::_to_copy", ["act::b0_moe_out"], "act::b0_n2_fp32"),
        "n2_sq": op("aten::pow", ["act::b0_n2_fp32"], "act::b0_n2_sq", args=[{"type": "tensor"}, {"type": "scalar", "value": 2.0}]),
        "n2_mean": op("aten::mean.dim", ["act::b0_n2_sq"], "act::b0_n2_mean"),
        "n2_eps": op("aten::add", ["act::b0_n2_mean"], "act::b0_n2_eps", args=[{"type": "tensor"}, {"type": "scalar", "value": 1e-6}]),
        "n2_inv": op("aten::rsqrt", ["act::b0_n2_eps"], "act::b0_n2_inv"),
        "n2_mul": op("aten::mul", ["act::b0_n2_fp32", "act::b0_n2_inv"], "act::b0_n2_norm"),
        "n2_w": op("aten::mul", ["act::b0_n2_norm", "param::block.0.post_ffn_norm_2.weight"], "act::b0_n2_w"),
        "n2_out": op("aten::_to_copy", ["act::b0_n2_w"], "act::b0_n2_out"),
        "merge_0": op("aten::add", ["act::b0_n2_out", "act::b0_dense_ffn"], "act::b0_merge"),
        # post_ffn_norm unfused fp32 -> fp16
        "pf_cast": op("aten::_to_copy", ["act::b0_merge"], "act::b0_pf_fp32"),
        "pf_sq": op("aten::mul", ["act::b0_pf_fp32", "act::b0_pf_fp32"], "act::b0_pf_sq"),
        "pf_mean": op("aten::mean", ["act::b0_pf_sq"], "act::b0_pf_mean"),
        "pf_eps": op("aten::add", ["act::b0_pf_mean"], "act::b0_pf_eps", args=[{"type": "tensor"}, {"type": "scalar", "value": 1e-6}]),
        "pf_inv": op("aten::pow", ["act::b0_pf_eps"], "act::b0_pf_inv", args=[{"type": "tensor"}, {"type": "scalar", "value": -0.5}]),
        "pf_mul": op("aten::mul", ["act::b0_pf_fp32", "act::b0_pf_inv"], "act::b0_pf_norm"),
        "pf_w": op("aten::mul", ["act::b0_pf_norm", "param::block.0.post_ffn_norm.weight"], "act::b0_pf_w"),
        "pf_out": op("aten::_to_copy", ["act::b0_pf_w"], "act::b0_pf_out"),
        "res_add_0": op("aten::add", ["act::b0_pf_out", "act::b0_post_attn"], "act::b0_res_add"),
        "lscale_0": op("aten::mul", ["act::b0_res_add", "param::block.0.layer_scale"], "act::b0_xout"),
        # Block 1: fan-out at act::b0_xout (router + decoy expert norm + residual)
        "b1_rn_cast": op("aten::_to_copy", ["act::b0_xout"], "act::b1_rn_fp32"),
        "b1_rn_sq": op("aten::pow", ["act::b1_rn_fp32"], "act::b1_rn_sq", args=[{"type": "tensor"}, {"type": "scalar", "value": 2.0}]),
        "b1_rn_mean": op("aten::mean", ["act::b1_rn_sq"], "act::b1_rn_mean"),
        "b1_rn_eps": op("aten::add", ["act::b1_rn_mean"], "act::b1_rn_eps", args=[{"type": "tensor"}, {"type": "scalar", "value": 1e-6}]),
        "b1_rn_inv": op("aten::rsqrt", ["act::b1_rn_eps"], "act::b1_rn_inv"),
        "b1_rn_mul": op("aten::mul", ["act::b1_rn_fp32", "act::b1_rn_inv"], "act::b1_rn_norm"),
        "b1_rn_fp16": op("aten::_to_copy", ["act::b1_rn_norm"], "act::b1_rn_fp16"),
        "b1_rscale": op("aten::mul", ["act::b1_rn_fp16", "param::block.1.router.scale"], "act::b1_rscaled"),
        "b1_rscalar": op("aten::mul", ["act::b1_rscaled"], "act::b1_rfin", args=[{"type": "tensor"}, {"type": "scalar", "value": inv_sqrt_h}]),
        "b1_router": op("aten::linear", ["act::b1_rfin", "param::block.1.router.proj.weight"], "act::b1_logits"),
        # Decoy expert norm (MUST NOT be chosen for the router!)
        "b1_decoy_norm": op("custom::rms_norm", ["act::b0_xout", "param::block.1.pre_ffn_norm_2.weight"], "act::b1_exp_in", epsilon=1e-5),
        "moe_1": op(FUSED_OP, ["act::b1_exp_in"], "act::b1_moe_out", top_k=2, num_experts=E, hidden_states_tid="act::b1_exp_in",
                    expert_gate_weight_ids=[f"param::block.1.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_1": op("aten::add", ["act::b0_xout", "act::b1_moe_out"], "act::b1_xout"),
    }
    dag = {"tensors": tensors, "ops": ops, "execution_order": list(ops.keys())}
    skips = {}
    idx = index_lookahead_routers(dag, weight_residency_tier, skips=skips)
    l0 = "param::block.0.ffn.expert.0.up.weight"
    assert l0 in idx and len(idx[l0]) == 1 and skips == {}
    tgt = idx[l0][0]
    assert tgt.norm_tid is None  # NEVER decoy pre_ffn_norm_2.weight
    assert tgt.norm_eps == pytest.approx(1e-6)
    assert tgt.norm_compute_dtype == "float32"
    assert tgt.norm_out_dtype == "float16"
    assert tgt.router_scale_tid == "param::block.1.router.scale"
    assert tgt.router_input_scalar == pytest.approx(inv_sqrt_h)
    assert [s.kind for s in tgt.post_steps] == ["rms_norm", "cast", "add_ready", "rms_norm", "cast", "add_ready", "scale_param"]

    # High-amplitude y_moe (~500 in fp16) that would overflow x^2 to inf if computed in fp16!
    y_moe = np.array([[500.0, -480.0, 520.0, -490.0]], dtype=np.float16)
    dense_ffn = np.array([[0.25, -0.5, 0.75, -0.25]], dtype=np.float16)
    post_attn = np.array([[1.0, -0.5, 0.25, 2.0]], dtype=np.float16)
    w_n2 = np.array([1.2, 0.8, 1.5, 0.7], dtype=np.float32)
    w_pf = np.array([0.9, 1.1, 0.8, 1.3], dtype=np.float32)
    lscale = np.array([0.85], dtype=np.float16)
    rscale = np.array([0.2, 3.0, 0.5, 2.0], dtype=np.float16)
    decoy_norm = np.array([10.0, 0.01, 0.01, 0.01], dtype=np.float16)
    W_r = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.0, -1.0, 0.5, 1.0],
    ], dtype=np.float16)

    # Reference execution of Block 0 -> x_out and Block 1 router (in exact graph dtypes)
    def ref_rms_fp32_to_fp16(x16, w32=None, eps=1e-6):
        x32 = x16.astype(np.float32)
        y32 = x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
        if w32 is not None:
            y32 = y32 * w32
        return y32.astype(np.float16)

    ref_n2 = ref_rms_fp32_to_fp16(y_moe, w_n2)
    ref_merge = (ref_n2 + dense_ffn).astype(np.float16)
    ref_pf = ref_rms_fp32_to_fp16(ref_merge, w_pf)
    ref_xout = ((ref_pf + post_attn).astype(np.float16) * lscale).astype(np.float16)
    assert np.all(np.isfinite(ref_xout))
    ref_rin = (ref_rms_fp32_to_fp16(ref_xout, None) * rscale * np.float16(inv_sqrt_h)).astype(np.float16)
    ref_logits = ref_rin.astype(np.float32) @ W_r.astype(np.float32).T
    expected_experts = sorted(int(e) for e in np.argsort(-ref_logits, axis=-1)[0, :2].tolist())

    # Triton post_steps x_out equality + expert prediction
    FakeT = _triton_fake_tensor_cls()
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    slots = {
        "act::b0_dense_ffn": 0, "act::b0_post_attn": 1,
        "param::block.0.post_ffn_norm_2.weight": 2, "param::block.0.post_ffn_norm.weight": 3,
        "param::block.0.layer_scale": 4, "param::block.1.router.scale": 5,
        "param::block.1.router.proj.weight": 6, "param::block.1.pre_ffn_norm_2.weight": 7,
    }
    t_arena = [
        FakeT(dense_ffn, "float16"), FakeT(post_attn, "float16"),
        FakeT(w_n2, "float32"), FakeT(w_pf, "float32"),
        FakeT(lscale, "float16"), FakeT(rscale, "float16"),
        FakeT(W_r, "float16"), FakeT(decoy_norm, "float16"),
    ]
    t_xout = t_moe._apply_triton_post_steps(slots, t_arena, tgt.post_steps, FakeT(y_moe, "float16"))
    assert t_xout is not None and np.all(np.isfinite(t_xout.arr))
    np.testing.assert_allclose(t_xout.arr.astype(np.float32), ref_xout.astype(np.float32), rtol=1e-3, atol=1e-3)
    assert t_moe._predict_triton_lookahead(slots, t_arena, tgt, FakeT(y_moe, "float16")) == expected_experts

    # PyTorch post_steps x_out equality + expert prediction
    if _has_torch_branch():
        import torch
        from neurobrix.pytorch.core.runtime.graph.expert_store import _apply_torch_post_steps, _predict_torch_lookahead
        on_card = _card_tensor(torch)
        p_arena = [
            on_card(dense_ffn), on_card(post_attn), on_card(w_n2), on_card(w_pf),
            on_card(lscale), on_card(rscale), on_card(W_r), on_card(decoy_norm),
        ]
        p_xout = _apply_torch_post_steps(slots, p_arena, tgt.post_steps, on_card(y_moe))
        assert p_xout is not None and torch.isfinite(p_xout).all()
        np.testing.assert_allclose(p_xout.float().numpy(), ref_xout.astype(np.float32), rtol=1e-3, atol=1e-3)
        assert _predict_torch_lookahead(slots, p_arena, tgt, on_card(y_moe)) == expected_experts


def test_named_refusals_for_indexing_and_execution_all_in_summary(monkeypatch):
    """(c) Named indexing & execution skip counters with zero silent drops."""
    import numpy as np
    from neurobrix.core.optim.passes import const_fold
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    # 1. Branch add planned AFTER moe_op -> post_branch_after_moe:aten::add
    dag = _mock_moe_dag(n_blocks=2)
    dag["tensors"]["act::late_branch"] = {"shape": [1, 16], "dtype": "float16"}
    dag["ops"]["late_op"] = {"op_type": "aten::relu", "input_tensor_ids": ["act::b0_res"],
                             "output_tensor_ids": ["act::late_branch"], "attributes": {}}
    dag["ops"]["add_0"]["input_tensor_ids"] = ["act::late_branch", "act::b0_mul"]
    # Place late_op AFTER moe_0 in execution_order
    dag["execution_order"] = [u for u in dag["execution_order"] if u != "add_0"] + ["late_op", "add_0"]
    skips = {}
    assert index_lookahead_routers(dag, weight_residency_tier, skips=skips) == {}
    assert skips.get("post_branch_after_moe:aten::add") == 1

    # 2. Unknown downstream op -> no_residual:aten::tanh
    dag = _mock_moe_dag(n_blocks=2)
    dag["ops"]["view_0"]["op_type"] = "aten::tanh"
    skips = {}
    assert index_lookahead_routers(dag, weight_residency_tier, skips=skips) == {}
    assert skips.get("no_residual:aten::tanh") == 1

    # 3. Disallowed const_fold op on router -> router_folded_through:aten::mul.Tensor
    dag = _mock_moe_dag(n_blocks=2)
    dag["tensors"]["fold::bad_r"] = {"shape": [8, 16], "dtype": "float16"}
    dag["ops"]["router_1"]["input_tensor_ids"] = ["act::b1_ffn_in", "fold::bad_r"]
    dag[const_fold.PLAN_KEY] = {
        "pass": "const_fold",
        "op_uids": ["f_bad"],
        "hot_uids": [],
        "frontier_tids": ["fold::bad_r"],
        "ops": {"f_bad": {"op_type": "aten::mul.Tensor",
                          "input_tensor_ids": ["param::block.1.ffn.router.weight", "param::block.1.norm1.weight"],
                          "output_tensor_ids": ["fold::bad_r"], "attributes": {}}},
    }
    skips = {}
    assert index_lookahead_routers(dag, weight_residency_tier, skips=skips) == {}
    assert skips.get("router_folded_through:aten::mul.Tensor") == 1

    # 4. Unknown upstream op before router -> router_input_unrecognized:aten::gelu
    dag = _mock_moe_dag(n_blocks=2)
    dag["tensors"]["act::b1_gelu"] = {"shape": [1, 16], "dtype": "float16"}
    dag["ops"]["gelu_1"] = {"op_type": "aten::gelu", "input_tensor_ids": ["act::b1_ffn_in"],
                            "output_tensor_ids": ["act::b1_gelu"], "attributes": {}}
    dag["ops"]["router_1"]["input_tensor_ids"] = ["act::b1_gelu", "param::block.1.ffn.router.weight"]
    skips = {}
    assert index_lookahead_routers(dag, weight_residency_tier, skips=skips) == {}
    assert skips.get("router_input_unrecognized:aten::gelu") == 1

    # 5. Execution skip counters on Triton (and PyTorch) exposed in residency.summary()
    from neurobrix.core.runtime.expert_residency import LookaheadTarget, PostStep
    FakeT = _triton_fake_tensor_cls()
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    res = ExpertResidency(n_slots=4)
    tgt = LookaheadTarget(
        source_layer="L0", target_layer="L1", offset=1,
        router_tid="r", bias_tid="b", norm_tid="n", top_k=2, choice_routing=None,
        residual_tid="res", norm_eps=1e-6,
        post_steps=(PostStep("add_ready", tensor_tid="res"),),
        router_scale_tid="s",
    )
    out_gpu = FakeT(np.ones((1, 4), dtype=np.float32), kind="cuda")
    # router_missing & router_not_on_card
    assert t_moe._predict_triton_lookahead({}, [], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    assert t_moe._predict_triton_lookahead({"r": 0}, [FakeT(np.ones((4, 4)), kind="cpu")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    # step_tensor_missing & step_tensor_not_on_card
    r_gpu = FakeT(np.ones((4, 4), dtype=np.float32), kind="cuda")
    assert t_moe._predict_triton_lookahead({"r": 0}, [r_gpu], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1}, [r_gpu, FakeT(np.ones((1, 4)), kind="cpu")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    # norm_missing & norm_not_on_card
    res_gpu = FakeT(np.ones((1, 4), dtype=np.float32), kind="cuda")
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1}, [r_gpu, res_gpu], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2}, [r_gpu, res_gpu, FakeT(np.ones((4,)), kind="cpu")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    # scale_missing & scale_not_on_card
    n_gpu = FakeT(np.ones((4,), dtype=np.float32), kind="cuda")
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2}, [r_gpu, res_gpu, n_gpu], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2, "s": 3}, [r_gpu, res_gpu, n_gpu, FakeT(np.ones((4,)), kind="cpu")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    # bias_missing & bias_not_on_card
    s_gpu = FakeT(np.ones((4,), dtype=np.float32), kind="cuda")
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2, "s": 3}, [r_gpu, res_gpu, n_gpu, s_gpu], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2, "s": 3, "b": 4}, [r_gpu, res_gpu, n_gpu, s_gpu, FakeT(np.ones((4,)), kind="cpu")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    # router_shape
    bad_r = FakeT(np.ones((4, 7), dtype=np.float32), kind="cuda")
    assert t_moe._predict_triton_lookahead({"r": 0, "res": 1, "n": 2, "s": 3, "b": 4}, [bad_r, res_gpu, n_gpu, s_gpu, FakeT(np.ones((4,)), kind="cuda")], tgt, out_gpu, on_skip=res.note_lookahead_skip) == []
    summary = res.summary()
    for key in ("router_missing", "router_not_on_card", "step_tensor_missing", "step_tensor_not_on_card",
                "norm_missing", "norm_not_on_card", "scale_missing", "scale_not_on_card",
                "bias_missing", "bias_not_on_card", "router_shape"):
        assert res.prefetch_skipped.get(key) == 1, (key, res.prefetch_skipped)
        assert key in summary


def test_lookahead_gate_counts_only_emitted_h2d_copies_and_reopens_on_reset_request():
    """(d) LookaheadGate ignores cached experts, closes after min_samples misses, and reopens on reset_request()."""
    gate = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, min_samples=2)
    res = ExpertResidency(n_slots=4, gate=gate)
    # Pre-populate experts 0 and 1 at layer L1 into cache
    res.assign("L1", [0, 1])
    # Predicting already-resident [0, 1] emits 0 H2D copies -> gate must NOT record any prediction
    assert res.plan_lookahead("L1", [0, 1], protect={("L0", 0)}) == []
    assert gate._pending == {}
    assert gate.stats() is None
    assert gate.should_prefetch("L1") is True

    # Predicting mixed [1 (cached), 2 (miss), 3 (miss)] records ONLY emitted [2, 3]
    emitted = res.plan_lookahead("L1", [1, 2, 3], protect={("L0", 0)})
    assert emitted == [2, 3]
    assert gate._pending["L1"] == [2, 3]

    # Actual routing hits neither 2 nor 3 -> 2 wasted >= min_samples -> gate closes
    res.assign("L1", [0, 1])
    assert gate.total_hits == 0 and gate.total_wasted == 2
    assert gate.should_prefetch("L1") is False

    # New request calls reset_request() -> gate reopens immediately
    gate.reset_request()
    assert gate.stats() is None
    assert gate.should_prefetch("L1") is True


def test_qwen3_glm_schema_const_fold_post_steps_and_choice_routing(monkeypatch):
    """(b2) Qwen3/GLM schema: shared expert add + residual add, const_fold bf16->fp32 router, choice_routing."""
    import numpy as np
    from neurobrix.core.optim.passes import const_fold
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    H, E = 4, 4
    choice = {"score_func": "sigmoid", "n_group": 1, "topk_group": 1, "routed_scaling_factor": 1.0}
    tensors = {
        "act::b0_res": {"shape": [1, H], "dtype": "float16"},
        "act::b0_shared": {"shape": [1, H], "dtype": "float16"},
        "act::b0_hs": {"shape": [1, H], "dtype": "float16"},
        "act::b0_out": {"shape": [1, H], "dtype": "float16"},
        "act::b0_sum1": {"shape": [1, H], "dtype": "float16"},
        "act::b0_xout": {"shape": [1, H], "dtype": "float16"},
        "act::b1_norm": {"shape": [1, H], "dtype": "float16"},
        "act::b1_norm_fp32": {"shape": [1, H], "dtype": "float32"},
        "act::b1_logits": {"shape": [1, E], "dtype": "float32"},
        "act::b1_out": {"shape": [1, H], "dtype": "float16"},
        "act::b1_xout": {"shape": [1, H], "dtype": "float16"},
        "param::block.1.pre_ffn_norm.weight": {"shape": [H], "dtype": "float16", "is_parameter": True},
        "param::block.1.ffn.router.weight": {"shape": [E, H], "dtype": "bfloat16", "is_parameter": True},
        "fold::b1_router_fp32": {"shape": [E, H], "dtype": "float32"},
        "param::block.1.ffn.router.e_score_correction_bias": {"shape": [E], "dtype": "float32", "is_parameter": True},
    }
    for b in (0, 1):
        for e in range(E):
            tensors[f"param::block.{b}.ffn.expert.{e}.up.weight"] = {"shape": [8, H], "dtype": "float16", "is_parameter": True}

    def op(kind, ins, out, **attrs):
        return {"op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out], "attributes": attrs}

    ops = {
        "shared_0": op("aten::mul", ["act::b0_hs"], "act::b0_shared", args=[{"type": "tensor"}, {"type": "scalar", "value": 0.5}]),
        "moe_0": op(FUSED_OP, ["act::b0_hs"], "act::b0_out", top_k=2, num_experts=E, hidden_states_tid="act::b0_hs",
                    choice_routing=choice,
                    expert_gate_weight_ids=[f"param::block.0.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_shared_0": op("aten::add", ["act::b0_out", "act::b0_shared"], "act::b0_sum1"),
        "add_res_0": op("aten::add", ["act::b0_res", "act::b0_sum1"], "act::b0_xout"),
        "norm_1": op("custom::rms_norm", ["act::b0_xout", "param::block.1.pre_ffn_norm.weight"], "act::b1_norm", epsilon=1e-5),
        "cast_1": op("aten::_to_copy", ["act::b1_norm"], "act::b1_norm_fp32"),
        "router_1": op("aten::linear", ["act::b1_norm_fp32", "fold::b1_router_fp32"], "act::b1_logits"),
        "moe_1": op(FUSED_OP, ["act::b1_norm"], "act::b1_out", top_k=2, num_experts=E, hidden_states_tid="act::b1_norm",
                    choice_routing=choice,
                    expert_gate_weight_ids=[f"param::block.1.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_1": op("aten::add", ["act::b0_xout", "act::b1_out"], "act::b1_xout"),
    }
    fold_ops = {"f_r": op("aten::_to_copy", ["param::block.1.ffn.router.weight"], "fold::b1_router_fp32")}
    dag = {
        "tensors": tensors,
        "ops": ops,
        "execution_order": list(ops.keys()),
        const_fold.PLAN_KEY: {
            "pass": "const_fold", "op_uids": ["f_r"], "hot_uids": [],
            "frontier_tids": ["fold::b1_router_fp32"], "ops": fold_ops,
        },
    }
    skips = {}
    idx = index_lookahead_routers(dag, weight_residency_tier, skips=skips)
    l0 = "param::block.0.ffn.expert.0.up.weight"
    assert l0 in idx and skips == {}
    tgt = idx[l0][0]
    assert tgt.router_tid == "fold::b1_router_fp32"
    assert [s.kind for s in tgt.post_steps] == ["add_ready", "add_ready"]

    y_moe = np.array([[1.0, -0.5, 0.25, 0.75]], dtype=np.float16)
    shared = np.array([[0.5, 0.5, -0.25, 0.25]], dtype=np.float16)
    res = np.array([[0.25, 1.0, 0.5, -0.5]], dtype=np.float16)
    norm_w = np.ones((H,), dtype=np.float16)
    W_r = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    bias = np.array([0.0, 0.0, 0.9, 0.8], dtype=np.float32)
    ref_xout = (res + (y_moe + shared).astype(np.float16)).astype(np.float16)
    x32 = ref_xout.astype(np.float32)
    x_norm = (x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + 1e-5) * norm_w.astype(np.float32)).astype(np.float16)
    logits = x_norm.astype(np.float32) @ W_r.T
    scores = 1.0 / (1.0 + np.exp(-logits)) + bias
    expected = sorted(int(e) for e in np.argsort(-scores, axis=-1)[0, :2].tolist())

    slots = {
        "act::b0_shared": 0, "act::b0_res": 1, "param::block.1.pre_ffn_norm.weight": 2,
        "fold::b1_router_fp32": 3, "param::block.1.ffn.router.e_score_correction_bias": 4,
    }
    FakeT = _triton_fake_tensor_cls()
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    monkeypatch.setattr(
        t_moe, "choice_route_triton",
        lambda logits, k, norm, cfg, bias: (
            None,
            FakeT(np.argsort(-(1.0 / (1.0 + np.exp(-logits.arr)) + bias.arr), axis=-1)[:, :k]),
        ),
    )
    t_arena = [FakeT(shared, "float16"), FakeT(res, "float16"), FakeT(norm_w, "float16"),
               FakeT(W_r, "float32"), FakeT(bias, "float32")]
    t_xout = t_moe._apply_triton_post_steps(slots, t_arena, tgt.post_steps, FakeT(y_moe, "float16"))
    np.testing.assert_allclose(t_xout.arr.astype(np.float32), ref_xout.astype(np.float32), rtol=1e-3, atol=1e-3)
    assert t_moe._predict_triton_lookahead(slots, t_arena, tgt, FakeT(y_moe, "float16")) == expected
    if _has_torch_branch():
        import torch
        from neurobrix.pytorch.core.runtime.graph.expert_store import _apply_torch_post_steps, _predict_torch_lookahead
        on_card = _card_tensor(torch)
        p_arena = [on_card(shared), on_card(res), on_card(norm_w), on_card(W_r), on_card(bias)]
        p_xout = _apply_torch_post_steps(slots, p_arena, tgt.post_steps, on_card(y_moe))
        np.testing.assert_allclose(p_xout.float().numpy(), ref_xout.astype(np.float32), rtol=1e-3, atol=1e-3)
        assert _predict_torch_lookahead(slots, p_arena, tgt, on_card(y_moe)) == expected


def test_prefetch_next_records_only_emitted_non_resident_experts_both_branches():
    """(d2) prefetch_next on both NBXExpertStore and TorchExpertStore records only non-resident `experts`, never cached `pred`."""
    from neurobrix.triton.expert_store import NBXExpertStore

    gate = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, min_samples=2)
    res = ExpertResidency(n_slots=4, gate=gate)
    res.assign("L0", [0])
    res.assign("L1", [1, 2])
    # Now L1's experts [1, 2] are already resident; prefetch_next(L0, [0]) must emit 0 and NOT touch gate
    s = object.__new__(NBXExpertStore)
    s.in_place = False
    s.residency = res
    s.hosts = {"L0": None, "L1": None}
    s.host_homes = {}
    s.ram_pool = None
    s.drain_ahead = lambda protect: 0
    sent = []
    s.send_ahead = lambda layer, experts, protect: (sent.append((layer, list(experts))), len(experts))[1]
    assert s.prefetch_next("L0", [0]) == 0
    assert sent == [] and gate._pending == {} and gate.stats() is None

    # Evict L1's expert 2 by filling slots with L0 experts, leaving L1 expert 1 resident and 2 non-resident
    res.assign("L0", [0, 3, 4])
    assert res.slot_of("L1", 1) is None or res.slot_of("L1", 2) is None
    expected_emitted = [e for e in [1, 2] if res.slot_of("L1", e) is None]
    assert s.prefetch_next("L0", [0]) == len(expected_emitted)
    assert gate._pending["L1"] == expected_emitted


def test_bf16_graph_on_fp16_arena_predicts_without_dtype_mismatch_both_branches(monkeypatch):
    """QA BLOQUANT 1 (M11): DAG declares bfloat16 while V100 arena holds float16 weights & activations."""
    import numpy as np
    from neurobrix.core.runtime.expert_residency import PostStep
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    H, E = 4, 6
    tensors = {
        "act::b0_res": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b0_hs": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b0_out": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b0_n_fp32": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n_sq": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n_mean": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n_eps": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n_inv": {"shape": [1, 1], "dtype": "float32"},
        "act::b0_n_mul": {"shape": [1, H], "dtype": "float32"},
        "act::b0_n_bf16": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b0_sum": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b0_xout": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b1_norm": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b1_scaled": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b1_logits": {"shape": [1, E], "dtype": "bfloat16"},
        "act::b1_out": {"shape": [1, H], "dtype": "bfloat16"},
        "act::b1_xout": {"shape": [1, H], "dtype": "bfloat16"},
        "param::block.0.layer_scale": {"shape": [1], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.pre_ffn_norm.weight": {"shape": [H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.router.scale": {"shape": [H], "dtype": "bfloat16", "is_parameter": True},
        "param::block.1.ffn.router.weight": {"shape": [E, H], "dtype": "bfloat16", "is_parameter": True},
    }
    for b in (0, 1):
        for e in range(E):
            tensors[f"param::block.{b}.ffn.expert.{e}.up.weight"] = {"shape": [8, H], "dtype": "bfloat16", "is_parameter": True}

    def op(kind, ins, out, **attrs):
        return {"op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out], "attributes": attrs}

    ops = {
        "moe_0": op(FUSED_OP, ["act::b0_hs"], "act::b0_out", top_k=2, num_experts=E, hidden_states_tid="act::b0_hs",
                    expert_gate_weight_ids=[f"param::block.0.ffn.expert.{e}.up.weight" for e in range(E)]),
        "n_cast": op("aten::_to_copy", ["act::b0_out"], "act::b0_n_fp32"),
        "n_sq": op("aten::pow", ["act::b0_n_fp32"], "act::b0_n_sq", args=[{"type": "tensor"}, {"type": "scalar", "value": 2.0}]),
        "n_mean": op("aten::mean", ["act::b0_n_sq"], "act::b0_n_mean"),
        "n_eps": op("aten::add", ["act::b0_n_mean"], "act::b0_n_eps", args=[{"type": "tensor"}, {"type": "scalar", "value": 1e-6}]),
        "n_inv": op("aten::rsqrt", ["act::b0_n_eps"], "act::b0_n_inv"),
        "n_mul": op("aten::mul", ["act::b0_n_fp32", "act::b0_n_inv"], "act::b0_n_mul"),
        "n_bf16": op("aten::_to_copy", ["act::b0_n_mul"], "act::b0_n_bf16"),
        "add_0": op("aten::add", ["act::b0_res", "act::b0_n_bf16"], "act::b0_sum"),
        "lscale_0": op("aten::mul", ["act::b0_sum", "param::block.0.layer_scale"], "act::b0_xout"),
        "norm_1": op("custom::rms_norm", ["act::b0_xout", "param::block.1.pre_ffn_norm.weight"], "act::b1_norm", epsilon=1e-6),
        "rscale_1": op("aten::mul", ["act::b1_norm", "param::block.1.router.scale"], "act::b1_scaled"),
        "router_1": op("aten::linear", ["act::b1_scaled", "param::block.1.ffn.router.weight"], "act::b1_logits"),
        "moe_1": op(FUSED_OP, ["act::b1_norm"], "act::b1_out", top_k=2, num_experts=E, hidden_states_tid="act::b1_norm",
                    expert_gate_weight_ids=[f"param::block.1.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_1": op("aten::add", ["act::b0_xout", "act::b1_out"], "act::b1_xout"),
    }
    dag = {"tensors": tensors, "ops": ops, "execution_order": list(ops.keys())}
    idx = index_lookahead_routers(dag, weight_residency_tier, skips={})
    tgt = idx["param::block.0.ffn.expert.0.up.weight"][0]
    assert tgt.router_dtype == "bfloat16"

    # Arena holds ALL tensors in float16 (V100 FP16 plan over BF16 container) with |y_moe| ~ 500
    y_moe = np.array([[500.0, -450.0, 520.0, -480.0]], dtype=np.float16)
    res_np = np.array([[0.5, -0.25, 1.0, 0.25]], dtype=np.float16)
    lscale = np.array([0.9], dtype=np.float16)
    norm_w = np.array([1.0, 1.2, 0.8, 1.1], dtype=np.float16)
    rscale = np.array([0.5, 2.0, 1.5, 0.4], dtype=np.float16)
    W_r = np.array([
        [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.5, 0.0], [0.0, -1.0, 1.0, 0.5],
    ], dtype=np.float16)

    def ref_rms(x16, w16=None):
        x32 = x16.astype(np.float32)
        y32 = x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6)
        if w16 is not None:
            y32 = y32 * w16.astype(np.float32)
        return y32.astype(np.float16)

    ref_xout = ((res_np + ref_rms(y_moe)).astype(np.float16) * lscale).astype(np.float16)
    ref_in = (ref_rms(ref_xout, norm_w) * rscale).astype(np.float16)
    expected = sorted(int(e) for e in np.argsort(-(ref_in.astype(np.float32) @ W_r.astype(np.float32).T), axis=-1)[0, :2].tolist())

    slots = {
        "act::b0_res": 0, "param::block.0.layer_scale": 1,
        "param::block.1.pre_ffn_norm.weight": 2, "param::block.1.router.scale": 3,
        "param::block.1.ffn.router.weight": 4,
    }
    # Triton branch (all arena tensors float16, never cast to bfloat16)
    casts = []
    FakeT = _triton_fake_tensor_cls(casts_log=casts)
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    t_arena = [FakeT(res_np, "float16"), FakeT(lscale, "float16"), FakeT(norm_w, "float16"),
               FakeT(rscale, "float16"), FakeT(W_r, "float16")]
    t_xout = t_moe._apply_triton_post_steps(slots, t_arena, tgt.post_steps, FakeT(y_moe, "float16"))
    assert t_xout is not None and t_xout.nbx_dtype == "float16" and np.all(np.isfinite(t_xout.arr))
    assert t_moe._predict_triton_lookahead(slots, t_arena, tgt, FakeT(y_moe, "float16")) == expected
    assert "bfloat16" not in casts

    # Unknown dtype in PostStep -> named skip step_dtype_unknown:bogus_dt (no silent fallback)
    bad_skips = []
    assert t_moe._apply_triton_post_steps(slots, t_arena, (PostStep("cast", out_dtype="bogus_dt"),),
                                          FakeT(y_moe, "float16"), on_skip=bad_skips.append) is None
    assert bad_skips == ["step_dtype_unknown:bogus_dt"]

    # PyTorch branch (all arena tensors torch.float16, zero c10::BFloat16 != c10::Half RuntimeError)
    if _has_torch_branch():
        import torch
        from neurobrix.pytorch.core.runtime.graph.expert_store import _apply_torch_post_steps, _predict_torch_lookahead
        on_card = _card_tensor(torch)
        p_arena = [on_card(res_np), on_card(lscale), on_card(norm_w), on_card(rscale), on_card(W_r)]
        p_xout = _apply_torch_post_steps(slots, p_arena, tgt.post_steps, on_card(y_moe))
        assert p_xout is not None and p_xout.dtype == torch.float16 and torch.isfinite(p_xout).all()
        assert _predict_torch_lookahead(slots, p_arena, tgt, on_card(y_moe)) == expected
        p_skips = []
        assert _apply_torch_post_steps(slots, p_arena, (PostStep("cast", out_dtype="bogus_dt"),),
                                       on_card(y_moe), on_skip=p_skips.append) is None
        assert p_skips == ["step_dtype_unknown:bogus_dt"]


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_request_units_resets_closed_lookahead_gate_on_both_branches(branch, monkeypatch):
    """QA BLOQUANT 2 (M12/M13): real RuntimeExecutor._request_units reopens a closed LookaheadGate."""
    if branch == "pytorch" and not _has_torch_branch():
        pytest.skip("the PyTorch branch is not installed")
    if branch == "pytorch":
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    else:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    gate = LookaheadGate(h2d_gbps=12.0, host_memory_gbps=48.0, min_samples=2)
    gate.record_prediction("L1", [2, 3])
    gate.record_actual("L1", [0, 1])
    assert gate.should_prefetch("L1") is False

    class _StopAfterSetup(Exception):
        pass

    ex = object.__new__(RuntimeExecutor)
    ex.mode = branch
    ex._binned_request = None
    ex.executors = {"model": SimpleNamespace(_expert_store=SimpleNamespace(residency=ExpertResidency(4, gate=gate)))}
    ex._prepare_defaults = lambda inputs: {}
    ex._init_variable_resolver = lambda inputs, defaults: None
    ex._set_runtime_resolution_on_executors = lambda defaults: None
    ex._init_helpers = lambda: (_ for _ in ()).throw(_StopAfterSetup())
    ex._container_identity = lambda: "unit-test-model"

    monkeypatch.setattr("neurobrix.core.runtime.resolution.variable_resolver.to_engine_container", lambda x, m: x)
    with pytest.raises(_StopAfterSetup):
        gen = ex._request_units(None, {}, None, None) if branch == "pytorch" else ex._request_units(None, {}, None, None, {})
        next(gen)

    assert gate.should_prefetch("L1") is True
    assert gate.stats() is None


def test_hot_transpose_between_weight_and_mm_with_square_e_eq_h(monkeypatch):
    """QA M6: hot aten::t between [E, H] weight and aten::mm with E == H flips router_transposed to False."""
    import numpy as np
    from neurobrix.triton import moe as t_moe
    from neurobrix.triton.neurotax import weight_residency_tier

    H = E = 4
    tensors = {
        "act::b0_res": {"shape": [1, H], "dtype": "float32"},
        "act::b0_hs": {"shape": [1, H], "dtype": "float32"},
        "act::b0_out": {"shape": [1, H], "dtype": "float32"},
        "act::b0_xout": {"shape": [1, H], "dtype": "float32"},
        "act::b1_w_t": {"shape": [H, E], "dtype": "float32"},
        "act::b1_logits": {"shape": [1, E], "dtype": "float32"},
        "act::b1_out": {"shape": [1, H], "dtype": "float32"},
        "act::b1_xout": {"shape": [1, H], "dtype": "float32"},
        "param::block.1.ffn.router.weight": {"shape": [E, H], "dtype": "float32", "is_parameter": True},
    }
    for b in (0, 1):
        for e in range(E):
            tensors[f"param::block.{b}.ffn.expert.{e}.up.weight"] = {"shape": [8, H], "dtype": "float32", "is_parameter": True}

    def op(kind, ins, out, **attrs):
        return {"op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out], "attributes": attrs}

    ops = {
        "moe_0": op(FUSED_OP, ["act::b0_hs"], "act::b0_out", top_k=1, num_experts=E, hidden_states_tid="act::b0_hs",
                    expert_gate_weight_ids=[f"param::block.0.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_0": op("aten::add", ["act::b0_res", "act::b0_out"], "act::b0_xout"),
        "hot_t_1": op("aten::t", ["param::block.1.ffn.router.weight"], "act::b1_w_t"),
        "router_1": op("aten::mm", ["act::b0_xout", "act::b1_w_t"], "act::b1_logits"),
        "moe_1": op(FUSED_OP, ["act::b0_xout"], "act::b1_out", top_k=1, num_experts=E, hidden_states_tid="act::b0_xout",
                    expert_gate_weight_ids=[f"param::block.1.ffn.expert.{e}.up.weight" for e in range(E)]),
        "add_1": op("aten::add", ["act::b0_xout", "act::b1_out"], "act::b1_xout"),
    }
    dag = {"tensors": tensors, "ops": ops, "execution_order": list(ops.keys())}
    tgt = index_lookahead_routers(dag, weight_residency_tier, skips={})["param::block.0.ffn.expert.0.up.weight"][0]
    assert tgt.router_transposed is False  # mm (True) ^ hot aten::t (True) == False

    # Asymmetric 4x4 weight W [E, H]: x @ W.T selects expert 2, while x @ W selects expert 1!
    W = np.array([
        [0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
        [5.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
    ], dtype=np.float32)
    res_np = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    out_np = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    slots = {"act::b0_res": 0, "param::block.1.ffn.router.weight": 1}

    FakeT = _triton_fake_tensor_cls()
    _patch_triton_lookahead_ops(monkeypatch, FakeT)
    assert t_moe._predict_triton_lookahead(slots, [FakeT(res_np), FakeT(W)], tgt, FakeT(out_np)) == [2]
    if _has_torch_branch():
        import torch
        from neurobrix.pytorch.core.runtime.graph.expert_store import _predict_torch_lookahead
        on_card = _card_tensor(torch)
        assert _predict_torch_lookahead(slots, [on_card(res_np), on_card(W)], tgt, on_card(out_np)) == [2]
