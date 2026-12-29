"""The routed experts an expert store reads from the container's files are not host memory: the plan's host footprint
prices the dense part and the pinned experts of a discrete store, never the experts left in the files, on both Prism
twins; the KV host tier, which gets the installed RAM less that footprint, gets their bytes back.

Unit scope: a synthetic routed topology on a stubbed card and host, no container, no card.
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.pytorch.prism import host_footprint as pt_host
from neurobrix.triton.prism import host_footprint as tr_host
from tests.unit.prism.test_an_expert_store_is_never_refused_for_the_host_budget import (
    EXPERT_MB, EXPERTS, LAYERS, MB, TWINS, _topology)

DT = {"float16": 2, "bfloat16": 2, "float32": 4}
DENSE_MB, ROUTED_MB = 1_712, LAYERS * EXPERTS * EXPERT_MB


def _plan(pinned_mb):
    alloc = NS(device="cuda:0", dtype="float16", shard_map={"s0": "cpu"}, strategy="expert_store",
               expert_host_pinned_mb=pinned_mb)
    mem = NS(weight_bytes=(DENSE_MB + ROUTED_MB) * MB, activation_bytes=0, overhead_bytes=0)
    return NS(components={"lm": alloc}, component_memory={"lm": mem}, loading_mode="lazy")


def _steady(topo_mod, engine, pinned_mb, unified=False):
    topologies = {"lm": _topology(topo_mod)}
    plan = _plan(pinned_mb)
    held = topo_mod.file_held_expert_bytes(topologies, plan, None, lambda device, profile: unified)
    names = [n for l in topologies["lm"].layers for n in l.expert_weight_names]
    keys = {"lm": {n: EXPERT_MB * MB // 4 for n in names}}               # gate and up: a quarter each, down: a half
    keys["lm"].update({n: EXPERT_MB * MB // 2 for n in names if "down_proj" in n})
    keys["lm"]["model.layers.0.input_layernorm.weight"] = DENSE_MB * MB
    shards = {"lm": {"s0": sum(keys["lm"].values())}}
    common = dict(load_workers=1, pinned_in_flight=1, file_held_bytes=held)
    if topo_mod.__name__.startswith("neurobrix.pytorch"):
        f = pt_host.host_footprint(plan, keys, shards, None, DT, **common)
    else:
        f = tr_host.host_footprint(plan, keys, shards, engine, None, DT, lambda k: True, **common)
    return f["steady"]["lm"] / MB


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_a_store_that_pins_every_expert_holds_all_its_weights(solver_mod, topo_mod, mode):
    assert _steady(topo_mod, mode, None) == DENSE_MB + ROUTED_MB


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
@pytest.mark.parametrize("pinned_mb", [0.0, 6_004.0])
def test_the_experts_left_in_the_files_are_not_host_memory(solver_mod, topo_mod, mode, pinned_mb):
    pinned_experts_mb = int(pinned_mb // EXPERT_MB) * EXPERT_MB
    assert _steady(topo_mod, mode, pinned_mb) == DENSE_MB + pinned_experts_mb


def test_the_triton_prism_prices_the_compiled_engine_by_the_same_rule():
    from neurobrix.triton.prism import expert_topology as topo_mod
    assert _steady(topo_mod, "compiled", 0.0) == DENSE_MB


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_solver_hands_the_file_held_bytes_to_the_footprint(solver_mod, topo_mod, mode, monkeypatch):
    """The solver's own pricing step passes what the topology says (the wiring, not the arithmetic)."""
    if solver_mod.__name__.startswith("neurobrix.pytorch"):
        pytest.importorskip("torch")
    s = solver_mod.PrismSolver()
    s._mode, s._expert_topology = mode, {"lm": _topology(topo_mod)}
    seen = {}

    def _priced(*args, **kw):
        seen.update(kw)
        raise StopIteration                       # the call is what this test reads; nothing after it runs
    host_mod = pt_host if solver_mod.__name__.startswith("neurobrix.pytorch") else tr_host
    monkeypatch.setattr(host_mod, "host_footprint", _priced)
    monkeypatch.setattr(solver_mod.load_ceiling, "settle", lambda plan, prof, price, *a: price(1))
    monkeypatch.setattr(solver_mod, "unified_device_bytes", lambda *a: 0)
    monkeypatch.setattr(solver_mod, "_device_is_unified", lambda device, profile: False)
    for name in ("_weight_sizes_by_component", "_stored_dtypes_by_component", "_output_bytes", "_peak_loaded_bytes"):
        monkeypatch.setattr(s, name, lambda *a: {} if "by_component" in name else 0)
    monkeypatch.setattr(s, "_streamed_loads", lambda plan: {})
    container = NS(get_shard_sizes=lambda: {}, cache_path=None)
    profile = NS(cpu=None, devices=[])
    with pytest.raises(StopIteration):
        s._price_host_footprint(_plan(0.0), profile, container, [])
    assert seen["file_held_bytes"] == {"lm": ROUTED_MB * MB}


def test_the_kv_host_tier_gets_the_bytes_back(monkeypatch):
    from neurobrix.core.state import kv_tier
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: None)
    monkeypatch.setattr(kv_tier, "host_pages_page_locked", lambda profile: True)
    monkeypatch.setattr(kv_tier, "KVTier", lambda budget, *a, **k: budget)
    monkeypatch.setattr(kv_tier, "host_tier_pays_off", lambda *a, **k: (True, ""))
    profile = NS(cpu=NS(ram_mb=64_000))

    def tier(side_mb):
        plan = NS(kv_cache_plan=NS(max_cache_len=16), host_footprint={"total_bytes": int(side_mb * MB)})
        return kv_tier.kv_tier_for(plan, profile, backend=NS())[0]
    assert tier(DENSE_MB) - tier(DENSE_MB + ROUTED_MB) == pytest.approx(ROUTED_MB)
