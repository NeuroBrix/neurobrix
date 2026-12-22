"""An expert store is never refused because its routed experts exceed the host budget - both Prism twins.

A routed component on a discrete card used to need EVERY weight pinned under the host budget (`_try_zero3`): a
57.6 GB model on a 48 GB host rung was refused the store and streamed its layers (~19 GB uploaded per token).
Now the host holds the dense part for certain and the experts the budget pins, the most routed first (else in
layer order); every other expert is read from the container's files (the unified store's brick,
core/runtime/expert_files.py). The card's expert cache is still sized from what the card has free after the dense
part and the reserves.

Unit scope: a synthetic routed topology on a stubbed card and host, no container, no card. Each cell runs on the
PyTorch Prism and on its Triton twin.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism import expert_topology as pt_topo, solver as pt_solver
from neurobrix.triton.prism import expert_topology as tr_topo, solver as tr_solver

pytestmark = pytest.mark.usefixtures("branch_side")   # the streamed plan prices its pieces' constants from vendor files (tests/conftest.py)

MB = 1024 * 1024
LAYERS, EXPERTS, TOP_K, EXPERT_MB = 24, 64, 6, 8          # 12 288 MB of routed experts
WEIGHT_MB, HOST_MB = 14_000, 8_000                         # every weight over the host budget
TWINS = [pytest.param(pt_solver, pt_topo, "compiled", id="pytorch"),
         pytest.param(tr_solver, tr_topo, "triton", id="triton")]


def _engine(topo_mod, engine):
    """The engine keyword the Triton twin's expert-file rules take; the PyTorch Prism plans the compiled engine only,
    so its rules take none."""
    return {} if topo_mod is pt_topo else {"engine": engine}


def _topology(topo_mod):
    layers = []
    for i in range(LAYERS):
        names = tuple(f"model.layers.{i}.mlp.experts.{e}.{p}_proj.weight" for p in ("gate", "up", "down")
                      for e in range(EXPERTS))
        layers.append(topo_mod.RoutedLayer(op_uid=f"moe::{i}", block=i, n_experts=EXPERTS, top_k=TOP_K,
                                           norm_topk_prob=None, expert_bytes=EXPERT_MB * MB, shared_bytes=0,
                                           expert_weight_names=names, key=f"param::{names[0]}"))
    return topo_mod.ExpertTopology(component="lm", layers=layers)


def _solver(solver_mod, topo_mod, mode, usable_mb=13_000.0, host_mb=HOST_MB):
    s = solver_mod.PrismSolver()
    s._mode = mode
    s._lm_component_name = "lm"
    s._target_dtype_str = "float16"
    s._expert_topology = {"lm": _topology(topo_mod)}
    s._estimate_kv_cache_bytes = lambda c, d: int(600 * MB)
    s._parse_blocks = lambda c, n: {"block_sizes": {0: 400.0, 1: 400.0}}
    s._usable_mb = lambda dev: usable_mb
    s._get_component_dtype = lambda c, n: "float16"
    s._loads_on_demand = lambda strat: False
    s._live_activation_mb = lambda mem, dev=None: float(mem.activation_mb)   # the arena factor: its own tests
    s._host_budget_mb = lambda profile: float(host_mb)
    s._refuse_unheld_expert_files = lambda container, name, alloc: None   # the dtype rule: its own test
    s._fresh_devices = lambda devices: list(devices)
    s._whole_usable_mb = lambda dev: usable_mb
    s._place_component_fgp = lambda *a: None
    s._arena_over_allocation = lambda *a: None
    s._stream_declaration = lambda *a: None
    s._spatial_component_tiling = lambda *a: None
    s._record_rung_tiling_decline = lambda *a: None
    s._deferred_drain_floor_mb = lambda dev: 0.0
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0, has_unified_memory=False)],
                              cpu=SimpleNamespace(ram_mb=host_mb * 2))
    dev = SimpleNamespace(device_string="cuda:0", capacity_mb=16_000.0, budget_mb=16_000.0,
                          free_mb=16_000.0, recommended_mb=16_000.0, tile_rung_mb=0.0,
                          get_cost_multiplier=lambda d: 1.0, spec=SimpleNamespace(has_unified_memory=False))
    return s, profile, [dev]


def _mem(solver_mod, w, a=2_000, o=700):
    return solver_mod.ComponentMemory(component_name="lm", weight_bytes=int(w * MB), activation_bytes=int(a * MB),
                                      overhead_bytes=int(o * MB))


def _plan(solver_mod):
    alloc = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                           architecture="volta", vendor="nvidia", strategy="zero3")
    return SimpleNamespace(strategy="zero3", components={"lm": alloc},
                           component_memory={"lm": _mem(solver_mod, WEIGHT_MB)},
                           kv_cache_plan=SimpleNamespace(memory_bytes=int(500 * MB)), total_memory_mb=0.0)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_zero3_is_not_refused_when_the_experts_exceed_the_host_budget(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    s, prof, devs = _solver(solver_mod, topo_mod, mode)
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "float16")
    got = s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, container)
    assert got is not None, "the store was refused: every routed expert was asked to fit the host budget"
    assert got[0]["lm"][0] == "zero3:cuda:0"


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_a_dense_part_over_the_host_budget_is_still_refused(solver_mod, topo_mod, mode):
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=1_000)
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, None) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_store_pins_up_to_the_host_budget_and_reads_the_rest_from_the_files(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    s, prof, devs = _solver(solver_mod, topo_mod, mode)
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "float16")
    plan = _plan(solver_mod)
    s._zero3_resident_budgets(container, plan, devs, prof)
    lm = plan.components["lm"]
    assert lm.strategy == "expert_store", lm.strategy               # not refused, not streamed
    routed = LAYERS * EXPERTS * EXPERT_MB
    dense = WEIGHT_MB - routed
    assert lm.resident_weight_mb == dense
    assert lm.expert_host_pinned_mb == HOST_MB - dense               # pinned to the host budget, no more
    assert not lm.expert_files                                       # the unified store's flag stays unified-only
    held = s._file_backed_experts(plan, prof, container)["lm"]
    pinned_experts = int(lm.expert_host_pinned_mb // EXPERT_MB)
    assert len(held) == (LAYERS * EXPERTS - pinned_experts) * 3
    # layer order without a routing record: the first layers pinned, the last ones read from the files
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in held
    assert f"model.layers.{LAYERS - 1}.mlp.experts.{EXPERTS - 1}.down_proj.weight" in held


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_a_host_that_pins_every_expert_reads_none_from_the_files(solver_mod, topo_mod, mode):
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=64_000)
    plan = _plan(solver_mod)
    s._zero3_resident_budgets(None, plan, devs, prof)
    assert plan.components["lm"].strategy == "expert_store"
    assert plan.components["lm"].expert_host_pinned_mb is None
    assert s._file_backed_experts(plan, prof, None) == {}


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_card_cache_follows_the_free_figure(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    caches = []
    for i, usable in enumerate((13_000.0, 12_000.0)):
        s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=usable)
        container = _write_weights_index(tmp_path / f"u{i}", s._expert_topology["lm"], "float16")
        plan = _plan(solver_mod)
        s._zero3_resident_budgets(container, plan, devs, prof)
        caches.append(plan.components["lm"].expert_cache_mb)
    # usable - held (lm live 2 000 + 700 - KV estimate 600 + KV planned 500) - dense
    dense = WEIGHT_MB - LAYERS * EXPERTS * EXPERT_MB
    assert caches == [13_000 - 2_600 - dense, 12_000 - 2_600 - dense], caches


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_host_side_travels_with_the_plan_and_is_stated(solver_mod, topo_mod, mode, tmp_path):
    alloc = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=1.0,
                                           architecture="volta", vendor="nvidia", strategy="expert_store",
                                           expert_cache_mb=4_000.0, expert_host_pinned_mb=6_000.0)
    plan = solver_mod.ExecutionPlan(components={"lm": alloc}, target_dtype="float16", total_memory_mb=1.0,
                                    component_memory={}, strategy="zero3")
    plan.save(tmp_path / "plan.json")
    back = solver_mod.ExecutionPlan.load(tmp_path / "plan.json")
    assert back.components["lm"].expert_host_pinned_mb == 6_000.0
    assert solver_mod.plan_record(plan)["components"][0]["expert_store"]["expert_host_pinned_mb"] == 6_000.0
    text = solver_mod.explain_plan(plan)
    assert "6000 MB of experts pinned" in text and "layer order" in text, text


def test_the_fill_order_is_the_most_routed_first_else_layer_order():
    from neurobrix.core.runtime.expert_residency import expert_fill_order
    layers = {"a": 3, "b": 2}
    assert expert_fill_order(layers) == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1)]
    freq = {"a": [1, 9, 0], "b": [5, 9]}
    assert expert_fill_order(layers, freq) == [("a", 1), ("b", 1), ("b", 0), ("a", 0), ("a", 2)]
    assert expert_fill_order(layers, {"a": [1, 9, 0]}) == expert_fill_order(layers)   # a layer uncounted


def test_the_host_homes_pin_while_one_more_expert_fits():
    from neurobrix.core.runtime.expert_residency import FILE, PINNED, expert_host_homes
    layers = {"a": 3, "b": 2}
    assert expert_host_homes(layers, 10, None) == {"a": {0: PINNED, 1: PINNED, 2: PINNED},
                                                   "b": {0: PINNED, 1: PINNED}}
    homes = expert_host_homes(layers, 10, 25, {"a": [1, 9, 0], "b": [5, 9]})
    assert homes == {"a": {1: PINNED, 0: FILE, 2: FILE}, "b": {1: PINNED, 0: FILE}}


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_prism_prefers_expert_store_over_layer_streaming(solver_mod, topo_mod, mode):
    s, prof, _ = _solver(solver_mod, topo_mod, mode)
    prof.topology = None
    prof.cpu.cores = 16
    assert s._score_strategy("zero3", {"lm": ("zero3:cuda:0", {})}, prof) > s._score_strategy(
        "layer_streaming", {"lm": ("cuda:0", {})}, prof)
    alloc = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=1.0,
                                           architecture="volta", vendor="nvidia", strategy="expert_store",
                                           expert_cache_mb=4_000.0)
    plan = solver_mod.ExecutionPlan(components={"lm": alloc}, target_dtype="float16", total_memory_mb=1.0,
                                    component_memory={}, strategy="zero3")
    text = solver_mod.explain_plan(plan)
    assert "most routed first" in text and "layer order" in text, text


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_b1_oversized_zero3_moe_is_declined_when_expert_store_does_not_fit_the_card(solver_mod, topo_mod, mode):
    """B1: when usable card room cannot hold dense + minimum expert cache, the component stays zero3 and
    pins ALL weights on the host, so it must be declined when full weight_mb exceeds host_budget_mb."""
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=3_500.0, host_mb=HOST_MB)
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, None) is None
    assert s._try_lazy_sequential([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, None) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_b1_host_held_weight_mb_and_others_mb_never_undercount_zero3_moe(solver_mod, topo_mod, mode):
    """B1: host_held_weight_mb returns full weight_mb when alloc is None or strategy != expert_store."""
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=15_000)
    floor = s._expert_store_floor("lm", float(WEIGHT_MB), 1.0)
    z3_alloc = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                              architecture="volta", vendor="nvidia", strategy="zero3")
    assert topo_mod.host_held_weight_mb(floor, float(WEIGHT_MB)) == float(WEIGHT_MB)
    assert topo_mod.host_held_weight_mb(floor, float(WEIGHT_MB), z3_alloc) == float(WEIGHT_MB)
    # Two MoEs: one stays zero3 (14_000 MB), the other is expert_store (dense 1_712) -> 14_000 + 1_712 > 15_000 -> refuse!
    plan = _plan(solver_mod)
    plan.components["other_moe"] = solver_mod.ComponentAllocation(
        name="other_moe", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
        architecture="volta", vendor="nvidia", strategy="zero3")
    plan.component_memory["other_moe"] = _mem(solver_mod, WEIGHT_MB)
    s._expert_topology["other_moe"] = _topology(topo_mod)
    with pytest.raises(RuntimeError):
        topo_mod.pin_experts_to_host_budget(
            s._expert_store_floor, s._host_budget_mb,
            lambda d, p: False, None, None, plan, "lm", plan.components["lm"], prof)


def test_m1_n_experts_mismatch_in_routing_stats_is_refused_by_name(tmp_path):
    """m1: both expert_fill_order and routing_reuse.recorded_frequency refuse by name when n_experts differs."""
    import json
    from neurobrix.core.runtime.expert_residency import expert_fill_order
    from neurobrix.core.runtime.routing_reuse import recorded_frequency

    with pytest.raises(ValueError, match="experts"):
        expert_fill_order({"a": 4, "b": 2}, {"a": [1, 2], "b": [3, 4]})

    comp_dir = tmp_path / "components" / "lm"
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "profile.json").write_text(json.dumps({
        "routing_reuse": {"n_experts": 3, "frequency": {"l0": [1, 2, 3]}}
    }))
    with pytest.raises(ValueError, match="lm"):
        recorded_frequency(tmp_path, "lm", n_experts=4)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_m3_discrete_non_compute_stored_dtype_over_host_budget_declines_cleanly(solver_mod, topo_mod, mode, tmp_path):
    """m3: a discrete MoE stored in bfloat16 under a float16 plan past host budget declines cleanly at Prism
    entry instead of raising ZERO FALLBACK during settling."""
    import json
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=HOST_MB)
    # Restore real dtype check (do not stub _refuse_unheld_expert_files)
    comp = tmp_path / "components" / "lm"
    comp.mkdir(parents=True, exist_ok=True)
    tensors = {n: {"shard": "shard_000.safetensors", "dtype": "bfloat16"}
               for l in s._expert_topology["lm"].layers for n in l.expert_weight_names}
    (comp / "weights_index.json").write_text(json.dumps({"tensors": tensors}))
    container = SimpleNamespace(cache_path=tmp_path)
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, container) is None
    assert s._try_lazy_sequential([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, container) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_m4_room_mb_negative_refuses_instead_of_clamping_to_zero(solver_mod, topo_mod, mode):
    """m4: when dense parts alone exceed the host budget (room_mb < 0), pin_experts_to_host_budget refuses."""
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=1_000)
    plan = _plan(solver_mod)
    with pytest.raises(RuntimeError):
        topo_mod.pin_experts_to_host_budget(
            s._expert_store_floor, s._host_budget_mb,
            lambda d, p: False, None, None, plan, "lm", plan.components["lm"], prof)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_m7_one_host_ram_ledger_accounts_all_holders_and_extras(solver_mod, topo_mod, mode):
    """m7: one host-RAM ledger sums zero3, lazy_sequential+zero3/cpu, expert_store pinned share, and extensible
    holders against _host_budget_mb; _try_lazy_sequential and pin_experts_to_host_budget read it."""
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=6_000)
    # lm dense = 1712 MB (becomes expert_store), aux = 5000 MB (dense zero3) -> 1712 + 5000 = 6712 > 6000 -> decline
    lm_mem = _mem(solver_mod, WEIGHT_MB, a=2_000, o=700)
    aux_mem = _mem(solver_mod, 5_000, a=9_000, o=100)  # > usable_mb whole -> lands zero3:cuda:0, holds 5000 MB on host
    assert s._try_lazy_sequential([("lm", lm_mem), ("aux", aux_mem)], {}, devs, {}, prof, None) is None
    # Ledger API directly with extensible extra_mb (for #119 held pieces and decoded constants)
    ledger_mod = __import__(f"neurobrix.{mode if mode == 'triton' else 'pytorch'}.prism.host_ram_ledger",
                            fromlist=["price_host_ram_ledger"])
    led = ledger_mod.price_host_ram_ledger(
        {"lm": 1_712.0, "aux": 3_500.0}, 6_000.0, extra_mb={"decoded_constants": 1_000.0})
    assert led.total_mb == 6_212.0 and not led.fits


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_m2_prism_reads_routing_record_once_and_hands_decision_to_plan(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    """m2: Prism reads routing frequency once and attaches expert_host_homes + expert_frequency to alloc."""
    import json
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=HOST_MB)
    topo = s._expert_topology["lm"]
    freq = {l.key: [EXPERTS - e for e in range(EXPERTS)] for l in topo.layers}
    comp = tmp_path / "components" / "lm"
    comp.mkdir(parents=True, exist_ok=True)
    (comp / "profile.json").write_text(json.dumps({"routing_reuse": {"n_experts": EXPERTS, "frequency": freq}}))
    (comp / "weights_index.json").write_text(json.dumps({
        "tensors": {n: {"shard": "s.safetensors", "dtype": "float16"}
                    for l in topo.layers for n in l.expert_weight_names}}))
    container = SimpleNamespace(cache_path=tmp_path)
    plan = _plan(solver_mod)
    s._zero3_resident_budgets(container, plan, devs, prof)
    lm = plan.components["lm"]
    assert lm.expert_frequency == freq
    assert lm.expert_host_homes is not None
    # Round-trips through ExecutionPlan.save / load
    full_plan = solver_mod.ExecutionPlan(components={"lm": lm}, target_dtype="float16", total_memory_mb=1.0,
                                         component_memory={}, strategy="zero3")
    full_plan.save(tmp_path / "plan.json")
    back = solver_mod.ExecutionPlan.load(tmp_path / "plan.json")
    assert back.components["lm"].expert_host_homes == lm.expert_host_homes
    assert back.components["lm"].expert_frequency == freq


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_119_held_pieces_counted_directly_in_host_ram_ledger(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    """Held pieces (ExecutionPlan.layer_stream_host_held and HostHeldPieces) are counted
    directly in the ONE host-RAM ledger alongside zero3 / lazy_sequential+zero3 / expert_store holders."""
    from neurobrix.core.runtime.host_held import HostHeldPieces

    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=6_000)
    streamed_mem = _mem(solver_mod, 5_000, a=1_000, o=100)
    aux_mem = _mem(solver_mod, 3_000, a=1_000, o=100)
    allocs = {"streamed": ("cuda:0", {}), "aux": ("zero3:cuda:0", {})}
    mems = {"streamed": streamed_mem, "aux": aux_mem}

    # 1. Plan-level ExecutionPlan.layer_stream_host_held entry (4000 MB held) + aux zero3 (3000 MB) -> 7000 > 6000
    held_plan = {"streamed": {"pieces": [0, 1], "bytes": 4_000 * MB, "pinned": [0], "pinned_bytes": 2_000 * MB}}
    led = s._host_ram_ledger(allocs, mems, devs, prof, None, strategy="lazy_sequential",
                             layer_stream_host_held=held_plan)
    assert led.host_held_mb == {"streamed": 4_000.0}
    assert led.total_mb == 7_000.0 and not led.fits

    # 2. Live HostHeldPieces instance (HeldPiece.nbytes)
    tier = HostHeldPieces("streamed", {"pieces": [0, 1], "pinned": [0]})
    tier.pieces[0].keep(None, 2_000 * MB, None)
    tier.pieces[1].keep(None, 2_000 * MB, None)
    led_live = s._host_ram_ledger(allocs, mems, devs, prof, None, strategy="lazy_sequential",
                                  layer_stream_host_held={"streamed": tier})
    assert led_live.host_held_mb == {"streamed": 4_000.0}
    assert led_live.total_mb == 7_000.0 and not led_live.fits

    # 3. Discrete expert_store settling reads plan.layer_stream_host_held through the same ledger:
    # lm dense = 1712 MB + 4500 MB held pieces = 6212 > 6000 -> refused; at 7000 MB -> pins 788 MB.
    plan = _plan(solver_mod)
    plan.components["streamed"] = solver_mod.ComponentAllocation(
        name="streamed", devices=["cuda:0"], dtype="float16", memory_mb=5_000.0,
        architecture="volta", vendor="nvidia", strategy="single_gpu")
    plan.component_memory["streamed"] = streamed_mem
    plan.layer_stream_host_held = {"streamed": {"pieces": [0], "bytes": 4_500 * MB, "pinned": [], "pinned_bytes": 0}}
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "float16")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        s._zero3_resident_budgets(container, plan, devs, prof)

    plan7 = _plan(solver_mod)
    plan7.components["streamed"] = solver_mod.ComponentAllocation(
        name="streamed", devices=["cuda:0"], dtype="float16", memory_mb=5_000.0,
        architecture="volta", vendor="nvidia", strategy="single_gpu")
    plan7.component_memory["streamed"] = streamed_mem
    plan7.layer_stream_host_held = {"streamed": {"pieces": [0], "bytes": 4_500 * MB, "pinned": [], "pinned_bytes": 0}}
    s7, prof7, devs7 = _solver(solver_mod, topo_mod, mode, host_mb=7_000)
    s7._zero3_resident_budgets(container, plan7, devs7, prof7)
    assert plan7.components["lm"].expert_host_pinned_mb == 788.0


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_b1_narrowed_two_zero3_components_entry_predicts_store_settle_declines(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    """B1 narrowed: two zero3 components on one card; entry predicts expert_store for lm,
    settle sees aux's streaming window leaves lm below dense + floor so lm stays full zero3;
    the settled plan exceeds the host budget so Prism declines zero3 and steps down."""
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    branch = "triton" if mode == "triton" else "pytorch"
    cpu_mod = __import__(f"neurobrix.{branch}.prism.cpu_config", fromlist=["CPUConfig"])
    struct_mod = __import__(f"neurobrix.{branch}.prism.structure", fromlist=["DeviceBrand", "DeviceSpec", "PrismProfile"])
    of_mod = __import__(f"neurobrix.{branch}.prism.owed_facts", fromlist=["measure_owed"])

    spec = struct_mod.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16_000,
        compute_capability="7.0", supports_dtypes=["float32", "float16"],
        architecture="volta", brand=struct_mod.DeviceBrand.NVIDIA, unified_memory=False,
    )
    profile = struct_mod.PrismProfile(
        id="v100-host9g", vendor="nvidia", devices=[spec],
        cpu=cpu_mod.CPUConfig(model="Xeon", cores=8, threads=16, ram_mb=18_000, architecture="x86_64"),
    )
    aux_comp = SimpleNamespace(name="aux", profile={"config": {"creator_dtype": "float16"}})
    lm_comp = SimpleNamespace(name="lm", profile={"config": {"creator_dtype": "float16"}})

    _write_weights_index(tmp_path, _topology(topo_mod), "float16")

    class _Container:
        cache_path = tmp_path
        def get_manifest(self): return {"family": "image"}
        def get_neural_components(self): return [aux_comp, lm_comp]
        def get_component(self, name): return {"aux": aux_comp, "lm": lm_comp}.get(name)
        def get_graph(self, name): return {}
        def get_shard_sizes(self): return {}

    def _build_solver(*, allow_stream: bool):
        s = solver_mod.PrismSolver()
        s._expert_topology = {"lm": _topology(topo_mod)}
        s._lm_component_name = "lm"
        s._target_dtype_str = "float16"
        monkeypatch.setattr(of_mod, "measure_owed", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_prepare_devices", lambda _p: [
            solver_mod.DeviceState(device_string="cuda:0", capacity_mb=16_000.0, used_mb=0.0,
                                   live_free_mb=15_500.0, budget_mb=15_000.0, recommended_mb=15_000.0, spec=spec),
        ])
        monkeypatch.setattr(s, "_compute_memory", lambda *a, **kw: {
            "aux": _mem(solver_mod, 6_000, a=1_000, o=100),
            "lm": _mem(solver_mod, WEIGHT_MB, a=2_000, o=700),
        })
        monkeypatch.setattr(s, "_usable_mb", lambda dev: 10_000.0)
        if hasattr(s, "_whole_usable_mb"):              # the Triton twin's whole figure (net of its drain floor)
            monkeypatch.setattr(s, "_whole_usable_mb", lambda dev: 10_000.0)
        monkeypatch.setattr(s, "_host_budget_mb", lambda _p: 9_000.0)
        monkeypatch.setattr(s, "_parse_blocks", lambda c, n: {"block_sizes": {0: 2_400.0, 1: 2_400.0}} if n == "aux" else {"block_sizes": {0: 400.0, 1: 400.0}})
        monkeypatch.setattr(s, "_live_activation_mb", lambda mem, dev=None: float(mem.activation_mb))
        monkeypatch.setattr(s, "_get_component_dtype", lambda c, n: "float16")
        monkeypatch.setattr(s, "_loads_on_demand", lambda strat: False)
        monkeypatch.setattr(s, "_flow_topology", lambda *a, **kw: {})
        monkeypatch.setattr(s, "_kv_declared", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_read_lm_config", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_estimate_times", lambda *a, **kw: {})
        monkeypatch.setattr(s, "_detect_op_level_tiling_pairs", lambda *a, **kw: {})
        monkeypatch.setattr(s, "_weight_sizes_by_component", lambda *a, **kw: {
            "aux": {"w": 6_000 * MB}, "lm": {"w": WEIGHT_MB * MB},
        })
        if hasattr(s, "_assign_drain_cliffs"):       # the Triton twin's drain cliffs
            monkeypatch.setattr(s, "_assign_drain_cliffs", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_assign_attention_budgets", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_price_host_footprint", lambda *a, **kw: None)
        for name in ("_try_single_gpu", "_try_single_gpu_lifecycle", "_try_lazy_sequential",
                     "_try_op_level_tiling", "_try_cpu_execution", "_try_cpu_streaming"):
            monkeypatch.setattr(s, name, lambda *a, **kw: None)
        if allow_stream:
            def _stream(*a, **kw):
                s._layer_stream_window_bytes = int(4_000 * MB)
                s._layer_stream_partitions = {
                    "aux": SimpleNamespace(segments=[SimpleNamespace(index=0, first_op="0", last_op="1", op_count=2, weight_bytes=6_000 * MB, weight_names=["w"])], chunks=[], swapped=False, resident=[], total_weight_bytes=6_000 * MB),
                    "lm": SimpleNamespace(segments=[SimpleNamespace(index=0, first_op="0", last_op="1", op_count=2, weight_bytes=WEIGHT_MB * MB, weight_names=["w"])], chunks=[], swapped=False, resident=[], total_weight_bytes=WEIGHT_MB * MB),
                }
                s._layer_stream_graphs = {}
                s._layer_stream_cut_graphs = {"aux": {"tensors": {}, "execution_order": ["0", "1"], "ops": {op: {"op_type": "aten::add", "input_tensor_ids": [], "output_tensor_ids": [], "attributes": {}} for op in ("0", "1",)}}, "lm": {"tensors": {}, "execution_order": ["0", "1"], "ops": {op: {"op_type": "aten::add", "input_tensor_ids": [], "output_tensor_ids": [], "attributes": {}} for op in ("0", "1",)}}}
                s._layer_stream_moe = {}
                s._layer_stream_tilings = {}
                return {"aux": ("cuda:0", {}), "lm": ("cuda:0", {})}, s._prepare_devices(profile)
            monkeypatch.setattr(s, "_try_layer_streaming", _stream)
        else:
            monkeypatch.setattr(s, "_try_layer_streaming", lambda *a, **kw: None)
        return s

    # Entry check alone predicts store (6000 + 1712 = 7712 <= 9000):
    s_entry = _build_solver(allow_stream=True)
    mems = s_entry._compute_memory()
    assert s_entry._try_zero3(sorted(mems.items(), key=lambda x: -x[1].total_bytes), mems,
                              s_entry._prepare_devices(profile), {}, profile, _Container()) is not None

    # Full solve must decline zero3 once settled (6000 + 14000 = 20000 > 9000) and step down:
    plan = _build_solver(allow_stream=True).solve(_Container(), profile, solver_mod.InputConfig(batch_size=1), mode=mode)
    assert plan.strategy == "layer_streaming", plan.strategy
    assert any(name == "zero3" and "host" in reason.lower() for name, _score, reason in plan.rejected), plan.rejected

    # With no lower strategy available, zero3 is declined cleanly rather than overcommitting host RAM:
    with pytest.raises(RuntimeError, match="zero3 rejected: settled host RAM"):
        _build_solver(allow_stream=False).solve(_Container(), profile, solver_mod.InputConfig(batch_size=1), mode=mode)


def _write_weights_index(root, topo, dtype: str = "float16"):
    import json
    for comp_name in (topo.component,):
        comp = root / "components" / comp_name
        comp.mkdir(parents=True, exist_ok=True)
        tensors = {n: {"shard": "shard_000.safetensors", "dtype": dtype}
                   for l in topo.layers for n in l.expert_weight_names}
        (comp / "weights_index.json").write_text(json.dumps({"tensors": tensors}))
    return SimpleNamespace(cache_path=root)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_can_read_discrete_expert_files_returns_false_when_cache_absent(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    topo = _topology(topo_mod)
    assert topo_mod.can_read_discrete_expert_files(topo, None, "float16", **_engine(topo_mod, mode)) is False
    assert topo_mod.can_read_discrete_expert_files(topo, SimpleNamespace(cache_path=None), "float16", **_engine(topo_mod, mode)) is False
    assert topo_mod.can_read_discrete_expert_files(topo, SimpleNamespace(cache_path=tmp_path / "missing"), "float16",
                                             **_engine(topo_mod, mode)) is False


def test_compiled_file_backed_plan_rejected_when_page_release_unsupported(monkeypatch, tmp_path):
    import mmap
    s, prof, devs = _solver(pt_solver, pt_topo, "compiled")
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "float16")
    monkeypatch.delattr(mmap, "MADV_DONTNEED", raising=False)
    assert pt_topo.can_read_discrete_expert_files(s._expert_topology["lm"], container, "float16") is False
    assert s._try_zero3([("lm", _mem(pt_solver, WEIGHT_MB))], {}, devs, {}, prof, container) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_host_ledger_checks_resolved_compute_dtype(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    s, prof, devs = _solver(solver_mod, topo_mod, mode)
    # Stored in bfloat16, dominant dtype bfloat16, but resolved compute dtype is float16 (e.g. V100)
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "bfloat16")
    s._get_component_dtype = lambda c, n: "bfloat16"
    s._target_dtype_str = "float16"
    s._component_dtypes = {"lm": "float16"}
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, container) is None
    # Matching resolved compute dtype on the same index is accepted
    s._target_dtype_str = "bfloat16"
    s._component_dtypes = {"lm": "bfloat16"}
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, container) is not None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_two_discrete_expert_stores_coordinate_device_and_host(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=13_000.0, host_mb=8_000.0)
    t1 = _topology(topo_mod)
    t2 = topo_mod.ExpertTopology(
        component="lm2",
        layers=[topo_mod.RoutedLayer(
            op_uid=l.op_uid, block=l.block, n_experts=l.n_experts, top_k=l.top_k,
            norm_topk_prob=l.norm_topk_prob, expert_bytes=l.expert_bytes, shared_bytes=l.shared_bytes,
            expert_weight_names=tuple("lm2." + n for n in l.expert_weight_names), key="param::lm2." + l.key[7:],
        ) for l in t1.layers],
    )
    s._expert_topology = {"lm": t1, "lm2": t2}
    _write_weights_index(tmp_path, t1, "float16")
    container = _write_weights_index(tmp_path, t2, "float16")
    alloc1 = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                            architecture="volta", vendor="nvidia", strategy="zero3")
    alloc2 = solver_mod.ComponentAllocation(name="lm2", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                            architecture="volta", vendor="nvidia", strategy="zero3")
    plan = SimpleNamespace(
        strategy="zero3",
        components={"lm": alloc1, "lm2": alloc2},
        component_memory={"lm": _mem(solver_mod, WEIGHT_MB), "lm2": _mem(solver_mod, WEIGHT_MB)},
        kv_cache_plan=SimpleNamespace(memory_bytes=int(500 * MB)),
        total_memory_mb=0.0,
    )
    s._zero3_resident_budgets(container, plan, devs, prof)
    assert alloc1.strategy == "expert_store" and alloc2.strategy == "expert_store"
    dense = WEIGHT_MB - LAYERS * EXPERTS * EXPERT_MB
    assert alloc1.resident_weight_mb == dense and alloc2.resident_weight_mb == dense
    assert alloc1.expert_cache_mb >= TOP_K * EXPERT_MB and alloc2.expert_cache_mb >= TOP_K * EXPERT_MB
    routed = LAYERS * EXPERTS * EXPERT_MB
    pinned_1 = routed if alloc1.expert_host_pinned_mb is None else alloc1.expert_host_pinned_mb
    pinned_2 = routed if alloc2.expert_host_pinned_mb is None else alloc2.expert_host_pinned_mb
    total_pinned = dense * 2 + pinned_1 + pinned_2
    assert total_pinned <= 8_000.0


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_dense_host_refusal_uses_typed_exception(solver_mod, topo_mod, mode):
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["HostDenseBudgetError", "settle_candidate_host_budget"])
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=1_000)
    plan = _plan(solver_mod)
    with pytest.raises(hrl.HostDenseBudgetError):
        topo_mod.pin_experts_to_host_budget(
            s._expert_store_floor, s._host_budget_mb,
            lambda d, p: False, None, None, plan, "lm", plan.components["lm"], prof)
    # settle_candidate_host_budget declines on HostDenseBudgetError (not string matching), re-raises unrelated RuntimeError
    p, _cm, why = hrl.settle_candidate_host_budget(
        lambda *a: _plan(solver_mod), s._zero3_resident_budgets, s._host_ram_ledger, s.__dict__,
        None, "zero3", {"lm": ("zero3:cuda:0", {})}, devs,
        {"lm": _mem(solver_mod, WEIGHT_MB)}, {"lm": "float16"}, None, prof, None,
    )
    assert p is None and "dense weights" in why
    with pytest.raises(RuntimeError, match="unrelated"):
        hrl.settle_candidate_host_budget(
            lambda *a: _plan(solver_mod),
            lambda *a: (_ for _ in ()).throw(RuntimeError("unrelated needs for its dense weights")),
            s._host_ram_ledger, s.__dict__,
            None, "zero3", {"lm": ("zero3:cuda:0", {})}, devs,
            {"lm": _mem(solver_mod, WEIGHT_MB)}, {"lm": "float16"}, None, prof, None,
        )


def test_can_drop_pages_twin_pair_parity_and_pytorch_r34_isolation(monkeypatch):
    import mmap
    import subprocess
    import sys
    from nbxtensor.io import mapped_shards as MS
    from neurobrix.core.runtime import expert_files

    # Shared core holds neither copy
    assert not hasattr(expert_files, "can_drop_mapped_pages")
    assert hasattr(pt_topo, "can_drop_pages")
    assert getattr(tr_topo, "can_drop_pages", None) is MS.can_drop_pages

    # Twin pair drift check across all mmap states
    assert pt_topo.can_drop_pages() is MS.can_drop_pages()
    with monkeypatch.context() as mp:
        mp.setattr(mmap, "MADV_DONTNEED", 4, raising=False)
        mp.setattr(mmap, "mmap", type("_MadviseMmap", (), {"madvise": lambda self, *a: None}))
        assert pt_topo.can_drop_pages() is MS.can_drop_pages() is True
    monkeypatch.delattr(mmap, "MADV_DONTNEED", raising=False)
    assert pt_topo.can_drop_pages() is MS.can_drop_pages() is False
    monkeypatch.undo()
    monkeypatch.setattr(mmap, "mmap", type("_NoMadviseMmap", (), {}))
    assert pt_topo.can_drop_pages() is MS.can_drop_pages() is False

    # Calling PyTorch's check loads zero nbxtensor modules in sys.modules (R34):
    # 1) Direct module load without neurobrix.__init__ loads zero nbxtensor modules
    # 2) Importing neurobrix.pytorch.mapped_pages after neurobrix adds zero nbxtensor modules (no nbxtensor.io)
    probe = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('_pt_mp', 'src/neurobrix/pytorch/mapped_pages.py'); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert isinstance(mod.can_drop_pages(), bool); "
        "assert [k for k in sys.modules if k == 'nbxtensor' or k.startswith('nbxtensor.')] == []; "
        "import neurobrix; "
        "before = {k for k in sys.modules if k == 'nbxtensor' or k.startswith('nbxtensor.')}; "
        "from neurobrix.pytorch.mapped_pages import can_drop_pages; "
        "assert isinstance(can_drop_pages(), bool); "
        "after = {k for k in sys.modules if k == 'nbxtensor' or k.startswith('nbxtensor.')}; "
        "assert after == before, sorted(after - before); "
        "assert 'nbxtensor.io.mapped_shards' not in sys.modules"
    )
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_page_release_unsupported_uses_distinct_typed_exception(solver_mod, topo_mod, mode, monkeypatch, tmp_path):
    import mmap
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(
        f"neurobrix.{branch}.prism.host_ram_ledger",
        fromlist=["HostDenseBudgetError", "HostPageReleaseUnsupportedError", "settle_candidate_host_budget"],
    )
    assert issubclass(hrl.HostPageReleaseUnsupportedError, RuntimeError)
    assert not issubclass(hrl.HostPageReleaseUnsupportedError, hrl.HostDenseBudgetError)

    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=5_000)
    plan = _plan(solver_mod)
    container = _write_weights_index(tmp_path, s._expert_topology["lm"], "float16")
    monkeypatch.delattr(mmap, "MADV_DONTNEED", raising=False)

    with pytest.raises(hrl.HostPageReleaseUnsupportedError) as exc_info:
        topo_mod.pin_experts_to_host_budget(
            s._expert_store_floor, s._host_budget_mb,
            lambda d, p: False, None, container, plan, "lm", plan.components["lm"], prof,
            **({} if topo_mod is pt_topo else {"engine": "compiled"}),
        )
    assert not isinstance(exc_info.value, hrl.HostDenseBudgetError)

    with pytest.raises(hrl.HostPageReleaseUnsupportedError):
        topo_mod.refuse_unheld_expert_files(s._expert_topology["lm"], container, "lm", plan.components["lm"],
                                            **_engine(topo_mod, "compiled"))

    # settle_candidate_host_budget explicitly declines HostPageReleaseUnsupportedError so Prism steps down
    p, _cm, why = hrl.settle_candidate_host_budget(
        lambda *a: _plan(solver_mod),
        lambda *a: (_ for _ in ()).throw(hrl.HostPageReleaseUnsupportedError("lm")),
        s._host_ram_ledger, s.__dict__,
        container, "zero3", {"lm": ("zero3:cuda:0", {})}, devs,
        {"lm": _mem(solver_mod, WEIGHT_MB)}, {"lm": "float16"}, None, prof, None,
    )
    assert p is None and "madvise(MADV_DONTNEED)" in why
    if mode == "compiled":
        p2, _cm2, why2 = hrl.settle_candidate_host_budget(
            lambda *a: _plan(solver_mod), s._zero3_resident_budgets, s._host_ram_ledger, s.__dict__,
            container, "zero3", {"lm": ("zero3:cuda:0", {})}, devs,
            {"lm": _mem(solver_mod, WEIGHT_MB)}, {"lm": "float16"}, None, prof, None,
        )
        assert p2 is None and "madvise(MADV_DONTNEED)" in why2


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_store_budget_with_peers_does_not_fall_back_when_peer_floor_fails(solver_mod, topo_mod, mode):
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["store_budget_with_peers"])
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=6_000.0)
    s._expert_topology["lm2"] = _topology(topo_mod)
    plan = _plan(solver_mod)
    plan.components["lm2"] = solver_mod.ComponentAllocation(
        name="lm2", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
        architecture="volta", vendor="nvidia", strategy="zero3")
    plan.component_memory["lm2"] = _mem(solver_mod, WEIGHT_MB)
    # lm fits solo (room=6000), but reserving lm2's floor leaves room < lm's floor -> store_budget returns None
    calls = []
    def fake_store_budget(name, weight_mb, avail_mb, mult):
        calls.append(avail_mb)
        return (1712.0, 200.0) if avail_mb > 3_500.0 else None
    ops = dict(s._zero3_ops())
    ops["store_budget"] = fake_store_budget
    ops["usable_mb"] = lambda d: 4_000.0
    got = hrl.store_budget_with_peers(
        ops, ["lm", "lm2"], "lm", plan, {"cuda:0": devs[0]}, devs[0], prof, None,
        {}, "lm", 0, 0, 4_000.0, 0.0, float(WEIGHT_MB), 1.0,
    )
    assert len(calls) == 2
    assert got is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_compulsory_host_weights_reserved_before_optional_pinning(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    import json
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    # Two 4000 MB MoEs (2000 dense + 2000 routed) on 8000 MB host:
    # A is file-compatible (float16 stored & compute); B is bf16 stored / f16 compute (must pin all 4000 MB!).
    dense_mb = 2_000.0
    routed = {"a": 10_000.0, "b": 2_000.0}
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=16_000.0, host_mb=8_000.0)
    s._expert_store_floor = lambda n, w, m: (dense_mb, 200.0, routed[n])
    s._expert_store_budget = lambda n, w, r, m: (dense_mb, 500.0) if r >= dense_mb + 200.0 else None

    def _topo_for(comp_name):
        layers = [topo_mod.RoutedLayer(
            op_uid="moe::0", block=0, n_experts=4, top_k=2, norm_topk_prob=None,
            expert_bytes=int(500 * MB), shared_bytes=0,
            expert_weight_names=tuple(f"{comp_name}.layers.0.experts.{e}.weight" for e in range(4)),
            key=f"param::{comp_name}.layers.0.experts.0.weight",
        )]
        return topo_mod.ExpertTopology(component=comp_name, layers=layers)

    t_a = _topo_for("a")
    t_b = _topo_for("b")
    s._expert_topology = {"a": t_a, "b": t_b}
    s._component_dtypes = {"a": "float16", "b": "float16"}
    for comp_name, topo, dtype in (("a", t_a, "float16"), ("b", t_b, "bfloat16")):
        comp = tmp_path / "components" / comp_name
        comp.mkdir(parents=True, exist_ok=True)
        tensors = {n: {"shard": "s.safetensors", "dtype": dtype}
                   for l in topo.layers for n in l.expert_weight_names}
        (comp / "weights_index.json").write_text(json.dumps({"tensors": tensors}))
    container = SimpleNamespace(cache_path=tmp_path)

    alloc_a = solver_mod.ComponentAllocation(name="a", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                            architecture="volta", vendor="nvidia", strategy="zero3")
    alloc_b = solver_mod.ComponentAllocation(name="b", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                            architecture="volta", vendor="nvidia", strategy="zero3")
    plan = SimpleNamespace(
        strategy="zero3",
        components={"a": alloc_a, "b": alloc_b},
        component_memory={"a": _mem(solver_mod, 12_000.0), "b": _mem(solver_mod, 4_000.0)},
        kv_cache_plan=SimpleNamespace(memory_bytes=int(200 * MB)),
        total_memory_mb=0.0,
    )
    s._zero3_resident_budgets(container, plan, devs, prof)
    # b cannot use file views -> all 4000 MB compulsory (expert_host_pinned_mb stays None); a pins <= 2000 MB
    assert alloc_a.strategy == "expert_store" and alloc_b.strategy == "expert_store"
    assert alloc_b.expert_host_pinned_mb is None
    assert alloc_a.expert_host_pinned_mb == pytest.approx(2_000.0)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_discrete_store_can_read_files_returns_false_when_cache_absent(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["discrete_store_can_read_files"])
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    topo = _topology(topo_mod)
    alloc = solver_mod.ComponentAllocation(
        name="lm", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
        architecture="volta", vendor="nvidia", strategy="expert_store",
    )
    args = (({"lm": topo}, {"lm": "float16"}, "float16", "lm", alloc, topo_mod.can_read_discrete_expert_files)
            if topo_mod is pt_topo else
            ({"lm": topo}, {"lm": "float16"}, "float16", mode, "lm", alloc,
             topo_mod.can_read_discrete_expert_files, solver_mod.engine_of))
    assert hrl.discrete_store_can_read_files(None, *args) is False
    assert hrl.discrete_store_can_read_files(SimpleNamespace(cache_path=None), *args) is False
    assert hrl.discrete_store_can_read_files(SimpleNamespace(cache_path=tmp_path / "missing"), *args) is False
    valid = _write_weights_index(tmp_path, topo, "float16")
    assert hrl.discrete_store_can_read_files(valid, *args) is True


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_zero3_fallback_preserves_peer_store_device_floors(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    # Two 14_000 MB MoEs on one card (usable 4_000 MB, c1 window 800 MB, c1 dense=2_000+floor=1_000, c2 dense=1_200+floor=512).
    # c1 fits solo (4_000 >= 3_000) but not after c2 peer floor (4_000 - 1_712 = 2_288 < 3_000).
    # c1 ordinary zero3 fallback must still leave c2 peer floor so c2 stays expert_store!
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=4_000.0, host_mb=21_000.0)
    t1 = _topology(topo_mod)
    t2 = topo_mod.ExpertTopology(
        component="lm2",
        layers=[topo_mod.RoutedLayer(
            op_uid=l.op_uid, block=l.block, n_experts=l.n_experts, top_k=l.top_k,
            norm_topk_prob=l.norm_topk_prob, expert_bytes=l.expert_bytes, shared_bytes=l.shared_bytes,
            expert_weight_names=tuple("lm2." + n for n in l.expert_weight_names), key="param::lm2." + l.key[7:],
        ) for l in t1.layers],
    )
    s._expert_topology = {"lm": t1, "lm2": t2}
    s._expert_store_floor = lambda n, w, m: (2_000.0, 1_000.0, 12_000.0) if n == "lm" else (1_200.0, 512.0, 12_800.0)
    def _budget(n, w, r, m):
        dense, fl, routed = s._expert_store_floor(n, w, m)
        if not (dense + fl <= r < w):
            return None
        return dense, float(min(r - dense, routed))
    s._expert_store_budget = _budget
    _write_weights_index(tmp_path, t1, "float16")
    container = _write_weights_index(tmp_path, t2, "float16")
    a1 = solver_mod.ComponentAllocation(name="lm", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                        architecture="volta", vendor="nvidia", strategy="zero3")
    a2 = solver_mod.ComponentAllocation(name="lm2", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                        architecture="volta", vendor="nvidia", strategy="zero3")
    plan = SimpleNamespace(
        strategy="zero3",
        components={"lm": a1, "lm2": a2},
        component_memory={"lm": _mem(solver_mod, WEIGHT_MB, a=0, o=0), "lm2": _mem(solver_mod, WEIGHT_MB, a=0, o=0)},
        kv_cache_plan=None,
        total_memory_mb=0.0,
    )
    s._zero3_resident_budgets(container, plan, devs, prof)
    assert a1.strategy == "zero3"
    assert a1.resident_weight_mb <= 4_000.0 - 1_712.0 - 800.0
    assert a2.strategy == "expert_store"


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_fractional_cache_floor_preserved_and_validated(solver_mod, topo_mod, mode):
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["store_budget_with_peers"])
    # Two stores: 10 MiB dense + 1.5 MiB floor each, 23 MiB total room -> 11.5 MiB for first store -> 1.5 MiB cache
    expert_bytes = int(1.5 * MB) // 2
    t1 = topo_mod.ExpertTopology("lm", [topo_mod.RoutedLayer(
        op_uid="m0", block=0, n_experts=20, top_k=2, norm_topk_prob=None,
        expert_bytes=expert_bytes, shared_bytes=0, expert_weight_names=(), key="param::lm.0",
    )])
    t2 = topo_mod.ExpertTopology("lm2", [topo_mod.RoutedLayer(
        op_uid="m0", block=0, n_experts=20, top_k=2, norm_topk_prob=None,
        expert_bytes=expert_bytes, shared_bytes=0, expert_weight_names=(), key="param::lm2.0",
    )])
    topos = {"lm": t1, "lm2": t2}
    res = topo_mod.expert_store_budget(topos, "lm", 25.0, 11.5, 1.0)
    assert res is not None
    assert res[1] >= 1.5
    assert int(res[1] * MB // expert_bytes) >= 2

    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=23.0, host_mb=100.0)
    s._expert_topology = topos
    plan = _plan(solver_mod)
    plan.components["lm2"] = solver_mod.ComponentAllocation(
        name="lm2", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
        architecture="volta", vendor="nvidia", strategy="zero3")
    plan.component_memory["lm"] = _mem(solver_mod, 25, a=0, o=0)
    plan.component_memory["lm2"] = _mem(solver_mod, 25, a=0, o=0)
    got = hrl.store_budget_with_peers(
        s._zero3_ops(), ["lm", "lm2"], "lm", plan, {"cuda:0": devs[0]}, devs[0], prof, None,
        {}, "lm", 0, 0, 23.0, 0.0, 25.0, 1.0,
    )
    assert got is not None and got[1] >= 1.5
    # store_budget_with_peers also rejects a store grant whose cache is below floor
    bad_ops = dict(s._zero3_ops())
    bad_ops["store_budget"] = lambda n, w, r, m: (10.0, 1.0)
    assert hrl.store_budget_with_peers(
        bad_ops, ["lm"], "lm", plan, {"cuda:0": devs[0]}, devs[0], prof, None,
        {}, "lm", 0, 0, 23.0, 0.0, 25.0, 1.0,
    ) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_unified_multi_store_shortfall_declines_into_rejected(solver_mod, topo_mod, mode, tmp_path):
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["settle_candidate_host_budget", "UnifiedExpertStoreRoomError"])
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=2_000.0, host_mb=64_000.0)
    prof.devices[0].has_unified_memory = True
    devs[0].spec.has_unified_memory = True
    devs[0].device_string = "mps:0"
    s._graph_constants_mb = lambda *a: 0.0
    t1 = _topology(topo_mod)
    t2 = topo_mod.ExpertTopology(
        component="lm2",
        layers=[topo_mod.RoutedLayer(
            op_uid=l.op_uid, block=l.block, n_experts=l.n_experts, top_k=l.top_k,
            norm_topk_prob=l.norm_topk_prob, expert_bytes=l.expert_bytes, shared_bytes=l.shared_bytes,
            expert_weight_names=tuple("lm2." + n for n in l.expert_weight_names), key="param::lm2." + l.key[7:],
        ) for l in t1.layers],
    )
    s._expert_topology = {"lm": t1, "lm2": t2}
    _write_weights_index(tmp_path, t1, "float16")
    container = _write_weights_index(tmp_path, t2, "float16")

    def _build(allocs, cm, d, cd, p, strat):
        a1 = solver_mod.ComponentAllocation(name="lm", devices=["mps:0"], dtype="float16", memory_mb=0.0,
                                            architecture="apple_silicon", vendor="apple", strategy="expert_store")
        a2 = solver_mod.ComponentAllocation(name="lm2", devices=["mps:0"], dtype="float16", memory_mb=0.0,
                                            architecture="apple_silicon", vendor="apple", strategy="expert_store")
        return SimpleNamespace(
            strategy=strat, components={"lm": a1, "lm2": a2}, component_memory=cm,
            kv_cache_plan=None, total_memory_mb=0.0,
        )

    mems = {"lm": _mem(solver_mod, WEIGHT_MB, a=0, o=0), "lm2": _mem(solver_mod, WEIGHT_MB, a=0, o=0)}
    p, _cm, why = hrl.settle_candidate_host_budget(
        _build, s._zero3_resident_budgets, s._host_ram_ledger, s.__dict__,
        container, "lazy_sequential", {"lm": ("mps:0", {}), "lm2": ("mps:0", {})}, devs,
        mems, {"lm": "float16", "lm2": "float16"}, None, prof, None,
    )
    assert p is None and why is not None and "top_k" in why

    # When peer floors fit, settle accepts both unified expert stores cleanly
    s_ok, prof_ok, devs_ok = _solver(solver_mod, topo_mod, mode, usable_mb=4_000.0, host_mb=64_000.0)
    prof_ok.devices[0].has_unified_memory = True
    devs_ok[0].spec.has_unified_memory = True
    devs_ok[0].device_string = "mps:0"
    s_ok._graph_constants_mb = lambda *a: 0.0
    s_ok._expert_topology = {"lm": t1, "lm2": t2}
    p_ok, _cm_ok, why_ok = hrl.settle_candidate_host_budget(
        _build, s_ok._zero3_resident_budgets, s_ok._host_ram_ledger, s_ok.__dict__,
        container, "lazy_sequential", {"lm": ("mps:0", {}), "lm2": ("mps:0", {})}, devs_ok,
        mems, {"lm": "float16", "lm2": "float16"}, None, prof_ok, None,
    )
    assert p_ok is not None and why_ok is None
    assert p_ok.components["lm"].strategy == "expert_store"
    assert p_ok.components["lm2"].strategy == "expert_store"


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_spread_experts_preserves_fractional_cache_and_validates_floor(
    solver_mod, topo_mod, mode, monkeypatch,
):
    """Partial spreading preserves fractional home expert_cache_mb (>= floor_mb) and refuses sub-floor results."""
    expert_bytes = int(0.75 * MB)
    n_experts, top_k = 4, 2
    floor_mb = top_k * expert_bytes / MB  # 1.5 MiB

    def _make_setup(cache_mb, layer_specs=None, curve=None):
        s, _prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=10.0, host_mb=100.0)
        specs = layer_specs or [(0, n_experts, top_k), (1, n_experts, top_k)]
        layers = [
            topo_mod.RoutedLayer(
                op_uid=f"moe::{b}", block=b, n_experts=ne, top_k=tk,
                norm_topk_prob=None, expert_bytes=expert_bytes, shared_bytes=0,
                expert_weight_names=tuple(
                    f"model.layers.{b}.mlp.experts.{e}.{proj}_proj.weight"
                    for proj in ("gate", "up", "down") for e in range(ne)
                ),
                key=f"param::model.layers.{b}.mlp.experts.0.gate_proj.weight",
            )
            for b, ne, tk in specs
        ]
        s._expert_topology = {"lm": topo_mod.ExpertTopology(component="lm", layers=layers)}
        s._moe_op_reserve_mb = lambda name, ls: 0.5
        dev0 = devs[0]
        dev1 = SimpleNamespace(
            device_string="cuda:1", capacity_mb=4.0, budget_mb=4.0, free_mb=4.0,
            recommended_mb=4.0, tile_rung_mb=0.0, get_cost_multiplier=lambda d: 1.0,
            spec=SimpleNamespace(has_unified_memory=False),
        )
        alloc = solver_mod.ComponentAllocation(
            name="lm", devices=["cuda:0"], dtype="float16", memory_mb=2.0,
            architecture="volta", vendor="nvidia", strategy="expert_store",
            resident_weight_mb=1.0, expert_cache_mb=cache_mb,
        )
        plan = SimpleNamespace(
            strategy="zero3", components={"lm": alloc},
            component_memory={"lm": _mem(solver_mod, 10.0, a=0, o=0)},
            total_memory_mb=2.0,
        )
        monkeypatch.setattr(topo_mod, "routing_reuse", lambda cache_path, comp: curve)
        return s, plan, alloc, [dev0, dev1]

    # 1. Partial spreading without reuse curve: block 1 placed on cuda:1, block 0 stays on home with 1.5 MiB cache.
    s, plan, alloc, devs = _make_setup(floor_mb)
    s._spread_experts(plan, "lm", alloc, devs, 1.0, container=SimpleNamespace(cache_path=None))
    assert alloc.expert_cards == {"cuda:1": {"blocks": [1, 1], "cache_mb": 3.0, "experts": 4}}
    assert alloc.expert_cache_mb == pytest.approx(floor_mb)
    assert int(alloc.expert_cache_mb * MB // expert_bytes) == top_k

    # 2. Partial spreading with reuse curve: home holds block 1 while block 0 keeps fractional 1.5 MiB cache.
    curve = [(1.0, 0.2), (8.0, 0.9)]
    s, plan, alloc, devs = _make_setup(
        4.5,
        layer_specs=[(0, n_experts, top_k), (1, n_experts, top_k), (2, n_experts, top_k)],
        curve=curve,
    )
    s._spread_experts(plan, "lm", alloc, devs, 1.0, container=SimpleNamespace(cache_path="/unused"))
    assert "cuda:1" in alloc.expert_cards
    assert alloc.expert_cache_mb == pytest.approx(floor_mb)
    assert int(alloc.expert_cache_mb * MB // expert_bytes) >= top_k

    # 3. Reuse curve skips home-block counts that would shrink left_mb below floor_mb.
    s, plan, alloc, devs = _make_setup(
        4.0,
        layer_specs=[(0, 2, 2), (1, 4, 4), (2, 4, 4)],
        curve=curve,
    )
    s._spread_experts(plan, "lm", alloc, devs, 1.0, container=SimpleNamespace(cache_path="/unused"))
    assert alloc.expert_cards == {"cuda:1": {"blocks": [2, 2], "cache_mb": 3.0, "experts": 4}}
    assert alloc.expert_cache_mb == pytest.approx(4.0)

    # 4. End-to-end _zero3_resident_budgets preserves fractional 1.5 MiB cache during partial spreading.
    s, plan, alloc, devs = _make_setup(0.0)
    alloc.strategy = "zero3"
    s._usable_mb = lambda dev: 2.5
    s._parse_blocks = lambda c, n: {"block_sizes": {0: 0.0}}
    s._live_activation_mb = lambda mem, dev=None: 0.0
    plan.component_memory["lm"] = _mem(solver_mod, 7.0, a=0, o=0)
    plan.kv_cache_plan = SimpleNamespace(memory_bytes=0)
    s._zero3_resident_budgets(SimpleNamespace(cache_path=None), plan, devs, SimpleNamespace(
        devices=[SimpleNamespace(index=0, has_unified_memory=False), SimpleNamespace(index=1, has_unified_memory=False)],
        cpu=SimpleNamespace(ram_mb=200.0),
    ))
    assert alloc.strategy == "expert_store"
    assert alloc.expert_cards == {"cuda:1": {"blocks": [1, 1], "cache_mb": 3.0, "experts": 4}}
    assert alloc.expert_cache_mb == pytest.approx(floor_mb)

    # 5. Sub-floor remaining home cache after partial spreading is refused explicitly without partial mutation.
    s, plan, alloc, devs = _make_setup(1.25)
    with pytest.raises(RuntimeError, match="floor"):
        s._spread_experts(plan, "lm", alloc, devs, 1.0, container=SimpleNamespace(cache_path=None))
    assert alloc.expert_cards == {}
    assert alloc.expert_cache_mb == pytest.approx(1.25)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_peer_store_charges_preceding_zero3_streaming_window(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    """Preceding zero3 streaming windows stay charged against co-resident peers until unloaded."""
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["store_budget_with_peers"])

    def _topo(name):
        t0 = _topology(topo_mod)
        return topo_mod.ExpertTopology(
            component=name,
            layers=[topo_mod.RoutedLayer(
                op_uid=l.op_uid, block=l.block, n_experts=l.n_experts, top_k=l.top_k,
                norm_topk_prob=l.norm_topk_prob, expert_bytes=l.expert_bytes, shared_bytes=l.shared_bytes,
                expert_weight_names=tuple(f"{name}." + n for n in l.expert_weight_names),
                key=f"param::{name}." + l.key[7:],
            ) for l in t0.layers],
        )

    def _make_solver(usable_mb, floors, windows, *, loads_on_demand=False, phases=None, host_mb=50_000.0):
        s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=usable_mb, host_mb=host_mb)
        s._expert_topology = {n: _topo(n) for n in floors if floors[n] is not None}
        s._expert_store_floor = lambda n, w, m: floors.get(n)
        def _budget(n, w, r, m):
            fl = floors.get(n)
            if fl is None:
                return None
            dense, min_cache, routed = fl
            if not (dense + min_cache <= r < w):
                return None
            return dense, float(min(r - dense, routed))
        s._expert_store_budget = _budget
        s._parse_blocks = lambda c, n: {"block_sizes": {0: windows[n] / 2.0, 1: windows[n] / 2.0}}
        s._loads_on_demand = lambda strat: loads_on_demand
        s._flow_phases = lambda c: phases
        s._unloaded_by_request = lambda c: set()
        s._estimate_kv_cache_bytes = lambda c, d: 0
        s._live_activation_mb = lambda mem, dev=None: 0.0
        for t in s._expert_topology.values():
            _write_weights_index(tmp_path, t, "float16")
        return s, prof, devs, SimpleNamespace(cache_path=tmp_path)

    def _make_plan(names, weights, strategies=None, devices=None):
        strategies = strategies or {}
        devices = devices or {}
        comps = {
            n: solver_mod.ComponentAllocation(
                name=n, devices=[devices.get(n, "cuda:0")], dtype="float16", memory_mb=0.0,
                architecture="volta", vendor="nvidia", strategy=strategies.get(n, "zero3"),
            )
            for n in names
        }
        mems = {n: _mem(solver_mod, weights[n], a=0, o=0) for n in names}
        return SimpleNamespace(strategy="zero3", components=comps, component_memory=mems,
                               kv_cache_plan=SimpleNamespace(memory_bytes=0), total_memory_mb=0.0)

    # 1. Exact 4,000 MiB two-component scenario (A=1488 + window 800, B=store floor 1712).
    floors2 = {"a": (2_000.0, 1_000.0, 12_000.0), "b": (1_200.0, 512.0, 12_800.0)}
    wins2 = {"a": 800.0, "b": 800.0}
    for on_demand, phs in ((False, None), (True, None), (True, [{"a", "b"}])):
        s, prof, devs, cont = _make_solver(4_000.0, floors2, wins2, loads_on_demand=on_demand, phases=phs)
        plan = _make_plan(["a", "b"], {"a": 14_000.0, "b": 14_000.0})
        s._zero3_resident_budgets(cont, plan, devs, prof)
        a, b = plan.components["a"], plan.components["b"]
        assert a.strategy == "zero3" and a.resident_weight_mb == pytest.approx(1_488.0)
        assert b.strategy == "expert_store"
        assert b.resident_weight_mb + b.expert_cache_mb == pytest.approx(1_712.0)
        assert a.resident_weight_mb + 800.0 + b.resident_weight_mb + b.expert_cache_mb <= 4_000.0

    # 2. Three-component scenario exercising _peer_held_mb for B before store-capable C.
    floors3 = {"a": (2_000.0, 1_000.0, 12_000.0), "b": (1_000.0, 400.0, 12_000.0), "c": (800.0, 200.0, 12_000.0)}
    wins3 = {"a": 800.0, "b": 600.0, "c": 600.0}
    s3, prof3, devs3, cont3 = _make_solver(4_000.0, floors3, wins3, loads_on_demand=True, phases=[{"a", "b", "c"}])
    plan3 = _make_plan(["a", "b", "c"], {"a": 14_000.0, "b": 14_000.0, "c": 14_000.0})
    s3._zero3_resident_budgets(cont3, plan3, devs3, prof3)
    pa, pb, pc = plan3.components["a"], plan3.components["b"], plan3.components["c"]
    assert pa.strategy == "zero3" and pb.strategy == "expert_store" and pc.strategy == "expert_store"
    peak3 = pa.resident_weight_mb + 800.0 + pb.resident_weight_mb + pb.expert_cache_mb + pc.resident_weight_mb + pc.expert_cache_mb
    assert peak3 <= 4_000.0

    # Direct store_budget_with_peers call with granted={"a": ...} also charges A's window in _peer_held_mb.
    plan3_direct = _make_plan(["a", "b", "c"], {"a": 14_000.0, "b": 14_000.0, "c": 14_000.0})
    plan3_direct.components["a"].resident_weight_mb = 800.0
    got_b = hrl.store_budget_with_peers(
        s3._zero3_ops(), ["a", "b", "c"], "b", plan3_direct, {"cuda:0": devs3[0]}, devs3[0], prof3, cont3,
        {"a": int(800 * MB)}, "a", 0, 0, 3_200.0, 600.0, 14_000.0, 1.0,
    )
    # 4000 - (800 A resident + 800 A window + 1000 C floor) = 1400 -> dense 1000 + cache 400
    assert got_b == pytest.approx((1_000.0, 400.0))

    # 3. Multiple preceding zero3 components (a, b) share max window (never sum) when sizing store c.
    floors_m = {"a": None, "b": None, "c": (1_200.0, 500.0, 12_800.0)}
    wins_m = {"a": 800.0, "b": 600.0, "c": 600.0}
    sm, profm, devsm, contm = _make_solver(
        4_000.0, floors_m, wins_m, loads_on_demand=True, phases=[{"a", "d"}, {"b", "e"}, {"a", "b", "c"}],
    )
    plan_m = _make_plan(
        ["a", "b", "c", "d", "e"],
        {"a": 14_000.0, "b": 14_000.0, "c": 14_000.0, "d": 2_200.0, "e": 2_900.0},
        strategies={"d": "single_gpu", "e": "single_gpu"},
    )
    sm._zero3_resident_budgets(contm, plan_m, devsm, profm)
    assert plan_m.components["a"].resident_weight_mb == pytest.approx(1_000.0)
    assert plan_m.components["b"].resident_weight_mb == pytest.approx(500.0)
    assert plan_m.components["c"].strategy == "expert_store"
    assert plan_m.components["c"].resident_weight_mb + plan_m.components["c"].expert_cache_mb == pytest.approx(1_700.0)

    # 4. Disjoint phases: A unloads before B loads, so A's window does not shrink B's store.
    floors_d = {"a": None, "b": (1_200.0, 512.0, 12_800.0)}
    sd, profd, devsd, contd = _make_solver(
        4_000.0, floors_d, wins2, loads_on_demand=True, phases=[{"a"}, {"b"}],
    )
    plan_d = _make_plan(["a", "b"], {"a": 14_000.0, "b": 14_000.0})
    sd._zero3_resident_budgets(contd, plan_d, devsd, profd)
    assert plan_d.components["a"].resident_weight_mb == pytest.approx(3_200.0)
    assert plan_d.components["b"].strategy == "expert_store"
    assert plan_d.components["b"].resident_weight_mb + plan_d.components["b"].expert_cache_mb == pytest.approx(4_000.0)

    # 5. Fully-resident zero3 component (resident_weight_mb >= weight_mb) streams nothing -> no window charged.
    sf, proff, devsf, contf = _make_solver(4_000.0, floors2, wins2, loads_on_demand=False)
    plan_f = _make_plan(["a", "b"], {"a": 1_000.0, "b": 14_000.0})
    sf._zero3_resident_budgets(contf, plan_f, devsf, proff)
    assert plan_f.components["a"].resident_weight_mb == pytest.approx(1_000.0)
    assert plan_f.components["b"].strategy == "expert_store"
    assert plan_f.components["b"].resident_weight_mb + plan_f.components["b"].expert_cache_mb == pytest.approx(3_000.0)

    # 6. Component on another device (cuda:0) never charges its window to a peer on cuda:1.
    sc, profc, devsc, contc = _make_solver(4_000.0, floors_d, wins2, loads_on_demand=False)
    sc._usable_mb = lambda d: 4_000.0 if d.device_string == "cuda:0" else 5_000.0
    dev1 = SimpleNamespace(
        device_string="cuda:1", capacity_mb=16_000.0, budget_mb=16_000.0, free_mb=16_000.0,
        recommended_mb=16_000.0, tile_rung_mb=0.0, get_cost_multiplier=lambda d: 1.0,
        spec=SimpleNamespace(has_unified_memory=False),
    )
    profc.devices.append(SimpleNamespace(index=1, has_unified_memory=False))
    plan_c = _make_plan(["a", "b"], {"a": 14_000.0, "b": 14_000.0}, devices={"a": "cuda:0", "b": "cuda:1"})
    sc._zero3_resident_budgets(contc, plan_c, devsc + [dev1], profc)
    assert plan_c.components["a"].resident_weight_mb == pytest.approx(3_200.0)
    assert plan_c.components["b"].strategy == "expert_store"
    # b on cuda:1 sees all 5000 on its own card (neither a's 3200 grant nor a's 800 window on cuda:0 charges cuda:1).
    assert plan_c.components["b"].resident_weight_mb + plan_c.components["b"].expert_cache_mb == pytest.approx(5_000.0)



@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_spread_home_experts_never_returns_zero_slot_cache(
    solver_mod, topo_mod, mode, monkeypatch,
):
    """Whole-block home selection preserves the runtime top_k cache floor so n_slots >= top_k."""
    expert_bytes = int(0.75 * MB)
    n_experts, top_k = 2, 2
    floor_mb = top_k * expert_bytes / MB  # 1.5 MiB

    def _layers():
        return [
            topo_mod.RoutedLayer(
                op_uid=f"moe::{b}", block=b, n_experts=n_experts, top_k=top_k,
                norm_topk_prob=None, expert_bytes=expert_bytes, shared_bytes=0,
                expert_weight_names=(f"l{b}.g", f"l{b}.u", f"l{b}.d"), key=f"param::l{b}.g",
            )
            for b in (0, 1)
        ]

    curve = [(1.0, 0.2), (8.0, 0.9)]
    monkeypatch.setattr(topo_mod, "routing_reuse", lambda cache_path, comp: curve)

    # 1. Remaining block 0 is 1.5 MiB and home cache is 1.5 MiB: must NOT hold block 0 whole into a 0-slot cache.
    layers1 = _layers()
    topo1 = topo_mod.ExpertTopology(component="lm", layers=list(layers1))
    cards1 = {"cuda:1": {"blocks": [1, 1], "cache_mb": 2.0, "experts": 2}}
    rem1 = topo_mod.spread_home_experts(
        "lm", topo1, [layers1[0]], cards1,
        SimpleNamespace(device="cuda:0", expert_cache_mb=1.5), 1.0,
        container=SimpleNamespace(cache_path="/unused"),
    )
    assert rem1 == pytest.approx(floor_mb)
    assert "cuda:0" not in cards1
    assert int(rem1 * MB // expert_bytes) >= top_k

    # 2. Home cache fits block 0 whole PLUS floor_mb (3.0 MiB): remaining cache still preserves floor_mb.
    layers2 = _layers()
    topo2 = topo_mod.ExpertTopology(component="lm", layers=list(layers2))
    cards2 = {"cuda:1": {"blocks": [1, 1], "cache_mb": 2.0, "experts": 2}}
    rem2 = topo_mod.spread_home_experts(
        "lm", topo2, [layers2[0]], cards2,
        SimpleNamespace(device="cuda:0", expert_cache_mb=3.0), 1.0,
        container=SimpleNamespace(cache_path="/unused"),
    )
    assert rem2 == pytest.approx(floor_mb)
    assert int(rem2 * MB // expert_bytes) >= top_k

    # 3. Peer cards take all blocks (layers empty on entry): remaining cache still preserves floor_mb.
    layers3 = _layers()
    topo3 = topo_mod.ExpertTopology(component="lm", layers=list(layers3))
    cards3 = {"cuda:1": {"blocks": [0, 1], "cache_mb": 3.0, "experts": 4}}
    rem3 = topo_mod.spread_home_experts(
        "lm", topo3, [], cards3,
        SimpleNamespace(device="cuda:0", expert_cache_mb=1.5), 1.0,
        container=SimpleNamespace(cache_path="/unused"),
    )
    assert rem3 == pytest.approx(floor_mb)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_ordinary_zero3_reserves_feasible_later_store_or_window(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    """Ordinary zero3 component reserves a later store peer's feasible floor (or window when store does not fit)."""
    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)

    def _setup(usable_mb, floors, windows):
        s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=usable_mb, host_mb=100_000.0)
        s._expert_topology = {
            n: topo_mod.ExpertTopology(component=n, layers=_topology(topo_mod).layers)
            for n in floors if floors[n] is not None
        }
        s._expert_store_floor = lambda n, w, m: floors.get(n)
        def _budget(n, w, r, m):
            fl = floors.get(n)
            if fl is None:
                return None
            dense, min_cache, routed = fl
            if not (dense + min_cache <= r < w):
                return None
            return dense, float(min(r - dense, routed))
        s._expert_store_budget = _budget
        s._parse_blocks = lambda c, n: {"block_sizes": {0: windows[n] / 2.0, 1: windows[n] / 2.0}}
        s._loads_on_demand = lambda strat: False
        s._flow_phases = lambda c: None
        s._unloaded_by_request = lambda c: set()
        s._estimate_kv_cache_bytes = lambda c, d: 0
        s._live_activation_mb = lambda mem, dev=None: 0.0
        for t in s._expert_topology.values():
            _write_weights_index(tmp_path, t, "float16")
        comps = {
            n: solver_mod.ComponentAllocation(
                name=n, devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                architecture="volta", vendor="nvidia", strategy="zero3",
            )
            for n in floors
        }
        mems = {n: _mem(solver_mod, 14_000.0, a=0, o=0) for n in floors}
        plan = SimpleNamespace(
            strategy="zero3", components=comps, component_memory=mems,
            kv_cache_plan=SimpleNamespace(memory_bytes=0), total_memory_mb=0.0,
        )
        return s, prof, devs, SimpleNamespace(cache_path=tmp_path), plan

    # 1. Ordinary A (no store budget) precedes store-capable B whose floor (1,712) fits: A keeps 1,488 and B gets store.
    s1, prof1, devs1, cont1, plan1 = _setup(
        4_000.0, {"a": None, "b": (1_200.0, 512.0, 12_800.0)}, {"a": 800.0, "b": 800.0},
    )
    s1._zero3_resident_budgets(cont1, plan1, devs1, prof1)
    assert plan1.components["a"].strategy == "zero3"
    assert plan1.components["a"].resident_weight_mb == pytest.approx(1_488.0)
    assert plan1.components["b"].strategy == "expert_store"
    assert plan1.components["b"].resident_weight_mb + plan1.components["b"].expert_cache_mb == pytest.approx(1_712.0)

    # 2. Store-capable B's floor (1,712) cannot fit alongside A's window (800) in 2,200 MiB:
    # A reserves B's ordinary window (600) instead of failing or starving B.
    s2, prof2, devs2, cont2, plan2 = _setup(
        2_200.0, {"a": None, "b": (1_200.0, 512.0, 12_800.0)}, {"a": 800.0, "b": 600.0},
    )
    s2._zero3_resident_budgets(cont2, plan2, devs2, prof2)
    assert plan2.components["a"].resident_weight_mb == pytest.approx(1_400.0)
    assert plan2.components["b"].strategy == "zero3"
    assert plan2.components["b"].resident_weight_mb == pytest.approx(0.0)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_store_budget_with_peers_reserves_ungranted_peer_window(
    solver_mod, topo_mod, mode, monkeypatch, tmp_path,
):
    """store_budget_with_peers recomputes peak with current window=0 even when granted_windows is empty."""
    from neurobrix.pytorch.prism import host_ram_ledger as pt_hrl
    from neurobrix.triton.prism import host_ram_ledger as tr_hrl
    hrl = pt_hrl if mode == "compiled" else tr_hrl

    monkeypatch.setattr(topo_mod, "can_drop_pages", lambda: True)
    monkeypatch.setattr(solver_mod, "can_drop_pages", lambda: True)

    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=4_000.0, host_mb=100_000.0)
    floors = {"a": (1_000.0, 500.0, 12_000.0), "b": None}
    windows = {"a": 800.0, "b": 1_200.0}
    s._expert_topology = {"a": topo_mod.ExpertTopology(component="a", layers=_topology(topo_mod).layers)}
    s._expert_store_floor = lambda n, w, m: floors.get(n)
    def _budget(n, w, r, m):
        fl = floors.get(n)
        if fl is None:
            return None
        dense, min_cache, routed = fl
        if not (dense + min_cache <= r < w):
            return None
        return dense, float(min(r - dense, routed))
    s._expert_store_budget = _budget
    s._parse_blocks = lambda c, n: {"block_sizes": {0: windows[n] / 2.0, 1: windows[n] / 2.0}}
    s._loads_on_demand = lambda strat: False
    s._flow_phases = lambda c: None
    s._unloaded_by_request = lambda c: set()
    s._estimate_kv_cache_bytes = lambda c, d: 0
    s._live_activation_mb = lambda mem, dev=None: 0.0
    _write_weights_index(tmp_path, s._expert_topology["a"], "float16")
    cont = SimpleNamespace(cache_path=tmp_path)

    comps = {
        n: solver_mod.ComponentAllocation(
            name=n, devices=["cuda:0"], dtype="float16", memory_mb=0.0,
            architecture="volta", vendor="nvidia", strategy="zero3",
        )
        for n in ("a", "b")
    }
    mems = {n: _mem(solver_mod, 14_000.0, a=0, o=0) for n in ("a", "b")}
    plan = SimpleNamespace(
        strategy="zero3", components=comps, component_memory=mems,
        kv_cache_plan=SimpleNamespace(memory_bytes=0), total_memory_mb=0.0,
    )

    # Direct check with empty granted/granted_windows: 4000 - 1200 (b's window) = 2800 -> (1000, 1800)
    got = hrl.store_budget_with_peers(
        s._zero3_ops(), ["a", "b"], "a", plan, {"cuda:0": devs[0]}, devs[0], prof, cont,
        {}, "a", 0, 0, 2_800.0, 800.0, 14_000.0, 1.0, granted_windows={},
    )
    assert got == pytest.approx((1_000.0, 1_800.0))

    # End-to-end: A takes 2,800 store, leaving B 1,200 for its 1,200 window without Zero3GrantRefused.
    s._zero3_resident_budgets(cont, plan, devs, prof)
    assert plan.components["a"].strategy == "expert_store"
    assert plan.components["a"].resident_weight_mb + plan.components["a"].expert_cache_mb == pytest.approx(2_800.0)
    assert plan.components["b"].strategy == "zero3"
    assert plan.components["b"].resident_weight_mb == pytest.approx(0.0)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_capped_zero3_grant_never_exceeds_base_room(
    solver_mod, topo_mod, mode,
):
    """When peer_cap lowers residency and widens the streaming window, resident + eff_win <= base_room."""
    from neurobrix.pytorch.prism import host_ram_ledger as pt_hrl
    from neurobrix.triton.prism import host_ram_ledger as tr_hrl
    from neurobrix.pytorch.prism import zero3_window as pt_zw
    from neurobrix.triton.prism import zero3_window as tr_zw
    hrl = pt_hrl if mode == "compiled" else tr_hrl
    zw = pt_zw if mode == "compiled" else tr_zw

    # Two 1 MiB blocks, one 6 MiB non-block key, total 8 MiB on a 15 MiB card with a 5 MiB peer_a holding
    # (so base_room = 10 MiB) and peer_b ordinary window = 5 MiB (so peer_cap = 5 MiB).
    # Uncapped grant: 8 MiB resident + 2 MiB window; capped to 5 MiB -> window widens to 7 MiB (5 + 7 = 12 > 10!).
    blocks = {
        "key_sizes": {"blk0": 1 * MB, "blk1": 1 * MB, "emb": 6 * MB},
        "key_dtypes": {"blk0": "float16", "blk1": "float16", "emb": "float16"},
        "block_sizes": {0: 1.0, 1: 1.0},
        "non_block_keys": ["emb"],
    }
    s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=15.0, host_mb=100.0)
    s._expert_store_floor = lambda n, w, m: None
    s._expert_store_budget = lambda n, w, r, m: None
    s._loads_on_demand = lambda strat: False
    s._live_activation_mb = lambda mem, dev=None: 0.0
    s._zero3_blocks = lambda c, n: blocks if n == "target" else {
        "key_sizes": {"x0": int(2.5 * MB), "x1": int(2.5 * MB)},
        "key_dtypes": {"x0": "float16", "x1": "float16"},
        "block_sizes": {0: 2.5, 1: 2.5},
        "non_block_keys": [],
    }
    s._zero3_window_mb = lambda c, n, r=0.0: 2.0 if n == "target" else 5.0
    comps = {
        "peer_a": solver_mod.ComponentAllocation(
            name="peer_a", devices=["cuda:0"], dtype="float16", memory_mb=5.0,
            architecture="volta", vendor="nvidia", strategy="single_gpu",
        ),
        "target": solver_mod.ComponentAllocation(
            name="target", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
            architecture="volta", vendor="nvidia", strategy="zero3",
        ),
        "peer_b": solver_mod.ComponentAllocation(
            name="peer_b", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
            architecture="volta", vendor="nvidia", strategy="zero3",
        ),
    }
    mems = {
        "peer_a": _mem(solver_mod, 5.0, a=0, o=0),
        "target": _mem(solver_mod, 8.0, a=0, o=0),
        "peer_b": _mem(solver_mod, 20.0, a=0, o=0),
    }
    plan = SimpleNamespace(
        strategy="zero3", components=comps, component_memory=mems,
        kv_cache_plan=SimpleNamespace(memory_bytes=0), total_memory_mb=0.0,
    )
    granted = {}
    granted_windows = {}
    residency = {}
    ops = s._zero3_ops()
    held_mb, room_mb = hrl.zero3_device_room(
        ops, plan, {"cuda:0": devs[0]}, devs[0], prof, None, granted, None, 0, 0,
        "target", 2.0, granted_windows=granted_windows,
    )
    hrl.apply_zero3_residency(
        ops, ["target", "peer_b"], "target", plan, {"cuda:0": devs[0]}, devs[0], prof, None,
        granted, residency, None, 0, 0, held_mb, room_mb, 2.0, 8.0, 1.0,
        granted_windows=granted_windows,
    )
    res = plan.components["target"].resident_weight_mb
    eff_win = zw.zero3_window_mb(blocks, res)
    assert res + eff_win <= 10.0  # base_room = 15 - 5 = 10
    assert res == pytest.approx(3.0)
    assert eff_win == pytest.approx(7.0)

@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_streaming_window_reads_without_shadowing_and_single_engine_of(solver_mod, topo_mod, mode):
    """Ledger reads window_mb and zero3_blocks unconditionally without shadowing, and host_footprint shares branch_door.engine_of."""
    from neurobrix import branch_door
    branch = "triton" if mode == "triton" else "pytorch"
    hrl = __import__(f"neurobrix.{branch}.prism.host_ram_ledger", fromlist=["streaming_window_mb"])
    hf = __import__(f"neurobrix.{branch}.prism.host_footprint", fromlist=["engine_of"])
    assert hf.engine_of is branch_door.engine_of
    assert not hasattr(hrl, "zero3_window_mb")
    with pytest.raises(KeyError):
        hrl.streaming_window_mb({"is_unified": lambda d, p: False}, None, "lm", SimpleNamespace(device_string="cuda:0"), None)
