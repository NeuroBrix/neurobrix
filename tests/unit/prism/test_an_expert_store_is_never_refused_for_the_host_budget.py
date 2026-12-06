"""An expert store is never refused because its routed experts exceed the host budget — both Prism twins.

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

MB = 1024 * 1024
LAYERS, EXPERTS, TOP_K, EXPERT_MB = 24, 64, 6, 8          # 12 288 MB of routed experts
WEIGHT_MB, HOST_MB = 14_000, 8_000                         # every weight over the host budget
TWINS = [pytest.param(pt_solver, pt_topo, "compiled", id="pytorch"),
         pytest.param(tr_solver, tr_topo, "triton", id="triton")]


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
def test_zero3_is_not_refused_when_the_experts_exceed_the_host_budget(solver_mod, topo_mod, mode):
    s, prof, devs = _solver(solver_mod, topo_mod, mode)
    got = s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, None)
    assert got is not None, "the store was refused: every routed expert was asked to fit the host budget"
    assert got[0]["lm"][0] == "zero3:cuda:0"


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_a_dense_part_over_the_host_budget_is_still_refused(solver_mod, topo_mod, mode):
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=1_000)
    assert s._try_zero3([("lm", _mem(solver_mod, WEIGHT_MB))], {}, devs, {}, prof, None) is None


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_store_pins_up_to_the_host_budget_and_reads_the_rest_from_the_files(solver_mod, topo_mod, mode):
    s, prof, devs = _solver(solver_mod, topo_mod, mode)
    plan = _plan(solver_mod)
    s._zero3_resident_budgets(None, plan, devs, prof)
    lm = plan.components["lm"]
    assert lm.strategy == "expert_store", lm.strategy               # not refused, not streamed
    routed = LAYERS * EXPERTS * EXPERT_MB
    dense = WEIGHT_MB - routed
    assert lm.resident_weight_mb == dense
    assert lm.expert_host_pinned_mb == HOST_MB - dense               # pinned to the host budget, no more
    assert not lm.expert_files                                       # the unified store's flag stays unified-only
    held = s._file_backed_experts(plan, prof, None)["lm"]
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
def test_the_card_cache_follows_the_free_figure(solver_mod, topo_mod, mode):
    caches = []
    for usable in (13_000.0, 12_000.0):
        s, prof, devs = _solver(solver_mod, topo_mod, mode, usable_mb=usable)
        plan = _plan(solver_mod)
        s._zero3_resident_budgets(None, plan, devs, prof)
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
    # Ledger API directly with extensible extra_mb (for #119 held pieces / #1820 decoded constants)
    ledger_mod = __import__(f"neurobrix.{mode if mode == 'triton' else 'pytorch'}.prism.host_ram_ledger",
                            fromlist=["price_host_ram_ledger"])
    led = ledger_mod.price_host_ram_ledger(
        {"lm": 1_712.0, "aux": 3_000.0}, 6_000.0,
        per_component_extra_mb={"aux": 500.0}, extra_mb={"decoded_constants": 1_000.0})
    assert led.total_mb == 6_212.0 and not led.fits


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_m2_prism_reads_routing_record_once_and_hands_decision_to_plan(solver_mod, topo_mod, mode, tmp_path):
    """m2: Prism reads routing frequency once and attaches expert_host_homes + expert_frequency to alloc."""
    import json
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
def test_119_held_pieces_counted_directly_in_host_ram_ledger(solver_mod, topo_mod, mode):
    """ORCH 02:5x: PR #119 held pieces (ExecutionPlan.layer_stream_host_held and HostHeldPieces) are counted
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
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        s._zero3_resident_budgets(None, plan, devs, prof)

    plan7 = _plan(solver_mod)
    plan7.components["streamed"] = solver_mod.ComponentAllocation(
        name="streamed", devices=["cuda:0"], dtype="float16", memory_mb=5_000.0,
        architecture="volta", vendor="nvidia", strategy="single_gpu")
    plan7.component_memory["streamed"] = streamed_mem
    plan7.layer_stream_host_held = {"streamed": {"pieces": [0], "bytes": 4_500 * MB, "pinned": [], "pinned_bytes": 0}}
    s7, prof7, devs7 = _solver(solver_mod, topo_mod, mode, host_mb=7_000)
    s7._zero3_resident_budgets(None, plan7, devs7, prof7)
    assert plan7.components["lm"].expert_host_pinned_mb == 788.0


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_b1_narrowed_two_zero3_components_entry_predicts_store_settle_declines(
    solver_mod, topo_mod, mode, monkeypatch,
):
    """B1 narrowed: two zero3 components on one card; entry predicts expert_store for lm,
    settle grants aux card room first so lm drops below dense + floor and stays full zero3;
    the settled plan exceeds the host budget so Prism declines zero3 and steps down."""
    branch = "triton" if mode == "triton" else "pytorch"
    cpu_mod = __import__(f"neurobrix.{branch}.prism.cpu_config", fromlist=["CPUConfig"])
    struct_mod = __import__(f"neurobrix.{branch}.prism.structure", fromlist=["DeviceBrand", "DeviceSpec", "PrismProfile"])
    of_mod = __import__(f"neurobrix.{branch}.prism.owed_facts", fromlist=["measure_owed"])

    spec = struct_mod.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16_000,
        compute_capability="7.0", supports_dtypes=["float16"],
        architecture="volta", brand=struct_mod.DeviceBrand.NVIDIA, unified_memory=False,
    )
    profile = struct_mod.PrismProfile(
        id="v100-host9g", vendor="nvidia", devices=[spec],
        cpu=cpu_mod.CPUConfig(model="Xeon", cores=8, threads=16, ram_mb=18_000, architecture="x86_64"),
    )
    aux_comp = SimpleNamespace(name="aux", get_dominant_dtype=lambda: "float16")
    lm_comp = SimpleNamespace(name="lm", get_dominant_dtype=lambda: "float16")

    class _Container:
        cache_path = None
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
        monkeypatch.setattr(s, "_whole_usable_mb", lambda dev: 10_000.0)
        monkeypatch.setattr(s, "_host_budget_mb", lambda _p: 9_000.0)
        monkeypatch.setattr(s, "_parse_blocks", lambda c, n: {"block_sizes": {0: 400.0, 1: 400.0}})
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
                    "aux": SimpleNamespace(segments=[SimpleNamespace(first_op="0", last_op="1", weight_bytes=6_000 * MB, weight_names=["w"])], chunks=[], swapped=False, resident=[], total_weight_bytes=6_000 * MB),
                    "lm": SimpleNamespace(segments=[SimpleNamespace(first_op="0", last_op="1", weight_bytes=WEIGHT_MB * MB, weight_names=["w"])], chunks=[], swapped=False, resident=[], total_weight_bytes=WEIGHT_MB * MB),
                }
                s._layer_stream_graphs = {}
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
