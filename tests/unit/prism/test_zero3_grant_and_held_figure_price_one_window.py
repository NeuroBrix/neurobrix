"""A zero3 component's grant and the plan's held figure price ONE streaming window, at the dtype its loader holds.

`_zero3_resident_budgets` granted the residency against the two-block window, then kept `min(room, weights)`; when that
fell under the non-block weights, `_held_as_planned_mb` charged the wider window (one block beside the largest non-block
weight) for the same residency, so the plan held more than its usable part by its own arithmetic: usable 1 000 MB, 100 MB
of activations, 100 MB blocks, two 500 MB tables - granted 700 MB, held 700 + 100 + 600 = 1 400 MB. The window was also
priced at the device's multiplier for the STORED dtype: a float32 table the loader holds in float16 counted at twice
what crosses. And the guidance split read the class of the top candidate before the cascade's own exclusions
(`_declined_why`), so a declined resident plan hid the split.

What each test would do if the code were wrong, in both Prism twins: a grant whose held figure is over the usable part
(red); a window priced at stored float32 widths under a float16 run (red); a declined top candidate read as the batch's
class (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

MB = 1024 * 1024
BRANCHES = ["pytorch", "triton"]


def _parsed(block_mb=100.0, tables_mb=(500.0, 500.0), dtype="float16", n_blocks=10):
    keys = {f"blocks.{i}.w": block_mb for i in range(n_blocks)}
    keys.update({f"table{i}": t for i, t in enumerate(tables_mb)})
    return {"blocks": {i: [f"blocks.{i}.w"] for i in range(n_blocks)},
            "block_sizes": {i: block_mb for i in range(n_blocks)},
            "non_block_keys": [f"table{i}" for i in range(len(tables_mb))],
            "key_sizes": {k: int(v * MB) for k, v in keys.items()},
            "key_dtypes": {k: dtype for k in keys}}


def _solver(branch, parsed, run_dtype="float16", usable_mb=1000.0):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._lm_component_name = None
    s._component_dtypes = {"enc": run_dtype}
    s._parse_blocks = lambda c, n: parsed
    s._usable_mb = lambda dev: usable_mb
    s._get_component_dtype = lambda c, n: "float16"
    s._loads_on_demand = lambda strat: False
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb     # the Triton arena's factor is 1 here
    return s, mod


def _plan(mod, weight_mb, activation_mb):
    alloc = mod.ComponentAllocation(name="enc", devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                    architecture="volta", vendor="nvidia", strategy="zero3")
    mem = mod.ComponentMemory(component_name="enc", weight_bytes=int(weight_mb * MB),
                              activation_bytes=int(activation_mb * MB), overhead_bytes=0)
    return SimpleNamespace(strategy="lazy_sequential", components={"enc": alloc}, component_memory={"enc": mem},
                           kv_cache_plan=None)


_PROFILE = SimpleNamespace(devices=[SimpleNamespace(index=0, has_unified_memory=False)])
_DEV = SimpleNamespace(device_string="cuda:0", spec=SimpleNamespace(brand=None, architecture=None), get_cost_multiplier=lambda d: 1.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_grant_under_the_non_block_weights_holds_no_more_than_the_usable_part(branch):
    s, mod = _solver(branch, _parsed())
    plan = _plan(mod, weight_mb=2000.0, activation_mb=100.0)
    s._zero3_resident_budgets(None, plan, [_DEV], _PROFILE)
    alloc, mem = plan.components["enc"], plan.component_memory["enc"]
    # the two-block room (700 MB) does not hold the 1 000 MB of tables: the window is one block beside a table
    assert alloc.resident_weight_mb == 1000.0 - 100.0 - (100.0 + 500.0)
    assert s._held_as_planned_mb(None, "enc", mem, _DEV, alloc) <= 1000.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_grant_that_holds_the_non_block_weights_keeps_the_two_block_window(branch):
    s, mod = _solver(branch, _parsed(), usable_mb=3000.0)
    plan = _plan(mod, weight_mb=4000.0, activation_mb=100.0)
    s._zero3_resident_budgets(None, plan, [_DEV], _PROFILE)
    alloc, mem = plan.components["enc"], plan.component_memory["enc"]
    assert alloc.resident_weight_mb == 3000.0 - 100.0 - 2 * 100.0           # unchanged where it was right
    assert s._held_as_planned_mb(None, "enc", mem, _DEV, alloc) == 3000.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_window_is_priced_at_the_dtype_the_loader_holds(branch):
    """Stored float32, run float16: both loaders hold every floating weight in float16 (`expert_files.held_dtype`)."""
    s, _ = _solver(branch, _parsed(block_mb=200.0, tables_mb=(1000.0,), dtype="float32"))
    assert s._zero3_window_mb(None, "enc") == 100.0 + 500.0
    assert s._zero3_window_mb(None, "enc", resident_mb=None) == 2 * 100.0
    assert s._zero3_window_mb(None, "enc", resident_mb=500.0) == 2 * 100.0    # the held table, not the stored one


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_run_in_the_stored_dtype_prices_the_stored_bytes(branch):
    s, _ = _solver(branch, _parsed(block_mb=200.0, tables_mb=(1000.0,), dtype="float32"), run_dtype="float32")
    assert s._zero3_window_mb(None, "enc") == 200.0 + 1000.0


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("declined", ["_oom_declined", "_host_declined"])
def test_the_split_reads_the_class_of_the_plan_the_cascade_would_take(branch, declined):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    resident = (100.0, "single_gpu", {"transformer": ("cuda:0", "float16")}, None)
    streamed = (50.0, "zero3", {"transformer": ("zero3:cuda:0", "float16")}, None)
    assert s._plan_class([resident, streamed]) == 2
    setattr(s, declined, {"single_gpu"})
    assert s._plan_class([resident, streamed]) == 1
    assert s._plan_class([resident]) == -1


def _flow(branch, specs, usable_mb, *, phases=(), lm=None, kv_priced_mb=0.0, kv_planned_mb=0.0, dealt=None):
    """A solver and a plan on one card, loaded on demand. `specs`: `{name: (strategy, weight, activation, block) MB}`.
    `dealt`: `{name: (devices, MB held on the card besides its cache, share of its cache held there)}`."""
    parsed = {n: _parsed(block_mb=b, tables_mb=(), n_blocks=max(1, int(w // b))) for n, (_s, w, _a, b) in specs.items()}
    s, mod = _solver(branch, None, usable_mb=usable_mb)
    s._component_dtypes = {n: "float16" for n in specs}
    s._parse_blocks = lambda c, n: parsed[n]
    s._loads_on_demand = lambda strat: True
    s._flow_phases = lambda c: [set(p) for p in phases]
    s._unloaded_by_request = lambda c: set()
    s._component_output_bytes = lambda n: 7 * MB
    s._lm_component_name = lm
    s._estimate_kv_cache_bytes = lambda c: int(kv_priced_mb * MB)
    s._whole_component_mb = lambda c, n, mem, dev: mem.weight_mb + mem.activation_mb
    comps, mems = {}, {}
    for n, (strategy, weight, act, _b) in specs.items():
        comps[n] = mod.ComponentAllocation(name=n, devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                           architecture="volta", vendor="nvidia", strategy=strategy)
        mems[n] = mod.ComponentMemory(component_name=n, weight_bytes=int(weight * MB),
                                      activation_bytes=int(act * MB), overhead_bytes=0)
    for n, (devices, _held, _share) in (dealt or {}).items():
        comps[n].devices, comps[n].shard_map = devices, {str(i): d for i, d in enumerate(devices)}
    s._sharded_held_mb = lambda c, n, *a, kv_cache_bytes=None, **kw: dealt[n][1] + dealt[n][2] * (kv_cache_bytes or 0) / MB
    plan = SimpleNamespace(strategy="lazy_sequential", components=comps, component_memory=mems,
                           kv_cache_plan=SimpleNamespace(memory_bytes=int(kv_planned_mb * MB)) if lm else None)
    s._zero3_resident_budgets(None, plan, [_DEV], _PROFILE)
    return s, plan


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("phases", [(), (("enc", "mid", "dec"),), (("enc", "mid"), ("dec",))])
def test_a_plan_the_grants_filled_to_the_last_mb_passes_the_door_of_a_free_card(branch, phases):
    """Several zero3 components in one phase: the grant fills the card beside ONE window, so does the door's figure."""
    budget = importlib.import_module(f"neurobrix.{branch}.prism.memory_budget")
    specs = {"enc": ("zero3", 6000.0, 100.0, 300.0), "mid": ("zero3", 5000.0, 200.0, 250.0),
             "dec": ("zero3", 9000.0, 150.0, 200.0)}
    s, plan = _flow(branch, specs, 8000.0, phases=phases)
    planned = s._on_demand_peak_mb(plan, None, _DEV)
    assert 8000.0 - 1.0 <= planned <= 8000.0 + 1e-3         # filled, and not one window per component over it
    free = SimpleNamespace(kind="device", measured=True, free_mb=8001.0, held_by_others_mb=0.0, display_active=False,
                           unified=False, capacity_mb=8001.0, source="")
    assert budget.execution_door(free, planned) is None
    free.free_mb, free.held_by_others_mb = 7000.0, 1001.0
    assert "1001 MB held by other processes" in budget.execution_door(free, planned)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_component_held_whole_by_its_grant_streams_no_window(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 1000.0, 50.0, 500.0), "dec": ("zero3", 900.0, 60.0, 450.0)}, 8000.0)
    assert [a.resident_weight_mb for a in plan.components.values()] == [1000.0, 900.0]
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 50.0 + 900.0 + 60.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_door_charges_the_dearest_window_whichever_component_streams_it(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0), "dec": ("zero3", 9000.0, 150.0, 200.0)}, 8000.0)
    for a, r in zip(plan.components.values(), (1000.0, 2000.0)):
        a.resident_weight_mb = r
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 100.0 + 2000.0 + 150.0 + 2 * 300.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_door_reads_the_planned_cache_of_a_streamed_decoder(branch):
    """The decoder's activations carry the ESTIMATED cache; the grant counts the planned one in its place."""
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0), "lm": ("zero3", 9000.0, 900.0, 200.0)}, 8000.0,
                    lm="lm", kv_priced_mb=700.0, kv_planned_mb=1500.0)
    for a, r in zip(plan.components.values(), (1000.0, 2000.0)):
        a.resident_weight_mb = r
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1100.0 + (2000.0 + 900.0 - 700.0 + 1500.0) + 600.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_tiled_component_beside_a_streamed_one_costs_its_tile_at_the_door(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0), "vae": ("single_gpu", 500.0, 20000.0, 100.0)}, 30000.0)
    plan.components["enc"].resident_weight_mb = 1000.0
    plan.component_tiling = {"vae": {"tile": 1}}
    s._tiled_component_mb = lambda c, n, mem, dev, tiling: 900.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 100.0 + 600.0 + 900.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_shard_is_counted_on_its_second_card_beside_a_streamed_component(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0), "lm": ("pipeline_parallel", 9000.0, 100.0, 200.0)}, 30000.0)
    plan.components["enc"].resident_weight_mb = 1000.0
    lm = plan.components["lm"]
    lm.devices, lm.shard_map = ["cuda:1", "cuda:0"], {"a": "cuda:1", "b": "cuda:0"}
    s._sharded_held_mb = lambda *a, **kw: 4600.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 100.0 + 600.0 + 4600.0


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("seed", range(40))
def test_no_grant_is_refused_by_the_door_whatever_the_flow(branch, seed):
    """Random flows (streamed and whole components, phases, a decoder's cache): where the bare streams fit the card,
    the plan the grants settled reads at the door within the usable part."""
    import random
    rng = random.Random(seed)
    names = [f"c{i}" for i in range(rng.randint(2, 6))]
    specs = {n: ("zero3" if i == 0 or rng.random() < 0.7 else "single_gpu", w := rng.uniform(300, 4000),
                 rng.uniform(150, 400), w / rng.randint(8, 30)) for i, n in enumerate(names)}
    cut = rng.randint(0, len(names))
    phases = [()] if cut == 0 else [p for p in (names[:cut], names[cut:]) if p]
    lm = rng.choice([None, "c0"])
    whole = sum(w + a for k, w, a, _b in specs.values() if k != "zero3")
    bare = whole + sum(a for k, _w, a, _b in specs.values() if k == "zero3") + max(2 * b for *_x, b in specs.values()) + 400.0
    usable = bare + rng.uniform(0, 4000)
    s, plan = _flow(branch, specs, usable, phases=[] if cut == 0 else phases, lm=lm, kv_priced_mb=100.0,
                    kv_planned_mb=rng.uniform(50, 400))
    assert s._on_demand_peak_mb(plan, None, _DEV) <= usable + 1e-3


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_component_streamed_alone_is_charged_its_own_window(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0)}, 8000.0)
    plan.components["enc"].resident_weight_mb = 1000.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 100.0 + 2 * 300.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_card_that_shares_the_host_memory_streams_no_window(branch):
    s, plan = _flow(branch, {"enc": ("zero3", 6000.0, 100.0, 300.0), "dec": ("zero3", 9000.0, 150.0, 200.0)}, 8000.0)
    for a, r in zip(plan.components.values(), (1000.0, 2000.0)):
        a.resident_weight_mb = r
    unified = SimpleNamespace(**{**vars(_DEV), "spec": SimpleNamespace(has_unified_memory=True)})
    s_window = s._on_demand_peak_mb(plan, None, _DEV)
    assert s._on_demand_peak_mb(plan, None, unified) == s_window - 2 * 300.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_expert_store_costs_its_cache_and_the_outputs_carried_to_it_and_streams_no_window(branch):
    s, plan = _flow(branch, {"enc": ("single_gpu", 500.0, 100.0, 100.0), "moe": ("zero3", 9000.0, 150.0, 200.0)}, 8000.0,
                    phases=(("enc",), ("moe",)))
    moe = plan.components["moe"]
    moe.strategy, moe.resident_weight_mb, moe.expert_cache_mb = "expert_store", 1000.0, 3000.0
    ops = s._zero3_ops()
    s._zero3_ops = lambda: {**ops, "floor": lambda n, w, m: (1.0, 1.0) if n == "moe" else None}
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 3000.0 + 150.0 + 7.0


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("devices, outliving", [(["cuda:0", "cuda:1"], 1500.0), (["cuda:1", "cuda:0"], 0.0)])
def test_a_dealt_decoders_cache_outlives_it_on_the_card_where_the_grant_reads_it(branch, devices, outliving):
    """The decoder's phase costs its shard as placed; the phase after it keeps the planned cache on its first card."""
    s, plan = _flow(branch, {"lm": ("pipeline_parallel", 9000.0, 900.0, 200.0), "dec": ("zero3", 6000.0, 100.0, 300.0)},
                    30000.0, phases=(("lm",), ("dec",)), lm="lm", kv_priced_mb=700.0, kv_planned_mb=1500.0)
    plan.components["dec"].resident_weight_mb = 1000.0
    lm = plan.components["lm"]
    lm.devices, lm.shard_map = devices, {"a": "cuda:0", "b": "cuda:1"}
    s._sharded_held_mb = lambda *a, **kw: 800.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 1000.0 + 100.0 + 600.0 + 7.0 + outliving
    s._sharded_held_mb = lambda *a, **kw: 4600.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 4600.0


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("devices", [["cuda:0", "cuda:1"], ["cuda:1", "cuda:0"]])
def test_a_grant_settled_beside_a_dealt_component_passes_the_door(branch, devices):
    """The grant charges the part the card holds, on the first card and on the second, and fills the rest."""
    s, plan = _flow(branch, {"enc": ("zero3", 9000.0, 100.0, 300.0), "big": ("pipeline_parallel", 20000.0, 900.0, 200.0)},
                    8000.0, dealt={"big": (devices, 3000.0, 0.0)})
    assert plan.components["enc"].resident_weight_mb == pytest.approx(8000.0 - 3000.0 - 100.0 - 600.0, abs=1.0)
    assert 8000.0 - 1.0 <= s._on_demand_peak_mb(plan, None, _DEV) <= 8000.0 + 1e-3


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("devices, outliving", [(["cuda:0", "cuda:1"], 1500.0), (["cuda:1", "cuda:0"], 0.0)])
def test_a_grant_beside_a_dealt_decoder_reads_the_planned_cache_as_the_door_does(branch, devices, outliving):
    """Half the planned cache is in the decoder's part; the outputs its phase hands on are carried to the next one."""
    s, plan = _flow(branch, {"lm": ("pipeline_parallel", 9000.0, 900.0, 200.0), "dec": ("zero3", 9000.0, 100.0, 300.0)},
                    8000.0, phases=(("lm",), ("dec",)), lm="lm", kv_priced_mb=700.0, kv_planned_mb=1500.0,
                    dealt={"lm": (devices, 2000.0, 0.5)})
    assert plan.components["dec"].resident_weight_mb == pytest.approx(8000.0 - 100.0 - 600.0 - 7.0 - outliving, abs=1.0)
    assert 8000.0 - 1.0 <= s._on_demand_peak_mb(plan, None, _DEV) <= 8000.0 + 1e-3
    plan.components["dec"].resident_weight_mb = 0.0
    assert s._on_demand_peak_mb(plan, None, _DEV) == 2000.0 + 750.0
    plan.kv_cache_plan = None                               # no plan of the cache: the part keeps its own estimate
    seen = []
    s._sharded_held_mb = lambda *a, kv_cache_bytes=None, **kw: seen.append(kv_cache_bytes) or 2000.0
    s._on_demand_peak_mb(plan, None, _DEV)
    assert seen and set(seen) == {None}


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_planned_cache_is_handed_to_the_decoder_alone(branch):
    s, plan = _flow(branch, {"lm": ("zero3", 6000.0, 900.0, 200.0), "big": ("pipeline_parallel", 20000.0, 900.0, 200.0)},
                    8000.0, lm="lm", kv_priced_mb=700.0, kv_planned_mb=1500.0,
                    dealt={"big": (["cuda:0", "cuda:1"], 3000.0, 1.0)})
    assert plan.components["lm"].resident_weight_mb == pytest.approx(8000.0 - 3000.0 - 200.0 - 1500.0 - 400.0, abs=1.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_streamed_components_alone_carry_no_output_and_a_part_on_other_cards_changes_nothing(branch):
    specs = {"enc": ("zero3", 9000.0, 100.0, 300.0), "dec": ("zero3", 9000.0, 100.0, 300.0)}
    phases = (("enc",), ("dec",))
    s, plan = _flow(branch, specs, 8000.0, phases=phases)
    alone = [a.resident_weight_mb for a in plan.components.values()]
    assert alone == pytest.approx([8000.0 - 700.0] * 2, abs=1.0)
    s, plan = _flow(branch, {**specs, "vae": ("single_gpu", 500.0, 100.0, 100.0)}, 8000.0, phases=(*phases, ("vae",)),
                    dealt={"vae": (["cuda:0"], 1.0, 0.0)})      # whole on one card: its map names it, it is not dealt
    assert [plan.components[n].resident_weight_mb for n in specs] == alone
    s, plan = _flow(branch, {**specs, "far": ("pipeline_parallel", 20000.0, 900.0, 200.0)}, 8000.0, phases=phases,
                    dealt={"far": (["cuda:1", "cuda:2"], 3000.0, 0.0)})
    assert [plan.components[n].resident_weight_mb for n in specs] == alone
    assert s._on_demand_peak_mb(plan, None, _DEV) == pytest.approx(8000.0, abs=1.0)
