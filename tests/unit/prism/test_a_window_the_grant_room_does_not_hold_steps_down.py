"""A zero3 component's grant (`_zero3_resident_budgets`, both Prism twins) is read against the room the plan leaves on
the card: the usable part less the KV cache as planned and the components held beside it. Admission (`_place_component`
Strategy 3, `_try_zero3`) saw the usable part less the component's own activations only, so a component admitted there
could meet a grant-time room under its window. `zero3_grant_mb` then kept nothing resident and streamed a window wider
than the room — a plan over the card by its own figures, out of memory at run, routed or not.

Now the grant refuses that window by name (`zero3_window.Zero3GrantRefused`, "zero3 grant refused"), and the candidate
loop of `_solve_at_rung` settles the grant with the candidate's own KV cache before it takes the candidate
(`host_ram_ledger.settle_candidate_host_budget`, which settles the host side through the one ledger after it): a refused
grant is turned down there like the KV check, the solver's state put back, and the next candidate is tried; none left,
the solver's refusal names it.

What each test would do if the code were wrong: a plan with resident 0 and a window wider than its room (red); the
loop's grant priced without the KV cache, so the candidate is taken and refused only after it (red); the loop never
pricing the grant (red)."""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace as NS

import pytest

MB = 1024 * 1024
BRANCHES = ("pytorch", "triton")


def _mem(mod, name, w, a, o):
    return mod.ComponentMemory(component_name=name, weight_bytes=int(w * MB), activation_bytes=int(a * MB),
                               overhead_bytes=int(o * MB))


def _alloc(mod, name, strategy):
    return mod.ComponentAllocation(name=name, devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                   architecture="volta", vendor="nvidia", strategy=strategy)


def _solver(branch, usable_mb, routed=False):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._lm_component_name = "lm"
    s._target_dtype_str = "float16"
    s._estimate_kv_cache_bytes = lambda c, d: int(600 * MB)
    s._parse_blocks = lambda c, n: {"block_sizes": {0: 400.0, 1: 400.0, 2: 300.0}}
    s._usable_mb = lambda dev: usable_mb
    s._get_component_dtype = lambda c, n: "float16"
    s._loads_on_demand = lambda strat: False
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb      # the arena's factor is not this test's
    if routed:      # a routed component whose store's floor (dense 9 000 MB + two 100 MB experts) the room never holds
        layers = [NS(stacked=False, top_k=2, expert_bytes=int(100 * MB), n_experts=40, block=i) for i in range(3)]
        s._expert_topology = {"lm": NS(layers=layers, routed_bytes=int(3000 * MB))}
    profile = NS(devices=[NS(index=0, has_unified_memory=False)])
    dev = NS(device_string="cuda:0", get_cost_multiplier=lambda d: 1.0)
    return s, mod, profile, [dev]


def _plan(mod, kv_planned_mb):
    return NS(strategy="lazy_sequential",
              components={"lm": _alloc(mod, "lm", "zero3"), "head": _alloc(mod, "head", "single_gpu")},
              component_memory={"lm": _mem(mod, "lm", 12_000, 2_000, 700), "head": _mem(mod, "head", 300, 50, 10)},
              kv_cache_plan=NS(memory_bytes=int(kv_planned_mb * MB)) if kv_planned_mb is not None else None)


# lm live 2 000 + 700 - 600 (its KV estimate) = 2 100, head whole 360: held 2 460 MB before the KV cache as planned.
# usable 3 600: the room is 1 040 MB with a 100 MB cache (the 800 MB window fits, 240 MB stay resident), 640 MB with a
# 500 MB one (it does not) — admission, which saw 3 600 - 2 000 = 1 600 MB, took both.
USABLE = 3_600.0


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("branch", BRANCHES)
def test_a_grant_room_under_the_window_is_refused_by_name(branch, routed):
    s, mod, prof, devs = _solver(branch, USABLE, routed)
    zw = importlib.import_module(f"neurobrix.{branch}.prism.zero3_window")
    plan = _plan(mod, 500.0)
    with pytest.raises(zw.Zero3GrantRefused, match=r"zero3 grant refused: 'lm' on cuda:0 \(usable 3600 MB - held 2960 MB"
                                                    r" with the KV cache as planned\) streams its weights through a 800 MB"
                                                    r" window and its room there is 640 MB"):
        s._zero3_resident_budgets(None, plan, devs, prof)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_window_the_room_holds_is_granted_as_before(branch):
    s, mod, prof, devs = _solver(branch, USABLE)
    plan = _plan(mod, 100.0)
    s._zero3_resident_budgets(None, plan, devs, prof)
    alloc = plan.components["lm"]
    assert alloc.strategy == "zero3" and alloc.resident_weight_mb == 1_040 - 800   # never 0 with a wider window


def _settle(branch, s, mod, devs, prof, kv_mb):
    led = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    allocs = {"lm": ("zero3:cuda:0", {}), "head": ("cuda:0", {})}
    mem = _plan(mod, None).component_memory
    fits = lambda *a, **k: NS(fits=True, total_mb=0.0, budget_mb=0.0)       # the host side is not this test's
    return led.settle_candidate_host_budget(
        lambda allocs, mem, devices, dtypes, profile, strategy: _plan(mod, None), s._zero3_resident_budgets, fits,
        s.__dict__, None, "lazy_sequential", allocs, devs, mem, {}, NS(memory_bytes=int(kv_mb * MB)), prof, None)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_loop_prices_the_grant_with_the_candidate_s_kv_cache(branch):
    s, mod, prof, devs = _solver(branch, USABLE)
    plan, _mem_taken, why = _settle(branch, s, mod, devs, prof, 100)
    assert why is None and plan.components["lm"].resident_weight_mb == 240.0
    s.__dict__["_zero3_residency"] = {"before": "kept"}
    plan, _mem_taken, why = _settle(branch, s, mod, devs, prof, 500)
    assert plan is None and why.startswith("zero3 grant refused: 'lm'"), why
    assert s.__dict__["_zero3_residency"] == {"before": "kept"}       # a declined candidate leaves no grant behind


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_refused_grant_steps_the_loop_down(branch):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    src = inspect.getsource(mod.PrismSolver._solve_at_rung)
    loop = src[src.index("for best in OF.each_rank_priced("):]
    loop = loop[:loop.index("allocations, chosen_strategy, chosen_devices")]
    after = loop[loop.index("settle_candidate_host_budget("):]
    # with the candidate's KV cache; declined, the candidate is turned down as the KV check turns one down, and the
    # loop tries the next
    assert "cand_kv_plan, profile" in after[:after.index(")\n")]
    assert after.index("if plan is None:") < after.index(
        "self._rejected.append((strat_name, float(score), _settled_why))") < after.index("continue")
