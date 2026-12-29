"""Two zero3 components held together (`_zero3_resident_budgets`, both Prism twins): the residency granted to the first
leaves room for the window of the one granted after it, so whichever runs, the card holds no more than its usable part.
Before, the first took every MB beside the second's activations; the second's room fell under its own window, its
residency was 0 and its window was kept anyway - 8 000 MB usable, 100 MB of activations each, 100 MB and 200 MB blocks:
7 600 + 100 + 100 + 400 = 8 200 MB while the second ran.

What each test would do if the code were wrong: the second component's pass holds more than the usable part (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

MB = 1024 * 1024
BRANCHES = ["pytorch", "triton"]


def _parsed(block_mb, n_blocks=40):
    keys = {f"blocks.{i}.w": block_mb for i in range(n_blocks)}
    return {"blocks": {i: [f"blocks.{i}.w"] for i in range(n_blocks)},
            "block_sizes": {i: block_mb for i in range(n_blocks)}, "non_block_keys": [],
            "key_sizes": {k: int(v * MB) for k, v in keys.items()}, "key_dtypes": {k: "float16" for k in keys}}


def _setup(branch, usable_mb=8000.0):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._lm_component_name = None
    s._component_dtypes = {"a": "float16", "b": "float16"}
    blocks = {"a": _parsed(100.0), "b": _parsed(200.0)}
    s._parse_blocks = lambda c, n: blocks[n]
    s._usable_mb = lambda dev: usable_mb
    s._get_component_dtype = lambda c, n: "float16"
    s._loads_on_demand = lambda strat: False
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb
    comps, mems = {}, {}
    for n, w in (("a", 20000.0), ("b", 20000.0)):
        comps[n] = mod.ComponentAllocation(name=n, devices=["cuda:0"], dtype="float16", memory_mb=0.0,
                                           architecture="volta", vendor="nvidia", strategy="zero3")
        mems[n] = mod.ComponentMemory(component_name=n, weight_bytes=int(w * MB), activation_bytes=int(100 * MB),
                                      overhead_bytes=0)
    plan = SimpleNamespace(strategy="lazy_sequential", components=comps, component_memory=mems, kv_cache_plan=None)
    return s, plan


_PROFILE = SimpleNamespace(devices=[SimpleNamespace(index=0, has_unified_memory=False)])
_DEV = SimpleNamespace(device_string="cuda:0", spec=SimpleNamespace(brand=None, architecture=None), get_cost_multiplier=lambda d: 1.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_whichever_runs_the_card_holds_no_more_than_its_usable_part(branch):
    s, plan = _setup(branch)
    s._zero3_resident_budgets(None, plan, [_DEV], _PROFILE)
    for running, other in (("a", "b"), ("b", "a")):
        held = s._held_as_planned_mb(None, running, plan.component_memory[running], _DEV, plan.components[running])
        beside = float(plan.components[other].resident_weight_mb) + plan.component_memory[other].activation_mb
        assert held + beside <= 8000.0, (running, held, beside)
