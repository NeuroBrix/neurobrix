"""A zero3 component's grant and the plan's held figure price ONE streaming window, at the dtype its loader holds.

`_zero3_resident_budgets` granted the residency against the two-block window, then kept `min(room, weights)`; when that
fell under the non-block weights, `_held_as_planned_mb` charged the wider window (one block beside the largest non-block
weight) for the same residency, so the plan held more than its usable part by its own arithmetic: usable 1 000 MB, 100 MB
of activations, 100 MB blocks, two 500 MB tables — granted 700 MB, held 700 + 100 + 600 = 1 400 MB. The window was also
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
    s._target_dtype_str = run_dtype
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
_DEV = SimpleNamespace(device_string="cuda:0", get_cost_multiplier=lambda d: 1.0)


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
