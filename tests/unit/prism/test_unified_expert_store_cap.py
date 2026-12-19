"""Unit tests for vendor-policy unified-memory ExpertStore cap in both host_ram_ledger twins."""

import inspect
from types import SimpleNamespace

from neurobrix.pytorch.prism import host_ram_ledger as pt_ledger, solver as pt_solver
from neurobrix.triton.prism import host_ram_ledger as tr_ledger, solver as tr_solver


def _fake_dev(brand="apple", arch="apple_m4_pro"):
    return SimpleNamespace(device_string="mps", brand=brand, architecture=arch)


def _fake_ops(*, unified: bool, dense_mb: float, cache_mb: float, floor_mb: float):
    return {
        "is_unified": lambda dev_str, profile: unified,
        "store_budget": lambda name, weight_mb, avail, mult: (dense_mb, min(cache_mb, max(0.0, avail - dense_mb))),
        "floor": lambda name, weight_mb, mult: (dense_mb, floor_mb),
        "usable_mb": lambda dev: 16384.0,
        "comp_dtype": lambda c, n: "bfloat16",
        "live_act_mb": lambda *a, **kw: 0.0,
        "graph_constants_mb": lambda *a, **kw: 0.0,
        "window_mb": lambda *a, **kw: 0.0,
        "kv_mb": lambda *a, **kw: 0.0,
    }


def _fake_plan():
    return SimpleNamespace(components={"lm": SimpleNamespace(device="mps")}, component_memory={})


def test_solvers_contain_no_inline_magic_cap():
    for mod in (pt_solver, tr_solver):
        src = inspect.getsource(mod.PrismSolver._zero3_resident_budgets)
        assert "* 0.5" not in src
        assert "_unified_cap_mb" not in src


def test_store_budget_with_peers_enforces_vendor_policy_on_both_twins(monkeypatch):
    from neurobrix import branch_door
    dev = _fake_dev()
    plan = _fake_plan()
    for side, ledger in (("pytorch", pt_ledger), ("triton", tr_ledger)):
        monkeypatch.setattr(branch_door, "_CHOSEN", [side])
        # Mac M4 Pro 24 GB DeepSeek-Coder-V2-Lite: dense=3182, room=10179, floor=99
        ops = _fake_ops(unified=True, dense_mb=3182.0, cache_mb=6997.0, floor_mb=99.0)
        res = ledger.store_budget_with_peers(
            ops, ["lm"], "lm", plan, {"mps": dev}, dev, None, None,
            {}, None, 0, 0, 10179.0, 0.0, 14000.0, 1.0, granted_windows={},
        )
        assert res == (3182.0, 3498.5)

        # Floor is never violated when room is tight
        ops_tight = _fake_ops(unified=True, dense_mb=3182.0, cache_mb=618.0, floor_mb=500.0)
        res_tight = ledger.store_budget_with_peers(
            ops_tight, ["lm"], "lm", plan, {"mps": dev}, dev, None, None,
            {}, None, 0, 0, 3800.0, 0.0, 14000.0, 1.0, granted_windows={},
        )
        assert res_tight == (3182.0, 500.0)

        # Discrete GPU is NOT capped by unified policy
        ops_disc = _fake_ops(unified=False, dense_mb=3182.0, cache_mb=6997.0, floor_mb=99.0)
        res_disc = ledger.store_budget_with_peers(
            ops_disc, ["lm"], "lm", plan, {"mps": dev}, dev, None, None,
            {}, None, 0, 0, 10179.0, 0.0, 14000.0, 1.0, granted_windows={},
        )
        assert res_disc == (3182.0, 6997.0)
