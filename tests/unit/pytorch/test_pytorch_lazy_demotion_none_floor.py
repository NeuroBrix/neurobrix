"""Card-less unit tests for pytorch/prism/lazy_demotion.py None expert_floor handling."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.pytorch.prism.lazy_demotion import resolve_lazy_phase_overflow


def _dev(budget_mb: float = 15845.0):
    return SimpleNamespace(
        device_string="cuda:0",
        budget_mb=budget_mb,
        get_cost_multiplier=lambda _dtype: 1.0,
    )


def test_resolve_lazy_phase_overflow_dense_none_floor_declines_without_typeerror():
    """When expert_floor returns None on a dense component, return False instead of TypeError."""
    dev = _dev(budget_mb=15845.0)
    allocations = {"model": ("cuda:0", None), "head": ("cuda:0", None)}
    mem_of = {
        "model": SimpleNamespace(weight_mb=14218.0),
        "head": SimpleNamespace(weight_mb=1555.0),
    }
    ops = {
        "tiling": {},
        "stream": {},
        "tiled_mb": lambda *_a, **_kw: 0.0,
        "comp_dtype": lambda _c, _n: "bf16",
        "whole_mb": lambda _c, _n, m, _d: m.weight_mb,
        "live_act_mb": lambda _m: 64.0,
        "phase_peak": lambda _c, costs: sum(costs.values()) / (1024 * 1024),
        "drain_floor": lambda _d: 256.0,
        "expert_floor": lambda _n, _w, _m: None,
        "place_comp": lambda *_a, **_kw: ("zero3:cuda:0", None),
    }
    assert resolve_lazy_phase_overflow(ops, None, allocations, mem_of, dev, [dev], {}, None) is False
    assert allocations == {"model": ("cuda:0", None), "head": ("cuda:0", None)}


def test_resolve_lazy_phase_overflow_routed_moe_demotes_to_zero3():
    """When expert_floor returns a positive floor, overflowing MoE component demotes to zero3."""
    dev = _dev(budget_mb=15845.0)
    allocations = {"moe": ("cuda:0", None), "head": ("cuda:0", None)}
    mem_of = {
        "moe": SimpleNamespace(weight_mb=14218.0),
        "head": SimpleNamespace(weight_mb=1555.0),
    }
    ops = {
        "tiling": {},
        "stream": {},
        "tiled_mb": lambda *_a, **_kw: 0.0,
        "comp_dtype": lambda _c, _n: "bf16",
        "whole_mb": lambda _c, _n, m, _d: m.weight_mb,
        "live_act_mb": lambda _m: 64.0,
        "phase_peak": lambda _c, costs: sum(costs.values()) / (1024 * 1024),
        "drain_floor": lambda _d: 256.0,
        "expert_floor": lambda _n, _w, _m: (2000.0, 2000.0, 12218.0),
        "place_comp": lambda *_a, **_kw: ("zero3:cuda:0", None),
    }
    assert resolve_lazy_phase_overflow(ops, None, allocations, mem_of, dev, [dev], {}, None) is True
    assert allocations["moe"] == ("zero3:cuda:0", None)
