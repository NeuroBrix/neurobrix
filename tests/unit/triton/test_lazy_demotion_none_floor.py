"""Unit tests for `resolve_lazy_phase_overflow` handling of `None` expert_floor."""
from types import SimpleNamespace

from neurobrix.triton.prism.lazy_demotion import resolve_lazy_phase_overflow


def _make_ops(expert_floor_fn, place_comp_fn=None):
    return {
        "tiling": {},
        "stream": {},
        "comp_dtype": lambda _c, _n: "float32",
        "whole_mb": lambda _c, _n, mem, _dev: mem.weight_mb,
        "live_act_mb": lambda mem: mem.act_mb,
        "tiled_mb": lambda _c, _n, mem, _dev, _t: mem.weight_mb,
        "phase_peak": lambda _c, costs: sum(costs.values()) / (1024 * 1024),
        "drain_floor": lambda _dev: 256.0,
        "expert_floor": expert_floor_fn,
        "place_comp": place_comp_fn or (lambda *_a, **_kw: None),
    }


def test_resolve_lazy_phase_overflow_declines_cleanly_when_expert_floor_is_none():
    """Dense components whose `expert_floor` returns None must decline lazy_sequential instead of raising TypeError."""
    dev = SimpleNamespace(
        device_string="cuda:0",
        budget_mb=32000.0,
        get_cost_multiplier=lambda _dt: 1.0,
    )
    mem_of = {
        "transformer": SimpleNamespace(weight_mb=28000.0, act_mb=512.0),
        "transformer_2": SimpleNamespace(weight_mb=28000.0, act_mb=512.0),
    }
    allocations = {
        "transformer": ("cuda:0", {}),
        "transformer_2": ("cuda:0", {}),
    }
    ops = _make_ops(lambda _name, _mb, _mult: None)

    ok = resolve_lazy_phase_overflow(
        ops,
        container=object(),
        allocations=allocations,
        mem_of=mem_of,
        dev=dev,
        devices=["cuda:0"],
        shard_sizes={},
        profile=None,
    )
    assert ok is False
    assert allocations["transformer"] == ("cuda:0", {})


def test_resolve_lazy_phase_overflow_demotes_when_expert_floor_is_positive():
    """Routed-MoE components with positive expert count demote to zero3 when overflowing."""
    dev = SimpleNamespace(
        device_string="cuda:0",
        budget_mb=32000.0,
        get_cost_multiplier=lambda _dt: 1.0,
    )
    mem_of = {
        "moe": SimpleNamespace(weight_mb=28000.0, act_mb=512.0),
        "head": SimpleNamespace(weight_mb=4000.0, act_mb=256.0),
    }
    allocations = {
        "moe": ("cuda:0", {}),
        "head": ("cuda:0", {}),
    }
    ops = _make_ops(
        lambda _name, _mb, _mult: (4000.0, 8),
        place_comp_fn=lambda *_a, **_kw: ("zero3:cuda:0", {}),
    )

    ok = resolve_lazy_phase_overflow(
        ops,
        container=object(),
        allocations=allocations,
        mem_of=mem_of,
        dev=dev,
        devices=["cuda:0"],
        shard_sizes={},
        profile=None,
    )
    assert ok is True
    assert allocations["moe"] == ("zero3:cuda:0", {})
