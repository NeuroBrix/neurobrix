"""Cardless unit tests for lazy_sequential phase-overflow MoE demotion (Triton and PyTorch twins)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism.solver import DeviceState as PyTorchDeviceState
from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
from neurobrix.triton.prism.solver import DeviceState as TritonDeviceState
from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver


def _make_solver(cls, dev_cls, *, routed_moe: bool, demote_override=None):
    solver = cls()
    triton = cls is TritonPrismSolver
    solver._mode = "triton" if triton else "compiled"
    solver._component_tiling = {}
    solver._component_stream = {}
    solver._unified_expert_stores = {}

    dev = dev_cls(
        device_string="cuda:0",
        capacity_mb=31284.0,
        external_used_mb=0.0,
        # the Triton hot loop keeps its smallest drain (256 MB) off the card's budget; the compiled engine queues
        # none, so its card is given the budget the Triton one leaves: the same room on both sides
        budget_mb=31284.0 if triton else 31284.0 - 256.0,
        spec=SimpleNamespace(has_unified_memory=False, brand="nvidia", architecture="volta", index=0, memory_mb=32768),
    )
    dev.get_cost_multiplier = lambda _dt: 1.0

    # model: 30,830 MB whole (30,000 MB weights + 830 MB act); lm_head: 400 MB whole (380 MB weights + 20 MB act)
    # Individually both fit room (31,028 MB), but together in decode: 31,230 MB > 31,028 MB.
    mem_model = SimpleNamespace(weight_mb=30000.0, activation_mb=830.0)
    mem_head = SimpleNamespace(weight_mb=380.0, activation_mb=20.0)
    sorted_comps = [("model", mem_model), ("lm_head", mem_head)]
    shard_sizes = {"model": {"s0": 30000 << 20}, "lm_head": {"s1": 380 << 20}}

    solver._fresh_devices = lambda devs: list(devs)
    solver._parse_blocks = lambda *_a: {"blocks": []}
    solver._get_component_dtype = lambda _c, _n: "float16"
    solver._live_activation_mb = lambda m, _d=None: float(m.activation_mb)
    solver._whole_component_mb = lambda _c, _n, m, _d: float(m.weight_mb + m.activation_mb)
    solver._usable_mb = lambda _d: 31028.0
    if triton:
        solver._whole_usable_mb = lambda _d: 31028.0
        solver._arena_over_allocation = lambda *_a: None
        solver._deferred_drain_floor_mb = lambda _d: 256.0
    solver._phase_peak_carried_mb = lambda _c, costs: sum(costs.values()) / (1024 * 1024)
    solver._zero3_window_mb = lambda _c, _n: 512.0

    def _floor(name, _w, _m):
        if name == "model" and routed_moe:
            return (1700.0, 200.0, 16.5)
        return (0.0, 0.0, 0.0)

    solver._expert_store_floor = _floor
    solver._host_ram_ledger = lambda *_a, **_kw: SimpleNamespace(fits=True)
    if demote_override is not None:
        orig_place = solver._place_component

        def _wrapped_place(container, comp_name, mem, devices, s_sizes, profile, allow_whole=True):
            if not allow_whole:
                return demote_override(comp_name, s_sizes)
            return orig_place(container, comp_name, mem, devices, s_sizes, profile, allow_whole=allow_whole)

        solver._place_component = _wrapped_place
    container = SimpleNamespace(components={"model": None, "lm_head": None})
    profile = SimpleNamespace(devices=[dev.spec])
    return solver, sorted_comps, [dev], shard_sizes, profile, container


@pytest.mark.parametrize(
    "cls,dev_cls",
    [
        (TritonPrismSolver, TritonDeviceState),
        (PyTorchPrismSolver, PyTorchDeviceState),
    ],
)
def test_lazy_sequential_demotes_routed_moe_and_keeps_lm_head_resident(cls, dev_cls):
    solver, sorted_comps, devices, shard_sizes, profile, container = _make_solver(
        cls, dev_cls, routed_moe=True
    )
    res = solver._try_lazy_sequential(sorted_comps, dict(sorted_comps), devices, shard_sizes, profile, container)
    assert res is not None
    allocations, _ = res
    assert allocations["model"][0] == "zero3:cuda:0"
    assert allocations["lm_head"][0] == "cuda:0"


@pytest.mark.parametrize(
    "cls,dev_cls",
    [
        (TritonPrismSolver, TritonDeviceState),
        (PyTorchPrismSolver, PyTorchDeviceState),
    ],
)
@pytest.mark.parametrize(
    "routed_moe,demote_override",
    [
        (False, None),
        (False, lambda comp, s_sizes: ("cuda:0", {s: "cuda:1" for s in s_sizes.get(comp, {})})),
        (False, lambda comp, s_sizes: ("cpu", {s: "cpu" for s in s_sizes.get(comp, {})})),
        (True, lambda comp, s_sizes: ("cuda:0", {s: "cuda:1" for s in s_sizes.get(comp, {})})),
        (True, lambda comp, s_sizes: ("cuda:1", {s: "cuda:1" for s in s_sizes.get(comp, {})})),
        (True, lambda comp, s_sizes: ("cpu", {s: "cpu" for s in s_sizes.get(comp, {})})),
    ],
)
def test_lazy_sequential_declines_non_zero3_or_dense_demotions(cls, dev_cls, routed_moe, demote_override):
    solver, sorted_comps, devices, shard_sizes, profile, container = _make_solver(
        cls, dev_cls, routed_moe=routed_moe, demote_override=demote_override
    )
    res = solver._try_lazy_sequential(sorted_comps, dict(sorted_comps), devices, shard_sizes, profile, container)
    assert res is None
