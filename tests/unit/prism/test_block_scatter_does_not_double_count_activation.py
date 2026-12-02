"""Regression (RED before fix): _try_block_scatter must not double-count mem.activation_mb.

In _try_block_scatter, act_reserve_mb = mem.activation_mb is already checked in
`d.can_fit(_block_cost(d) + act_reserve_mb)` on every packed device. Also adding
`act_per_block = mem.activation_mb / n_blocks` permanently into `target.used_mb`
(inflated by packing_overhead) double-counted 1.087x the component activation across
the cluster, causing a 4-GPU V100 (2x32 GB + 2x16 GB) Triton run of a 47-block
~56 GB MoE model to decline block_scatter on block 46 and fall back to zero3
streaming 29/47 blocks per pass.
"""
from __future__ import annotations

from types import SimpleNamespace
import pytest


@pytest.mark.parametrize("twin", ["triton", "pytorch"])
def test_block_scatter_fits_47_block_56gb_moe_on_4_cards_without_double_counting_activation(twin, monkeypatch):
    solver_mod = __import__(f"neurobrix.{twin}.prism.solver", fromlist=["PrismSolver", "DeviceState", "ComponentMemory"])
    PrismSolver = solver_mod.PrismSolver
    DeviceState = solver_mod.DeviceState
    ComponentMemory = solver_mod.ComponentMemory

    solver = PrismSolver()
    # Exact 4-card Triton usable budgets (2x32 GB + 2x16 GB V100)
    spec32 = SimpleNamespace(supports_dtypes=["float16", "float32"], memory_mb=32501)
    spec16 = SimpleNamespace(supports_dtypes=["float16", "float32"], memory_mb=16151)
    devices = [
        DeviceState(device_string="cuda:2", capacity_mb=31284.0, used_mb=0.0, components=[], spec=spec32),
        DeviceState(device_string="cuda:3", capacity_mb=31284.0, used_mb=0.0, components=[], spec=spec32),
        DeviceState(device_string="cuda:1", capacity_mb=14934.0, used_mb=0.0, components=[], spec=spec16),
        DeviceState(device_string="cuda:0", capacity_mb=14932.0, used_mb=0.0, components=[], spec=spec16),
    ]

    # 47 blocks (~1250 MB each -> ~58750 MB total) + 520 MB non-block weights + 4540 MB activation
    # Wait: match exact 1015 weights (55902 MB across 47 blocks = 1189.4 MB/block; block 46 ~ 1416 MB)
    n_blocks = 47
    blocks_dict = {i: [f"model.layers.{i}.weight"] for i in range(n_blocks)}
    block_sizes = {i: (1416.0 if i == 46 else 1185.0) for i in range(n_blocks)}
    parsed = {
        "blocks": blocks_dict,
        "block_sizes": block_sizes,
        "non_block_mb": 2000.0,
        "non_block_keys": ["model.embed_tokens.weight"],
    }
    monkeypatch.setattr(solver, "_parse_blocks", lambda container, comp_name: parsed)
    monkeypatch.setattr(solver, "_get_component_dtype", lambda container, comp_name: "float16")

    MB = 1024 * 1024
    comp_mem = {
        "model": ComponentMemory(
            component_name="model",
            weight_bytes=57900 * MB,
            activation_bytes=4540 * MB,
            overhead_bytes=0,
        ),
        "lm_head": ComponentMemory(
            component_name="lm_head",
            weight_bytes=606 * MB,
            activation_bytes=128 * MB,
            overhead_bytes=0,
        ),
    }
    sorted_comps = [("model", comp_mem["model"]), ("lm_head", comp_mem["lm_head"])]
    container = SimpleNamespace(components={}, model_name="GLM-4.7-Flash")
    profile = SimpleNamespace(topology=None, devices=[spec32, spec32, spec16, spec16])

    res = solver._try_block_scatter(sorted_comps, comp_mem, devices, {}, profile, container)
    assert res is not None, f"{twin} _try_block_scatter declined: {getattr(solver, '_declined', None)}"
    allocations, packed = res
    assert "model" in allocations and str(allocations["model"][0]).startswith("fgp:")
    # Every device hosting scattered blocks must still preserve full 4540 MB activation headroom
    for d in packed:
        if any(c.startswith("model.") for c in d.components):
            assert d.free_mb >= 4540.0 - (606.0 if "lm_head" in d.components else 0.0) - 1e-6, (d.device_string, d.free_mb)
