"""Regression tests for Prism block_scatter activation reserve accounting.

1. _try_block_scatter must NOT double-count component activation by both
   checking `d.can_fit(_block_cost(d) + act_reserve_mb)` AND permanently
   adding `act_per_block` into `target.used_mb`.
2. _try_block_scatter MUST preserve each block-holding card's activation
   reserve when allocating regular components afterwards: a regular
   component must be placed on another card (or decline) rather than eating
   a scattered component's activation reserve.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest


def _make_device(DeviceState, device_string: str, capacity_mb: float):
    spec = SimpleNamespace(
        device_string=device_string,
        supports_bf16=False,
        supports_fp16=True,
        supports_dtypes=["float32", "float16"],
        vram_mb=capacity_mb,
    )
    return DeviceState(
        device_string=device_string,
        capacity_mb=capacity_mb,
        used_mb=0.0,
        components=[],
        spec=spec,
    )


def _make_solver(branch: str, blocks_dict: dict):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    solver = mod.PrismSolver()
    solver._parse_blocks = lambda container, comp_name: blocks_dict
    solver._get_component_dtype = lambda container, comp_name: "float16"
    solver._weight_dtype_mult = {"model": 1.0, "lm_head": 1.0}      # stored in float16, held in float16
    return mod, solver


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_block_scatter_fits_near_capacity_4gpu_without_double_counting_activation(branch):
    """4 heterogeneous GPUs (2x32 GB + 2x16 GB) holding a 56.5 GB 47-block
    model with 4,540 MB activation reserve must pack into block_scatter and
    keep free_mb >= act_reserve_mb on EVERY block-holding card.
    """
    mod, solver = _make_solver(
        branch,
        {
            "non_block_mb": 420.0,
            "non_block_keys": ["embed.weight", "norm.weight"],
            "blocks": {i: [f"layers.{i}.weight"] for i in range(47)},
            "block_sizes": {i: 1193.0 for i in range(47)},
        },
    )
    act_reserve_mb = 4540.0
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(56_508 * 1024 * 1024),
            activation_bytes=int(act_reserve_mb * 1024 * 1024),
            overhead_bytes=0,
        )
    }
    devices = [
        _make_device(mod.DeviceState, "cuda:2", 31284.0),
        _make_device(mod.DeviceState, "cuda:3", 31284.0),
        _make_device(mod.DeviceState, "cuda:1", 14934.0),
        _make_device(mod.DeviceState, "cuda:0", 14932.0),
    ]
    profile = SimpleNamespace(topology=None)

    result = solver._try_block_scatter(
        [("model", comp_mem["model"])],
        comp_mem,
        devices,
        {"model": {}},
        profile,
        container=None,
    )

    assert result is not None, f"{branch}: block_scatter unexpectedly declined"
    allocations, fresh = result
    assert allocations["model"][0].startswith("fgp:")
    block_devs = set(allocations["model"][1].values())
    for d in fresh:
        if d.device_string in block_devs:
            assert d.free_mb >= act_reserve_mb, (
                f"{branch}: {d.device_string} free_mb={d.free_mb:.1f} < reserve={act_reserve_mb:.1f}"
            )


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_block_scatter_regular_component_respects_block_card_reserve(branch):
    """When block-holding cards (cuda:0, cuda:1) have only ~235 MB above
    act_reserve_mb (4,000 MB), a regular component (lm_head, 1,000 MB) must
    NOT eat their reserve - it must be placed on cuda:2 where the reserve
    survives on every block-holding card.
    """
    mod, solver = _make_solver(
        branch,
        {
            "non_block_mb": 0.0,
            "non_block_keys": [],
            "blocks": {i: [f"layers.{i}.weight"] for i in range(10)},
            "block_sizes": {i: 2000.0 for i in range(10)},
        },
    )
    act_reserve_mb = 4000.0
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(20_000 * 1024 * 1024),
            activation_bytes=int(act_reserve_mb * 1024 * 1024),
            overhead_bytes=0,
        ),
        "lm_head": mod.ComponentMemory(
            component_name="lm_head",
            weight_bytes=int(900 * 1024 * 1024),
            activation_bytes=int(100 * 1024 * 1024),
            overhead_bytes=0,
        ),
    }
    # At fgp_utilization_target=0.85, each 2,000 MB block costs ~2,352.9 MB.
    # cuda:0 & cuda:1 (16,000 MB each) take 5 blocks (~11,764.7 MB), leaving ~4,235.3 MB
    # (~235 MB above the 4,000 MB reserve) - too tight for 1,000 MB lm_head.
    # cuda:2 (5,000 MB) holds 0 blocks (reserve=0) and comfortably hosts lm_head.
    devices = [
        _make_device(mod.DeviceState, "cuda:0", 16000.0),
        _make_device(mod.DeviceState, "cuda:1", 16000.0),
        _make_device(mod.DeviceState, "cuda:2", 5000.0),
    ]
    profile = SimpleNamespace(topology=None)

    result = solver._try_block_scatter(
        [("model", comp_mem["model"]), ("lm_head", comp_mem["lm_head"])],
        comp_mem,
        devices,
        {"model": {}, "lm_head": {"lm_head.weight": 900 * 1024 * 1024}},
        profile,
        container=None,
    )

    assert result is not None, f"{branch}: block_scatter should place lm_head on cuda:2"
    allocations, fresh = result
    assert allocations["lm_head"][0] == "cuda:2", (
        f"{branch}: lm_head placed on {allocations['lm_head'][0]}, eating a block card's reserve"
    )
    block_devs = set(allocations["model"][1].values())
    for d in fresh:
        if d.device_string in block_devs:
            assert d.free_mb >= act_reserve_mb, (
                f"{branch}: {d.device_string} free_mb={d.free_mb:.1f} < reserve={act_reserve_mb:.1f}"
            )


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_block_scatter_declines_when_regular_component_would_eat_every_card_reserve(branch):
    """When NO card can hold lm_head without eating a block-holding card's
    activation reserve, _try_block_scatter must decline cleanly (return None).
    """
    mod, solver = _make_solver(
        branch,
        {
            "non_block_mb": 0.0,
            "non_block_keys": [],
            "blocks": {i: [f"layers.{i}.weight"] for i in range(10)},
            "block_sizes": {i: 2000.0 for i in range(10)},
        },
    )
    act_reserve_mb = 4000.0
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(20_000 * 1024 * 1024),
            activation_bytes=int(act_reserve_mb * 1024 * 1024),
            overhead_bytes=0,
        ),
        "lm_head": mod.ComponentMemory(
            component_name="lm_head",
            weight_bytes=int(900 * 1024 * 1024),
            activation_bytes=int(100 * 1024 * 1024),
            overhead_bytes=0,
        ),
    }
    # Both cards have 16,000 MB: 5 blocks (~11,764.7 MB) leave ~4,235.3 MB.
    # Neither card can add 1,000 MB lm_head without violating the 4,000 MB reserve.
    devices = [
        _make_device(mod.DeviceState, "cuda:0", 16000.0),
        _make_device(mod.DeviceState, "cuda:1", 16000.0),
    ]
    profile = SimpleNamespace(topology=None)

    result = solver._try_block_scatter(
        [("model", comp_mem["model"]), ("lm_head", comp_mem["lm_head"])],
        comp_mem,
        devices,
        {"model": {}, "lm_head": {"lm_head.weight": 900 * 1024 * 1024}},
        profile,
        container=None,
    )

    assert result is None, f"{branch}: block_scatter must decline rather than eat activation reserve"
