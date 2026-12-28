"""Unit tests for #3533: sequential pipeline_parallel FGP under lazy_sequential (PyTorch Prism)."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest


def _make_2x32g_fixture():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, PrismSolver

    solver = object.__new__(PrismSolver)
    solver._component_tiling = {}
    solver._tiling_exactness = {}
    solver._component_stream = {}
    solver._unified_expert_stores = {}
    solver._declined = {}
    solver._rejected = []
    solver._candidates = []
    solver._time_estimates = {}
    solver._selection_reason = ""
    solver._serve_cold_fallback = False

    spec32 = SimpleNamespace(
        vram_mb=32768.0, has_unified_memory=False, architecture="volta", compute_capability="7.0", name="Tesla V100-SXM2-32GB", vendor="nvidia",
        vendor_profile="nvidia_volta", brand=SimpleNamespace(value="nvidia"), supports_dtypes=["float16", "float32"], get_device_string=lambda: "cuda:0",
    )
    devices = [
        DeviceState(device_string="cuda:0", capacity_mb=31000.0, spec=spec32),
        DeviceState(device_string="cuda:1", capacity_mb=31000.0, spec=spec32),
    ]
    profile = SimpleNamespace(
        cpu=SimpleNamespace(ram_mb=256000.0),
        gpus=[spec32, spec32],
        devices=[spec32, spec32],
        refused_devices=[],
    )

    # Wan2.1-I2V-14B shape: 65.6 GB on-disk F32 (40 blocks * 1600 MB + 1600 MB non_block),
    # 31.3 GB compute dtype (float16) + 5.0 GB activations, plus text_encoder 13.1 GB + 2.0 GB act.
    mib = 1024 * 1024
    tr_mem = ComponentMemory("transformer", int(31300 * mib), int(5000 * mib), int(500 * mib), activation_profiled=True)
    te_mem = ComponentMemory("text_encoder", int(13100 * mib), int(2000 * mib), int(200 * mib), activation_profiled=True)
    comp_mem = {"transformer": tr_mem, "text_encoder": te_mem}
    sorted_comps = [("transformer", tr_mem), ("text_encoder", te_mem)]

    tr_blocks = {
        "blocks": {i: [f"blocks.{i}.weight"] for i in range(40)},
        "kv_layers": {},
        "block_sizes": {i: 1600.0 for i in range(40)},
        "non_block_keys": ["patch_embedding.weight", "head.weight"],
        "non_block_mb": 1600.0,
        "key_sizes": {f"blocks.{i}.weight": int(1600 * mib) for i in range(40)},
    }
    te_blocks = {"blocks": {}, "block_sizes": {}, "non_block_keys": ["te.weight"], "non_block_mb": 13100.0, "key_sizes": {}}
    shard_sizes = {
        "transformer": {"model-00001.safetensors": int(65600 * mib)},
        "text_encoder": {"te-00001.safetensors": int(13100 * mib)},
    }
    container = SimpleNamespace(topology={"flow": {"type": "iterative_process"}})

    solver._parse_blocks = lambda c, name: tr_blocks if name == "transformer" else te_blocks
    solver._get_component_dtype = lambda c, name: "float16"
    solver._whole_component_mb = lambda c, name, m, d: m.weight_mb + m.activation_mb + m.overhead_bytes / mib
    solver._usable_mb = lambda d: d.capacity_mb * 0.90
    solver._live_activation_mb = lambda m, dev=None: m.activation_mb
    solver._phase_peak_carried_mb = lambda c, costs: max(costs.values()) / mib
    solver._expert_store_floor = lambda *a, **kw: None
    solver._host_ram_ledger = lambda *a, **kw: SimpleNamespace(fits=True)
    solver._unified_store_mb = lambda *a, **kw: None
    solver._get_component_dtypes = lambda c, cm, devs: {n: "float16" for n in cm}
    return solver, container, sorted_comps, comp_mem, devices, shard_sizes, profile


def test_pytorch_lazy_sequential_places_f32_disk_transformer_as_sequential_pipeline_parallel(monkeypatch):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "chosen", lambda: "pytorch")
    solver, container, sorted_comps, comp_mem, devices, shard_sizes, profile = _make_2x32g_fixture()

    # Single-GPU guard: _place_component_fgp returns None when len(devices) < 2
    assert solver._place_component_fgp(container, "transformer", comp_mem["transformer"], devices[:1], "float16") is None

    res = solver._try_lazy_sequential(sorted_comps, comp_mem, devices, shard_sizes, profile, container)
    assert res is not None, "_try_lazy_sequential must place 31.3 GB compute / 65.6 GB F32-disk transformer via FGP"
    allocations, _ = res
    tr_dev, tr_shard = allocations["transformer"]
    te_dev, _ = allocations["text_encoder"]

    assert tr_dev == "fgp:cuda:0,cuda:1"
    assert te_dev == "cuda:0"

    # Contiguous sequential block fill: exactly 1 transition from cuda:0 -> cuda:1 (ZERO ping-pong)
    block_devs = [tr_shard[f"blocks.{i}.weight"] for i in range(40)]
    transitions = sum(1 for a, b in zip(block_devs, block_devs[1:]) if a != b)
    assert transitions == 1, f"Expected 1 contiguous pipeline boundary, got {transitions}: {block_devs}"
    assert block_devs[0] == "cuda:0" and block_devs[-1] == "cuda:1"

    plan = solver._build_plan(allocations, comp_mem, devices, {n: "float16" for n in comp_mem}, profile, "lazy_sequential")
    assert plan.strategy == "lazy_sequential"
    assert plan.loading_mode == "lazy"
    assert plan.components["transformer"].strategy == "pipeline_parallel"
    assert plan.components["transformer"].devices == ["cuda:0", "cuda:1"]
    assert plan.components["transformer"].sharded is True
    assert plan.components["text_encoder"].strategy == "single_gpu"
    assert plan.components["text_encoder"].devices == ["cuda:0"]
