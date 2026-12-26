"""Regression tests for #4062: true memory accounting for multi-card Prism strategies
(pipeline_parallel, block_scatter, fgp_sequential, weight_sharding) across both branches.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

MB = 1024 * 1024
BRANCHES = ("triton", "pytorch")


def _make_device(DeviceState, device_string: str, capacity_mb: float, *, supports_bf16: bool = False, supports_fp16: bool = True, index: int = 0):
    dtypes = ["float32"] + (["float16"] if supports_fp16 else []) + (["bfloat16"] if supports_bf16 else [])
    spec = SimpleNamespace(
        index=index,
        name=f"GPU-{device_string}",
        device_string=device_string,
        memory_mb=capacity_mb,
        vram_mb=capacity_mb,
        has_unified_memory=False,
        supports_bf16=supports_bf16,
        supports_fp16=supports_fp16,
        supports_dtypes=dtypes,
    )
    return DeviceState(
        device_string=device_string,
        capacity_mb=capacity_mb,
        used_mb=0.0,
        components=[],
        spec=spec,
    )


def _glm_blocks(n_blocks: int = 47, block_mb: float = 1190.0, non_block_mb: float = 1182.0):
    blocks = {i: [f"model.layers.{i}.weight"] for i in range(n_blocks)}
    block_sizes = {i: block_mb for i in range(n_blocks)}
    key_sizes = {f"model.layers.{i}.weight": int(block_mb * MB) for i in range(n_blocks)}
    key_sizes["model.embed_tokens.weight"] = int(non_block_mb * MB)
    return {
        "blocks": blocks,
        "block_sizes": block_sizes,
        "non_block_mb": non_block_mb,
        "non_block_keys": ["model.embed_tokens.weight"],
        "key_sizes": key_sizes,
    }


def _make_solver(branch: str, blocks_dict: dict, *, dtype: str = "float16", drain_mb: float = 2000.0):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    solver = mod.PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    solver._parse_blocks = lambda container, comp_name: blocks_dict
    solver._get_component_dtype = lambda container, comp_name: dtype
    solver._weight_dtype_mult = {"model": 1.0, "lm_head": 1.0}
    solver._declined = {}
    if hasattr(solver, "_drain_profile_memory"):
        mem_cfg = {
            "deferred_drain_cliff_bytes": int(drain_mb * MB),
            "deferred_drain_floor_bytes": int(256 * MB),
            "deferred_drain_reserve_bytes": int(128 * MB),
        }
        solver._drain_profile_memory = lambda dev: mem_cfg
    if hasattr(solver, "_runtime_growth_fact"):
        solver._runtime_growth_fact = lambda spec: 0.0
    if hasattr(solver, "_load_copies_mb"):
        solver._load_copies_mb = 0.0
    return mod, solver


def _block_ranges_by_dev(shard_map: dict, n_blocks: int):
    by_dev: dict[str, list[int]] = {}
    for i in range(n_blocks):
        dev = shard_map[f"model.layers.{i}.weight"]
        by_dev.setdefault(dev, []).append(i)
    return by_dev


def test_fgp_utilization_target_removed_from_prism_defaults():
    from neurobrix.core.config.system import PRISM_DEFAULTS
    assert "fgp_utilization_target" not in PRISM_DEFAULTS


@pytest.mark.parametrize("branch", BRANCHES)
def test_glm47_flash_fits_two_32gb_cards_in_pipeline_block_scatter_and_fgp_seq(branch):
    """GLM-4.7-Flash numbers (57,112 MB weights, 47 blocks x 1,190 MB + 1,182 MB non-block,
    1,575 MB activation) fit whole across 2x 32 GB (31,284 MB free each) with true memory accounting."""
    blocks = _glm_blocks(47, 1190.0, 1182.0)
    mod, solver = _make_solver(branch, blocks)
    fgp_mod = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential")

    act_mb = 1575.0
    weight_mb = 47 * 1190.0 + 1182.0  # 57,112 MB
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(weight_mb * MB),
            activation_bytes=int(act_mb * MB),
            overhead_bytes=0,
        )
    }
    devices = [
        _make_device(mod.DeviceState, "cuda:0", 31284.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 31284.0, index=1),
    ]
    profile = SimpleNamespace(topology=None)

    # 1. pipeline_parallel
    pp = solver._try_pipeline_parallel([("model", comp_mem["model"])], comp_mem, devices, {"model": {}}, profile, None)
    assert pp is not None, f"{branch}: pipeline_parallel declined: {solver._declined}"
    allocs, fresh = pp
    assert allocs["model"][0] == "fgp:cuda:0,cuda:1"
    smap = allocs["model"][1]
    by_dev = _block_ranges_by_dev(smap, 47)
    assert list(by_dev.keys()) == ["cuda:0", "cuda:1"]
    assert max(by_dev["cuda:0"]) + 1 == min(by_dev["cuda:1"])
    # True weight accounting: sum of used_mb equals exact weight_mb (no 1/0.85 inflation, no act_per_block)
    assert sum(d.used_mb for d in fresh) == pytest.approx(weight_mb, rel=1e-6)
    for d in fresh:
        assert d.free_mb >= act_mb, f"{branch}: {d.device_string} free_mb={d.free_mb:.1f} < act={act_mb}"

    # 2. block_scatter
    solver._declined = {}
    bs = solver._try_block_scatter([("model", comp_mem["model"])], comp_mem, devices, {"model": {}}, profile, None)
    assert bs is not None, f"{branch}: block_scatter declined: {solver._declined}"
    _, bs_fresh = bs
    assert sum(d.used_mb for d in bs_fresh) == pytest.approx(weight_mb, rel=1e-6)
    for d in bs_fresh:
        assert d.free_mb >= act_mb

    # 3. fgp_sequential
    seq_fresh = [_make_device(mod.DeviceState, "cuda:0", 31284.0, index=0),
                 _make_device(mod.DeviceState, "cuda:1", 31284.0, index=1)]
    seq = fgp_mod.place_component_fgp_sequential("model", comp_mem["model"], blocks, seq_fresh, "float16", solver._place_block_across_gpus)
    assert seq is not None
    assert seq[0] == "fgp:cuda:0,cuda:1"
    seq_by_dev = _block_ranges_by_dev(seq[1], 47)
    assert max(seq_by_dev["cuda:0"]) + 1 == min(seq_by_dev["cuda:1"])
    assert sum(d.used_mb for d in seq_fresh) == pytest.approx(weight_mb, rel=1e-6)
    for d in seq_fresh:
        assert d.free_mb >= act_mb


@pytest.mark.parametrize("branch", BRANCHES)
def test_heterogeneous_2x16_and_2x32_proportional_and_min_cards(branch):
    """On 2x16 GB + 2x32 GB:
    - Order [16G, 16G, 32G, 32G]: proportional shares in card order, contiguous ranges, every card keeps act_reserve_mb.
    - Order [32G, 32G, 16G, 16G]: minimum number of cards (uses only the two 32G cards).
    """
    blocks = _glm_blocks(47, 1190.0, 1182.0)
    mod, solver = _make_solver(branch, blocks)
    act_mb = 1575.0
    weight_mb = 47 * 1190.0 + 1182.0
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(weight_mb * MB),
            activation_bytes=int(act_mb * MB),
            overhead_bytes=0,
        )
    }
    profile = SimpleNamespace(topology=None)

    # Case 1: 16G cards first -> must use all 4 cards proportionally, NOT give 16G cards a 32G share
    devs_16_first = [
        _make_device(mod.DeviceState, "cuda:0", 14934.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 14934.0, index=1),
        _make_device(mod.DeviceState, "cuda:2", 31284.0, index=2),
        _make_device(mod.DeviceState, "cuda:3", 31284.0, index=3),
    ]
    pp = solver._try_pipeline_parallel([("model", comp_mem["model"])], comp_mem, devs_16_first, {"model": {}}, profile, None)
    assert pp is not None, f"{branch}: heterogeneous [16,16,32,32] declined: {solver._declined}"
    allocs, fresh = pp
    by_dev = _block_ranges_by_dev(allocs["model"][1], 47)
    # Contiguous ranges in original card order
    assert list(by_dev.keys()) == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    prev_end = -1
    for dname in ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]:
        idxs = by_dev[dname]
        assert idxs[0] == prev_end + 1
        assert idxs == list(range(idxs[0], idxs[-1] + 1))
        prev_end = idxs[-1]
    # 32G cards hold significantly more blocks than 16G cards (proportional to free room)
    assert len(by_dev["cuda:2"]) > len(by_dev["cuda:0"]) * 1.8
    assert len(by_dev["cuda:3"]) > len(by_dev["cuda:1"]) * 1.8
    for d in fresh:
        assert d.free_mb >= act_mb

    # Case 2: 32G cards first -> minimum number of cards (2 cards only)
    devs_32_first = [
        _make_device(mod.DeviceState, "cuda:2", 31284.0, index=2),
        _make_device(mod.DeviceState, "cuda:3", 31284.0, index=3),
        _make_device(mod.DeviceState, "cuda:0", 14934.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 14934.0, index=1),
    ]
    solver._declined = {}
    pp2 = solver._try_pipeline_parallel([("model", comp_mem["model"])], comp_mem, devs_32_first, {"model": {}}, profile, None)
    assert pp2 is not None
    used_devs = set(pp2[0]["model"][1].values())
    assert used_devs == {"cuda:2", "cuda:3"}, f"{branch}: expected minimum 2 cards, got {used_devs}"


@pytest.mark.parametrize("branch", BRANCHES)
def test_pipeline_parallel_kv_cache_fits_and_refuses_by_name_when_tight(branch):
    """Point C: accepted pipeline_parallel lodges the 1,556 MB KV cache; when cards cannot fit the KV cache,
    _candidate_cache refuses and explicitly names the KV cache."""
    blocks = _glm_blocks(47, 1190.0, 1182.0)
    mod, solver = _make_solver(branch, blocks)
    solver._lm_component_name = "model"
    solver._serve_mode = False
    solver._serve_requested = False
    solver._serve_cold_fallback = False
    solver._input_config = None
    solver._unloaded_by_request = lambda container: set()
    solver._triton_arena_factor = lambda on=None: 1.0
    kv_bytes = int(1556 * MB)
    solver._estimate_kv_cache_bytes = lambda container: kv_bytes
    solver._kv_declared = lambda container: ("model", {"window": 4096})

    def _fake_kv_plan(container, room_bytes, profile=None, kv_devices=None):
        if room_bytes < kv_bytes:
            raise RuntimeError(f"need {kv_bytes // MB} MB for KV cache, only {room_bytes // MB} MB left")
        return SimpleNamespace(memory_bytes=kv_bytes, max_cache_len=1536)

    solver._compute_kv_cache_plan = _fake_kv_plan
    solver._state_policy_for = lambda *a, **k: SimpleNamespace(name="none", reason="no quantized KV runtime")

    act_mb = 1575.0
    weight_mb = 47 * 1190.0 + 1182.0
    comp_mem = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(weight_mb * MB),
            activation_bytes=int(act_mb * MB),
            overhead_bytes=0,
        )
    }
    fake_container = SimpleNamespace(get_component=lambda n: None)
    profile = SimpleNamespace(topology=None, devices=[], cpu=None)

    # 2x 32 GB: pipeline_parallel accepted AND 1,556 MB KV cache fits
    devs_ok = [
        _make_device(mod.DeviceState, "cuda:0", 31284.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 31284.0, index=1),
    ]
    profile.devices = [d.spec for d in devs_ok]
    pp = solver._try_pipeline_parallel([("model", comp_mem["model"])], comp_mem, devs_ok, {"model": {}}, profile, fake_container)
    assert pp is not None
    cc_ok = solver._candidate_cache("pipeline_parallel", pp[0], pp[1], fake_container, comp_mem, profile)
    kv_plan, why = cc_ok[0], cc_ok[-1]
    assert why is None and kv_plan is not None and kv_plan.memory_bytes == kv_bytes

    # Tight cards: weights + tiny forward activation (86 MB) fit pipeline_parallel,
    # but remaining room (~400 MB/card -> 800 MB total) cannot fit 1,556 MB KV cache -> refused naming KV cache
    comp_mem_tight = {
        "model": mod.ComponentMemory(
            component_name="model",
            weight_bytes=int(weight_mb * MB),
            activation_bytes=int(86 * MB),
            overhead_bytes=0,
        )
    }
    solver._estimate_kv_cache_bytes = lambda container: 0  # serve-like: KV not bundled into activation_bytes
    devs_tight = [
        _make_device(mod.DeviceState, "cuda:0", 29300.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 29300.0, index=1),
    ]
    profile.devices = [d.spec for d in devs_tight]
    pp_tight = solver._try_pipeline_parallel([("model", comp_mem_tight["model"])], comp_mem_tight, devs_tight, {"model": {}}, profile, fake_container)
    assert pp_tight is not None
    cc_t = solver._candidate_cache("pipeline_parallel", pp_tight[0], pp_tight[1], fake_container, comp_mem_tight, profile)
    kv_plan_t, why_t = cc_t[0], cc_t[-1]
    assert kv_plan_t is None
    assert why_t is not None and "KV cache" in why_t


@pytest.mark.parametrize("branch", BRANCHES)
def test_pipeline_parallel_protects_reserve_from_regular_and_checks_max_capacity(branch):
    """Carbon review (2): regular components must not eat pipelined block card act_reserve_mb,
    and capacity_threshold / largest_cap use max(d.capacity_mb) not devices[0]."""
    blocks = {
        "non_block_mb": 0.0,
        "non_block_keys": [],
        "blocks": {i: [f"layers.{i}.weight"] for i in range(10)},
        "block_sizes": {i: 2000.0 for i in range(10)},
    }
    mod, solver = _make_solver(branch, blocks)
    act_mb = 4000.0
    comp_mem = {
        "model": mod.ComponentMemory(component_name="model", weight_bytes=int(20000 * MB), activation_bytes=int(act_mb * MB), overhead_bytes=0),
        "lm_head": mod.ComponentMemory(component_name="lm_head", weight_bytes=int(900 * MB), activation_bytes=int(100 * MB), overhead_bytes=0),
    }
    profile = SimpleNamespace(topology=None)

    # 14,500 MB per card -> 5 blocks = 10,000 MB, 4,500 MB free (500 MB above 4,000 MB reserve) -> 1,000 MB lm_head must NOT fit on cuda:0/1
    devs = [
        _make_device(mod.DeviceState, "cuda:0", 14500.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 14500.0, index=1),
    ]
    res = solver._try_pipeline_parallel([("model", comp_mem["model"]), ("lm_head", comp_mem["lm_head"])], comp_mem, devs, {"model": {}, "lm_head": {"lm_head.weight": int(900 * MB)}}, profile, None)
    assert res is None
    assert "pipeline_parallel" in solver._declined and "lm_head" in solver._declined["pipeline_parallel"]

    # Mixed [16G, 32G]: a 20 GB component fits whole on cuda:1 (32G * 0.80 = 25.6G), so pipeline_parallel declines as whole-fit
    solver._declined = {}
    small_mem = {"model": mod.ComponentMemory(component_name="model", weight_bytes=int(19000 * MB), activation_bytes=int(1000 * MB), overhead_bytes=0)}
    devs_mixed = [
        _make_device(mod.DeviceState, "cuda:0", 16000.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 32000.0, index=1),
    ]
    assert solver._try_pipeline_parallel([("model", small_mem["model"])], small_mem, devs_mixed, {"model": {}}, profile, None) is None
    assert "fits a card whole" in solver._declined.get("pipeline_parallel", "")
    solver._declined = {}
    assert solver._try_block_scatter([("model", small_mem["model"])], small_mem, devs_mixed, {"model": {}}, profile, None) is None
    assert "fits a card whole" in solver._declined.get("block_scatter", "")


@pytest.mark.parametrize("branch", BRANCHES)
def test_oversized_model_declined_with_reason_and_weight_sharding_never_silent(branch):
    """Points D & E:
    - Truly oversized model is declined with explicit reasons.
    - Every decline path of _try_weight_sharding calls _decline (zero silent return None),
      including GLM-4.7-Flash cold (1,575 MB > _dealt_usable_mb) vs serve (86 MB <= _dealt_usable_mb).
    """
    blocks = _glm_blocks(47, 1500.0, 1000.0)  # 71,500 MB > 2x 31,284 MB
    mod, solver = _make_solver(branch, blocks)
    profile = SimpleNamespace(topology=None)

    big_mem = {"model": mod.ComponentMemory(component_name="model", weight_bytes=int(71500 * MB), activation_bytes=int(1575 * MB), overhead_bytes=0)}
    devs2 = [
        _make_device(mod.DeviceState, "cuda:0", 31284.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 31284.0, index=1),
    ]
    assert solver._try_pipeline_parallel([("model", big_mem["model"])], big_mem, devs2, {"model": {}}, profile, None) is None
    assert "pipeline_parallel" in solver._declined and "fits no card" in solver._declined["pipeline_parallel"]

    solver._declined = {}
    assert solver._try_block_scatter([("model", big_mem["model"])], big_mem, devs2, {"model": {}}, profile, None) is None
    assert "block_scatter" in solver._declined and "fits no card" in solver._declined["block_scatter"]

    # _try_weight_sharding decline paths:
    # (1) single device
    solver._declined = {}
    assert solver._try_weight_sharding([("model", big_mem["model"])], big_mem, devs2[:1], {"model": {}}, profile, None) is None
    assert "one device only" in solver._declined.get("weight_sharding", "")

    # (2) every component fits whole (using max capacity, not devices[0])
    solver._declined = {}
    fit_mem = {"model": mod.ComponentMemory(component_name="model", weight_bytes=int(20000 * MB), activation_bytes=int(1000 * MB), overhead_bytes=0)}
    devs_16_32 = [_make_device(mod.DeviceState, "cuda:0", 16000.0, index=0), _make_device(mod.DeviceState, "cuda:1", 32000.0, index=1)]
    assert solver._try_weight_sharding([("model", fit_mem["model"])], fit_mem, devs_16_32, {"model": {"s0": int(10000 * MB), "s1": int(10000 * MB)}}, profile, None) is None
    assert "fits a card whole" in solver._declined.get("weight_sharding", "")

    # (3) fewer than 2 weight files
    solver._declined = {}
    assert solver._try_weight_sharding([("model", big_mem["model"])], big_mem, devs2, {"model": {"only_one.safetensors": int(71500 * MB)}}, profile, None) is None
    assert "fewer than two weight files" in solver._declined.get("weight_sharding", "")

    # (4) GLM-4.7-Flash cold (1,575 MB) vs serve (86 MB) on 2x 32 GB (57,112 MB across 2 shards = 28,556 MB/card)
    glm_shards = {"model": {"s0.safetensors": int(28556 * MB), "s1.safetensors": int(28556 * MB)}}
    glm_cold = {"model": mod.ComponentMemory(component_name="model", weight_bytes=int(57112 * MB), activation_bytes=int(1575 * MB), overhead_bytes=0)}
    glm_serve = {"model": mod.ComponentMemory(component_name="model", weight_bytes=int(57112 * MB), activation_bytes=int(86 * MB), overhead_bytes=0)}

    solver._declined = {}
    assert solver._try_weight_sharding([("model", glm_cold["model"])], glm_cold, devs2, glm_shards, profile, None) is None
    assert "exceed usable room" in solver._declined.get("weight_sharding", "")

    solver._declined = {}
    ws_serve = solver._try_weight_sharding([("model", glm_serve["model"])], glm_serve, devs2, glm_shards, profile, None)
    assert ws_serve is not None, f"{branch}: weight_sharding should succeed in serve mode (86 MB act)"

    # (5) regular component cannot fit beside sharded weights
    solver._declined = {}
    glm_serve_with_head = {
        "model": glm_serve["model"],
        "lm_head": mod.ComponentMemory(component_name="lm_head", weight_bytes=int(3000 * MB), activation_bytes=int(500 * MB), overhead_bytes=0),
    }
    res_reg = solver._try_weight_sharding(
        [("model", glm_serve_with_head["model"]), ("lm_head", glm_serve_with_head["lm_head"])],
        glm_serve_with_head, devs2, {**glm_shards, "lm_head": {"h.safetensors": int(2000 * MB)}}, profile, None,
    )
    assert res_reg is None
    assert "lm_head" in solver._declined.get("weight_sharding", "")


@pytest.mark.parametrize("branch", BRANCHES)
def test_place_block_across_gpus_true_weight_and_per_device_dtype(branch):
    """Carbon review (1) & (2): place_block_across_gpus uses true weight (no *1.05, no act_per_key)
    and evaluates get_real_block_size on each candidate device rather than devices[0]."""
    mod, solver = _make_solver(branch, {}, dtype="bfloat16")
    # card0 does NOT support bf16 (cost_mult=2.0 -> 3000 MB key weighs 6000 MB),
    # card1 DOES support bf16 (cost_mult=1.0 -> 3000 MB key weighs 3000 MB).
    # Both have 5,000 MB capacity and 1,000 MB reserve -> only card1 can fit 3000 + 1000 <= 5000!
    d0 = _make_device(mod.DeviceState, "cuda:0", 5000.0, supports_bf16=False, supports_fp16=False, index=0)
    d1 = _make_device(mod.DeviceState, "cuda:1", 5000.0, supports_bf16=True, supports_fp16=True, index=1)
    key_sizes = {"k0": int(3000 * MB)}
    placed = solver._place_block_across_gpus("t", 0, ["k0"], key_sizes, [d0, d1], "bfloat16", act_reserve_mb=1000.0)
    assert placed == {"k0": "cuda:1"}
    assert d1.used_mb == pytest.approx(3000.0, rel=1e-6)
