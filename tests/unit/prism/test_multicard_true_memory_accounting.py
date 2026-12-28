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
        "kv_layers": {i: 1 for i in range(n_blocks)},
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
        "kv_layers": {i: 1 for i in range(10)},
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


# ---------------------------------------------------------------------------
# Card #4176: per-card KV share in block-sharded placements, _held_as_planned_mb,
# lazy_demotion fgp: phase checks, and _on_demand_peak_mb phase peak
# ---------------------------------------------------------------------------


def _gemma31b_blocks(n_blocks: int = 60, total_weight_mb: float = 58038.0):
    block_mb = total_weight_mb / n_blocks
    blocks = {i: [f"model.language_model.layers.{i}.weight"] for i in range(n_blocks)}
    block_sizes = {i: block_mb for i in range(n_blocks)}
    key_sizes = {f"model.language_model.layers.{i}.weight": int(block_mb * MB) for i in range(n_blocks)}
    return {
        "blocks": blocks,
        "block_sizes": block_sizes,
        "kv_layers": {i: 1 for i in range(n_blocks)},
        "non_block_mb": 0.0,
        "non_block_keys": [],
        "key_sizes": key_sizes,
    }


@pytest.mark.parametrize("branch", BRANCHES)
def test_gemma31b_cold_video_fits_pipeline_parallel_and_block_scatter_with_per_card_kv(branch):
    """Gemma-4-31B-it cold_video geometry on 2x32 + 2x16 (31917, 31917, 15567, 15567 MB):
    model.language_model = 58038 MB in 60 blocks + kv_bytes = 5550 MB + non-KV act
    (2341 MB Triton / 482 MB PyTorch), lm_head = 2688 + 2 MB, vision_tower = 1105 + 559 MB,
    embed_vision = 31 MB. Both pipeline_parallel and block_scatter succeed in both branches,
    block weights stay exact in used_mb, and each card keeps its own KV share + non-KV act."""
    n_blocks = 60
    lm_weight_mb = 58038.0
    kv_mb = 5550.0
    non_kv_act_mb = 2341.0 if branch == "triton" else 482.0
    lm_act_mb = kv_mb + non_kv_act_mb

    blocks = _gemma31b_blocks(n_blocks=n_blocks, total_weight_mb=lm_weight_mb)
    mod, solver = _make_solver(branch, blocks)
    solver._weight_dtype_mult = {
        "model.language_model": 1.0,
        "lm_head": 1.0,
        "vision_tower": 1.0,
        "embed_vision": 1.0,
    }

    comp_mem = {
        "model.language_model": mod.ComponentMemory(
            component_name="model.language_model",
            weight_bytes=int(lm_weight_mb * MB),
            activation_bytes=int(lm_act_mb * MB),
            overhead_bytes=0,
            kv_bytes=int(kv_mb * MB),
        ),
        "lm_head": mod.ComponentMemory(
            component_name="lm_head",
            weight_bytes=int(2688.0 * MB),
            activation_bytes=int(2.0 * MB),
            overhead_bytes=0,
        ),
        "vision_tower": mod.ComponentMemory(
            component_name="vision_tower",
            weight_bytes=int(1105.0 * MB),
            activation_bytes=int(559.0 * MB),
            overhead_bytes=0,
        ),
        "embed_vision": mod.ComponentMemory(
            component_name="embed_vision",
            weight_bytes=int(31.0 * MB),
            activation_bytes=0,
            overhead_bytes=0,
        ),
    }
    sorted_comps = list(comp_mem.items())
    shard_sizes = {k: {} for k in comp_mem}
    devices = [
        _make_device(mod.DeviceState, "cuda:2", 31917.0, index=2),
        _make_device(mod.DeviceState, "cuda:3", 31917.0, index=3),
        _make_device(mod.DeviceState, "cuda:0", 15567.0, index=0),
        _make_device(mod.DeviceState, "cuda:1", 15567.0, index=1),
    ]
    profile = SimpleNamespace(topology=None)
    regular_required = (2688.0 + 2.0) + (1105.0 + 559.0) + 31.0

    for strat_name, try_fn in (
        ("pipeline_parallel", solver._try_pipeline_parallel),
        ("block_scatter", solver._try_block_scatter),
    ):
        solver._declined = {}
        res = try_fn(sorted_comps, comp_mem, devices, shard_sizes, profile, None)
        assert res is not None, f"{branch} {strat_name} declined: {solver._declined}"
        allocs, fresh = res
        assert allocs["model.language_model"][0].startswith("fgp:")
        smap = allocs["model.language_model"][1]
        # Exact weight sum in used_mb (blocks hold pure weights; regular components hold weight + act)
        assert sum(d.used_mb for d in fresh) == pytest.approx(lm_weight_mb + regular_required, rel=1e-4)
        # Every card holding blocks keeps its own block KV share + non-KV activation headroom
        counts = {}
        for i in range(n_blocks):
            dev_s = smap[f"model.language_model.layers.{i}.weight"]
            counts[dev_s] = counts.get(dev_s, 0) + 1
        assert sum(counts.values()) == n_blocks
        for d in fresh:
            cnt = counts.get(d.device_string, 0)
            if cnt > 0:
                card_kv = kv_mb * (cnt / n_blocks)
                assert d.free_mb >= card_kv + non_kv_act_mb - 1e-3, (
                    f"{branch} {strat_name} {d.device_string}: free={d.free_mb:.1f} < kv={card_kv:.1f} + act={non_kv_act_mb:.1f}"
                )


@pytest.mark.parametrize("branch", BRANCHES)
def test_held_as_planned_mb_charges_per_card_kv_share_for_fgp_and_first_card_for_tp(branch):
    """_held_as_planned_mb charges only blocks_on_card / total_blocks of KV on each fgp: card
    (never 100% of KV on every card), and 100% on devices[0] / 0% elsewhere for tp:."""
    n_blocks = 60
    lm_weight_mb = 58038.0
    kv_mb = 5550.0
    non_kv_act_mb = 2341.0
    blocks = _gemma31b_blocks(n_blocks=n_blocks, total_weight_mb=lm_weight_mb)
    mod, solver = _make_solver(branch, blocks)
    if branch == "triton":
        solver._live_activation_mb = lambda mem, dev=None: non_kv_act_mb * 1.35 + kv_mb
        expected_non_kv = non_kv_act_mb * 1.35
    else:
        solver._live_activation_mb = lambda mem, dev=None: non_kv_act_mb + kv_mb
        expected_non_kv = non_kv_act_mb

    # 22 blocks on cuda:2, 22 on cuda:3, 8 on cuda:0, 8 on cuda:1
    shard_map = {}
    for i in range(n_blocks):
        if i < 22:
            d_str = "cuda:2"
        elif i < 44:
            d_str = "cuda:3"
        elif i < 52:
            d_str = "cuda:0"
        else:
            d_str = "cuda:1"
        shard_map[f"model.language_model.layers.{i}.weight"] = d_str

    mem = mod.ComponentMemory(
        component_name="model.language_model",
        weight_bytes=int(lm_weight_mb * MB),
        activation_bytes=int((kv_mb + non_kv_act_mb) * MB),
        overhead_bytes=0,
        kv_bytes=int(kv_mb * MB),
    )
    alloc_fgp = mod.ComponentAllocation(
        name="model.language_model",
        devices=["cuda:2", "cuda:3", "cuda:0", "cuda:1"],
        dtype="float16",
        memory_mb=0.0,
        architecture="volta",
        vendor="nvidia",
        strategy="pipeline_parallel",
        shard_map=shard_map,
    )
    container = SimpleNamespace()
    for dev_str, cnt in (("cuda:2", 22), ("cuda:3", 22), ("cuda:0", 8), ("cuda:1", 8)):
        dev = _make_device(mod.DeviceState, dev_str, 31917.0)
        held = solver._held_as_planned_mb(container, "model.language_model", mem, dev, alloc_fgp)
        expected = lm_weight_mb * (cnt / n_blocks) + expected_non_kv + kv_mb * (cnt / n_blocks)
        assert held == pytest.approx(expected, rel=1e-4)
        # Must NEVER charge 100% of KV on a partial card
        assert held < lm_weight_mb * (cnt / n_blocks) + expected_non_kv + kv_mb - 1000.0

    # Sealed KV plan bytes override mem.kv_bytes when provided
    dev0 = _make_device(mod.DeviceState, "cuda:0", 15567.0)
    held_sealed = solver._held_as_planned_mb(
        container, "model.language_model", mem, dev0, alloc_fgp, kv_cache_bytes=int(3000.0 * MB),
    )
    assert held_sealed == pytest.approx(lm_weight_mb * (8 / n_blocks) + expected_non_kv + 3000.0 * (8 / n_blocks), rel=1e-4)

    # weight_sharding (tp:): kv_share = 1.0 on devices[0], 0.0 on other cards
    tp_files = {"part-0.safetensors": int(29019 * MB), "part-1.safetensors": int(29019 * MB)}
    tp_container = SimpleNamespace(get_shard_sizes=lambda: {"model.language_model": tp_files})
    alloc_tp = mod.ComponentAllocation(
        name="model.language_model",
        devices=["cuda:2", "cuda:3"],
        dtype="float16",
        memory_mb=0.0,
        architecture="volta",
        vendor="nvidia",
        strategy="weight_sharding",
        shard_map={"part-0.safetensors": "cuda:2", "part-1.safetensors": "cuda:3"},
    )
    held_tp0 = solver._held_as_planned_mb(tp_container, "model.language_model", mem, _make_device(mod.DeviceState, "cuda:2", 31917.0), alloc_tp)
    held_tp1 = solver._held_as_planned_mb(tp_container, "model.language_model", mem, _make_device(mod.DeviceState, "cuda:3", 31917.0), alloc_tp)
    assert held_tp0 == pytest.approx(29019.0 + expected_non_kv + kv_mb, rel=1e-4)
    assert held_tp1 == pytest.approx(29019.0 + expected_non_kv, rel=1e-4)


def test_triton_compute_fgp_drain_costs_mb_uses_per_card_kv_share():
    """compute_fgp_drain_costs_mb charges only kv_share * kv_bytes on each card."""
    from neurobrix.triton.prism.per_card_kv import compute_fgp_drain_costs_mb, fgp_per_card_weights_bytes
    from neurobrix.triton.prism.solver import ComponentMemory

    n_blocks = 60
    blocks = _gemma31b_blocks(n_blocks=n_blocks, total_weight_mb=58038.0)
    shard_map = {
        f"model.language_model.layers.{i}.weight": ("cuda:2" if i < 48 else "cuda:0")
        for i in range(n_blocks)
    }
    mem = ComponentMemory(
        component_name="model.language_model",
        weight_bytes=int(58038.0 * MB),
        activation_bytes=int((5550.0 + 2341.0) * MB),
        overhead_bytes=0,
        kv_bytes=int(5550.0 * MB),
    )
    whole_mb: dict[str, float] = {}
    compute_fgp_drain_costs_mb(
        lambda c, n, m, sm: fgp_per_card_weights_bytes(lambda _c, _n: blocks, c, n, m, sm),
        SimpleNamespace(), "model.language_model", mem, shard_map,
        {"cuda:2": object(), "cuda:0": object()}, whole_mb,
    )
    # cuda:0 holds 12/60 = 20% of blocks -> 11607.6 MB weights + 2341 MB non-KV + 1110 MB KV = 15058.6 MB
    assert whole_mb["cuda:0"] == pytest.approx(58038.0 * 0.2 + 2341.0 + 5550.0 * 0.2, rel=1e-4)
    assert whole_mb["cuda:2"] == pytest.approx(58038.0 * 0.8 + 2341.0 + 5550.0 * 0.8, rel=1e-4)


@pytest.mark.parametrize("branch", BRANCHES)
def test_lazy_phase_overflow_judges_fgp_shards_and_refuses_overflow(branch):
    """lazy_demotion evaluates fgp: shards on every card (including len(costs) == 1 for a sharded
    component), refuses overflow without relocating whole components, and leaves single whole
    components unjudged as before."""
    lazy_mod = importlib.import_module(f"neurobrix.{branch}.prism.lazy_demotion")
    mod, solver = _make_solver(branch, _gemma31b_blocks(60, 58038.0))

    lm_mem = mod.ComponentMemory("model.language_model", int(58038.0 * MB), int(7891.0 * MB), 0, kv_bytes=int(5550.0 * MB))
    head_mem = mod.ComponentMemory("lm_head", int(2688.0 * MB), int(2.0 * MB), 0)
    mem_of = {"model.language_model": lm_mem, "lm_head": head_mem}
    shard_map = {f"model.language_model.layers.{i}.weight": ("cuda:2" if i < 40 else "cuda:0") for i in range(60)}

    dev2 = _make_device(mod.DeviceState, "cuda:2", 31917.0, index=2)
    dev2.budget_mb = 31917.0
    dev0 = _make_device(mod.DeviceState, "cuda:0", 15567.0, index=0)
    dev0.budget_mb = 15567.0
    container = SimpleNamespace()

    def _make_ops(sharded_costs: dict[str, float]):
        ops = {
            "tiling": {},
            "stream": {},
            "tiled_mb": lambda *a: 0.0,
            "comp_dtype": lambda c, n: "float16",
            "whole_mb": lambda c, n, m, d: m.weight_mb + m.activation_mb,
            "sharded_mb": lambda c, n, m, d, where, sm: sharded_costs[d.device_string],
            "live_act_mb": lambda m, d=None: m.activation_mb,
            "phase_peak": lambda c, costs: sum(costs.values()) / MB,
            "expert_floor": lambda *a: None,
            "place_comp": lambda *a, **kw: None,
        }
        if branch == "triton":
            ops["drain_floor"] = lambda d: 256.0
        return ops

    allocs = {
        "model.language_model": ("fgp:cuda:2,cuda:0", shard_map),
        "lm_head": ("cuda:2", {}),
    }

    # 1) Single sharded component alone on cuda:0 overflowing room -> refused (False)
    ops_overflow_single = _make_ops({"cuda:2": 20000.0, "cuda:0": 16123.0})
    assert lazy_mod.lazy_phase_costs(ops_overflow_single, container, allocs, mem_of, dev0) is not None
    assert lazy_mod.resolve_lazy_phase_overflow(
        ops_overflow_single, container, dict(allocs), mem_of, dev0, [dev2, dev0], {}, None,
    ) is False

    # 2) Co-resident fgp: + lm_head on cuda:2 overflowing room -> refused (False), no relocation
    ops_overflow_pair = _make_ops({"cuda:2": 30000.0, "cuda:0": 12000.0})
    allocs_copy = dict(allocs)
    assert lazy_mod.resolve_lazy_phase_overflow(
        ops_overflow_pair, container, allocs_copy, mem_of, dev2, [dev2, dev0], {}, None,
    ) is False
    assert allocs_copy["lm_head"][0] == "cuda:2"

    # 3) Both cards within room -> accepted (True)
    ops_fit = _make_ops({"cuda:2": 25000.0, "cuda:0": 12000.0})
    assert lazy_mod.resolve_lazy_phase_overflow(
        ops_fit, container, dict(allocs), mem_of, dev2, [dev2, dev0], {}, None,
    ) is True
    assert lazy_mod.resolve_lazy_phase_overflow(
        ops_fit, container, dict(allocs), mem_of, dev0, [dev2, dev0], {}, None,
    ) is True

    # 4) Single WHOLE component alone on dev -> stays unjudged (None), preserving single-component rule
    whole_only = {"lm_head": ("cuda:2", {})}
    assert lazy_mod.lazy_phase_costs(ops_fit, container, whole_only, mem_of, dev2) is None


@pytest.mark.parametrize("branch", BRANCHES)
def test_on_demand_peak_mb_sums_coresident_phase_components_at_execution_door(branch):
    """At the execution door, _on_demand_peak_mb sums two co-resident components in the same phase
    on the same card (via _phase_peak_carried_mb) instead of taking only max(c1, c2)."""
    mod, solver = _make_solver(branch, _gemma31b_blocks(60, 58038.0))
    lm_mem = mod.ComponentMemory("model.language_model", int(12000.0 * MB), int(1500.0 * MB), 0)
    head_mem = mod.ComponentMemory("lm_head", int(2998.0 * MB), int(2.0 * MB), 0)
    comp_mem = {"model.language_model": lm_mem, "lm_head": head_mem}

    dev = _make_device(mod.DeviceState, "cuda:0", 15500.0, index=0)
    dev.budget_mb = 15500.0
    dev.live_free_mb = 15500.0
    dev.used_mb = 0.0

    plan = mod.ExecutionPlan(
        strategy="lazy_sequential",
        target_dtype="float16",
        total_memory_mb=16500.0,
        loading_mode="lazy",
        components={
            "model.language_model": mod.ComponentAllocation(
                name="model.language_model", devices=["cuda:0"], dtype="float16",
                memory_mb=13500.0, architecture="volta", vendor="nvidia", strategy="single_gpu",
            ),
            "lm_head": mod.ComponentAllocation(
                name="lm_head", devices=["cuda:0"], dtype="float16",
                memory_mb=3000.0, architecture="volta", vendor="nvidia", strategy="single_gpu",
            ),
        },
        component_memory=comp_mem,
    )
    solver._held_as_planned_mb = lambda c, n, m, d, a, **kw: 13500.0 if n == "model.language_model" else 3000.0
    solver._phase_peak = lambda c, costs, *a, **kw: sum(costs.values())

    peak = solver._on_demand_peak_mb(plan, None, dev)
    assert peak == pytest.approx(16500.0, rel=1e-4)
    assert peak > 13500.0

    # Single component on dev returns its own cost without calling _phase_peak_carried_mb
    plan_single = mod.ExecutionPlan(
        strategy="lazy_sequential",
        target_dtype="float16",
        total_memory_mb=13500.0,
        loading_mode="lazy",
        components={"model.language_model": plan.components["model.language_model"]},
        component_memory={"model.language_model": lm_mem},
    )
    assert solver._on_demand_peak_mb(plan_single, None, dev) == pytest.approx(13500.0, rel=1e-4)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("shard_mb,accepted", [(15000.0, True), (15400.0, False)])
def test_lazy_sequential_judges_a_dealt_component_by_its_shard_on_each_card(branch, shard_mb, accepted):
    """Through `_try_lazy_sequential`: the solver hands the phase check its own shard figure, and one shard over the
    card's room (15567 MB, less the 256 MB drain floor under Triton) declines the rung."""
    mod, solver = _make_solver(branch, _gemma31b_blocks(60, 30000.0))
    mem = mod.ComponentMemory("model.language_model", int(30000.0 * MB), int(500.0 * MB), 0)
    shard_map = {f"model.language_model.layers.{i}.weight": f"cuda:{i % 2}" for i in range(60)}
    solver._place_component = lambda *a, **kw: ("fgp:cuda:0,cuda:1", dict(shard_map))
    solver._expert_store_floor = lambda *a: (0.0, 0.0, 0.0)
    solver._host_ram_ledger = lambda *a, **kw: SimpleNamespace(fits=True)
    solver._phase_peak_carried_mb = lambda _c, costs: sum(costs.values()) / MB
    if branch == "triton":
        solver._deferred_drain_floor_mb = lambda _d: 256.0
    asked = []

    def _shard(_c, name, _mem, dev, where, smap):
        asked.append((name, dev.device_string, where, len(smap)))
        return shard_mb if dev.device_string == "cuda:1" else 9000.0

    solver._sharded_held_mb = _shard
    # the compiled engine keeps no drain: its cards are given the budget the Triton ones leave
    budget = 15567.0 if branch == "triton" else 15567.0 - 256.0
    devices = [_make_device(mod.DeviceState, f"cuda:{i}", budget, index=i) for i in range(2)]
    res = solver._try_lazy_sequential([("model.language_model", mem)], {"model.language_model": mem}, devices,
                                      {"model.language_model": {}}, SimpleNamespace(devices=[]), SimpleNamespace())
    assert (res is not None) is accepted
    assert asked == [("model.language_model", f"cuda:{i}", "fgp:cuda:0,cuda:1", 60) for i in range(2)]


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("placer", ["block_scatter", "fgp_sequential"])
@pytest.mark.parametrize("lm_weight_mb", [float(w) for w in range(70000, 90001, 500)])
def test_a_tight_decoder_keeps_its_cache_share_free_on_every_card_it_is_dealt_over(branch, placer, lm_weight_mb):
    """Gemma-4-31B-it's cache and activation on its four cards, the weights up to what the cards take: a placement
    leaves each card its own blocks' share of the cache beside the activation, and a decoder whose block grid holds
    every block with its share is placed."""
    n, kv_mb = 60, 5550.0
    act_mb = 2341.0 if branch == "triton" else 482.0
    caps = (("cuda:2", 31917.0, 2), ("cuda:3", 31917.0, 3), ("cuda:0", 15567.0, 0), ("cuda:1", 15567.0, 1))
    name, blocks = "model.language_model", _gemma31b_blocks(n, lm_weight_mb)
    mod, solver = _make_solver(branch, blocks)
    solver._weight_dtype_mult = {name: 1.0}
    mem = mod.ComponentMemory(name, int(lm_weight_mb * MB), int((kv_mb + act_mb) * MB), 0, kv_bytes=int(kv_mb * MB))
    devices = [_make_device(mod.DeviceState, d, c, index=i) for d, c, i in caps]
    if placer == "block_scatter":
        res = solver._try_block_scatter([(name, mem)], {name: mem}, devices, {name: {}}, SimpleNamespace(topology=None), None)
        shard_map = res and res[0][name][1]
    else:
        fgp_mod = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential")
        res = fgp_mod.place_component_fgp_sequential(name, mem, blocks, devices, "float16", solver._place_block_across_gpus)
        shard_map = res and res[1]
    block_mb = lm_weight_mb / n
    holds = sum(int((c - act_mb) // (block_mb + kv_mb / n)) for _d, c, _i in caps)
    assert (res is not None) is (holds >= n), (holds, solver._declined)
    if res is None:
        return
    for d, cap, _i in caps:
        count = sum(1 for where in shard_map.values() if where == d)
        assert count == 0 or cap - count * (block_mb + kv_mb / n) >= act_mb - 1e-3, (d, count)
