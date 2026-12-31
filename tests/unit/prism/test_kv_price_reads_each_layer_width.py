"""Tests for per-layer KV cache width pricing, planning, host tier reach, and allocation (both branches)."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest

from neurobrix.core.state.price import StateUndeclared, kv_layer_dims, kv_token_bytes
from neurobrix.core.state.kv_tier import (
    KVTier,
    attach_spill,
    clone_spill_policy,
    served_reach,
    spill_binding_key,
)


def _hetero_entry(layers_small: int = 40, layers_large: int = 8, kv_heads: int = 8, window: int = 131072):
    per_layer = [{"k_dim": 256, "v_dim": 256} for _ in range(layers_small)] + [
        {"k_dim": 512, "v_dim": 512} for _ in range(layers_large)
    ]
    return {
        "kind": "kv",
        "layers": layers_small + layers_large,
        "kv_heads": kv_heads,
        "k_dim": 512,
        "v_dim": 512,
        "window": window,
        "per_layer": per_layer,
    }


def _itemsize(dtype: str) -> int:
    return {"float32": 4, "float16": 2, "bfloat16": 2}[str(dtype).removeprefix("torch.")]


# ---------------------------------------------------------------------------
# 1. price.kv_layer_dims & kv_token_bytes
# ---------------------------------------------------------------------------

def test_kv_layer_dims_and_token_bytes_heterogeneous_and_uniform():
    entry = _hetero_entry()
    k_dims, v_dims = kv_layer_dims(entry)
    assert len(k_dims) == 48 and len(v_dims) == 48
    assert k_dims[:40] == (256,) * 40 and k_dims[40:] == (512,) * 8
    assert v_dims == k_dims

    # 40 * (256+256) + 8 * (512+512) = 28672; * 8 heads * 2 B = 458752 B/pos (fp16)
    assert kv_token_bytes(entry, "float16", 1, _itemsize) == 458_752
    assert kv_token_bytes(entry, "float32", 1, _itemsize) == 917_504
    assert kv_token_bytes(entry, "float16", 2, _itemsize) == 2 * 458_752

    # Uniform entry without per_layer: byte-identical to max-dim formula
    uniform = {"kind": "kv", "layers": 32, "kv_heads": 8, "k_dim": 128, "v_dim": 128}
    assert kv_layer_dims(uniform) == ((128,) * 32, (128,) * 32)
    assert kv_token_bytes(uniform, "float16", 1, _itemsize) == 32 * 8 * (128 + 128) * 2


@pytest.mark.parametrize(
    "bad_patch, expected_substr",
    [
        ({"per_layer": [{"k_dim": 256, "v_dim": 256}] * 3}, "per_layer"),
        ({"per_layer": [{"k_dim": 256}] + [{"k_dim": 256, "v_dim": 256}] * 47}, "v_dim"),
        ({"per_layer": [{"v_dim": 256}] + [{"k_dim": 256, "v_dim": 256}] * 47}, "k_dim"),
        ({"per_layer": [{"k_dim": 1024, "v_dim": 256}] + [{"k_dim": 256, "v_dim": 256}] * 47}, "k_dim"),
        ({"per_layer": [{"k_dim": 256, "v_dim": 1024}] + [{"k_dim": 256, "v_dim": 256}] * 47}, "v_dim"),
    ],
)
def test_kv_layer_dims_rejects_malformed_per_layer_naming_field(bad_patch, expected_substr):
    entry = {**_hetero_entry(), **bad_patch}
    with pytest.raises(StateUndeclared) as exc_info:
        kv_layer_dims(entry)
    assert expected_substr in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Both branches: KVCachePlan, _compute_kv_cache_plan, kv_plan_record
# ---------------------------------------------------------------------------

def _make_fake_container(tmp_path, entry):
    topo = {
        "components": {"lm": {}},
        "flow": {"type": "autoregressive_generation", "generation": {"lm_component": "lm", "head_component": None}},
        "state": {"lm": [entry]},
    }
    defaults = {"prompt_margin": 128, "lm_config": {"max_position_embeddings": entry["window"]}}
    (tmp_path / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    (tmp_path / "runtime").mkdir(exist_ok=True)
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    return SimpleNamespace(topology=topo, defaults=defaults, cache_path=tmp_path)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_compute_kv_cache_plan_fills_layer_dims_and_record(tmp_path, branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism.solver import PrismSolver
        from neurobrix.pytorch.prism.per_card_kv import kv_plan_record
    else:
        from neurobrix.triton.prism.solver import PrismSolver
        from neurobrix.triton.prism.per_card_kv import kv_plan_record

    entry = _hetero_entry()
    container = _make_fake_container(tmp_path, entry)
    solver = PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    solver._serve_mode = True
    solver._serve_requested = True
    solver._input_config = None
    solver._kv_dtype = lambda declared: "float16"
    solver._kv_sequences = lambda c: 1

    budget = 4 * 1024 * 1024 * 1024  # 4 GiB
    kv_plan = solver._compute_kv_cache_plan(container, budget, profile=None, kv_devices=None)
    assert kv_plan is not None
    assert kv_plan.per_token_bytes == 458_752
    assert kv_plan.layer_k_dims == (256,) * 40 + (512,) * 8
    assert kv_plan.layer_v_dims == (256,) * 40 + (512,) * 8
    assert kv_plan.max_cache_len == budget // 458_752

    # Serialization and copy preserve layer_k_dims / layer_v_dims
    rec = kv_plan_record(kv_plan)
    assert rec["layer_k_dims"] == list(kv_plan.layer_k_dims)
    assert rec["layer_v_dims"] == list(kv_plan.layer_v_dims)
    cloned = copy.deepcopy(kv_plan)
    assert cloned == kv_plan
    assert cloned.layer_k_dims == kv_plan.layer_k_dims


# ---------------------------------------------------------------------------
# 3. HostSpill, served_reach, attach_spill, clone_spill_policy, spill_binding_key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_served_reach_matches_host_spill_and_clone_preserves_widths(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch import kv_host_tier as backend
        from neurobrix.pytorch.prism.solver import KVCachePlan
    else:
        from neurobrix.triton import kv_host_tier as backend
        from neurobrix.triton.prism.solver import KVCachePlan

    k_dims = (256,) * 40 + (512,) * 8
    v_dims = k_dims
    assert backend.spill_bytes_per_position(48, 8, k_dims, v_dims, dtype="float32") == 917_504
    assert backend.spill_bytes_per_position(48, 8, k_dims, v_dims, dtype="float16") == 458_752

    kv_plan = KVCachePlan(
        max_cache_len=4096,
        num_layers=48,
        num_kv_heads=8,
        k_head_dim=512,
        v_head_dim=512,
        dtype="float32",
        memory_bytes=4096 * 917_504,
        per_token_bytes=917_504,
        session_reach=4096,
        served=True,
        layer_k_dims=k_dims,
        layer_v_dims=v_dims,
    )
    tier = KVTier(budget_mb=1024.0, pinned=False, source="test", slice_positions=4096, backend=backend)

    # Announced reach matches actual HostSpill.reach() for the same budget
    reach, _ = served_reach(kv_plan, tier, window=131072)
    cache = SimpleNamespace(page_tokens=64, card_pages=0, host_spill=None)
    attach_spill(cache, tier, kv_plan, window=131072)
    assert cache.host_spill is not None
    assert cache.host_spill.position_bytes() == 917_504
    assert reach == 4096 + cache.host_spill.reach()

    # clone_spill_policy keeps exact per-layer widths
    dst_cache = SimpleNamespace(page_tokens=64, card_pages=0, host_spill=None)
    clone_spill_policy(cache, dst_cache)
    assert dst_cache.host_spill is not None
    assert dst_cache.host_spill.position_bytes() == 917_504
    assert dst_cache.host_spill.reach() == cache.host_spill.reach()

    # spill_binding_key changes when layer_k_dims changes
    key1 = spill_binding_key(kv_plan, tier, 131072)
    kv_plan2 = copy.deepcopy(kv_plan)
    kv_plan2.layer_k_dims = (512,) * 48
    kv_plan2.layer_v_dims = (512,) * 48
    assert spill_binding_key(kv_plan2, tier, 131072) != key1


def test_pytorch_host_spill_append_and_partial_mixed_widths():
    pytest.importorskip("torch")
    from neurobrix.pytorch.kv_host_tier import HostSpill

    k_dims = (256, 512)
    v_dims = (256, 512)
    spill = HostSpill(2, 2, k_dims, v_dims, budget_bytes=64 * 1024 * 1024, dtype="float32")
    assert spill.position_bytes() == 2 * (256 + 256 + 512 + 512) * 4

    rng = np.random.default_rng(7)
    k0 = rng.standard_normal((1, 2, 4, 256)).astype(np.float32)
    v0 = rng.standard_normal((1, 2, 4, 256)).astype(np.float32)
    k1 = rng.standard_normal((1, 2, 4, 512)).astype(np.float32)
    v1 = rng.standard_normal((1, 2, 4, 512)).astype(np.float32)
    spill.append(0, k0, v0)
    spill.append(1, k1, v1)

    q0 = rng.standard_normal((4, 256)).astype(np.float32)
    q1 = rng.standard_normal((4, 512)).astype(np.float32)
    acc0, m0, l0 = spill.partial(0, q0, groups=2, scale=256 ** -0.5)
    acc1, m1, l1 = spill.partial(1, q1, groups=2, scale=512 ** -0.5)
    assert acc0.shape == (4, 256) and acc1.shape == (4, 512)
    assert np.all(np.isfinite(acc0)) and np.all(np.isfinite(acc1))


# ---------------------------------------------------------------------------
# 4. PyTorch PagedKVCache: held_bytes & tier_resume on heterogeneous layers
# ---------------------------------------------------------------------------

def test_pytorch_paged_kv_cache_held_bytes_and_tier_resume_heterogeneous():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch import kv_host_tier as backend
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    k_dims = (256,) * 40 + (512,) * 8
    v_dims = k_dims
    cfg = KVCacheConfig(
        num_layers=48,
        num_kv_heads=8,
        k_head_dim=512,
        v_head_dim=512,
        max_cache_len=64,
        dtype="float16",
        page_tokens=16,
        layer_k_dims=k_dims,
        layer_v_dims=v_dims,
    )
    src = PagedKVCache(cfg, page_tokens=16, async_release=False)
    for i in range(48):
        d = k_dims[i]
        k = torch.full((1, 8, 16, d), float(i + 1), dtype=torch.float16)
        v = torch.full((1, 8, 16, d), float(i + 101), dtype=torch.float16)
        src.update(i, k, v)

    # 1 granted page of 16 positions * 458_752 B/pos
    assert src.held_bytes() == 16 * 458_752

    # Park into KVTier, then restore into a brand-new cache via tier_resume (single-user session resume)
    tier = KVTier(budget_mb=128.0, pinned=False, source="test", slice_positions=64, backend=backend)
    ids = list(range(1, 17))
    assert tier.park(ids, src) == 1

    fresh = PagedKVCache(cfg, page_tokens=16, async_release=False)
    fresh.place(default_device=torch.device("cpu"))
    restored = tier.restore_into(fresh, ids + [99])
    assert restored == 16
    assert fresh.held_bytes() == 16 * 458_752
    for i in range(48):
        assert fresh.k_pools[i].shape[-1] == k_dims[i]
        assert fresh.v_pools[i].shape[-1] == v_dims[i]
        rk, rv = fresh._read(i, 16, torch.float16)
        assert rk.shape == (1, 8, 16, k_dims[i])
        assert rv.shape == (1, 8, 16, v_dims[i])
        assert torch.allclose(rk, torch.full_like(rk, float(i + 1)))
        assert torch.allclose(rv, torch.full_like(rv, float(i + 101)))


# ---------------------------------------------------------------------------
# 5. Distributed fgp: per_card_kv_accounting weighted by layer width
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_per_card_kv_accounting_weights_kv_share_by_layer_width(tmp_path, branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism.solver import DeviceState, PrismSolver
    else:
        from neurobrix.triton.prism.solver import DeviceState, PrismSolver

    # 4 blocks: blocks 0,1 (256/256) on cuda:0; blocks 2,3 (512/512) on cuda:1
    # Width weights: cuda:0 = 2*(256+256) = 1024, cuda:1 = 2*(512+512) = 2048 -> 1/3 vs 2/3
    entry = _hetero_entry(layers_small=2, layers_large=2, kv_heads=8)
    container = _make_fake_container(tmp_path, entry)

    solver = PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    solver._lm_component_name = "lm"
    solver._input_config = None
    solver._unloaded_by_request = lambda c: set()
    solver._parse_blocks = lambda c, comp_name: {
        "blocks": {i: [f"block.{i}.w"] for i in range(4)},
        "block_sizes": {i: 1000.0 for i in range(4)},
        "kv_layers": {i: 1 for i in range(4)},
        "non_block_keys": [],
        "non_block_mb": 0.0,
    }

    spec0 = SimpleNamespace(index=0, name="GPU0", memory_mb=16000, has_unified_memory=False)
    spec1 = SimpleNamespace(index=1, name="GPU1", memory_mb=16000, has_unified_memory=False)
    cards = [
        DeviceState(device_string="cuda:0", capacity_mb=16000.0, spec=spec0),
        DeviceState(device_string="cuda:1", capacity_mb=16000.0, spec=spec1),
    ]
    shard_map = {"block.0.w": "cuda:0", "block.1.w": "cuda:0", "block.2.w": "cuda:1", "block.3.w": "cuda:1"}
    strat_allocs = {"lm": ("fgp:cuda:0,cuda:1", shard_map)}
    mem = SimpleNamespace(weight_bytes=4000 * 1024 * 1024, activation_bytes=0, overhead_bytes=0, total_bytes=4000 * 1024 * 1024, weight_quant=None)

    res = solver._per_card_kv_accounting("pipeline_parallel", strat_allocs, {"lm": mem}, cards, None, 0, container=container)
    assert res is not None
    _, kv_share = res
    assert kv_share["cuda:0"] == pytest.approx(1.0 / 3.0)
    assert kv_share["cuda:1"] == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# 6. Triton _place_private_cache_for_restore reads plan layer dims directly
# ---------------------------------------------------------------------------

def test_triton_place_private_cache_uses_plan_layer_dims():
    import nbxtensor as nbx
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    from neurobrix.triton.prism.solver import KVCachePlan

    k_dims = (256, 512, 256)
    v_dims = (256, 512, 256)
    kv_plan = KVCachePlan(
        max_cache_len=64, num_layers=3, num_kv_heads=2, k_head_dim=512, v_head_dim=512,
        dtype="float16", memory_bytes=1024, per_token_bytes=16,
        layer_k_dims=k_dims, layer_v_dims=v_dims,
    )
    recorded = []

    class _FakeCache:
        num_layers = 3
        num_kv_heads = 2
        k_head_dim = 512
        v_head_dim = 512
        dtype = nbx.DType.float16
        k_pools = [None, None, None]

        def prefill(self, li, zk, zv, real=1):
            recorded.append((li, int(zk.shape[-1]), int(zv.shape[-1])))
            self.k_pools[li] = zk

        def clear(self):
            pass

        def tier_length(self):
            return 0

    handler = object.__new__(TritonAutoregressiveHandler)
    handler._primary_kv_cache = None
    handler.ctx = SimpleNamespace(
        plan=SimpleNamespace(kv_cache_plan=kv_plan, components={}),
        pkg=SimpleNamespace(topology={"components": {"lm": {}}, "flow": {"type": "autoregressive_generation", "generation": {"lm_component": "lm", "head_component": None}}}),
    )
    executor = SimpleNamespace(device="cpu", dag=None, _dag=None, graph=None)
    cache = _FakeCache()
    assert handler._place_private_cache_for_restore(cache, executor) is True
    assert recorded == [(0, 256, 256), (1, 512, 512), (2, 256, 256)]
