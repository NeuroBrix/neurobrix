"""CPU unit tests for RoPE/YaRN regime isolation in KVTier (L2 and L3), both branches, and propagation."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.long_context import YarnPlan
from neurobrix.core.state.kv_tier import KVTier, NATIVE_ROPE_REGIME, rope_regime_key


def _plan(**overrides) -> YarnPlan:
    base = dict(
        factor=2.0,
        window=65536,
        scale=1.0693147180559945,
        component="lm",
        inv_freq="buffer::model.rotary_emb.inv_freq",
        scale_ops=("op_cos", "op_sin"),
        original_max_position_embeddings=32768,
        beta_fast=32.0,
        beta_slow=1.0,
        rope_theta=1000000.0,
        attention_factor=None,
    )
    base.update(overrides)
    return YarnPlan(**base)


def test_rope_regime_key_is_canonical_immutable_and_sensitive_to_every_field():
    assert rope_regime_key(None) == NATIVE_ROPE_REGIME
    p0 = _plan()
    k0 = rope_regime_key(p0)
    assert isinstance(k0, tuple)
    assert hash(k0) == hash(rope_regime_key(_plan()))
    assert k0 != NATIVE_ROPE_REGIME

    variants = [
        replace(p0, component="decoder"),
        replace(p0, factor=4.0),
        replace(p0, window=131072),
        replace(p0, scale=1.2),
        replace(p0, inv_freq="buffer::other.inv_freq"),
        replace(p0, scale_ops=("op_cos", "op_sin_alt")),
        replace(p0, original_max_position_embeddings=16384),
        replace(p0, beta_fast=16.0),
        replace(p0, beta_slow=2.0),
        replace(p0, rope_theta=500000.0),
        replace(p0, attention_factor=1.15),
    ]
    for variant in variants:
        assert rope_regime_key(variant) != k0


def _pt_fill_cache(cache, value: float, length: int = 5):
    import torch
    cache.clear()
    k = torch.full((1, 2, length, 8), float(value), dtype=torch.float16)
    v = torch.full((1, 2, length, 8), -float(value), dtype=torch.float16)
    for layer in range(cache.config.num_layers):
        cache.update(layer, k, v)


def _pt_read_page0_k(cache) -> np.ndarray:
    page_id = cache.tables[0].pages[0]
    return cache.k_pools[0][page_id].detach().cpu().numpy().copy()


def test_pytorch_kv_tier_l2_and_l3_isolate_rope_regimes_and_preserve_on_return(tmp_path):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch import kv_host_tier
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    from neurobrix.pytorch.kv_session import KVSession

    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8,
        max_cache_len=32, dtype="float16", initial_cache_len=16, page_tokens=4,
    )
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    _pt_fill_cache(cache, 3.0, length=5)
    native_k = _pt_read_page0_k(cache)

    layers, kb, vb = cache.tier_layout()
    one_page_mb = (layers * (kb + vb)) / (1024 * 1024)
    l3_store = kv_host_tier.L3PageStore(str(tmp_path / "l3_pt"))
    # Strict 1-page L2 budget: parking under YaRN evicts the native page to L3.
    tier = KVTier(
        budget_mb=one_page_mb * 1.1, pinned=False, source="test", slice_positions=4,
        backend=kv_host_tier, l3_store=l3_store,
    )

    yarn_2 = _plan(factor=2.0, window=65536)
    yarn_4 = _plan(factor=4.0, window=131072)
    prompt = [1, 2, 3, 4, 9]

    # 1. Park under native RoPE.
    assert tier.park([1, 2, 3, 4, 5], cache) == 1
    assert tier.host_bytes() <= tier.budget_bytes
    assert tier.l3_spilled_pages == 0

    # 2. Switch to YaRN x2 -> same prefix yields 0 from L2 and 0 from L3 (both prepare and restore_into).
    tier.set_rope_regime(yarn_2)
    cache.clear()
    sess = KVSession(1 << 20, "test")
    assert tier.prepare(sess, cache, prompt) == 0
    assert tier.restore_into(cache, prompt) == 0
    assert tier.l3_restored_pages == 0

    # 3. Park under YaRN x2 -> evicts native page to L3 under native regime, keeps single budget.
    _pt_fill_cache(cache, 7.0, length=5)
    yarn2_k = _pt_read_page0_k(cache)
    assert tier.park([1, 2, 3, 4, 5], cache) == 1
    assert tier.host_bytes() <= tier.budget_bytes
    assert tier.l3_spilled_pages == 1
    assert l3_store.has((1, 2, 3, 4), rope_regime=NATIVE_ROPE_REGIME) is True
    assert l3_store.has((1, 2, 3, 4), rope_regime=rope_regime_key(yarn_2)) is False

    # 4. Switch to YaRN x4 -> 0 from L2 and 0 from L3 (neither native in L3 nor YaRN x2 in L2 matches).
    tier.set_rope_regime(yarn_4)
    cache.clear()
    assert tier.restore_into(cache, prompt) == 0
    assert tier.l3_restored_pages == 0

    # 5. Return to native -> native page restored intact from L3 (evicting YaRN x2 to L3 under YaRN x2 regime).
    tier.set_rope_regime(None)
    cache.clear()
    sess_back = KVSession(1 << 20, "test")
    assert tier.prepare(sess_back, cache, prompt) == 4
    assert tier.l3_restored_pages == 1
    assert tier.l3_spilled_pages == 2
    assert tier.host_bytes() <= tier.budget_bytes
    np.testing.assert_array_equal(_pt_read_page0_k(cache), native_k)

    # 6. Return to YaRN x2 -> YaRN x2 page restored intact from L3.
    tier.set_rope_regime(yarn_2)
    cache.clear()
    assert tier.restore_into(cache, prompt) == 4
    assert tier.l3_restored_pages == 2
    assert tier.host_bytes() <= tier.budget_bytes
    np.testing.assert_array_equal(_pt_read_page0_k(cache), yarn2_k)
    assert not torch.equal(torch.from_numpy(native_k), torch.from_numpy(yarn2_k))

    tier.close()


def test_pytorch_kv_tier_global_lru_eviction_across_regimes(tmp_path):
    pytest.importorskip("torch")
    from neurobrix.pytorch import kv_host_tier
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8,
        max_cache_len=32, dtype="float16", initial_cache_len=16, page_tokens=4,
    )
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    # t=1: Native parks A
    _pt_fill_cache(cache, 1.0, length=5)
    layers, kb, vb = cache.tier_layout()
    one_page_mb = (layers * (kb + vb)) / (1024 * 1024)
    l3_store = kv_host_tier.L3PageStore(str(tmp_path / "l3_lru"))
    # Budget holds strictly 2 host pages across all regimes.
    tier = KVTier(
        budget_mb=one_page_mb * 2.1, pinned=False, source="test", slice_positions=4,
        backend=kv_host_tier, l3_store=l3_store,
    )
    yarn_2 = _plan(factor=2.0)
    assert tier.park([1, 2, 3, 4, 5], cache) == 1

    # t=2: YaRN x2 parks B
    tier.set_rope_regime(yarn_2)
    _pt_fill_cache(cache, 2.0, length=5)
    assert tier.park([10, 11, 12, 13, 14], cache) == 1

    # t=3: Native touches A via restore_into -> YaRN x2's B is now the globally oldest leaf.
    tier.set_rope_regime(None)
    cache.clear()
    assert tier.restore_into(cache, [1, 2, 3, 4, 9]) == 4

    # t=4: Native parks C -> must evict YaRN x2's B (under YaRN x2 key), NOT Native's A!
    _pt_fill_cache(cache, 3.0, length=5)
    assert tier.park([20, 21, 22, 23, 24], cache) == 1
    assert tier.host_bytes() <= tier.budget_bytes
    assert tier.l3_spilled_pages == 1
    assert l3_store.has((10, 11, 12, 13), rope_regime=rope_regime_key(yarn_2)) is True
    assert l3_store.has((1, 2, 3, 4), rope_regime=NATIVE_ROPE_REGIME) is False

    # Native A is still in L2 (0 new L3 restores).
    cache.clear()
    assert tier.restore_into(cache, [1, 2, 3, 4, 9]) == 4
    assert tier.l3_restored_pages == 0

    tier.close()


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_executor_set_yarn_plan_propagates_rope_regime_to_kv_tier(branch, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.runtime import executor as mod
        from neurobrix.pytorch import kv_host_tier as backend
    else:
        from neurobrix.triton.core.runtime import executor as mod
        from neurobrix.triton import kv_host_tier as backend

    cls = mod.RuntimeExecutor
    rt = object.__new__(cls)
    rt.mode, rt._persistent_mode, rt._yarn_plan, rt._flow_ctx = "triton", True, None, None
    rt.executors = {}
    rt.kv_tier = KVTier(budget_mb=1, pinned=False, source="test", slice_positions=4, backend=backend)

    p2 = _plan(factor=2.0, window=65536)
    p2_alt = _plan(factor=2.0, window=65536, attention_factor=1.25)

    assert rt.kv_tier.rope_regime == NATIVE_ROPE_REGIME
    assert rt.set_yarn_plan(p2) is True
    assert rt.kv_tier.rope_regime == rope_regime_key(p2)

    assert rt.set_yarn_plan(p2) is False
    assert rt.kv_tier.rope_regime == rope_regime_key(p2)

    # Same factor, different YaRN parameter -> must still update regime and return True.
    assert rt.set_yarn_plan(p2_alt) is True
    assert rt.kv_tier.rope_regime == rope_regime_key(p2_alt)

    # Back to native.
    assert rt.set_yarn_plan(None) is True
    assert rt.kv_tier.rope_regime == NATIVE_ROPE_REGIME


def test_serving_engine_attach_kv_tier_syncs_initial_yarn_plan(monkeypatch):
    """InferenceEngine._attach_kv_tier attaches kv_tier and syncs its RoPE regime to executor.yarn_plan."""
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.triton import kv_host_tier as triton_backend
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    p2 = _plan(factor=2.0, window=65536)
    tier = KVTier(budget_mb=1, pinned=False, source="test", slice_positions=4, backend=triton_backend)
    assert tier.rope_regime == NATIVE_ROPE_REGIME

    rt = object.__new__(RuntimeExecutor)
    rt._yarn_plan = p2
    rt.kv_tier = None

    eng = object.__new__(InferenceEngine)
    eng._executor = rt
    monkeypatch.setattr(eng, "_build_kv_tier", lambda _hw, _te: (tier, "tier on"))

    note = eng._attach_kv_tier(SimpleNamespace(), frozenset({"triton"}))
    assert note == "tier on"
    assert rt.kv_tier is tier
    assert tier.rope_regime == rope_regime_key(p2)
