"""Zero-Torch Triton unit tests for RoPE/YaRN regime isolation in KVTier (L2 and L3) and L3PageStore."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nbxtensor.memory.kv_session import KVSession
from neurobrix.core.runtime.long_context import YarnPlan
from neurobrix.core.state.kv_tier import KVTier, NATIVE_ROPE_REGIME, rope_regime_key
from neurobrix.triton import kv_host_tier
from neurobrix.triton.core.runtime.executor import RuntimeExecutor
from neurobrix.triton.kv_host_tier import L3PageStore


TPP, LAYERS, H, D = 4, 2, 2, 8


class _TritonPagedCacheStandIn:
    """Minimal zero-Torch paged cache implementing the exact `tier_*` protocol for Triton KVTier tests."""

    batch = 1

    def __init__(self, pages: int = 8):
        self.page_tokens = TPP
        self.k = [np.zeros((pages, H, TPP, D), np.float16) for _ in range(LAYERS)]
        self.v = [np.zeros((pages, H, TPP, D), np.float16) for _ in range(LAYERS)]
        self.pages: list[int] = []
        self.length = 0
        self._next = 0
        self.spilled = 0

    def _reserve(self, n: int) -> None:
        while len(self.pages) * TPP < n:
            self.pages.append(self._next)
            self._next += 1

    def fill_const(self, val: float, length: int = 5) -> None:
        self.clear()
        self._reserve(length)
        for p in self.pages:
            for layer in range(LAYERS):
                self.k[layer][p].fill(np.float16(val + layer))
                self.v[layer][p].fill(np.float16(-val - layer))
        self.length = length

    def clear(self) -> None:
        self.pages, self.length = [], 0

    def truncate(self, n: int) -> None:
        self.length = n

    def tier_layout(self):
        return LAYERS, H * TPP * D * 2, H * TPP * D * 2

    def tier_length(self) -> int:
        return self.length

    @property
    def tables(self):
        return [SimpleNamespace(pages=self.pages)]

    def _view(self, host, hp: int, layer: int, which: str) -> np.ndarray:
        page = host.page_view(hp)
        off = layer * (host.k_page_bytes + host.v_page_bytes) + (host.k_page_bytes if which == "v" else 0)
        return page[off:off + host.k_page_bytes].view(np.float16).reshape(H, TPP, D)

    def tier_offload(self, pages, host, hps) -> None:
        for p, hp in zip(pages, hps):
            for layer in range(LAYERS):
                self._view(host, hp, layer, "k")[:] = self.k[layer][p]
                self._view(host, hp, layer, "v")[:] = self.v[layer][p]

    def tier_restore(self, host, hps, pages) -> None:
        for hp, p in zip(hps, pages):
            for layer in range(LAYERS):
                self.k[layer][p] = self._view(host, hp, layer, "k")
                self.v[layer][p] = self._view(host, hp, layer, "v")

    def tier_resume(self, n: int) -> None:
        self._reserve(n)
        self.length = n

    def page0_k(self) -> np.ndarray:
        return self.k[0][self.pages[0]].copy()


def _yarn(factor: float, window: int) -> YarnPlan:
    return YarnPlan(
        factor=factor,
        window=window,
        scale=1.0 + 0.1 * float(np.log(factor)),
        component="lm",
        inv_freq="buffer::model.rotary_emb.inv_freq",
        scale_ops=("op_cos", "op_sin"),
        original_max_position_embeddings=32768,
        beta_fast=32.0,
        beta_slow=1.0,
        rope_theta=1000000.0,
        attention_factor=None,
    )


def test_triton_l3_page_store_isolates_rope_regimes_on_disk(tmp_path: Path):
    store = L3PageStore(tmp_path / "l3_triton")
    k_native = NATIVE_ROPE_REGIME
    k_yarn2 = rope_regime_key(_yarn(2.0, 65536))
    k_yarn4 = rope_regime_key(_yarn(4.0, 131072))

    prefix = (1, 2, 3, 4)
    buf_native = np.full((32,), 11, dtype=np.uint8)
    buf_yarn2 = np.full((32,), 22, dtype=np.uint8)

    store.put(prefix, buf_native, rope_regime=k_native)
    assert store.has(prefix, rope_regime=k_native) is True
    assert store.has(prefix, rope_regime=k_yarn2) is False
    assert store.get(prefix, 32, rope_regime=k_yarn2) is None

    store.put(prefix, buf_yarn2, rope_regime=k_yarn2)
    assert store.has(prefix, rope_regime=k_native) is True
    assert store.has(prefix, rope_regime=k_yarn2) is True
    assert store.has(prefix, rope_regime=k_yarn4) is False

    np.testing.assert_array_equal(store.get(prefix, 32, rope_regime=k_native), buf_native)
    np.testing.assert_array_equal(store.get(prefix, 32, rope_regime=k_yarn2), buf_yarn2)
    assert store.get(prefix, 32, rope_regime=k_yarn4) is None

    store.close()
    assert store.has(prefix, rope_regime=k_native) is False
    assert store.has(prefix, rope_regime=k_yarn2) is False


def test_triton_kv_tier_l2_and_l3_isolate_rope_regimes_and_preserve_on_return(tmp_path: Path):
    cache = _TritonPagedCacheStandIn()
    cache.fill_const(5.0, length=5)
    native_k = cache.page0_k()

    layers, kb, vb = cache.tier_layout()
    one_page_mb = (layers * (kb + vb)) / (1024 * 1024)
    l3_store = L3PageStore(tmp_path / "l3_triton_tier")
    # Strict 1-page L2 budget shared across all RoPE regimes.
    tier = KVTier(
        budget_mb=one_page_mb * 1.1, pinned=False, source="test", slice_positions=TPP,
        backend=kv_host_tier, l3_store=l3_store,
    )

    rt = object.__new__(RuntimeExecutor)
    rt.mode, rt._persistent_mode, rt._yarn_plan, rt._flow_ctx = "triton", True, None, None
    rt.executors = {}
    rt.kv_tier = tier

    yarn_2 = _yarn(2.0, 65536)
    yarn_4 = _yarn(4.0, 131072)
    prompt = [1, 2, 3, 4, 9]

    # 1. Park under native RoPE.
    assert tier.park([1, 2, 3, 4, 5], cache) == 1
    assert tier.host_bytes() <= tier.budget_bytes
    assert tier.l3_spilled_pages == 0

    # 2. Switch to YaRN x2 via RuntimeExecutor.set_yarn_plan -> 0 positions from L2 and 0 from L3.
    assert rt.set_yarn_plan(yarn_2) is True
    cache.clear()
    sess = KVSession(1 << 20, "test")
    assert tier.prepare(sess, cache, prompt) == 0
    assert tier.restore_into(cache, prompt) == 0
    assert tier.l3_restored_pages == 0

    # 3. Park under YaRN x2 -> evicts native page to L3 under native key, never exceeding budget_bytes.
    cache.fill_const(9.0, length=5)
    yarn2_k = cache.page0_k()
    assert tier.park([1, 2, 3, 4, 5], cache) == 1
    assert tier.host_bytes() <= tier.budget_bytes
    assert tier.l3_spilled_pages == 1

    # 4. Switch to YaRN x4 -> 0 from L2 and 0 from L3.
    assert rt.set_yarn_plan(yarn_4) is True
    cache.clear()
    assert tier.restore_into(cache, prompt) == 0
    assert tier.l3_restored_pages == 0

    # 5. Return to native -> restores exact native page from L3, spills YaRN x2 to L3 under YaRN x2 key.
    assert rt.set_yarn_plan(None) is True
    cache.clear()
    sess_back = KVSession(1 << 20, "test")
    assert tier.prepare(sess_back, cache, prompt) == 4
    assert tier.l3_restored_pages == 1
    assert tier.l3_spilled_pages == 2
    assert tier.host_bytes() <= tier.budget_bytes
    np.testing.assert_array_equal(cache.page0_k(), native_k)

    # 6. Return to YaRN x2 -> restores exact YaRN x2 page from L3.
    assert rt.set_yarn_plan(yarn_2) is True
    cache.clear()
    assert tier.restore_into(cache, prompt) == 4
    assert tier.l3_restored_pages == 2
    assert tier.host_bytes() <= tier.budget_bytes
    np.testing.assert_array_equal(cache.page0_k(), yarn2_k)
    assert not np.array_equal(native_k, yarn2_k)

    tier.close()
