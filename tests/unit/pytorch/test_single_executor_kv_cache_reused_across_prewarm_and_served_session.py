"""Regression test for #3481: prewarm (kv_session=None) and served chat (kv_session!=None)
share one executor-scoped KV cache wrapper instead of keeping two full PagedKVCaches co-resident."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
from neurobrix.pytorch.core.runtime.executor import KV_MEMO


@dataclass
class _FakeCfg:
    layers: int = 47
    max_len: int = 4096


class _FakeCache:
    def __init__(self, tag: str):
        self.tag = tag
        self.holder = None
        self.spilled = False
        self.released = False
        self.reset_count = 0

    def tier_length(self) -> int:
        return 0

    def release(self) -> None:
        self.released = True


class _FakeWrapper:
    def __init__(self, tag: str):
        self.cache = _FakeCache(tag)
        self.reset_count = 0

    def reset_for_new_sequence(self) -> None:
        self.reset_count += 1


class _FakeExecutor:
    vendor = "nvidia"
    arch = "volta"


def _handler():
    h = object.__new__(AutoregressiveHandler)
    h.ctx = SimpleNamespace(scope=None, kv_tier=None, plan=SimpleNamespace(kv_cache_plan=None))
    return h


def test_prewarm_kv_cache_is_adopted_by_first_served_session_without_duplication():
    h = _handler()
    ex = _FakeExecutor()
    created = []

    def _create(_ctx, _lm_cfg, _dev, _dtype, hardware=None):
        w = _FakeWrapper(f"cache_{len(created)}")
        created.append(w)
        return w

    with (
        patch("neurobrix.pytorch.core.module.cache.factory.StateCacheFactory.config", return_value=_FakeCfg()),
        patch("neurobrix.pytorch.core.module.cache.factory.StateCacheFactory.create", side_effect=_create),
        patch("neurobrix.core.state.kv_tier.attach_spill", return_value="off"),
        patch("neurobrix.core.state.kv_tier.session_chunk_reserve", return_value=0),
    ):
        # 1. Prewarm (kv_session=None) allocates 1 cache in KV_MEMO
        w_prewarm = h._acquire_kv_wrapper(ex, None, None, {"max_position_embeddings": 4096}, "cuda:0", "float16", ("nvidia", "volta"))
        assert len(created) == 1
        assert len(ex.__dict__[KV_MEMO]) == 1

        # 2. First served chat (kv_session!=None) adopts the exact same wrapper (0 second allocation!)
        w_served = h._acquire_kv_wrapper(ex, object(), None, {"max_position_embeddings": 4096}, "cuda:0", "float16", ("nvidia", "volta"))
        assert w_served is w_prewarm
        assert len(created) == 1
        assert ex.__dict__["_kv_served_wrapper"] is w_prewarm
        assert ex.__dict__[KV_MEMO] == {}
        assert w_served.reset_count == 1

        # 3. Subsequent stateless request (kv_session=None) reuses _kv_served_wrapper instead of allocating a 2nd cache
        w_stateless = h._acquire_kv_wrapper(ex, None, None, {"max_position_embeddings": 4096}, "cuda:0", "float16", ("nvidia", "volta"))
        assert w_stateless is w_prewarm
        assert len(created) == 1
        assert w_stateless.reset_count == 2


def test_mismatched_idle_prewarm_cache_is_released_when_served_session_needs_new_config():
    h = _handler()
    ex = _FakeExecutor()
    stale = _FakeWrapper("stale_2048")
    ex.__dict__[KV_MEMO] = {(_FakeCfg(layers=47, max_len=2048).layers, 2048): stale}
    created = []

    def _create(_ctx, _lm_cfg, _dev, _dtype, hardware=None):
        w = _FakeWrapper("served_4096")
        created.append(w)
        return w

    with (
        patch("neurobrix.pytorch.core.module.cache.factory.StateCacheFactory.config", return_value=_FakeCfg(layers=47, max_len=4096)),
        patch("neurobrix.pytorch.core.module.cache.factory.StateCacheFactory.create", side_effect=_create),
        patch("neurobrix.core.state.kv_tier.attach_spill", return_value="off"),
        patch("neurobrix.core.state.kv_tier.session_chunk_reserve", return_value=0),
    ):
        w_served = h._acquire_kv_wrapper(ex, object(), None, {"max_position_embeddings": 4096}, "cuda:0", "float16", ("nvidia", "volta"))
        assert len(created) == 1
        assert stale.cache.released is True
        assert ex.__dict__[KV_MEMO] == {}
        assert ex.__dict__["_kv_served_wrapper"] is w_served
