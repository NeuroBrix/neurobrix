"""A PyTorch decode that runs alone on its executor takes the executor's KV cache, as its Triton twin does.

Port of triton/flow/autoregressive.py `_kv_cache_memo`: the cache of a request that runs alone stands for the
executor's lifetime, keyed by its config, and its contents reset in place at the next request; a request that
starts while another is alive owns a cache of its own; a serving session keeps its own wrapper as before.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.core.flow import autoregressive as ar_mod
from neurobrix.pytorch.core.module.cache import factory as fac_mod
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig

_DAG = {"ops": {"a": {"op_type": "aten::scaled_dot_product_attention"}}}


class _Wrapper:
    def __init__(self, config):
        self.config = config
        self.resets = 0

    def reset_for_new_sequence(self):
        self.resets += 1

    def get_interceptors(self):
        return {}


class _Executor:
    vendor, arch = "nvidia", "volta"

    def register_op_interceptors(self, _i):
        pass


class _Scope:
    def __init__(self, alone):
        self._alone = alone

    def alone(self):
        return self._alone


class _Made(list):
    pass


def _handler(scope=None):
    h = ar_mod.AutoregressiveHandler.__new__(ar_mod.AutoregressiveHandler)
    h.ctx = SimpleNamespace(scope=scope, kv_session=None, kv_tier=None, plan=None)
    return h


@pytest.fixture
def made(monkeypatch):
    made = _Made()
    made.cfg = {"n": 64}

    def _config(ctx, lm_config, hardware=None):
        return KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8,
                             max_cache_len=made.cfg["n"], dtype="float16", page_tokens=16)

    def _create(ctx, lm_config, device, dtype, hardware=None):
        w = _Wrapper(_config(ctx, lm_config, hardware))
        made.append(w)
        return w

    monkeypatch.setattr(fac_mod.StateCacheFactory, "config", staticmethod(_config))
    monkeypatch.setattr(fac_mod.StateCacheFactory, "create", staticmethod(_create))
    return made


def test_two_requests_alone_on_an_executor_share_its_cache_reset_in_place(made) -> None:
    ex = _Executor()
    _, w1 = _handler()._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    _, w2 = _handler(_Scope(alone=True))._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    assert w2 is w1 and len(made) == 1
    assert w1.resets == 1


def test_another_config_takes_another_cache(made) -> None:
    ex = _Executor()
    _, w1 = _handler()._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    made.cfg["n"] = 128
    _, w2 = _handler()._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    assert w2 is not w1 and len(made) == 2


def test_a_request_beside_a_live_one_owns_a_cache_of_its_own(made) -> None:
    ex = _Executor()
    _, w1 = _handler()._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    _, w2 = _handler(_Scope(alone=False))._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    _, w3 = _handler()._setup_kv_cache(ex, {}, _DAG, "cuda", "float16")
    assert w2 is not w1 and w3 is w1 and len(made) == 2


def test_another_executor_never_takes_this_ones_cache(made) -> None:
    _, w1 = _handler()._setup_kv_cache(_Executor(), {}, _DAG, "cuda", "float16")
    _, w2 = _handler()._setup_kv_cache(_Executor(), {}, _DAG, "cuda", "float16")
    assert w2 is not w1
