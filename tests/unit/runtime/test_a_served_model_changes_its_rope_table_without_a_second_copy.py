"""A served long-context model that changes its RoPE table (YaRN on or off, `set_yarn_plan`) holds ONE copy of its weights.

A warm daemon's executors are persistent: a plain unload is declined (`_unload_component_weights`), so the replaced
decoder kept its weights and its KV cache on the card while the rebuilt one loaded its own beside them, and a model that
fits its card once ran out of memory at its first long turn. Both branches; card-less.
"""
from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest

PLAN = SimpleNamespace(component="lm", factor=4.0, window=131072)


class _Component:
    """An executor stand-in: persistent as the runtime built it, its weights a table the unload empties."""

    def __init__(self, persistent):
        self._persistent, self._weights_loaded, self._weights = persistent, True, {"w": object()}

    def unload_weights(self):
        self._weights_loaded, self._weights = False, {}

    def cleanup(self):
        self.unload_weights()


def _runtime(mod, monkeypatch):
    """A warm runtime whose decoder is loaded; `at_build` records what the replaced one still held at the rebuild."""
    cls = mod.RuntimeExecutor
    rt = object.__new__(cls)
    rt.mode, rt._persistent_mode, rt._yarn_plan, rt._flow_ctx, rt.strategy = "triton", True, None, None, None
    rt.executors = {"lm": _Component(True)}
    rt.at_build = []
    monkeypatch.setattr(mod, "_release_device_memory", lambda *a, **k: None)
    monkeypatch.setattr(cls, "_get_primary_device", lambda self: "cpu")

    def unload(self, name):
        ex = self.executors[name]
        if not ex._persistent:
            ex.unload_weights()

    def build(self, name):
        rt.at_build.append(dict(self.executors[name]._weights))
        return _Component(self._persistent_mode)
    monkeypatch.setattr(cls, "_unload_component_weights", unload)
    monkeypatch.setattr(cls, "_build_executor", build)
    return rt


def _module(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.runtime import executor
    else:
        from neurobrix.triton.core.runtime import executor
    return executor


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_replaced_decoder_holds_no_weight_when_the_new_one_is_built_and_the_daemon_stays_warm(branch, monkeypatch):
    """Injection: `set_yarn_plan` asks for a plain unload (the persistent executor keeps its weights)."""
    rt = _runtime(_module(branch), monkeypatch)
    assert rt.set_yarn_plan(PLAN) is True
    assert rt.at_build == [{}]
    assert rt._persistent_mode is True and rt.executors["lm"]._persistent is True
    assert rt.set_yarn_plan(PLAN) is False and len(rt.at_build) == 1      # the same table: nothing rebuilt
    assert rt.set_yarn_plan(None) is True and rt.at_build == [{}, {}]     # and back


def test_the_pytorch_session_s_cache_gives_its_pools_back_with_the_decoder_it_belonged_to(monkeypatch):
    """Injection: `set_yarn_plan` leaves `_kv_served_wrapper` alone (the session still names the cache: its pools stay)."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    from neurobrix.pytorch.kv_session import KVSession
    rt = _runtime(_module("pytorch"), monkeypatch)
    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8, max_cache_len=64, dtype="float32",
                        page_tokens=16)
    cache = PagedKVCache(cfg, cfg.page_tokens, False)
    for layer in range(cfg.num_layers):
        cache.update(layer, torch.ones(1, 2, 5, 8), torch.ones(1, 2, 5, 8))
    lm, session = rt.executors["lm"], KVSession(64, "test")
    lm._kv_served_wrapper = SimpleNamespace(cache=cache)
    session.bind(lm, lm._kv_served_wrapper, cache)
    assert cache.k_pools
    rt.set_yarn_plan(PLAN)
    assert not cache.k_pools and cache.pool is None
    assert session.held(lm) is None


def test_the_triton_session_s_cache_goes_with_the_decoder_it_belonged_to(monkeypatch):
    """Injection: the session keeps naming the cache (its pools stay referenced until the next turn binds another,
    after the rebuilt decoder loaded its weights)."""
    from nbxtensor import memory as nbx_memory
    from nbxtensor.memory import KVSession
    mod = _module("triton")
    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: 0)

    class _Cache:
        uid, holder = 1, None
        k_pools = v_pools = k_scales = v_scales = k_zps = v_zps = ()
        layer_device = ()

        def clone_empty(self):
            return _Cache()

        def release(self):
            return 0
    rt, cache, session = _runtime(mod, monkeypatch), _Cache(), KVSession(64, "test")
    lm = rt.executors["lm"]
    lm.__dict__[mod.KV_MEMO] = {("cfg",): cache}
    session.bind(lm, cache, cache)
    gone = weakref.ref(cache)
    del cache
    rt.set_yarn_plan(PLAN)
    gc.collect()
    assert gone() is None
    assert session.held(lm) is None and session.token_ids == []
