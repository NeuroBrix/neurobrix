"""The KV cache a PyTorch executor keeps between requests (`KV_MEMO`) is counted where the card's memory is read, and
given back first when the device has no room, never a re-plan, a refusal or an out-of-memory for it.

The plan prices that cache once, beside the language model, outliving it (both Prisms' `_phase_peak(outliving=)`). Kept
between requests it is room the plan counted and no live request uses: an out-of-memory at a component releases it and
runs the call again (`RuntimeExecutor._execute_component`), a daemon's unload releases it (serving/engine.py), and the
demand a re-plan reads for another component never includes it (`_kv_tensors`). The cache a live request took is never
released under it. Card-less: the pools are host tensors.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from neurobrix.pytorch.core.runtime import executor as ex_mod
from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor, _kv_tensors
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

_CFG = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8, max_cache_len=64, dtype="float32",
                     page_tokens=16)
KV_MEMO, KV_TAKEN = "_kv_wrapper_memo", "_kv_wrapper_taken"      # as the executor names them
_POOL_BYTES = 2 * 2 * (4 * 2 * 16 * 8 * 4)          # layers x (K, V) x [64/16 pages, 2 heads, 16 positions, 8] fp32


def _filled_cache() -> PagedKVCache:
    """A cache whose two layers have run one 5-token prefill on the host."""
    cache = PagedKVCache(_CFG, _CFG.page_tokens, False)
    for layer in range(_CFG.num_layers):
        cache.update(layer, torch.ones(1, 2, 5, 8), torch.ones(1, 2, 5, 8))
    return cache


def _component(cache=None, taken=False):
    ex = SimpleNamespace(device="cpu", _weights_loaded=True, _weights={})
    if cache is not None:
        wrapper = SimpleNamespace(cache=cache)
        ex.__dict__[KV_MEMO] = {("cfg",): wrapper}
        if taken:
            ex.__dict__[KV_TAKEN] = wrapper
    return ex


def _runtime(executors, calls, replanned):
    rt = object.__new__(RuntimeExecutor)
    rt.executors = executors
    rt._completed, rt._replanned, rt._oom_observed = set(), set(), {}
    rt.replan = SimpleNamespace(is_device_oom=lambda e: "out of memory" in str(e), consented=None)

    def call(name, phase, loop_timestep):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB")
        return {"out": name}
    rt._execute_component_call = call
    rt._observed_demand_mb = lambda name, exc: None
    rt.release_host_tiers = lambda: None
    rt._replan_after_oom = lambda *a, **k: replanned.append(a)
    return rt


@pytest.fixture(autouse=True)
def _no_device_release(monkeypatch):
    monkeypatch.setattr(ex_mod, "_release_device_memory", lambda device: None)


def test_an_out_of_memory_beside_a_kept_cache_releases_it_and_runs_the_call_again_without_a_re_plan():
    """Injection: `_execute_component` re-plans at once (the kept cache stays on the card, the re-plan reads it as
    taken, and a plan that fitted is refused or descended)."""
    cache, calls, replanned = _filled_cache(), [], []
    rt = _runtime({"lm": _component(cache), "vision": _component()}, calls, replanned)
    assert RuntimeExecutor._execute_component(rt, "vision") == {"out": "vision"}
    assert calls == ["vision", "vision"] and replanned == []
    assert not cache.k_pools and cache.pool is None and cache.get_seq_len() == 0


def test_the_cache_a_live_request_took_is_never_released_under_it():
    """Injection: `release_kept_kv_caches` skips no wrapper (the decoding request loses its positions)."""
    cache, calls, replanned = _filled_cache(), [], []
    rt = _runtime({"lm": _component(cache, taken=True), "vision": _component()}, calls, replanned)
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert cache.get_seq_len() == 5 and len(cache.k_pools) == 2
    RuntimeExecutor._execute_component(rt, "vision")
    assert len(replanned) == 1                       # nothing kept to give back: the re-plan, as before


def test_release_returns_the_pools_bytes_and_the_cache_allocates_again_at_its_next_prefill():
    """Injection: `PagedKVCache.release` keeps the pools (nothing given back) or leaves the page pool set (the next
    prefill writes into pages that no longer exist)."""
    cache = _filled_cache()
    assert cache.release() == _POOL_BYTES
    assert not cache.k_pools and cache.release() == 0
    k, _ = cache.update(0, torch.full((1, 2, 3, 8), 2.0), torch.full((1, 2, 3, 8), 2.0))
    assert k.shape == (1, 2, 3, 8) and torch.all(k == 2.0)


def test_the_end_of_the_request_lets_its_kept_cache_be_released():
    """Injection: `_end_of_request` leaves `KV_TAKEN` (a daemon that served one request never gives its cache back)."""
    ex = _component(_filled_cache(), taken=True)
    RuntimeExecutor._end_of_request(SimpleNamespace(executors={"lm": ex}, _disarm_user_lora=lambda: None), SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__


def test_the_kept_cache_is_counted_beside_the_component_that_ran_out():
    """Injection: `_kv_tensors` reads the decoder's and the served session's caches only (the kept cache's bytes are
    then read as the failing component's own demand, and its re-plan priced on them)."""
    cache = _filled_cache()
    held = _kv_tensors(_component(cache))
    assert sum(t.numel() * t.element_size() for t in held) == _POOL_BYTES


def test_a_daemon_unload_releases_the_kept_caches(monkeypatch):
    """Injection: `InferenceEngine.unload` releases the weights and the host tiers only (the kept cache stays on the
    card after an idle unload, where another model was promised the room)."""
    from neurobrix.serving import engine as engine_mod
    monkeypatch.setattr(engine_mod, "device_empty_cache", lambda device: None)
    cache = _filled_cache()
    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"lm": _component(cache)}
    rt.hold_components = lambda persistent: None
    rt._unload_component_weights = lambda name: None
    rt.release_host_tiers = lambda: None
    eng = object.__new__(engine_mod.InferenceEngine)
    eng._executor, eng._device, eng._is_loaded = rt, "cpu", True
    eng._plan_loaded = lambda plan: None
    eng.unload()
    assert not cache.k_pools and eng._is_loaded is False
