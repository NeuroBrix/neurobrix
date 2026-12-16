"""The KV cache a Triton executor keeps between requests (`_kv_cache_memo`) is counted where the card's memory is read,
and a serving daemon's unload gives it back.

The plan prices that cache once, beside the language model, outliving it (`_phase_peak(outliving=)`). The demand a
re-plan reads for ANOTHER component that ran out of memory on the card never includes it (R30 mirror of the compiled
engine's `_kv_tensors`): it was read as that component's own and its re-plan priced on it. The daemon's unload, which
releases the card for another model, lets it go too: its replay plans retired, its interceptors dropped. A cache that
holds a serving session's conversation stays. Card-less: the pools are stand-ins counted by (card, MB).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.triton.core.runtime.executor import RuntimeExecutor

KV_MEMO = "_kv_cache_memo"      # as the executor and the flow name it

_MB = 1 << 20


def _cache(uid, mb_per_layer, cards, holder=None):
    """A paged cache stand-in: one K and one V pool per layer, each `mb_per_layer` MB, layer i on `cards[i]`."""
    n = len(cards)
    return SimpleNamespace(uid=uid, holder=holder, layer_device=list(cards),
                           k_pools=[("k", mb_per_layer)] * n, v_pools=[("v", mb_per_layer)] * n,
                           k_scales=[None] * n, v_scales=[None] * n, k_zps=[None] * n, v_zps=[None] * n)


@pytest.fixture
def weight_bytes(monkeypatch):
    """Each table's entries summed by MB (the selection of what is counted is what is shown)."""
    from nbxtensor import memory as nbx_memory
    monkeypatch.setattr(nbx_memory, "weight_bytes",
                        lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)


def test_the_kept_cache_on_the_card_is_not_the_failing_component_s_demand(weight_bytes):
    """Injection: `_observed_demand_mb` subtracts the loaded weights only. Card 0 holds 3 000 MB live at a 100 MB ask:
    the language model's weights are unloaded (a cold served request) and its kept cache stays, 2 layers x (K 300 +
    V 300) MB on card 0 and one layer on card 1 (not the card that ran out). The vision tower needed 700 MB."""
    lm = SimpleNamespace(_weights_loaded=False, _weights={"w": ("w", 9999)})
    lm.__dict__[KV_MEMO] = {("cfg",): _cache(1, 300, [0, 0, 1])}
    vision = SimpleNamespace(_weights_loaded=True, _weights={}, _held_window=(0,))
    rt = SimpleNamespace(executors={"lm": lm, "vision": vision})
    oom = RuntimeError("out of memory")
    oom.live, oom.requested, oom.device_idx = 3000 * _MB, 100 * _MB, 0
    assert RuntimeExecutor._observed_demand_mb(rt, "vision", oom) == pytest.approx(3000 + 100 - 1200)


def test_a_daemon_unload_lets_the_kept_cache_go_and_keeps_a_session_s(weight_bytes, monkeypatch):
    """Injection: `release_kept_kv_caches` leaves the memo (the pools stay referenced after the unload), or keeps the
    interceptors registered for the cache (they still hold it), or retires no replay plan (a plan keeps its pools)."""
    from neurobrix.triton import replay
    retired = []
    monkeypatch.setattr(replay, "drop_plans_by_contribution",
                        lambda pred: retired.append([u for u in (1, 2) if pred(("kv_decode_paged", 1, 1, u, 0))]))
    kept, session = _cache(1, 100, [0, 0]), _cache(2, 50, [0], holder=object())
    interceptor = SimpleNamespace(cache=kept, intercept=lambda: None)
    lm = SimpleNamespace(_pending_triton_interceptors={
        "aten::scaled_dot_product_attention": SimpleNamespace(__self__=interceptor),
        "aten::add": SimpleNamespace(__self__=SimpleNamespace(cache=None))})
    lm.__dict__[KV_MEMO] = {("a",): kept, ("b",): session}
    rt = SimpleNamespace(executors={"lm": lm})
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 400 * _MB
    assert lm.__dict__[KV_MEMO] == {("b",): session}
    assert list(lm._pending_triton_interceptors) == ["aten::add"]
    assert retired == [[1]]
