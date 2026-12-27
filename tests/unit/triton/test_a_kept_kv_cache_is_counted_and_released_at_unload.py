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
    total = 2 * n * mb_per_layer * _MB
    c = SimpleNamespace(uid=uid, holder=holder, layer_device=list(cards),
                        k_pools=[("k", mb_per_layer)] * n, v_pools=[("v", mb_per_layer)] * n,
                        k_scales=[None] * n, v_scales=[None] * n, k_zps=[None] * n, v_zps=[None] * n)
    def _release():
        if not c.k_pools and not c.v_pools:
            return 0
        c.k_pools, c.v_pools = [], []
        return total
    c.release = _release
    return c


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


def test_real_paged_kv_cache_release_order_and_memory_reclaimed(monkeypatch):
    """#4076: real nbxtensor.memory.PagedKVCache returns exact freed bytes, clears pools across
    release_decoder_kv_on_executor, release_autoregressive_kv_on_executor, and private_cache.keep_until_end;
    order is drop_plans -> drop_interceptors -> cache.release(); missing release() raises TypeError."""
    import numpy as np
    from nbxtensor import DType, Tensor
    from nbxtensor.memory import PagedKVCache
    from neurobrix.core.serving.request_scope import RequestScope
    from neurobrix.triton import replay
    from neurobrix.triton.core.runtime import executor as tr_exec
    from neurobrix.triton.flow import private_cache

    def _filled_cache():
        c = PagedKVCache(num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8, max_cache_len=32, dtype=DType.float32, page_tokens=16, async_release=False)
        k = Tensor.from_numpy(np.zeros((1, 2, 4, 8), dtype=np.float32), device="cpu")
        v = Tensor.from_numpy(np.zeros((1, 2, 4, 8), dtype=np.float32), device="cpu")
        for li in range(2):
            c.prefill(li, k, v, real=4)
        assert c.held_bytes() > 0 and c.pool is not None
        return c

    # 1. release_decoder_kv_on_executor frees real PagedKVCache and returns exact library bytes
    c_dec = _filled_cache()
    before_dec = c_dec.held_bytes()
    ex = SimpleNamespace(_decoder_kv_interceptor=SimpleNamespace(cache=c_dec, intercept=lambda: None))
    freed_dec = tr_exec.release_decoder_kv_on_executor(ex)
    assert freed_dec >= before_dec and freed_dec > 0
    assert c_dec.pool is None and c_dec.held_bytes() == 0
    assert c_dec.release() == 0

    # 2. release_autoregressive_kv_on_executor frees real PagedKVCache in KV_MEMO
    c_ar = _filled_cache()
    before_ar = c_ar.held_bytes()
    ex_ar = SimpleNamespace()
    ex_ar.__dict__[KV_MEMO] = {("cfg",): c_ar}
    freed_ar = tr_exec.release_autoregressive_kv_on_executor(ex_ar)
    assert freed_ar >= before_ar and freed_ar > 0
    assert c_ar.pool is None and c_ar.held_bytes() == 0

    # 3. private_cache.keep_until_end drops plans, drops interceptors, and calls cache.release() on end()
    c_priv = _filled_cache()
    itc_priv = SimpleNamespace(cache=c_priv, intercept=lambda: None)
    ex_priv = SimpleNamespace(_pending_triton_interceptors={"aten::scaled_dot_product_attention": SimpleNamespace(__self__=itc_priv)})
    scope = RequestScope("r_priv")
    private_cache.keep_until_end(scope, ex_priv, c_priv)
    assert c_priv in private_cache.live_caches(ex_priv, {})
    for fn in reversed(scope.ends):
        fn()
    assert c_priv.pool is None and c_priv.held_bytes() == 0
    assert private_cache.live_caches(ex_priv, {}) == []
    assert ex_priv._pending_triton_interceptors == {}

    # 4. Exact order in release_triton_kv_on_executor: drop_plans -> drop_interceptors -> cache.release()
    events = []
    monkeypatch.setattr(replay, "drop_plans_by_contribution", lambda pred: events.append("drop_plans"))
    orig_drop_itc = tr_exec._drop_triton_cache_interceptors
    def _spy_drop_itc(*a, **kw):
        events.append("drop_interceptors")
        return orig_drop_itc(*a, **kw)
    monkeypatch.setattr(tr_exec, "_drop_triton_cache_interceptors", _spy_drop_itc)
    spy_cache = SimpleNamespace(uid=99, holder=None, release=lambda: (events.append("release"), 128)[1])
    assert tr_exec.release_triton_kv_on_executor(SimpleNamespace(), cache=spy_cache) == 128
    assert events == ["drop_plans", "drop_interceptors", "release"]

    # 5. ZERO FALLBACK: cache object without release() raises explicit TypeError naming its type
    class _BrokenCache:
        uid = 42
        holder = None
    with pytest.raises(TypeError, match="ZERO FALLBACK.*_BrokenCache.*release"):
        tr_exec.release_triton_kv_on_executor(SimpleNamespace(), cache=_BrokenCache())


def test_drop_triton_sequence_breaks_reference_cycle_without_gc():
    """#4076: drop_triton_sequence clears _ops, _op_uid_interceptors, _op_interceptors before nulling
    _triton_seq so the cyclic sequence + interceptor + masks are freed immediately without gc.collect()."""
    import gc
    import weakref
    from neurobrix.triton.core.runtime.graph_executor_triton import drop_triton_sequence

    class _MaskHolder:
        pass

    class _FakeSeq:
        def __init__(self, holder):
            self.slot_store = SimpleNamespace(release=lambda: None)
            self._ops = []
            self._op_uid_interceptors = {"op::0": holder}
            self._op_interceptors = {"aten::scaled_dot_product_attention": holder}
            # Self-referential closure cycle mirroring TritonSequence._ops -> arg_resolvers -> seq
            self._ops.append(lambda: (self, holder))

    holder = _MaskHolder()
    ref = weakref.ref(holder)
    ex = SimpleNamespace(_triton_seq=_FakeSeq(holder), _triton_declared_output_ids=[1])
    del holder
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        drop_triton_sequence(ex)
        assert ex._triton_seq is None
        assert ref() is None, "cycle kept interceptor/masks alive without gc.collect()"
    finally:
        if was_enabled:
            gc.enable()


def test_kv_tier_has_match_skips_private_cache_placement_on_miss():
    """#4076: KVTier.has_match returns False without allocating when L2/L3 hold no prefix;
    _restore_prefix skips _place_private_cache_for_restore and still calls note_request."""
    from neurobrix.core.state.kv_tier import KVTier
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    class _DummyL3:
        def __init__(self, keys):
            self.keys = set(keys)
        def has(self, prefix_tuple, rope_regime=None):
            return prefix_tuple in self.keys

    tier_empty = KVTier(budget_mb=64, pinned=False, source="test", slice_positions=64, backend=SimpleNamespace())
    assert tier_empty.has_match([1, 2, 3, 4, 5], page_tokens=4) is False
    assert tier_empty.has_match([1, 2, 3], page_tokens=4) is False  # < 1 whole page (len-1)//4 == 0
    assert tier_empty.host is None  # zero allocation

    tier_l3 = KVTier(
        budget_mb=64, pinned=False, source="test", slice_positions=64,
        backend=SimpleNamespace(), l3_store=_DummyL3({(1, 2, 3, 4)}),
    )
    assert tier_l3.has_match([1, 2, 3, 4, 5], page_tokens=4) is True
    assert tier_l3.has_match([1, 2, 3, 4, 5], recurrent_state=object(), page_tokens=4) is False
    assert tier_l3.has_match([9, 9, 9, 9, 5], page_tokens=4) is False

    # Wire into TritonAutoregressiveHandler._restore_prefix: miss must NOT call _place_private_cache_for_restore
    placed = []
    handler = object.__new__(TritonAutoregressiveHandler)
    handler.ctx = SimpleNamespace(kv_tier=tier_empty)
    handler._place_private_cache_for_restore = lambda cache, ex: placed.append(1) or True
    kv_cache = SimpleNamespace(paged=True, spilled=False, page_tokens=4)
    session = SimpleNamespace(kv_wrapper=SimpleNamespace(cache=kv_cache), recurrent_state=None, executor=SimpleNamespace())
    assert handler._restore_prefix(None, session, [1, 2, 3, 4, 5], batch_size=1) == 0
    assert placed == []
    assert tier_empty.requests == 1 and tier_empty.reused_positions == 0
