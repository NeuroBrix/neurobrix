"""Decoder KV caches, unheld served wrappers, and recurrent states are released before a re-plan and at unload.

Covers both branches (PyTorch compiled and Triton zero-Torch):
- GraphExecutor.drop_op_uid_interceptors removes target op_uids, preserves OpLevelTilingEngine _op_uid_planned,
  and invalidates _compiled_seq / _triton_seq so no CompiledOp.func closure or SequenceGraph retains old pools.
- PyTorch RuntimeExecutor.release_kept_kv_caches and _release_for_a_new_plan release _decoder_kv_wrapper,
  unheld _kv_served_wrapper, _decoder_recurrent_state, _recurrent_state, clear _stream_runtime, and preserve
  active holders.
- Triton _kv_on_card includes _decoder_kv_interceptor.cache; RuntimeExecutor.release_kept_kv_caches and
  _release_for_a_new_plan release _decoder_kv_interceptor (with replay retirement + op_uid drop), recurrent
  states, clear _stream_runtime, call gc.collect() and _release_device_memory(..., component_released=True),
  and preserve active holders.
"""
from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor

_MB = 1 << 20


class _DummyCompiledSeq:
    def __init__(self, uid_map=None):
        self._op_uid_interceptors = dict(uid_map or {})
        self.dropped_weights = []

    def update_op_uid_interceptors(self, interceptors):
        self._op_uid_interceptors.update(interceptors)

    def drop_slots(self, weights: bool = False):
        self.dropped_weights.append(weights)


class _DummyTritonSeq:
    def __init__(self, uid_map=None):
        self._op_uid_interceptors = dict(uid_map or {})

    def update_op_uid_interceptors(self, interceptors):
        self._op_uid_interceptors.update(interceptors)


class _DummyRecurrentState:
    def __init__(self, uids):
        self._uids = list(uids)
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def get_interceptors(self):
        return {u: (lambda *a, **k: None) for u in self._uids}


def _bare_graph_executor(device="cpu"):
    ex = object.__new__(GraphExecutor)
    ex.device = device
    ex._compiled_seq = None
    ex._triton_seq = None
    ex._interceptors_dirty = False
    ex._op_interceptors = {}
    ex._op_uid_interceptors = {}
    ex._op_uid_groups = []
    ex._op_uid_planned = set()
    ex._op_uid_followers = {}
    ex._op_followers = {}
    ex._pending_triton_uid_interceptors = {}
    ex._pending_triton_interceptors = {}
    ex._weights_loaded = False
    ex._weights = {}
    return ex


# =============================================================================
# 1. GraphExecutor.drop_op_uid_interceptors (torch-free, both envs)
# =============================================================================


def test_drop_op_uid_interceptors_preserves_planned_and_invalidates_sequences():
    ex = _bare_graph_executor()
    dropped_triton = []
    ex._drop_triton_sequence = lambda: (dropped_triton.append(True), setattr(ex, "_triton_seq", None))

    cseq = _DummyCompiledSeq()
    tseq = _DummyTritonSeq()
    ex._compiled_seq = cseq
    ex._triton_seq = tseq

    ex.register_op_uid_interceptors({"conv::1": lambda: "tile"}, planned=("conv::1",))
    ex.register_op_uid_interceptors({"sdpa::1": lambda: "kv", "arange::1": lambda: "pos"})
    ex._pending_triton_uid_interceptors["sdpa::1"] = ex._op_uid_interceptors["sdpa::1"]
    ex._pending_triton_uid_interceptors["conv::1"] = ex._op_uid_interceptors["conv::1"]
    ex._interceptors_dirty = False

    n = ex.drop_op_uid_interceptors(["sdpa::1", "arange::1", "conv::1"])
    assert n == 2
    assert set(ex._op_uid_interceptors.keys()) == {"conv::1"}
    assert set(ex._pending_triton_uid_interceptors.keys()) == {"conv::1"}
    assert ex._op_uid_planned == {"conv::1"}
    assert ex._compiled_seq is None
    assert cseq.dropped_weights == [True]
    assert ex._interceptors_dirty is True
    assert ex._triton_seq is None
    assert dropped_triton == [True]

    # Re-registering after drop works cleanly (next open_decoder_cache even when changed == [])
    new_fn = lambda: "kv2"
    ex.register_op_uid_interceptors({"sdpa::1": new_fn})
    assert ex._op_uid_interceptors["sdpa::1"] is new_fn
    assert ex._pending_triton_uid_interceptors["sdpa::1"] is new_fn


def test_drop_op_uid_interceptors_noop_for_empty_unknown_or_planned_only():
    ex = _bare_graph_executor()
    cseq = _DummyCompiledSeq()
    tseq = _DummyTritonSeq()
    ex._compiled_seq = cseq
    ex._triton_seq = tseq
    ex.register_op_uid_interceptors({"conv::1": lambda: "tile"}, planned=("conv::1",))
    ex._interceptors_dirty = False

    assert ex.drop_op_uid_interceptors([]) == 0
    assert ex.drop_op_uid_interceptors(["unknown::99", "conv::1"]) == 0
    assert ex._compiled_seq is cseq
    assert ex._triton_seq is tseq
    assert cseq.dropped_weights == []
    assert ex._interceptors_dirty is False


# =============================================================================
# 2. PyTorch RuntimeExecutor (runs in nbx_t214, skipped in nbx_notorch)
# =============================================================================


def _make_torch_cache(holder=None):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8,
        max_cache_len=64, dtype="float32", page_tokens=16,
    )
    cache = PagedKVCache(cfg, cfg.page_tokens, False)
    for layer in range(cfg.num_layers):
        cache.update(layer, torch.ones(1, 2, 4, 8), torch.ones(1, 2, 4, 8))
    cache.holder = holder
    pool_bytes = 2 * 2 * (4 * 2 * 16 * 8 * 4)
    return cache, pool_bytes


class _TorchWrapperStub:
    def __init__(self, cache):
        self.cache = cache

    def intercept_sdpa(self, *a, **k):
        return None

    def intercept_arange(self, *a, **k):
        return None


def test_pytorch_release_kept_kv_caches_releases_decoder_kv_and_recurrent(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    events = []
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)
    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda dev: events.append(("release_dev", dev)))

    cache, pool_bytes = _make_torch_cache(holder=None)
    wrapper = _TorchWrapperStub(cache)
    rec = _DummyRecurrentState(["gdr::0", "conv::pad0"])

    ex = _bare_graph_executor("cpu")
    cseq = _DummyCompiledSeq()
    ex._compiled_seq = cseq
    ex.register_op_uid_interceptors({"tile::1": lambda: None}, planned=("tile::1",))
    ex.register_op_uid_interceptors({"sdpa::0": wrapper.intercept_sdpa, "arange::0": wrapper.intercept_arange})
    ex.register_op_uid_interceptors(rec.get_interceptors())
    ex._decoder_kv_wrapper = wrapper
    ex._decoder_recurrent_state = rec

    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"language_model": ex}

    freed = RuntimeExecutor.release_kept_kv_caches(rt)
    assert freed == pool_bytes
    assert not cache.k_pools
    assert "_decoder_kv_wrapper" not in ex.__dict__
    assert "_decoder_recurrent_state" not in ex.__dict__
    assert rec.reset_calls == 1
    assert set(ex._op_uid_interceptors.keys()) == {"tile::1"}
    assert ex._compiled_seq is None
    assert cseq.dropped_weights == [True]
    assert events == ["gc", ("release_dev", "cpu")]


def test_pytorch_release_kept_kv_caches_served_wrapper_unheld_vs_held(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda dev: None)

    # Case A: unheld _kv_served_wrapper + _recurrent_state -> both released
    cache_a, pool_bytes = _make_torch_cache(holder=None)
    wrapper_a = _TorchWrapperStub(cache_a)
    rec_a = _DummyRecurrentState(["gdr::1"])
    ex_a = _bare_graph_executor("cpu")
    cseq_a = _DummyCompiledSeq()
    ex_a._compiled_seq = cseq_a
    ex_a._op_interceptors = {
        "aten::scaled_dot_product_attention": wrapper_a.intercept_sdpa,
        "aten::other": lambda *a: None,
    }
    ex_a.register_op_uid_interceptors(rec_a.get_interceptors())
    ex_a._kv_served_wrapper = wrapper_a
    ex_a._recurrent_state = rec_a

    # Case B: held _kv_served_wrapper (active holder) + _recurrent_state -> both preserved
    cache_b, _ = _make_torch_cache(holder=object())
    wrapper_b = _TorchWrapperStub(cache_b)
    rec_b = _DummyRecurrentState(["gdr::2"])
    ex_b = _bare_graph_executor("cpu")
    cseq_b = _DummyCompiledSeq()
    ex_b._compiled_seq = cseq_b
    ex_b._op_interceptors = {"aten::scaled_dot_product_attention": wrapper_b.intercept_sdpa}
    ex_b.register_op_uid_interceptors(rec_b.get_interceptors())
    ex_b._kv_served_wrapper = wrapper_b
    ex_b._recurrent_state = rec_b

    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"lm_unheld": ex_a, "lm_held": ex_b}

    freed = RuntimeExecutor.release_kept_kv_caches(rt)
    assert freed == pool_bytes
    # Case A cleaned
    assert not cache_a.k_pools
    assert "_kv_served_wrapper" not in ex_a.__dict__
    assert "_recurrent_state" not in ex_a.__dict__
    assert rec_a.reset_calls == 1
    assert list(ex_a._op_interceptors.keys()) == ["aten::other"]
    assert "gdr::1" not in ex_a._op_uid_interceptors
    assert ex_a._compiled_seq is None
    # Case B preserved
    assert len(cache_b.k_pools) == 2
    assert ex_b.__dict__["_kv_served_wrapper"] is wrapper_b
    assert ex_b.__dict__["_recurrent_state"] is rec_b
    assert rec_b.reset_calls == 0
    assert "aten::scaled_dot_product_attention" in ex_b._op_interceptors
    assert "gdr::2" in ex_b._op_uid_interceptors
    assert ex_b._compiled_seq is cseq_b


def test_pytorch_release_for_a_new_plan_clears_stream_runtime_and_decoder_kv(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    events = []
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)
    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda dev: events.append(("release_dev", dev)))

    cache, _ = _make_torch_cache(holder=None)
    wrapper = _TorchWrapperStub(cache)
    ex = _bare_graph_executor("cpu")
    ex.register_op_uid_interceptors({"sdpa::0": wrapper.intercept_sdpa})
    ex._decoder_kv_wrapper = wrapper
    ex.release_invariant_state = lambda: events.append("invariant")

    rt = object.__new__(RuntimeExecutor)
    rt._persistent_mode = True
    rt._stream_runtime = {"language_model": object()}
    rt.executors = {"language_model": ex}
    rt.hold_components = lambda flag: events.append(("hold", flag))
    rt._unload_component_weights = lambda name: events.append(("unload", name))
    rt._get_primary_device = lambda: "cpu"

    was_warm = RuntimeExecutor._release_for_a_new_plan(rt)
    assert was_warm is True
    assert rt._stream_runtime == {}
    assert "_decoder_kv_wrapper" not in ex.__dict__
    assert not cache.k_pools
    assert "sdpa::0" not in ex._op_uid_interceptors
    # gc.collect happened before final _release_device_memory
    assert events[-2:] == ["gc", ("release_dev", "cpu")]


# =============================================================================
# 3. Triton zero-Torch RuntimeExecutor & _kv_on_card (runs in both envs)
# =============================================================================


def _triton_cache(uid, mb_per_layer, cards, holder=None):
    n = len(cards)
    return SimpleNamespace(
        uid=uid, holder=holder, layer_device=list(cards),
        k_pools=[("k", mb_per_layer)] * n, v_pools=[("v", mb_per_layer)] * n,
        k_scales=[None] * n, v_scales=[None] * n, k_zps=[None] * n, v_zps=[None] * n,
    )


class _TritonInterceptorStub:
    def __init__(self, cache):
        self.cache = cache

    def intercept_sdpa(self, *a, **k):
        return None


def test_triton_kv_on_card_includes_decoder_kv_interceptor(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from neurobrix.triton.core.runtime.executor import KV_MEMO, _kv_on_card

    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)

    memo_cache = _triton_cache(1, 50, [0, 1])
    dec_cache = _triton_cache(2, 100, [0, 0, 1])
    ex = SimpleNamespace()
    ex.__dict__[KV_MEMO] = {("cfg",): memo_cache}
    ex._decoder_kv_interceptor = _TritonInterceptorStub(dec_cache)

    card0 = _kv_on_card(ex, 0)
    card1 = _kv_on_card(ex, 1)
    # card 0: memo_cache layer 0 (2*50=100 MB) + dec_cache layers 0,1 (4*100=400 MB) = 500 MB
    assert nbx_memory.weight_bytes(card0) == 500 * _MB
    # card 1: memo_cache layer 1 (2*50=100 MB) + dec_cache layer 2 (2*100=200 MB) = 300 MB
    assert nbx_memory.weight_bytes(card1) == 300 * _MB


def test_triton_release_kept_kv_caches_decoder_interceptor_and_recurrent(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from neurobrix.triton import replay as triton_replay
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    events = []
    retired = []
    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)
    monkeypatch.setattr(
        triton_replay, "drop_plans_by_contribution",
        lambda pred: retired.append([u for u in (10, 20) if pred(("kv_decode_paged", 1, 1, u, 0))]),
    )
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)
    monkeypatch.setattr(
        tr_ex_mod, "_release_device_memory",
        lambda mode, dev, component_released=False: events.append(("release_dev", mode, dev, component_released)),
    )

    # Executor 1: unheld _decoder_kv_interceptor + _decoder_recurrent_state
    c1 = _triton_cache(10, 150, [0, 0], holder=None)
    itc1 = _TritonInterceptorStub(c1)
    rec1 = _DummyRecurrentState(["gdr::0"])
    ex1 = _bare_graph_executor("cuda:0")
    tseq1 = _DummyTritonSeq()
    ex1._triton_seq = tseq1
    dropped_seq1 = []
    ex1._drop_triton_sequence = lambda: (dropped_seq1.append(True), setattr(ex1, "_triton_seq", None))
    ex1.register_op_uid_interceptors({"tile::0": lambda: None}, planned=("tile::0",))
    ex1.register_op_uid_interceptors({"sdpa::0": itc1.intercept_sdpa})
    ex1.register_op_uid_interceptors(rec1.get_interceptors())
    ex1._decoder_kv_interceptor = itc1
    ex1._decoder_recurrent_state = rec1

    # Executor 2: held _decoder_kv_interceptor (active holder) + _recurrent_state -> both preserved
    c2 = _triton_cache(20, 80, [0], holder=object())
    itc2 = _TritonInterceptorStub(c2)
    rec2 = _DummyRecurrentState(["gdr::1"])
    ex2 = _bare_graph_executor("cuda:0")
    tseq2 = _DummyTritonSeq()
    ex2._triton_seq = tseq2
    ex2.register_op_uid_interceptors({"sdpa::1": itc2.intercept_sdpa})
    ex2.register_op_uid_interceptors(rec2.get_interceptors())
    ex2._decoder_kv_interceptor = itc2
    ex2._recurrent_state = rec2

    rt = object.__new__(RuntimeExecutor)
    rt.mode = "triton"
    rt.executors = {"lm1": ex1, "lm2": ex2}
    rt._get_primary_device = lambda: "cuda:0"

    freed = RuntimeExecutor.release_kept_kv_caches(rt)
    assert freed == 600 * _MB
    assert retired == [[10]]
    # ex1 released
    assert "_decoder_kv_interceptor" not in ex1.__dict__
    assert "_decoder_recurrent_state" not in ex1.__dict__
    assert rec1.reset_calls == 1
    assert set(ex1._op_uid_interceptors.keys()) == {"tile::0"}
    assert ex1._triton_seq is None
    assert dropped_seq1 == [True]
    # ex2 preserved
    assert ex2.__dict__["_decoder_kv_interceptor"] is itc2
    assert ex2.__dict__["_recurrent_state"] is rec2
    assert rec2.reset_calls == 0
    assert "sdpa::1" in ex2._op_uid_interceptors
    assert "gdr::1" in ex2._op_uid_interceptors
    assert ex2._triton_seq is tseq2
    # gc + release_device_memory(component_released=True)
    assert events == ["gc", ("release_dev", "triton", "cuda:0", True)]


def test_triton_release_kept_kv_caches_recurrent_only_still_releases_device_memory(monkeypatch):
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    events = []
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)
    monkeypatch.setattr(
        tr_ex_mod, "_release_device_memory",
        lambda mode, dev, component_released=False: events.append(("release_dev", mode, dev, component_released)),
    )

    rec = _DummyRecurrentState(["gdr::only"])
    ex = _bare_graph_executor("cuda:0")
    ex.register_op_uid_interceptors(rec.get_interceptors())
    ex._recurrent_state = rec

    rt = object.__new__(RuntimeExecutor)
    rt.mode = "triton"
    rt.executors = {"lm": ex}
    rt._get_primary_device = lambda: "cuda:0"

    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert "_recurrent_state" not in ex.__dict__
    assert rec.reset_calls == 1
    assert "gdr::only" not in ex._op_uid_interceptors
    assert events == ["gc", ("release_dev", "triton", "cuda:0", True)]


def test_triton_release_for_a_new_plan_clears_stream_runtime_and_decoder_kv(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from neurobrix.triton import replay as triton_replay
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    events = []
    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)
    monkeypatch.setattr(triton_replay, "drop_plans_by_contribution", lambda pred: None)
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)
    monkeypatch.setattr(
        tr_ex_mod, "_release_device_memory",
        lambda mode, dev, component_released=False: events.append(("release_dev", mode, dev, component_released)),
    )

    c = _triton_cache(30, 100, [0], holder=None)
    itc = _TritonInterceptorStub(c)
    ex = _bare_graph_executor("cuda:0")
    ex.register_op_uid_interceptors({"sdpa::0": itc.intercept_sdpa})
    ex._decoder_kv_interceptor = itc
    ex.release_invariant_state = lambda: events.append("invariant")

    rt = object.__new__(RuntimeExecutor)
    rt.mode = "triton"
    rt._persistent_mode = True
    rt._stream_runtime = {"language_model": object()}
    rt.executors = {"language_model": ex}
    rt.hold_components = lambda flag: events.append(("hold", flag))
    rt._unload_component_weights = lambda name: events.append(("unload", name))
    rt._get_primary_device = lambda: "cuda:0"

    was_warm = RuntimeExecutor._release_for_a_new_plan(rt)
    assert was_warm is True
    assert rt._stream_runtime == {}
    assert "_decoder_kv_interceptor" not in ex.__dict__
    assert "sdpa::0" not in ex._op_uid_interceptors
    assert events[-2:] == ["gc", ("release_dev", "triton", "cuda:0", True)]
