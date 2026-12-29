"""Decoder KV caches, unheld served wrappers, and recurrent states are released before a re-plan and at unload.

Covers both branches (PyTorch compiled and Triton zero-Torch):
- GraphExecutor.drop_op_uid_interceptors removes target op_uids, preserves OperationSplitter _op_uid_planned,
  and invalidates _compiled_seq / _triton_seq so no CompiledOp.func closure or SequenceGraph retains old pools.
- PyTorch RuntimeExecutor.release_kept_kv_caches and _release_for_a_new_plan release _decoder_kv_wrapper,
  unheld _kv_served_wrapper, _decoder_recurrent_state, _recurrent_state, clear _stream_runtime, and preserve
  active holders.
- Triton kv_on_card includes _decoder_kv_interceptor.cache; RuntimeExecutor.release_kept_kv_caches and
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
    ex._persistent = False
    ex._persistent, ex._weights_loaded = False, False
    ex._compiled_seq = None
    ex._triton_seq = None
    ex._interceptors_dirty = False
    ex._op_interceptors = {}
    ex._op_uid_interceptors = {}
    ex._op_uid_groups = []
    ex._op_uid_planned = set()
    ex._op_uid_followers = {}
    ex._op_uid_drop_followers = {}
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
    rt.strategy = None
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
# 3. Triton zero-Torch RuntimeExecutor & kv_on_card (runs in both envs)
# =============================================================================


def _triton_cache(uid, mb_per_layer, cards, holder=None):
    n = len(cards)
    total = 2 * n * mb_per_layer * _MB
    c = SimpleNamespace(
        uid=uid, holder=holder, layer_device=list(cards),
        k_pools=[("k", mb_per_layer)] * n, v_pools=[("v", mb_per_layer)] * n,
        k_scales=[None] * n, v_scales=[None] * n, k_zps=[None] * n, v_zps=[None] * n,
    )
    def _release():
        if not c.k_pools and not c.v_pools:
            return 0
        c.k_pools, c.v_pools = [], []
        return total
    c.release = _release
    return c


class _TritonInterceptorStub:
    def __init__(self, cache):
        self.cache = cache

    def intercept_sdpa(self, *a, **k):
        return None


def test_triton_kv_on_card_includes_decoder_kv_interceptor(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from neurobrix.triton.core.runtime.card_memory import KV_MEMO, kv_on_card

    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)

    memo_cache = _triton_cache(1, 50, [0, 1])
    dec_cache = _triton_cache(2, 100, [0, 0, 1])
    ex = SimpleNamespace()
    ex.__dict__[KV_MEMO] = {("cfg",): memo_cache}
    ex._decoder_kv_interceptor = _TritonInterceptorStub(dec_cache)

    card0 = kv_on_card(ex, 0)
    card1 = kv_on_card(ex, 1)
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
    rt.strategy = None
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


# ---------------------------------------------------------------------------
# Live-request OOM protection (open_decoder_cache, served resume, taken guards)
# ---------------------------------------------------------------------------

def _live_decoder_executor():
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from tests.unit.flow import test_every_decoding_flow_opens_the_one_cache as one

    ex = object.__new__(GraphExecutor)
    ex.__dict__.update(
        device="cpu",
        vendor="nvidia",
        arch="volta",
        _compiled_seq=None,
        _triton_seq=None,
        _interceptors_dirty=False,
        _op_interceptors={},
        _op_uid_interceptors={},
        _op_uid_groups=[],
        _op_uid_planned=set(),
        _op_uid_followers={},
        _op_uid_drop_followers={},
        _op_followers={},
        _pending_triton_uid_interceptors={},
        _pending_triton_interceptors={},
        _weights_loaded=False,
        _weights={},
        _dag=one._decoder_dag("input"),
    )
    return ex


def _run_live_decode_with_oom(oom_at, monkeypatch, oom_comp="dec"):
    torch = pytest.importorskip("torch")
    from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    from tests.unit.flow import test_every_decoding_flow_opens_the_one_cache as one

    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    ex = _live_decoder_executor()
    ctx = one._ctx(ex)
    ctx.mode = "compiled"
    rt = object.__new__(RuntimeExecutor)
    ex._persistent = True
    rt.executors = {"dec": ex, "other": SimpleNamespace(device="cpu")}
    rt.plan = SimpleNamespace(operation_split={}, cfg_split_components=(), strategy="s")
    rt._persistent_mode = True
    rt.strategy = None
    rt._stream_runtime = {}
    rt._completed, rt._replanned, rt._oom_observed, rt._oom_strategies = set(), set(), {}, set()
    rt._ended = set()
    rt.replan = SimpleNamespace(
        is_device_oom=lambda e: "out of memory" in str(e),
        consented=None,
        record_growth=lambda: None,
        record_observed=None,
        solve=lambda *a, **kw: None,
    )
    rt.hold_components = lambda flag: None
    rt._unload_component_weights = lambda name: None
    rt._get_primary_device = lambda: "cpu"
    rt.release_host_tiers = lambda: None
    rt._disarm_user_lora = lambda: None

    seen, st = [], {"oom": False}
    wr = open_decoder_cache(ctx, "dec", 64)
    assert wr is not None and ex._op_uid_interceptors
    steps = DecodeSteps(wr)

    def call(name, phase, t):
        n = 5 if not steps.one_token else 1
        if name == "dec" and ex._op_uid_interceptors:
            c = wr.config
            for layer_idx in range(c.num_layers):
                wr.cache.update(
                    layer_idx,
                    torch.ones(1, c.num_kv_heads, n, c.k_head_dim),
                    torch.ones(1, c.num_kv_heads, n, c.v_head_dim),
                )
        if steps.runs == oom_at and not st["oom"]:
            st["oom"] = True
            raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB")
        if name == "dec":
            seen.append((n, bool(ex._op_uid_interceptors), wr.cache.get_seq_len()))

    rt._execute_component_call = call
    err = None
    try:
        for s in range(4):
            steps.before_run()
            if oom_comp != "dec" and s == oom_at:
                rt._execute_component(oom_comp)
            rt._execute_component("dec")
            steps.after_run()
    except RuntimeError as e:
        err = str(e)
    return rt, ex, wr, seen, err


@pytest.mark.parametrize("oom_at", [0, 2])
def test_pytorch_open_decoder_cache_oom_refuses_without_dropping_live_cache(oom_at, monkeypatch, branch_side):
    _rt, ex, wr, seen, err = _run_live_decode_with_oom(oom_at, monkeypatch, oom_comp="dec")
    assert all(hooked for _, hooked, _ in seen), f"unhooked decode step ran without KV cache: {seen}"
    assert err is not None and "_op_uid_interceptors" in err
    assert ex.__dict__.get("_decoder_kv_wrapper") is wr
    assert ex._op_uid_interceptors


def test_pytorch_open_decoder_cache_oom_in_neighbor_component_preserves_live_cache(monkeypatch, branch_side):
    _rt, ex, wr, seen, err = _run_live_decode_with_oom(2, monkeypatch, oom_comp="other")
    assert all(hooked for _, hooked, _ in seen), f"neighbor OOM dropped live KV cache: {seen}"
    assert err is not None
    assert ex.__dict__.get("_decoder_kv_wrapper") is wr
    assert ex._op_uid_interceptors


def test_pytorch_open_decoder_cache_released_between_requests_after_end_of_request(monkeypatch, branch_side):
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN

    rt, ex, wr, seen, err = _run_live_decode_with_oom(99, monkeypatch)
    assert err is None
    assert [(h, seq_len) for _, h, seq_len in seen] == [(True, 5), (True, 6), (True, 7), (True, 8)]
    # While the request is still live (KV_TAKEN set), release_kept_kv_caches preserves the decoder cache
    assert ex.__dict__.get(KV_TAKEN) is wr
    assert rt.release_kept_kv_caches() == 0
    assert ex.__dict__.get("_decoder_kv_wrapper") is wr
    # End of request clears KV_TAKEN; release_kept_kv_caches between requests then frees the cache
    rt._end_of_request(SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__
    rt.release_kept_kv_caches()
    assert "_decoder_kv_wrapper" not in ex.__dict__
    assert not ex._op_uid_interceptors


def test_pytorch_taken_guard_preserves_unheld_decoder_wrapper_and_recurrent_state(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    # Executor 1: decoder wrapper with holder=None but marked KV_TAKEN -> must be preserved
    c1, bytes1 = _make_torch_cache(holder=None)
    w = _TorchWrapperStub(c1)
    rec1 = _DummyRecurrentState(["gdr::1"])
    ex1 = _bare_graph_executor("cpu")
    ex1.register_op_uid_interceptors({"sdpa::1": w.intercept_sdpa, **rec1.get_interceptors()})
    ex1._decoder_kv_wrapper = w
    ex1._decoder_recurrent_state = rec1
    ex1.__dict__[KV_TAKEN] = w

    # Executor 2: no decoder wrapper, no holder, only KV_TAKEN + _recurrent_state -> recurrent state preserved
    rec2 = _DummyRecurrentState(["gdr::2"])
    ex2 = _bare_graph_executor("cpu")
    ex2.register_op_uid_interceptors(rec2.get_interceptors())
    ex2._recurrent_state = rec2
    ex2.__dict__[KV_TAKEN] = object()

    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"dec": ex1, "lm": ex2}
    rt._disarm_user_lora = lambda: None

    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert ex1.__dict__["_decoder_kv_wrapper"] is w
    assert c1.k_pools
    assert ex1.__dict__["_decoder_recurrent_state"] is rec1
    assert rec1.reset_calls == 0
    assert ex2.__dict__["_recurrent_state"] is rec2
    assert rec2.reset_calls == 0

    # After _end_of_request clears KV_TAKEN, both are released cleanly
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert RuntimeExecutor.release_kept_kv_caches(rt) == bytes1
    assert "_decoder_kv_wrapper" not in ex1.__dict__
    assert "_decoder_recurrent_state" not in ex1.__dict__
    assert "_recurrent_state" not in ex2.__dict__
    assert not c1.k_pools
    assert rec1.reset_calls == 1
    assert rec2.reset_calls == 1


def test_pytorch_served_wrapper_resume_window_sets_taken_until_end_of_request(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    c, pool_bytes = _make_torch_cache(holder=SimpleNamespace(token_ids=[1, 2]))
    served = _TorchWrapperStub(c)
    served.reset_for_new_sequence = lambda: None

    ex = _bare_graph_executor("cpu")
    ex.register_op_interceptors({"aten::scaled_dot_product_attention": served.intercept_sdpa})
    ex.__dict__["_kv_served_wrapper"] = served

    handler = object.__new__(AutoregressiveHandler)
    handler.ctx = SimpleNamespace(scope=SimpleNamespace(alone=lambda: True), kv_tier=None)

    from neurobrix.pytorch.core.module.cache import factory as cache_factory
    monkeypatch.setattr(cache_factory.StateCacheFactory, "config", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr("dataclasses.astuple", lambda x: ("k",))

    got = handler._acquire_kv_wrapper(ex, object(), None, {}, "cpu", None, None)
    assert got is served
    assert served.cache.holder is None
    assert ex.__dict__.get(KV_TAKEN) is served

    # During the resume window (holder=None, before kv_session.bind), release_kept_kv_caches preserves served
    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"lm": ex}
    rt._disarm_user_lora = lambda: None
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert ex.__dict__["_kv_served_wrapper"] is served
    assert c.k_pools

    # After _end_of_request clears KV_TAKEN, served (still holder=None) is released
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert RuntimeExecutor.release_kept_kv_caches(rt) == pool_bytes
    assert "_kv_served_wrapper" not in ex.__dict__
    assert not c.k_pools


def test_pytorch_release_for_a_new_plan_preserves_taken_decoder_cache(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    c, _ = _make_torch_cache(holder=None)
    w = _TorchWrapperStub(c)
    rec = _DummyRecurrentState(["gdr::p"])
    ex = _bare_graph_executor("cpu")
    ex.register_op_uid_interceptors({"sdpa::p": w.intercept_sdpa, **rec.get_interceptors()})
    ex._decoder_kv_wrapper = w
    ex._decoder_recurrent_state = rec
    ex.__dict__[KV_TAKEN] = w

    rt = object.__new__(RuntimeExecutor)
    rt._persistent_mode = True
    rt.strategy = None
    rt._stream_runtime = {}
    rt.executors = {"dec": ex}
    rt.hold_components = lambda flag: None
    rt._unload_component_weights = lambda name: None
    rt._get_primary_device = lambda: "cpu"

    RuntimeExecutor._release_for_a_new_plan(rt)
    assert ex.__dict__["_decoder_kv_wrapper"] is w
    assert ex.__dict__["_decoder_recurrent_state"] is rec
    assert c.k_pools
    assert rec.reset_calls == 0
    assert "sdpa::p" in ex._op_uid_interceptors


def test_triton_taken_guard_and_release_for_a_new_plan_preserve_live_caches(monkeypatch):
    from nbxtensor import memory as nbx_memory
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.triton import replay as triton_replay
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.core.runtime.executor import KV_MEMO, RuntimeExecutor

    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(mb for t in tables for _k, mb in t.values()) * _MB)
    monkeypatch.setattr(triton_replay, "drop_plans_by_contribution", lambda pred: None)
    monkeypatch.setattr(tr_ex_mod, "_release_device_memory", lambda mode, dev, component_released=False: None)

    # Executor 1: taken decoder interceptor + recurrent state (holder=None)
    c_dec = _triton_cache(40, 150, [0], holder=None)
    itc = _TritonInterceptorStub(c_dec)
    rec1 = _DummyRecurrentState(["gdr::t1"])
    ex1 = _bare_graph_executor("cuda:0")
    ex1.register_op_uid_interceptors({"sdpa::t1": itc.intercept_sdpa, **rec1.get_interceptors()})
    ex1._decoder_kv_interceptor = itc
    ex1._decoder_recurrent_state = rec1
    ex1.__dict__[KV_TAKEN] = itc

    # Executor 2: taken KV_MEMO cache (stateless autoregressive, holder=None) + _recurrent_state
    c_memo = _triton_cache(41, 90, [0], holder=None)
    rec2 = _DummyRecurrentState(["gdr::t2"])
    ex2 = _bare_graph_executor("cuda:0")
    ex2.register_op_uid_interceptors(rec2.get_interceptors())
    ex2.__dict__[KV_MEMO] = {("k",): c_memo}
    ex2._recurrent_state = rec2
    ex2.__dict__[KV_TAKEN] = c_memo

    rt = object.__new__(RuntimeExecutor)
    rt.mode = "triton"
    rt._persistent_mode = True
    rt.strategy = None
    rt._stream_runtime = {}
    rt.executors = {"dec": ex1, "lm": ex2}
    rt.hold_components = lambda flag: None
    rt._unload_component_weights = lambda name: None
    rt._get_primary_device = lambda: "cuda:0"
    rt._disarm_user_lora = lambda: None

    # Mid-request: both release_kept_kv_caches and _release_for_a_new_plan preserve live caches & recurrent states
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    RuntimeExecutor._release_for_a_new_plan(rt)
    assert ex1.__dict__["_decoder_kv_interceptor"] is itc
    assert ex1.__dict__["_decoder_recurrent_state"] is rec1
    assert rec1.reset_calls == 0
    assert "sdpa::t1" in ex1._op_uid_interceptors
    assert ex2.__dict__[KV_MEMO][("k",)] is c_memo
    assert ex2.__dict__["_recurrent_state"] is rec2
    assert rec2.reset_calls == 0

    # End of request clears KV_TAKEN -> subsequent release frees both caches and recurrent states
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex1.__dict__ and KV_TAKEN not in ex2.__dict__
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 480 * _MB
    assert "_decoder_kv_interceptor" not in ex1.__dict__
    assert "_decoder_recurrent_state" not in ex1.__dict__
    assert not ex2.__dict__[KV_MEMO]
    assert "_recurrent_state" not in ex2.__dict__
    assert rec1.reset_calls == 1 and rec2.reset_calls == 1


# =============================================================================
# 4. drop_op_uid_interceptors propagation to _op_uid_drop_followers & strategies
# =============================================================================


def test_drop_op_uid_interceptors_propagates_to_followers_and_preserves_planned():
    base = _bare_graph_executor()
    piece = _bare_graph_executor()
    piece_dropped_triton = []
    piece._drop_triton_sequence = lambda: (piece_dropped_triton.append(True), setattr(piece, "_triton_seq", None))
    piece_cseq = _DummyCompiledSeq()
    piece_tseq = _DummyTritonSeq()
    piece._compiled_seq = piece_cseq
    piece._triton_seq = piece_tseq

    base.follow_interceptor_registrations(
        "layer_streaming:dec",
        op_uid=lambda interceptors, groups=(), planned=(): piece.register_op_uid_interceptors(
            interceptors, groups=groups, planned=planned,
        ),
        op_uid_drop=lambda op_uids: piece.drop_op_uid_interceptors(op_uids),
    )

    base.register_op_uid_interceptors({"conv::1": lambda: "tile"}, planned=("conv::1",))
    base.register_op_uid_interceptors({"sdpa::1": lambda: "kv", "arange::1": lambda: "pos"})
    piece._pending_triton_uid_interceptors["sdpa::1"] = piece._op_uid_interceptors["sdpa::1"]
    piece._pending_triton_uid_interceptors["conv::1"] = piece._op_uid_interceptors["conv::1"]
    piece._interceptors_dirty = False

    n = base.drop_op_uid_interceptors(["sdpa::1", "arange::1", "conv::1"])
    assert n == 2
    assert set(piece._op_uid_interceptors.keys()) == {"conv::1"}
    assert set(piece._pending_triton_uid_interceptors.keys()) == {"conv::1"}
    assert piece._op_uid_planned == {"conv::1"}
    assert piece._compiled_seq is None
    assert piece_cseq.dropped_weights == [True]
    assert piece._interceptors_dirty is True
    assert piece._triton_seq is None
    assert piece_dropped_triton == [True]

    # Follower-only op_uid is still notified even if base no longer holds it
    seen_drops = []
    base.follow_interceptor_registrations("layer_streaming:dec", op_uid_drop=lambda uids: seen_drops.append(list(uids)))
    assert base.drop_op_uid_interceptors(["sdpa::99", "conv::1"]) == 0
    assert seen_drops == [["sdpa::99"]]


def test_layer_streaming_triton_forwards_drop_op_uid_interceptors_to_pieces_and_chunked_piece():
    from neurobrix.triton.strategies.chunked_piece import ChunkedPiece
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    base = _bare_graph_executor("cuda:0")
    p0 = _bare_graph_executor("cuda:0")
    p0._dag = {"execution_order": ["conv::plan", "sdpa::0"]}
    p1 = _bare_graph_executor("cuda:0")
    p1._dag = {"execution_order": ["sdpa::1"]}

    holder = _bare_graph_executor("cuda:0")
    holder._dag = {"execution_order": ["in::0", "out::0"]}
    cp = object.__new__(ChunkedPiece)
    cp._axis = SimpleNamespace(order=["in::0", "out::0"])
    cp._first = 0
    cp._last = 0
    cp._chunk = {"first_op": "in::0", "last_op": "in::0"}
    cp._sym = "T"
    cp._holder = holder

    LayerStreamingStrategy._forward_operation_split("dec", base, [p0, p1, cp])
    base.register_op_uid_interceptors({"conv::plan": lambda: "tile"}, planned=("conv::plan",))
    base.register_op_uid_interceptors({"sdpa::0": lambda: "kv0", "sdpa::1": lambda: "kv1", "out::0": lambda: "kv2"})
    assert set(p0._op_uid_interceptors.keys()) == {"conv::plan", "sdpa::0"}
    assert set(p1._op_uid_interceptors.keys()) == {"sdpa::1"}
    assert set(holder._op_uid_interceptors.keys()) == {"out::0"}

    base.drop_op_uid_interceptors(["conv::plan", "sdpa::0", "sdpa::1", "in::0", "out::0"])
    assert set(p0._op_uid_interceptors.keys()) == {"conv::plan"}
    assert not p1._op_uid_interceptors
    assert not holder._op_uid_interceptors


def test_layer_streaming_pytorch_forwards_drop_op_uid_interceptors_to_pieces_and_chunked_piece():
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    base = _bare_graph_executor("cpu")
    p0 = _bare_graph_executor("cpu")
    p0._dag = {"execution_order": ["conv::plan", "sdpa::0"]}
    p1 = _bare_graph_executor("cpu")
    p1._dag = {"execution_order": ["sdpa::1"]}

    holder = _bare_graph_executor("cpu")
    holder._dag = {"execution_order": ["in::0", "out::0"]}
    cp = object.__new__(ChunkedPiece)
    cp._axis = SimpleNamespace(order=["in::0", "out::0"])
    cp._first = 0
    cp._last = 0
    cp._chunk = {"first_op": "in::0", "last_op": "in::0"}
    cp._sym = "T"
    cp._holder = holder

    LayerStreamingStrategy._forward_operation_split("dec", base, [p0, p1, cp])
    base.register_op_uid_interceptors({"conv::plan": lambda: "tile"}, planned=("conv::plan",))
    base.register_op_uid_interceptors({"sdpa::0": lambda: "kv0", "sdpa::1": lambda: "kv1", "out::0": lambda: "kv2"})
    assert set(p0._op_uid_interceptors.keys()) == {"conv::plan", "sdpa::0"}
    assert set(p1._op_uid_interceptors.keys()) == {"sdpa::1"}
    assert set(holder._op_uid_interceptors.keys()) == {"out::0"}

    base.drop_op_uid_interceptors(["conv::plan", "sdpa::0", "sdpa::1", "in::0", "out::0"])
    assert set(p0._op_uid_interceptors.keys()) == {"conv::plan"}
    assert not p1._op_uid_interceptors
    assert not holder._op_uid_interceptors


# =============================================================================
# 5. Four KV_TAKEN mutant killers from QA #3998 (real openers, memo, served bind)
# =============================================================================


@pytest.mark.usefixtures("branch_side")
def test_triton_real_open_decoder_cache_marks_and_releases_kv_taken(monkeypatch):
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.flow.decoder_cache import open_decoder_cache
    from tests.unit.flow import test_every_decoding_flow_opens_the_one_cache as one

    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    monkeypatch.setattr(tr_ex_mod, "_release_device_memory", lambda *a, **k: None)

    ex = _live_decoder_executor()
    ctx = one._ctx(ex)
    ctx.mode = "triton"

    itc = open_decoder_cache(ctx, "dec", 64)
    assert itc is not None and ex.__dict__[KV_TAKEN] is itc

    rt = object.__new__(tr_ex_mod.RuntimeExecutor)
    rt.executors = {"dec": ex}
    rt.mode = "triton"
    rt._get_primary_device = lambda: "cpu"
    rt._disarm_user_lora = lambda: None

    n = len(ex._op_uid_interceptors)
    assert n > 0
    rt.release_kept_kv_caches()
    assert ex._decoder_kv_interceptor is itc and len(ex._op_uid_interceptors) == n

    # Concurrent request still active (alone=False): KV_TAKEN stays set
    rt._end_of_request(SimpleNamespace(alone=lambda: False))
    assert ex.__dict__[KV_TAKEN] is itc

    # Last request ends (alone=True): KV_TAKEN cleared, cache & op_uids released, next open rebuilds cleanly
    rt._end_of_request(SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__
    rt.release_kept_kv_caches()
    assert "_decoder_kv_interceptor" not in ex.__dict__ and not ex._op_uid_interceptors
    itc2 = open_decoder_cache(ctx, "dec", 64)
    assert itc2 is not None and itc2 is not itc and len(ex._op_uid_interceptors) == n


@pytest.mark.usefixtures("branch_side")
def test_triton_stateless_autoregressive_marks_kv_taken_and_spares_live_memo(monkeypatch):
    from nbxtensor import device as nbx_device, memory as nbx_memory
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.triton import replay as triton_replay
    from neurobrix.triton.core.runtime import executor as tr_ex_mod
    from neurobrix.triton.core.runtime.executor import KV_MEMO, RuntimeExecutor
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    monkeypatch.setattr(tr_ex_mod, "_release_device_memory", lambda *a, **k: None)
    monkeypatch.setattr(triton_replay, "drop_plans_by_contribution", lambda pred: None)
    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: 64 * _MB)
    monkeypatch.setattr(
        nbx_device.device_files(),
        "in_force",
        lambda: {"_vendor": "nvidia", "_profile": "volta"},
    )

    ex = _bare_graph_executor("cpu")
    kv_plan = SimpleNamespace(
        num_layers=2,
        num_kv_heads=2,
        k_head_dim=8,
        v_head_dim=8,
        max_cache_len=64,
        dtype="float16",
        initial_cache_len=16,
        max_context=64,
        memory_bytes=64 * _MB,
        prefill_chunk=None,
    )
    handler = object.__new__(TritonAutoregressiveHandler)
    handler.ctx = SimpleNamespace(
        scope=SimpleNamespace(alone=lambda: True),
        kv_tier=None,
        plan=SimpleNamespace(kv_cache_plan=kv_plan),
        pkg=SimpleNamespace(defaults={}, topology={}),
        variable_resolver=SimpleNamespace(resolved={}),
        executors={"lm": ex},
    )

    kv_cache = handler._get_or_create_kv_cache(ex, {}, "none", None, decode_budget=16)
    assert kv_cache is not None
    assert kv_cache.holder is None
    assert ex.__dict__.get(KV_TAKEN) is kv_cache
    assert kv_cache in ex.__dict__[KV_MEMO].values()

    rt = object.__new__(RuntimeExecutor)
    rt.mode = "triton"
    rt.executors = {"lm": ex}
    rt._get_primary_device = lambda: "cpu"
    rt._disarm_user_lora = lambda: None

    # Live stateless request: KV_TAKEN protects KV_MEMO entry from release_kept_kv_caches
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert kv_cache in ex.__dict__[KV_MEMO].values()

    # After request ends, KV_TAKEN is cleared and release_kept_kv_caches frees the memo entry
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0  # unprefilled real PagedKVCache has no allocated pools
    assert not ex.__dict__[KV_MEMO]


def test_pytorch_stateless_kv_memo_taken_guard_protects_live_cache(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.module.cache import factory as cache_factory
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO, RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    c, pool_bytes = _make_torch_cache(holder=None)
    wrapper = _TorchWrapperStub(c)
    wrapper.reset_for_new_sequence = lambda: None

    ex = _bare_graph_executor("cpu")
    handler = object.__new__(AutoregressiveHandler)
    handler.ctx = SimpleNamespace(scope=SimpleNamespace(alone=lambda: True), kv_tier=None)

    monkeypatch.setattr(cache_factory.StateCacheFactory, "config", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(cache_factory.StateCacheFactory, "create", staticmethod(lambda *a, **kw: wrapper))
    monkeypatch.setattr("dataclasses.astuple", lambda x: ("k",))

    got = handler._acquire_kv_wrapper(ex, None, None, {}, "cpu", None, None)
    assert got is wrapper
    assert ex.__dict__[KV_MEMO][("k",)] is wrapper
    assert ex.__dict__.get(KV_TAKEN) is wrapper

    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"lm": ex}
    rt._disarm_user_lora = lambda: None

    # Live stateless request: KV_MEMO wrapper is protected by `wrapper is taken`
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert c.k_pools

    # After request ends, KV_TAKEN is cleared and KV_MEMO wrapper is released
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__
    assert RuntimeExecutor.release_kept_kv_caches(rt) == pool_bytes
    assert not c.k_pools


def test_pytorch_bind_served_wrapper_sets_kv_taken_until_end_of_request(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.module.cache import factory as cache_factory
    from neurobrix.pytorch.core.runtime import executor as pt_ex_mod
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO, RuntimeExecutor

    monkeypatch.setattr(pt_ex_mod, "_release_device_memory", lambda d: None)

    c, pool_bytes = _make_torch_cache(holder=None)
    promoted = _TorchWrapperStub(c)
    promoted.reset_for_new_sequence = lambda: None

    ex = _bare_graph_executor("cpu")
    ex.__dict__[KV_MEMO] = {("k",): promoted}

    handler = object.__new__(AutoregressiveHandler)
    handler.ctx = SimpleNamespace(
        scope=SimpleNamespace(alone=lambda: True),
        kv_tier=None,
        plan=SimpleNamespace(kv_cache_plan=None),
    )

    monkeypatch.setattr(cache_factory.StateCacheFactory, "config", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr("dataclasses.astuple", lambda x: ("k",))

    # Promote from KV_MEMO into _kv_served_wrapper via real _bind_served_wrapper (holder still None)
    got = handler._acquire_kv_wrapper(ex, object(), None, {}, "cpu", None, None)
    assert got is promoted
    assert ex.__dict__["_kv_served_wrapper"] is promoted
    assert promoted.cache.holder is None
    assert ex.__dict__.get(KV_TAKEN) is promoted

    rt = object.__new__(RuntimeExecutor)
    rt.executors = {"lm": ex}
    rt._disarm_user_lora = lambda: None

    # Before kv_session.bind sets holder, _bind_served_wrapper's KV_TAKEN protects _kv_served_wrapper
    assert RuntimeExecutor.release_kept_kv_caches(rt) == 0
    assert ex.__dict__["_kv_served_wrapper"] is promoted
    assert c.k_pools

    # After request ends, KV_TAKEN is cleared and unheld _kv_served_wrapper is released
    RuntimeExecutor._end_of_request(rt, SimpleNamespace(alone=lambda: True))
    assert KV_TAKEN not in ex.__dict__
    assert RuntimeExecutor.release_kept_kv_caches(rt) == pool_bytes
    assert "_kv_served_wrapper" not in ex.__dict__
    assert not c.k_pools
