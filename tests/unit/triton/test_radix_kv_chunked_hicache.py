"""Unit tests for Triton PR 2: L3PageStore, native PagedKVCache kv_quant wiring, and chunked prefill."""
from __future__ import annotations

import logging
import os as _os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor
from nbxtensor.dtype import DType
from nbxtensor.memory.paged_kv import PagedKVCache
from neurobrix.triton.kv_cache import TritonAttentionInterceptor
from neurobrix.triton.kv_host_tier import L3PageStore
from neurobrix.triton.session import TritonLMSession


def test_l3_page_store_put_has_get_mismatch_isolation_and_close(tmp_path: Path, monkeypatch):
    root = tmp_path / "l3"
    store_a = L3PageStore(root)
    store_b = L3PageStore(root)
    assert store_a.root_dir != store_b.root_dir

    arr = np.arange(24, dtype=np.uint8)
    store_a.put((1, 2, 3), arr)
    assert store_a.has((1, 2, 3)) is True
    assert store_b.has((1, 2, 3)) is False
    assert store_b.get((1, 2, 3), 24) is None

    got = store_a.get((1, 2, 3), 24)
    assert got is not None and got.shape == (24,) and got.dtype == np.uint8
    np.testing.assert_array_equal(got, arr)

    # Overwrite same prefix with same-sized B and verify short-lived ShardMaps returns B
    arr_b = (arr + 1).astype(np.uint8)
    store_a.put((1, 2, 3), arr_b)
    got_b = store_a.get((1, 2, 3), 24)
    assert got_b is not None
    np.testing.assert_array_equal(got_b, arr_b)
    assert len(list(Path(store_a.root_dir).glob("*.kvpage"))) == 1

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        store_a.get((1, 2, 3), 16)

    # Temp file cleanup on failed write
    monkeypatch.setattr("neurobrix.triton.kv_host_tier.advise_no_cache", lambda _fd: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        store_a.put((9, 9, 9), arr)
    assert not list(Path(store_a.root_dir).glob("*.tmp"))

    # Verify close() retains failed unlink entries for retry and raises after attempting remaining files
    real_os_unlink = _os.unlink
    fail_once = {"done": False}

    def _flaky_unlink(path):
        if not fail_once["done"]:
            fail_once["done"] = True
            raise OSError("unlink busy")
        return real_os_unlink(path)

    monkeypatch.setattr(_os, "unlink", _flaky_unlink)
    with pytest.raises(OSError, match="unlink busy"):
        store_a.close()
    assert store_a.has((1, 2, 3)) is True
    monkeypatch.setattr(_os, "unlink", real_os_unlink)

    store_a.close()
    store_b.close()
    assert store_a.has((1, 2, 3)) is False


def test_native_paged_kv_quant_modes_and_refusals():
    c_none = PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant="none")
    c_int8 = PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant="int8")
    c_int4 = PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant="int4_asymmetric")
    c_fp8 = PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant="fp8")
    assert (c_none.kv_quant, c_int8.kv_quant, c_int4.kv_quant, c_fp8.kv_quant) == ("none", "int8", "int4_asymmetric", "fp8")

    for bad in ("int2", "2-bit"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant=bad)

    interceptor = TritonAttentionInterceptor(SimpleNamespace(num_kv_heads=4, dtype=DType.float16), num_heads=8)
    assert interceptor.cache.num_kv_heads == 4


def test_triton_session_chunked_prefill_routes_start_zero_and_refuses_missing_cache_or_ids():
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), None, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 64, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 16, 40) == 16
    assert TritonLMSession._resolve_prefill_chunk(None, None, 0) is None
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        TritonLMSession._resolve_prefill_chunk(None, None, 32)

    sess = object.__new__(TritonLMSession)
    sess.chunked_prefill_tokens = 40
    sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
    called = []
    sess._prefill_chunks = lambda ids, bs, start, chunk, embeds: called.append((ids, bs, start, chunk)) or "CHUNKED"
    input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        sess.prefill(input_ids, batch_size=1, start=0, chunk=None, ids=None)
    out = sess.prefill(input_ids, batch_size=1, start=0, chunk=None, ids=list(range(40)))
    assert out == "CHUNKED"
    assert called == [(list(range(40)), 1, 0, 32)]


def test_flow_context_kv_quant_and_chunked_prefill_log_gating(caplog):
    from neurobrix.triton.strategies.base import StrategyContext

    assert StrategyContext.__dataclass_fields__["kv_quant"].default == "none"
    assert StrategyContext.__dataclass_fields__["chunked_prefill_tokens"].default == 0

    with caplog.at_level(logging.INFO):
        sess = object.__new__(TritonLMSession)
        sess.chunked_prefill_tokens = 32
        sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
        sess._prefill_chunks = lambda ids, bs, start, chunk, embeds: "CHUNKED"
        input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
        assert sess.prefill(input_ids, batch_size=1, ids=list(range(40))) == "CHUNKED"
    assert "[ChunkedPrefill] active: chunk_tokens=32 prompt_len=40 start=0" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        sess2 = object.__new__(TritonLMSession)
        sess2.chunked_prefill_tokens = 0
        sess2.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
        sess2._prefill_chunks = lambda ids, bs, start, chunk, embeds: "CHUNKED"
        input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
        assert sess2.prefill(input_ids, batch_size=1, chunk=16, ids=list(range(40))) == "CHUNKED"
    assert "[ChunkedPrefill] active" not in caplog.text


def test_runtime_executor_and_autoregressive_wiring_kills_mutants(monkeypatch):
    from neurobrix.core.runtime.loader import RuntimePackage
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    from neurobrix.triton.flow import autoregressive as ar_mod

    # M1: RuntimeExecutor forwards kv_quant & chunked_prefill_tokens into FlowContext and StrategyContext
    assert RuntimeExecutor.kv_quant == "none"
    assert RuntimeExecutor.chunked_prefill_tokens == 0
    ex = object.__new__(RuntimeExecutor)
    ex.kv_quant = "int8"
    ex.chunked_prefill_tokens = 96
    ex.pkg = RuntimePackage(None, None, manifest={}, topology={"flow": {"type": "autoregressive"}}, variables={}, defaults={})
    ex.plan = SimpleNamespace(kv_cache_plan=None, residency_plan=None, memory_plan=None)
    ex.mode = "triton"
    ex.variable_resolver = SimpleNamespace(resolve=lambda *a, **k: {}, resolved={})
    ex.executor = SimpleNamespace()
    ex._is_setup = True
    ex.seed = 0
    ex._dag = None
    ex._connections_index = {}
    ex._loop_id = None
    ex._nbx_path_str = ""
    ex._container_id = "/stand-in/container"   # the container identity a real load reads (`_container_identity`)
    ex._persistent_mode = False
    ex._binned_request = None
    ex.kv_tier = None
    ex.keep_host_tier = False
    ex._strategy_name = "single_gpu"
    ex._get_primary_device = lambda: 0
    ex._prepare_defaults = lambda _i: {}
    ex._init_variable_resolver = lambda *a, **k: None
    ex._set_runtime_resolution_on_executors = lambda *a, **k: None
    ex._init_helpers = lambda: None
    ex._init_kv_session = lambda: None
    ex._input_resolver = None
    ex._tensor_synthesizer = None
    ex._output_extractor = None
    ex._cfg_handler = None
    ex._seed = 0
    ex.executors = {}
    ex.modules = {}
    ex._executors = {}
    ex._kv_session = None
    ex.strategy = SimpleNamespace(end_request=lambda: None, cleanup=lambda: None, on_request_end=lambda: None)
    ex._resolve_flow_type = lambda *a, **k: "autoregressive"
    captured = {}

    class _FakeHandler:
        def __init__(self, ctx):
            captured["flow_ctx"] = ctx

        def execute(self):
            return "OK"

    ex._create_flow_handler = lambda _ft, ctx: _FakeHandler(ctx)
    assert ex.execute({}) == "OK"
    assert captured["flow_ctx"].kv_quant == "int8"
    assert captured["flow_ctx"].chunked_prefill_tokens == 96

    import neurobrix.triton.core.runtime.executor as ex_mod
    orig_names = ex_mod._branch_door.names
    monkeypatch.setattr(
        ex_mod._branch_door, "names",
        lambda pkg, sub, *n: [lambda _name, sctx: captured.setdefault("strategy_ctx", sctx)] if n == ("get_strategy",) else orig_names(pkg, sub, *n),
    )
    ex._init_strategy()
    assert captured["strategy_ctx"].kv_quant == "int8"
    assert captured["strategy_ctx"].chunked_prefill_tokens == 96

    # M2: TritonAutoregressiveHandler._setup_kv_interceptor forwards kv_params["kv_quant"] & refuses recompute
    h_recomp = object.__new__(ar_mod.TritonAutoregressiveHandler)
    h_recomp.ctx = SimpleNamespace(kv_quant="int8", mode="triton", kv_session=None)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        h_recomp._setup_kv_interceptor(SimpleNamespace(), {}, 8, True, False, set(), None)

    seen_kv_params = {}

    def _fake_paged_kv_cache(kv_params, *_a, **_kw):
        seen_kv_params.update(kv_params)
        return SimpleNamespace(num_layers=1, num_kv_heads=2, dtype=DType.float16, kv_quant=kv_params["kv_quant"], holder=None, clear=lambda: None)

    monkeypatch.setattr(ar_mod, "paged_kv_cache", _fake_paged_kv_cache)
    monkeypatch.setattr(ar_mod, "max_tokens_of", lambda *a, **k: 16)
    monkeypatch.setattr(ar_mod, "session_kv_params", lambda *a, **k: {"num_layers": 1, "num_kv_heads": 2, "k_head_dim": 64, "v_head_dim": 64, "max_cache_len": 128, "dtype": DType.float16})
    h_ok = object.__new__(ar_mod.TritonAutoregressiveHandler)
    h_ok.ctx = SimpleNamespace(kv_quant="int4_asymmetric", mode="triton", kv_session=None, kv_tier=None, scope=None, plan=None, pkg=SimpleNamespace(defaults={}, topology={}), variable_resolver=SimpleNamespace(resolved={}))
    fake_exec = SimpleNamespace(vendor=None, arch=None, register_triton_interceptors=lambda _i: None)
    h_ok._setup_kv_interceptor(fake_exec, {"max_position_embeddings": 128}, 8, True, True, {"aten::scaled_dot_product_attention"}, None)
    assert seen_kv_params["kv_quant"] == "int4_asymmetric"

    # M3: TritonAutoregressiveHandler._finalize_session forwards chunked_prefill_tokens to TritonLMSession
    import neurobrix.triton.recurrent_state as rec_mod
    monkeypatch.setattr(rec_mod, "attach_triton_recurrent_state", lambda *a, **k: None)
    monkeypatch.setattr(ar_mod, "TritonLMSession", lambda **kw: SimpleNamespace(**kw))
    h_ok.ctx.chunked_prefill_tokens = 128
    sess_out = h_ok._finalize_session(fake_exec, {}, None, None, 64, {}, False, True, 0, 2, [], lambda *a: None, "", None)
    assert sess_out.chunked_prefill_tokens == 128
