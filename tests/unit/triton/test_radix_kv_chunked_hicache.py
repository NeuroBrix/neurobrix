"""Unit tests for Triton PR 2: L3PageStore, native PagedKVCache kv_quant wiring, and chunked prefill."""
from __future__ import annotations

import logging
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
    # Overwrite same prefix with same-sized B and verify ShardMaps does not serve stale A
    arr_b = (arr + 1).astype(np.uint8)
    store_a.put((1, 2, 3), arr_b)
    got_b = store_a.get((1, 2, 3), 24)
    assert got_b is not None
    np.testing.assert_array_equal(got_b, arr_b)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        store_a.get((1, 2, 3), 16)

    # Temp file cleanup on failed write
    monkeypatch.setattr("neurobrix.triton.kv_host_tier.advise_no_cache", lambda _fd: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        store_a.put((9, 9, 9), arr)
    assert not list(Path(store_a.root_dir).glob("*.tmp"))

    # Verify close() retains failed unlink entries for retry and raises after attempting remaining files
    import os as _os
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
    assert (c_none.kv_quant, c_int8.kv_quant, c_int4.kv_quant) == ("none", "int8", "int4_asymmetric")

    for bad in ("int2", "2-bit", "fp8"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            PagedKVCache(1, 4, 64, 64, 128, DType.float16, 16, False, kv_quant=bad)

    interceptor = TritonAttentionInterceptor(SimpleNamespace(num_kv_heads=4, dtype=DType.float16), num_heads=8)
    assert interceptor.cache.num_kv_heads == 4


def test_triton_session_chunked_prefill_routes_start_zero_and_refuses_missing_cache():
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), None, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 64, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 16, 40) == 16
    assert TritonLMSession._resolve_prefill_chunk(None, None, 0) is None
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        TritonLMSession._resolve_prefill_chunk(None, None, 32)

    sess = object.__new__(TritonLMSession)
    sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
    called = []
    sess._prefill_chunks = lambda ids, bs, start, chunk: called.append((ids, bs, start, chunk)) or "CHUNKED"
    input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
    out = sess.prefill(input_ids, batch_size=1, start=0, chunk=None, ids=None, chunked_prefill_tokens=40)
    assert out == "CHUNKED"
    assert called == [(list(range(40)), 1, 0, 32)]


def test_triton_session_uses_init_chunked_prefill_tokens_and_executor_defaults():
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    assert RuntimeExecutor.kv_quant == "none"
    assert RuntimeExecutor.chunked_prefill_tokens == 0

    sess = object.__new__(TritonLMSession)
    sess.chunked_prefill_tokens = 40
    sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
    called = []
    sess._prefill_chunks = lambda ids, bs, start, chunk: called.append((ids, bs, start, chunk)) or "CHUNKED"
    input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
    out = sess.prefill(input_ids, batch_size=1, start=0, chunk=None, ids=None)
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
        sess._prefill_chunks = lambda ids, bs, start, chunk: "CHUNKED"
        input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
        assert sess.prefill(input_ids, batch_size=1) == "CHUNKED"
    assert "[ChunkedPrefill] active: chunk_tokens=32 prompt_len=40 start=0" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        sess2 = object.__new__(TritonLMSession)
        sess2.chunked_prefill_tokens = 0
        sess2.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
        sess2._prefill_chunks = lambda ids, bs, start, chunk: "CHUNKED"
        input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
        assert sess2.prefill(input_ids, batch_size=1, chunk=16) == "CHUNKED"
    assert "[ChunkedPrefill] active" not in caplog.text
