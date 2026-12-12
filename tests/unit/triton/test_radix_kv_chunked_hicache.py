"""Unit tests for Triton PR 2: L3PageStore, on-device KVQuantAdapter, TritonAttentionInterceptor, and chunked prefill."""
from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor
from neurobrix.triton.flow.kv_quant import KVQuantAdapter
from neurobrix.triton.kv_cache import TritonAttentionInterceptor
from neurobrix.triton.kv_host_tier import L3PageStore
from neurobrix.triton.session import TritonLMSession


def test_l3_page_store_put_has_get_mismatch_and_close(tmp_path: Path):
    store = L3PageStore(tmp_path / "l3")
    arr = np.arange(24, dtype=np.uint8)
    store.put((1, 2, 3), arr)
    assert store.has((1, 2, 3)) is True
    assert store.has((4, 5, 6)) is False
    got = store.get((1, 2, 3), 24)
    assert got is not None and got.shape == (24,) and got.dtype == np.uint8
    np.testing.assert_array_equal(got, arr)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        store.get((1, 2, 3), 16)
    store.close()
    assert store.has((1, 2, 3)) is False


def test_kv_quant_adapter_has_zero_numpy_calls_and_refuses_2bit():
    src = inspect.getsource(KVQuantAdapter)
    assert ".numpy(" not in src and "np." not in src

    with pytest.raises(ValueError, match="2-bit"):
        KVQuantAdapter("int2")
    with pytest.raises(ValueError, match="2-bit"):
        KVQuantAdapter("2-bit")
    assert KVQuantAdapter("none").mode == "none"
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        KVQuantAdapter("fp8")
    assert KVQuantAdapter("int8").mode == "int8"
    assert KVQuantAdapter("int4_asymmetric").mode == "int4_asymmetric"


def test_kv_quant_adapter_on_device_roundtrip_and_interceptor_wiring(monkeypatch):
    # Verify on-device nbxtensor op flow (monkeypatching nbxtensor elementwise/reduce ops on CPU)
    monkeypatch.setattr(nbxtensor, "abs", lambda t: nbxtensor.from_numpy(np.abs(t.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "amax", lambda t, dim=-1, keepdim=True: nbxtensor.from_numpy(np.amax(t.numpy(), axis=dim, keepdims=keepdim), device="cpu"))
    monkeypatch.setattr(nbxtensor, "clamp", lambda t, min=None, max=None: nbxtensor.from_numpy(np.clip(t.numpy(), min, max), device="cpu"))
    monkeypatch.setattr(nbxtensor, "round", lambda t: nbxtensor.from_numpy(np.rint(t.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "floor", lambda t: nbxtensor.from_numpy(np.floor(t.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "bitwise_and", lambda a, b: nbxtensor.from_numpy(np.bitwise_and(a.numpy(), b.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=-1: nbxtensor.from_numpy(np.concatenate([t.numpy() for t in ts], axis=dim), device="cpu"))
    _np_val = lambda o: o.numpy() if isinstance(o, nbxtensor.Tensor) else o
    monkeypatch.setattr(nbxtensor.Tensor, "__truediv__", lambda self, o: nbxtensor.from_numpy(self.numpy() / _np_val(o), device="cpu"))
    monkeypatch.setattr(nbxtensor.Tensor, "__mul__", lambda self, o: nbxtensor.from_numpy(self.numpy() * _np_val(o), device="cpu"))
    monkeypatch.setattr(nbxtensor.Tensor, "__add__", lambda self, o: nbxtensor.from_numpy(self.numpy() + _np_val(o), device="cpu"))
    monkeypatch.setattr(nbxtensor.Tensor, "__sub__", lambda self, o: nbxtensor.from_numpy(self.numpy() - _np_val(o), device="cpu"))
    monkeypatch.setattr(nbxtensor.Tensor, "__neg__", lambda self: nbxtensor.from_numpy(-self.numpy(), device="cpu"))
    monkeypatch.setattr(nbxtensor.Tensor, "__getitem__", lambda self, idx: nbxtensor.from_numpy(self.numpy()[idx], device="cpu"))

    x_np = np.array([[0.5, -1.0, 2.0, -0.25], [1.25, 0.0, -2.5, 0.75]], dtype=np.float32)
    x = nbxtensor.from_numpy(x_np, device="cpu")
    for mode, atol in (("none", 0.0), ("int8", 0.03), ("int4_asymmetric", 0.25)):
        adapter = KVQuantAdapter(mode)
        rt = adapter.roundtrip(x)
        assert rt.shape == x.shape
        np.testing.assert_allclose(rt.numpy(), x_np, atol=atol)

    # Verify TritonAttentionInterceptor wires _apply_kv_quant
    seen = []
    fake_cache = SimpleNamespace(num_kv_heads=2, dtype=nbxtensor.DType.float16)
    interceptor = TritonAttentionInterceptor(
        fake_cache,
        kv_quant=SimpleNamespace(mode="int8", roundtrip=lambda t: seen.append(t) or t),
    )
    k_out, v_out = interceptor._apply_kv_quant("K", "V")
    assert (k_out, v_out) == ("K", "V") and seen == ["K", "V"]


def test_triton_session_chunked_prefill_routes_start_zero_when_exceeding_eff_chunk():
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), None, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 64, 40) == 32
    assert TritonLMSession._resolve_prefill_chunk(SimpleNamespace(page_tokens=16), 16, 40) == 16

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


def test_flow_context_kv_quant_and_chunked_prefill_integration(caplog):
    import logging
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    from neurobrix.triton.strategies.base import StrategyContext

    assert StrategyContext.__dataclass_fields__["kv_quant"].default == "none"
    assert StrategyContext.__dataclass_fields__["chunked_prefill_tokens"].default == 0

    handler_fp8 = object.__new__(TritonAutoregressiveHandler)
    handler_fp8.ctx = SimpleNamespace(kv_quant="fp8")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        handler_fp8._kv_quant_adapter()

    handler_i8 = object.__new__(TritonAutoregressiveHandler)
    handler_i8.ctx = SimpleNamespace(kv_quant="int8")
    assert handler_i8._kv_quant_adapter().mode == "int8"

    with caplog.at_level(logging.INFO):
        sess = object.__new__(TritonLMSession)
        sess.chunked_prefill_tokens = 32
        sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0))
        sess._prefill_chunks = lambda ids, bs, start, chunk: "CHUNKED"
        input_ids = nbxtensor.from_numpy(np.arange(40, dtype=np.int64).reshape(1, 40), device="cpu")
        assert sess.prefill(input_ids, batch_size=1) == "CHUNKED"
    assert "[ChunkedPrefill] active: chunk_tokens=32 prompt_len=40 start=0" in caplog.text
