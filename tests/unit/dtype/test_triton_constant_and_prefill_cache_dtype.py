"""Regression tests for Triton constant conversion and prefill KV cache dtype alignment (#1963)."""
from __future__ import annotations

from types import SimpleNamespace
import sys
import pytest


def test_triton_convert_constant_matches_compiled_constant_dtype():
    nbx_dtype_mod = pytest.importorskip("nbxtensor.dtype.nbx_dtype")
    NBXDtype = nbx_dtype_mod.NBXDtype
    from neurobrix.triton.dtype import TritonDTypeEngine

    class _FakeTensor:
        def __init__(self, dt):
            self.nbx_dtype = dt

        def to(self, target):
            return _FakeTensor(target)

    # graph_dtype=float32, compute_dtype=float16 -> float32 constant converts to float16
    eng = TritonDTypeEngine(NBXDtype.float16, graph_dtype="float32", stores_fp64=False)
    out = eng.convert_constant(_FakeTensor(NBXDtype.float32))
    assert out.nbx_dtype == NBXDtype.float16

    # graph_dtype=float16, compute_dtype=float16 -> float32 constant (e.g. inv_freq) is preserved
    eng_half_graph = TritonDTypeEngine(NBXDtype.float16, graph_dtype="float16", stores_fp64=False)
    kept = eng_half_graph.convert_constant(_FakeTensor(NBXDtype.float32))
    assert kept.nbx_dtype == NBXDtype.float32


def test_triton_prefill_sdpa_aligns_qkv_to_cache_dtype(monkeypatch):
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    class _FakeTensor:
        def __init__(self, dt, shape=(1, 4, 8, 64)):
            self._dtype = dt
            self.shape = shape

        def to(self, dt):
            return _FakeTensor(dt, self.shape)

        def contiguous(self):
            return self

    seen = {}

    def _fake_sdpa(q, k, v, **kwargs):
        seen["dtypes"] = (q._dtype, k._dtype, v._dtype)
        return q

    class _FakeCache:
        num_kv_heads = 4
        dtype = "fp16"

        def prefill(self, layer_idx, k, v):
            seen["prefill"] = (layer_idx, k._dtype, v._dtype)

    monkeypatch.setitem(
        sys.modules,
        "nbxtensor.ops.attention_wrappers",
        SimpleNamespace(scaled_dot_product_attention_wrapper=_fake_sdpa),
    )
    monkeypatch.setitem(
        sys.modules,
        "nbxtensor.memory.paged_kv",
        SimpleNamespace(keys_seq_major=lambda q, k, pre: k, one_head_per_group=lambda x, h, g: x),
    )

    interceptor = TritonAttentionInterceptor(_FakeCache(), num_heads=4)
    q = _FakeTensor("fp32")
    k = _FakeTensor("fp32")
    v = _FakeTensor("fp32")
    out = interceptor.intercept(q, k, v, layer_idx=0)
    assert seen["dtypes"] == ("fp16", "fp16", "fp16")
    assert out._dtype == "fp16"
