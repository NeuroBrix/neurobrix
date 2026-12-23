"""Regression tests for Triton constant conversion and prefill KV cache dtype alignment."""
from __future__ import annotations

from types import SimpleNamespace
import sys
import pytest


def test_triton_convert_constant_matches_compiled_constant_dtype():
    nbx_dtype_mod = pytest.importorskip("nbxtensor.dtype.nbx_dtype")
    DType = nbx_dtype_mod.DType
    from neurobrix.triton.dtype import TritonDtypeEngine

    class _FakeTensor:
        def __init__(self, dt):
            self.nbx_dtype = dt
            self.dtype = dt

        def to(self, target):
            return _FakeTensor(target)

    for graph in ("float32", "float16", "bfloat16"):     # a float32 constant (an inv_freq, a window) is a table: kept
        eng = TritonDtypeEngine(DType.float16, graph_dtype=graph, stores_fp64=False)
        assert eng.convert_constant(_FakeTensor(DType.float32)).nbx_dtype == DType.float32

    # a half constant of the graph's dtype follows the compute dtype
    eng = TritonDtypeEngine(DType.float16, graph_dtype="bfloat16", stores_fp64=False)
    assert eng.convert_constant(_FakeTensor(DType.bfloat16)).nbx_dtype == DType.float16


def test_load_constant_triton_uses_compiled_constant_dtype(monkeypatch):
    nbx_dtype_mod = pytest.importorskip("nbxtensor.dtype.nbx_dtype")
    DType = nbx_dtype_mod.DType
    from nbxtensor import Tensor
    import numpy as np
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    class _FakeLoaded:
        def __init__(self, dt):
            self.nbx_dtype = dt
            self.dtype = dt

        def to(self, target):
            return _FakeLoaded(target)

    monkeypatch.setattr(
        Tensor,
        "from_numpy",
        staticmethod(lambda arr, dtype=None, device=None: _FakeLoaded(nbx_dtype_mod.parse_dtype(dtype if dtype is not None else str(arr.dtype)))),
    )

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype, ex.device, ex._weights, ex._component_from = "triton", "float16", "cuda:0", {}, None
    ex._triton_stores_fp64 = lambda: False
    from neurobrix.core.runtime.stored_constants import StoredConstant
    raw_f32 = np.zeros(2, dtype=np.float32).tobytes()
    fetch = lambda _read, _width: StoredConstant(raw=raw_f32, dtype="float32", shape=(2,))

    for graph in ("float32", "float16"):                 # a float32 constant is kept, whatever the graph's dtype
        ex._dag = {"torch_dtype": graph}
        ex._triton_side().load_stored_constant(ex, fetch, graph)
        assert ex._weights[graph].nbx_dtype == DType.float32


def test_triton_prefill_sdpa_aligns_qkv_to_cache_dtype(monkeypatch):
    """The interceptor compares a tensor's dtype through the library's public `nbx_dtype` (25d5ae1d9), so the
    fake tensor carries it, as the library's tensor does."""
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    class _FakeTensor:
        def __init__(self, dt, shape=(1, 4, 8, 64)):
            self._dtype = dt
            self.nbx_dtype = dt
            self.dtype = dt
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

    import nbxtensor.nn.functional as _nf
    monkeypatch.setattr(_nf, "scaled_dot_product_attention", _fake_sdpa)
    import nbxtensor.memory as _memory            # the door the interceptor reads both names at
    monkeypatch.setattr(_memory, "keys_seq_major", lambda q, k, pre: k)
    monkeypatch.setattr(_memory, "one_head_per_group", lambda x, h, g: x)

    interceptor = TritonAttentionInterceptor(_FakeCache(), num_heads=4)
    q = _FakeTensor("fp32")
    k = _FakeTensor("fp32")
    v = _FakeTensor("fp32")
    out = interceptor.intercept(q, k, v, layer_idx=0)
    assert seen["dtypes"] == ("fp16", "fp16", "fp16")
    assert out._dtype == "fp16"


@pytest.mark.parametrize("built,graph,bound", [
    ("float32", "bfloat16", "float32"), ("float64", "bfloat16", "float64"), ("float64", None, "float64"),   # a table
    ("bfloat16", "bfloat16", "float16"), ("float16", "bfloat16", "float16"),
    ("bfloat16", None, "float16"),                           # a graph that states no dtype: any half one is a weight's
    ("bfloat16", "float32", "bfloat16"),                     # the vendor's own choice, beside an fp32 graph
    ("int64", None, "int64"), ("bool", "bfloat16", "bool")])
def test_a_constant_is_bound_at_the_width_its_role_gives_it(built, graph, bound):
    from neurobrix.core.dtype.config import compiled_constant_dtype
    assert compiled_constant_dtype(built, "float16", graph) == bound
