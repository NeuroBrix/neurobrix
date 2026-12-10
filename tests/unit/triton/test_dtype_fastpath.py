"""Unit tests for TritonDtypeEngine hot-path fast paths."""

from unittest.mock import patch

import pytest

from nbxtensor import DType
from neurobrix.triton import dtype as triton_dtype


class _SpyTensor:
    """Minimal duck-typed tensor to count .to() and .contiguous() calls."""

    def __init__(self, dt: DType, contiguous: bool = True, name: str = "t"):
        self.nbx_dtype = dt
        self.dtype = dt
        self._contiguous = contiguous
        self.name = name
        self.to_calls = []
        self.contiguous_calls = 0

    def is_floating_point(self) -> bool:
        return self.nbx_dtype in (DType.float16, DType.bfloat16, DType.float32, DType.float64)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self):
        self.contiguous_calls += 1
        return _SpyTensor(self.nbx_dtype, contiguous=True, name=f"{self.name}.contig")

    def to(self, dt: DType):
        self.to_calls.append(dt)
        return _SpyTensor(dt, contiguous=True, name=f"{self.name}.to({dt.name})")


def test_dtype_cast_args_fp32_no_redundant_contiguous():
    fp16 = _SpyTensor(DType.float16, contiguous=False, name="fp16")
    fp32_c = _SpyTensor(DType.float32, contiguous=True, name="fp32_c")
    fp32_nc = _SpyTensor(DType.float32, contiguous=False, name="fp32_nc")

    out_fp16, out_c, out_nc = triton_dtype._cast_args_fp32((fp16, fp32_c, fp32_nc))
    assert fp16.to_calls == [DType.float32]
    assert out_fp16.contiguous_calls == 0
    assert fp16.contiguous_calls == 0
    assert out_c is fp32_c
    assert fp32_c.contiguous_calls == 0
    assert fp32_nc.contiguous_calls == 1
    assert out_nc.is_contiguous()


def test_dtype_wrap_complex_output_floor_preserves_fp64():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.float16, graph_dtype="float16", stores_fp64=False
    )
    fp16 = _SpyTensor(DType.float16, name="fp16")
    fp64 = _SpyTensor(DType.float64, contiguous=True, name="fp64")

    received = []
    wrapped = eng._wrap_complex_output(lambda *a: received.append(a) or a)
    wrapped(fp16, fp64)
    assert len(received) == 1
    assert received[0][0].nbx_dtype == DType.float32
    assert received[0][0].contiguous_calls == 0
    assert received[0][1] is fp64
    assert fp64.to_calls == []


def test_dtype_wrap_fp32_internal_hoists_amp_decision_for_bf16_only():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.bfloat16, graph_dtype="bfloat16", stores_fp64=False
    )
    fp16 = _SpyTensor(DType.float16, name="fp16")

    with patch.object(triton_dtype, "amp_fp32_output_dtype", wraps=triton_dtype.amp_fp32_output_dtype) as spy_amp:
        wrapped = eng._wrap_fp32_internal_compute_dtype_output(lambda x: x, force_cast_back=False)
        calls_at_wrap = spy_amp.call_count
        assert calls_at_wrap >= 1
        for _ in range(5):
            wrapped(fp16)
        assert spy_amp.call_count == calls_at_wrap

    # fp16 with unstated graph_dtype must not call amp_fp32_output_dtype at wrap time
    eng_fp16 = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.float16, graph_dtype=None, stores_fp64=False
    )
    with patch.object(triton_dtype, "amp_fp32_output_dtype") as spy_amp_fp16:
        eng_fp16._wrap_fp32_internal_compute_dtype_output(lambda x: x, force_cast_back=False)
        spy_amp_fp16.assert_not_called()


def test_dtype_lower_precision_and_promote_fast_path():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.bfloat16, graph_dtype="bfloat16", stores_fp64=False
    )
    a = _SpyTensor(DType.bfloat16, name="a")
    b = _SpyTensor(DType.bfloat16, name="b")
    c = _SpyTensor(DType.float32, name="c")

    seen = []
    lower_fn = eng._wrap_lower_precision(lambda *args: seen.append(args) or args[0])
    lower_fn(a)
    lower_fn(a, b)
    assert seen[0][0] is a
    assert seen[1][0] is a and seen[1][1] is b
    assert a.to_calls == [] and b.to_calls == []

    lower_fn(a, c)
    assert c.to_calls == [DType.bfloat16]

    seen.clear()
    promote_fn = eng._wrap_promote(lambda *args: seen.append(args) or args[0])
    promote_fn(a)
    promote_fn(a, b)
    assert seen[0][0] is a
    assert seen[1][0] is a and seen[1][1] is b
    assert a.to_calls == [] and b.to_calls == []

    c2 = _SpyTensor(DType.float32, name="c2")
    promote_fn(a, c2)
    assert a.to_calls == [DType.float32]
    assert c2.to_calls == []
