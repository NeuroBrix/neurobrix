"""Unit tests for fp16 large-scalar mul overflow guard in both Triton and PyTorch DtypeEngines."""

from nbxtensor import DType
from neurobrix.triton.dtype import TritonDtypeEngine


class _FakeNBXTensor:
    def __init__(self, val: float, nbx_dtype: DType):
        self.val = val
        self.nbx_dtype = nbx_dtype
        self.dtype = nbx_dtype

    def is_floating_point(self) -> bool:
        return self.nbx_dtype in (DType.float16, DType.bfloat16, DType.float32, DType.float64)

    def to(self, dt: DType):
        return _FakeNBXTensor(self.val, dt)


def test_triton_fp16_mul_large_scalar_promotes_to_fp32():
    eng = TritonDtypeEngine(compute_dtype=DType.float16, stores_fp64=True)
    seen = []

    def _raw_mul(a, b):
        seen.append((a, b))
        return a

    wrapped = eng.wrap_op("mul", _raw_mul)
    x = _FakeNBXTensor(2500.0, DType.float16)
    wrapped(x, 33.941125)
    assert seen[-1][0].nbx_dtype == DType.float32

    # Small scalar (<= 1.0) stays fp16
    wrapped(x, 0.125)
    assert seen[-1][0].nbx_dtype == DType.float16

    # Reversed operand order (scalar * tensor) also promotes
    wrapped(33.941125, x)
    assert seen[-1][1].nbx_dtype == DType.float32


def test_triton_bf16_mul_large_scalar_not_promoted():
    eng = TritonDtypeEngine(compute_dtype=DType.bfloat16, stores_fp64=True)
    seen = []

    def _raw_mul(a, b):
        seen.append((a, b))
        return a

    wrapped = eng.wrap_op("mul", _raw_mul)
    x = _FakeNBXTensor(2500.0, DType.bfloat16)
    wrapped(x, 33.941125)
    assert seen[-1][0].nbx_dtype == DType.bfloat16


def test_pytorch_fp16_mul_large_scalar_promotes_to_fp32():
    import pytest
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine

    eng = DtypeEngine(compute_dtype=torch.float16)
    wrapped = eng._make_mul_safe(torch.mul)
    x = torch.tensor([2500.0], dtype=torch.float16)
    out = wrapped(x, 33.94112549695428)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert abs(float(out.item()) - 2500.0 * 33.94112549695428) < 20.0

    # Small scalar stays fp16
    out_small = wrapped(x, 0.125)
    assert out_small.dtype == torch.float16
