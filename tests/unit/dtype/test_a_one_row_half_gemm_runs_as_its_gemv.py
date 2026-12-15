"""A half GEMM of one activation row runs as its GEMV on the lower-precision path.

`DtypeEngine._make_lower_precision_wrapper` given the plain ATen `mm` / `addmm` (the calibrated contract path, and every
half compute whose GEMM is not lifted to fp32) sends a call whose cast operands are ONE row on a CUDA device to `mv` /
`addmv` (each weight row read once, no tensor-core tile padded from one row), its output given back as the [1, N] row
the GEMM writes. Two rows or more, a host tensor, or a handler that is not the plain ATen op keep the call as it was.
The card-less cells run on fake CUDA tensors (FakeTensorMode, no card touched) or on host tensors and record the ATen
calls the wrapper makes; the CUDA cell skips without a card.
"""
from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from neurobrix.pytorch.core.dtype.engine import DtypeEngine

aten = torch.ops.aten


class _Calls(TorchDispatchMode):
    """Every ATen overload the wrapped call dispatches, in order, with its keyword arguments."""

    def __init__(self):
        super().__init__()
        self.ops = []
        self.kwargs = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "aten":
            self.ops.append(func)
            self.kwargs.append(dict(kwargs or {}))
        return func(*args, **(kwargs or {}))


def _fn(op: str, func, compute=torch.float16):
    eng = DtypeEngine(compute, graph_dtype=compute, activations_fp16_safe=compute == torch.float16)
    return eng.compile_op(f"aten::{op}", func, {})


def _record(op: str, func, make_args, compute=torch.float16, **kwargs):
    fn = _fn(op, func, compute)
    with FakeTensorMode():
        args = make_args()
        with _Calls() as calls:
            out = fn(*args, **kwargs)
    return out, calls


def _x(m, dtype=torch.float16):
    return torch.empty(m, 64, dtype=dtype, device="cuda")


def _w_t(dtype=torch.float16):
    # the weight as the graph feeds it: aten::t of an [out, in] parameter
    return torch.empty(128, 64, dtype=dtype, device="cuda").t()


def _products(ops):
    return [o for o in ops if o in (aten.mm.default, aten.addmm.default, aten.mv.default, aten.addmv.default)]


@pytest.mark.parametrize("compute", [torch.float16, torch.bfloat16])
def test_one_row_mm_runs_as_mv_and_gives_back_its_row(compute):
    out, calls = _record("mm", aten.mm, lambda: (_x(1, compute), _w_t(compute)), compute)
    assert _products(calls.ops) == [aten.mv.default]
    assert tuple(out.shape) == (1, 128) and out.stride() == (128, 1) and out.dtype == compute


def test_an_fp32_activation_is_cast_first_then_routed():
    out, calls = _record("mm", aten.mm, lambda: (_x(1, torch.float32), _w_t()))
    assert _products(calls.ops) == [aten.mv.default] and out.dtype == torch.float16


@pytest.mark.parametrize("m", [2, 4, 37])
def test_more_rows_keep_the_gemm(m):
    out, calls = _record("mm", aten.mm, lambda: (_x(m), _w_t()))
    assert _products(calls.ops) == [aten.mm.default]
    assert tuple(out.shape) == (m, 128)


@pytest.mark.parametrize("bias_shape", [(128,), (1, 128)])
def test_one_row_addmm_runs_as_addmv_with_its_scalars(bias_shape):
    out, calls = _record("addmm", aten.addmm,
                         lambda: (torch.empty(*bias_shape, dtype=torch.float16, device="cuda"), _x(1), _w_t()),
                         beta=0.5, alpha=2.0)
    products = _products(calls.ops)
    assert products == [aten.addmv.default]
    assert calls.kwargs[calls.ops.index(aten.addmv.default)] == {"beta": 0.5, "alpha": 2.0}
    assert tuple(out.shape) == (1, 128) and out.dtype == torch.float16


def test_two_row_addmm_keeps_the_gemm():
    _out, calls = _record("addmm", aten.addmm,
                          lambda: (torch.empty(128, dtype=torch.float16, device="cuda"), _x(2), _w_t()))
    assert _products(calls.ops) == [aten.addmm.default]


def test_a_handler_that_is_not_the_plain_aten_op_keeps_its_own_call():
    seen = []

    def bound_mm(a, b):
        seen.append(tuple(a.shape))
        return aten.mm(a, b)
    _out, calls = _record("mm", bound_mm, lambda: (_x(1), _w_t()))
    assert seen == [(1, 64)] and _products(calls.ops) == [aten.mm.default]


def test_host_operands_keep_the_gemm():
    fn = _fn("mm", aten.mm)
    a = torch.randn(1, 8).half()
    w = torch.randn(4, 8).half()
    with _Calls() as calls:
        out = fn(a, w.t())
    assert _products(calls.ops) == [aten.mm.default] and tuple(out.shape) == (1, 4)


_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card (half GEMV numerics)")


@_cuda
def test_the_gemv_equals_fp64_within_the_half_store_bound():
    torch.manual_seed(0)
    k, n = 4096, 512
    a = torch.randn(1, k, device="cuda").half()
    w = torch.randn(n, k, device="cuda").half()
    bias = torch.randn(n, device="cuda").half()
    ref = a.double() @ w.double().t()
    bound = (k * torch.finfo(torch.float32).eps * (a.double().abs() @ w.double().abs().t())
             + torch.finfo(torch.float16).eps * ref.abs())
    out = _fn("mm", aten.mm)(a, w.t())
    assert out.dtype == torch.float16 and ((out.double() - ref).abs() <= bound).all()
    out = _fn("addmm", aten.addmm)(bias, a, w.t())
    ref = ref + bias.double()
    assert ((out.double() - ref).abs() <= bound + torch.finfo(torch.float16).eps * ref.abs() + 1e-3).all()
