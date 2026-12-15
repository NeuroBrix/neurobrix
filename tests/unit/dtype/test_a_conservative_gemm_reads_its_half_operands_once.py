"""The conservative matmul default (fp16 compute, no precision contract) reads half operands once.

`DtypeEngine._make_fp32_wrapper` given a GEMM keeps its precision class (exact fp16 products, fp32
accumulate, fp32 output) without copying the weight: half operands go to the op's own `.dtype`
overload with out_dtype fp32; an fp32 operand keeps the fp32 path, upcast without a contiguous
copy. The card-less cells run on fake CUDA tensors (FakeTensorMode, no card touched, no CUDA dispatch:
they pass on a torch built without CUDA) or on host tensors, and record the ATen calls the wrapper
makes; the CUDA cells skip without a card and compare against fp64.
"""
from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from neurobrix.pytorch.core.dtype.engine import DtypeEngine

aten = torch.ops.aten


class _Calls(TorchDispatchMode):
    """Every ATen overload the wrapped call dispatches, in order, and its keyword arguments (device
    queries are not calls)."""

    def __init__(self):
        super().__init__()
        self.ops = []
        self.kwargs = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "aten":
            self.ops.append(func)
            self.kwargs.append(dict(kwargs or {}))
        return func(*args, **(kwargs or {}))


def _engine(contract: bool = False) -> DtypeEngine:
    return DtypeEngine(torch.float16, graph_dtype=torch.float16, activations_fp16_safe=contract)


def _record(op: str, func, make_args, contract: bool = False, **kwargs):
    """(result, the `_Calls` record) of the compiled `op` on fake CUDA tensors."""
    fn = _engine(contract).compile_op(f"aten::{op}", func, {})
    with FakeTensorMode():
        args = make_args()
        with _Calls() as calls:
            out = fn(*args, **kwargs)
    return out, calls


def _run(op: str, func, make_args, contract: bool = False, **kwargs):
    """(result, recorded ATen calls) of the compiled `op` on fake CUDA tensors."""
    out, calls = _record(op, func, make_args, contract, **kwargs)
    return out, calls.ops


def _x(dtype=torch.float16):
    return torch.empty(1, 64, dtype=dtype, device="cuda")


def _w_t(dtype=torch.float16):
    # the weight as the graph feeds it: aten::t of an [out, in] parameter (a transposed view)
    return torch.empty(128, 64, dtype=dtype, device="cuda").t()


def test_an_fp16_mm_calls_its_out_dtype_overload_and_copies_no_operand():
    out, ops = _run("mm", aten.mm, lambda: (_x(), _w_t()))
    assert ops == [aten.mm.dtype]
    assert out.dtype == torch.float32 and tuple(out.shape) == (1, 128)


def test_an_fp16_addmm_keeps_its_scalars_and_takes_an_fp16_or_fp32_bias():
    for bias_dtype in (torch.float16, torch.float32):
        out, calls = _record("addmm", aten.addmm,
                             lambda: (torch.empty(128, dtype=bias_dtype, device="cuda"), _x(), _w_t()),
                             beta=0.5, alpha=2.0)
        assert calls.ops == [aten.addmm.dtype], bias_dtype
        assert calls.kwargs == [{"beta": 0.5, "alpha": 2.0}], bias_dtype
        assert out.dtype == torch.float32


def test_an_addend_of_another_half_dtype_keeps_the_upcast_path():
    # the overload takes an addend at the operands' dtype or at fp32 only
    out, ops = _run("addmm", aten.addmm,
                    lambda: (torch.empty(128, dtype=torch.bfloat16, device="cuda"), _x(), _w_t()))
    assert aten.addmm.dtype not in ops and ops[-1] == aten.addmm.default
    assert out.dtype == torch.float32


def test_an_fp16_bmm_calls_its_out_dtype_overload():
    out, ops = _run("bmm", aten.bmm, lambda: (torch.empty(4, 1, 64, dtype=torch.float16, device="cuda"),
                                              torch.empty(4, 32, 64, dtype=torch.float16,
                                                          device="cuda").transpose(1, 2)))
    assert ops == [aten.bmm.dtype]
    assert out.dtype == torch.float32


def test_an_fp32_operand_keeps_the_fp32_path_without_a_contiguous_copy():
    seen = []

    def mm(a, b):
        seen.append(b)
        return aten.mm(a, b)
    out, ops = _run("mm", aten.mm, lambda: (_x(torch.float32), _w_t()))
    assert aten.mm.dtype not in ops
    assert ops.count(aten._to_copy.default) == 1          # the fp16 weight upcast, once
    assert aten.clone.default not in ops                  # never made contiguous
    assert ops[-1] == aten.mm.default and out.dtype == torch.float32
    # a non-ATen GEMM handler sees the upcast weight with its transposed strides
    _run("mm", mm, lambda: (_x(torch.float32), _w_t()))
    assert seen[0].dtype == torch.float32 and not seen[0].is_contiguous()


def test_a_gemm_without_an_out_dtype_overload_keeps_the_upcast_path():
    out, ops = _run("matmul", aten.matmul, lambda: (_x(), _w_t()))
    assert aten._to_copy.default in ops and aten.clone.default not in ops
    assert out.dtype == torch.float32


def test_fp32_operands_are_passed_as_they_are():
    out, ops = _run("mm", aten.mm, lambda: (_x(torch.float32), _w_t(torch.float32)))
    assert ops == [aten.mm.default]
    assert out.dtype == torch.float32


def test_a_handler_that_is_not_the_plain_aten_op_keeps_its_own_call():
    calls = []

    def quantized_like_mm(a, b):
        calls.append((a.dtype, b.dtype))
        return aten.mm(a, b)
    out, ops = _run("mm", quantized_like_mm, lambda: (_x(), _w_t()))
    assert calls == [(torch.float32, torch.float32)]
    assert aten.mm.dtype not in ops and out.dtype == torch.float32


def test_host_half_operands_keep_the_upcast_path():
    # no CUDA device: the overload has no kernel there; computed for real on the host
    fn = _engine().compile_op("aten::mm", aten.mm, {})
    a = torch.randn(2, 8).half()
    w = torch.randn(4, 8).half()
    out = fn(a, w.t())
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, a.float() @ w.float().t())


def test_the_calibrated_path_is_untouched():
    # two rows: one row on that path runs as its GEMV (test_a_one_row_half_gemm_runs_as_its_gemv.py)
    out, ops = _run("mm", aten.mm, lambda: (torch.empty(2, 64, dtype=torch.float16, device="cuda"), _w_t()),
                    contract=True)
    assert ops == [aten.mm.default] and out.dtype == torch.float16


def test_a_non_gemm_fp32_op_still_upcasts_and_makes_contiguous():
    # `div` shares the conservative branch: its operands keep today's contiguous fp32 copies (host
    # tensors computed for real: the copy path is device-blind, and a torch built without CUDA runs it)
    fn = _engine().compile_op("aten::div", aten.div, {})
    a = torch.randn(8, 4).half().t()
    b = torch.randn(4, 8).half()
    with _Calls() as calls:
        out = fn(a, b)
    assert out.dtype == torch.float32 and out.is_contiguous()
    torch.testing.assert_close(out, a.float() / b.float())
    assert aten._to_copy.default in calls.ops and aten.clone.default in calls.ops


# ---- CUDA cells: the numbers (skip without a card) ------------------------------------------------

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card (fp16 GEMM numerics)")


def _bound(a64, b64, k):
    # fp16 products are exact in fp32; an fp32 sum of k terms errs by at most k * eps32 * sum|a||b|
    return k * torch.finfo(torch.float32).eps * (a64.abs() @ b64.abs())


@_cuda
@pytest.mark.parametrize("m", [1, 4, 37])
def test_the_overload_equals_fp64_and_today_s_sgemm_within_the_fp32_accumulate_bound(m):
    torch.manual_seed(0)
    k, n = 4096, 512
    a = torch.randn(m, k, device="cuda").half()
    w = torch.randn(n, k, device="cuda").half()
    bias = torch.randn(n, device="cuda").half()
    eng = _engine()
    mm = eng.compile_op("aten::mm", aten.mm, {})
    addmm = eng.compile_op("aten::addmm", aten.addmm, {})
    a64, w64 = a.double(), w.double().t()
    bound = _bound(a64, w64, k)
    today = a.float().contiguous() @ w.float().t().contiguous()

    out = mm(a, w.t())
    assert out.dtype == torch.float32
    assert ((out.double() - a64 @ w64).abs() <= bound).all()
    assert ((out.double() - today.double()).abs() <= 2 * bound).all()

    out = addmm(bias, a, w.t())
    ref = bias.double() + a64 @ w64
    assert out.dtype == torch.float32 and ((out.double() - ref).abs() <= bound + 1e-6).all()


@_cuda
def test_the_bmm_overload_equals_fp64_within_the_fp32_accumulate_bound():
    torch.manual_seed(0)
    q = torch.randn(8, 1, 128, device="cuda").half()
    kt = torch.randn(8, 300, 128, device="cuda").half().transpose(1, 2)
    out = _engine().compile_op("aten::bmm", aten.bmm, {})(q, kt)
    ref = q.double() @ kt.double()
    bound = 128 * torch.finfo(torch.float32).eps * (q.double().abs() @ kt.double().abs())
    assert out.dtype == torch.float32 and ((out.double() - ref).abs() <= bound).all()
