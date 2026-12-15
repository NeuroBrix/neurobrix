"""A quantized GEMM under half compute runs its native kernel, widened, or the dense GEMM of its dequantized row tiles.

The CUDA int8 kernel reads fp32 alone: an fp16 or bf16 activation is widened to it exactly (`FusedGemm.reads`), the
kernel accumulates in fp32 and the product returns to the activation dtype, so the weight is never dequantized at decode.
Above its GEMV bound (`FusedGemm.gemv_bits`, the nbxtensor rule `M * quant_bits <= 32`) and wherever no kernel binds, the
weight's stored rows are dequantized a tile at a time, as many rows as the device's free bytes hold
(`_quantized_product`), never the whole weight at once: the technique the Triton twin's GEMM runs inside its kernel.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import neurobrix.pytorch.core.dtype.runtime_quant as rq
from neurobrix.pytorch.core.dtype.runtime_quant import (
    bind_fused_gemm,
    dequantize_tensor,
    fused_gemm_for,
    quantize_tensor,
    quantized_addmm,
    quantized_linear,
    quantized_matmul,
    quantized_mm,
)

F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16
CUDA_INT8 = rq._FUSED_GEMMS[("cuda", "int8")]


@pytest.mark.parametrize("dtype, reads", [(F32, F32), (F16, F32), (BF16, F32)])
def test_the_cuda_int8_kernel_reads_a_half_activation_widened_to_fp32(dtype, reads):
    assert CUDA_INT8.reads(dtype) == reads


def test_the_cuda_int8_kernel_is_bounded_to_the_gemv_rows_and_the_cpu_kernels_are_not():
    assert CUDA_INT8.gemv_bits == 32                     # nbxtensor quantized_matmul_gpu: M * quant_bits <= 32
    assert all(rq._FUSED_GEMMS[k].gemv_bits is None for k in (("cpu", "int8"), ("cpu", "int4"), ("cuda", "int4")))


def test_a_kernel_reading_no_dtype_that_holds_the_activation_reads_none():
    cuda_int4 = rq._FUSED_GEMMS[("cuda", "int4")]
    assert cuda_int4.reads(BF16) == BF16
    assert cuda_int4.reads(F16) is None and cuda_int4.reads(F32) is None


def test_a_weight_bound_under_half_compute_keeps_its_scales_in_the_dtype_its_kernel_reads(monkeypatch):
    monkeypatch.setattr(rq, "_has_kernel", lambda _op, _key: True)
    spec, reason = fused_gemm_for("cuda", (7, 0), F16, "int8")
    assert spec is CUDA_INT8 and reason == ""
    bound = bind_fused_gemm(quantize_tensor(torch.randn(16, 64).half(), "int8"), spec, F16)
    assert bound.kernel == "_weight_int8pack_mm" and bound.scale.dtype == F32


@pytest.mark.parametrize("dtype", [F16, BF16])
def test_a_widened_half_activation_gives_the_dense_product_in_its_own_dtype(dtype, monkeypatch):
    """The CPU int8 kernel made to read fp32 alone stands in for the CUDA one: a half activation runs through it and
    its product equals the dense GEMM of the dequantized weight, in the activation's dtype."""
    key = ("_weight_int8pack_mm", "cpu")
    monkeypatch.setitem(rq._KERNELS, key, replace(rq._KERNELS[key], dtypes=(F32,)))
    torch.manual_seed(0)
    qw = quantize_tensor(torch.randn(32, 128).to(dtype), "int8")
    bound = bind_fused_gemm(qw, replace(rq._FUSED_GEMMS[("cpu", "int8")], dtypes=(F32,)), dtype)
    x = torch.randn(3, 128).to(dtype)
    y = quantized_linear(x, bound)
    dense = (x.float() @ dequantize_tensor(qw, out_dtype=F32).t()).to(dtype)
    assert y.dtype == dtype and torch.allclose(y.float(), dense.float(), rtol=2 ** -6, atol=2 ** -6)


@pytest.mark.parametrize("rows, fused", [(1, True), (4, True), (5, False), (64, False)])
def test_a_gemv_bounded_kernel_computes_the_decode_rows_and_a_wider_product_runs_the_dense_gemm(rows, fused,
                                                                                                 monkeypatch):
    key = ("_weight_int8pack_mm", "cpu")
    monkeypatch.setitem(rq._KERNELS, key, replace(rq._KERNELS[key], gemv_bits=32))
    calls = []
    real = rq._fused_linear
    monkeypatch.setattr(rq, "_fused_linear", lambda *a, **k: calls.append(1) or real(*a, **k))
    qw = quantize_tensor(torch.randn(16, 64), "int8")
    bound = bind_fused_gemm(qw, rq._FUSED_GEMMS[("cpu", "int8")], F32)
    x = torch.randn(rows, 64)
    y = quantized_linear(x, bound)
    assert bool(calls) == fused
    assert torch.allclose(y, x @ dequantize_tensor(qw).t(), rtol=1e-4, atol=1e-4)
    calls.clear()
    yt = quantized_mm(x, bound.with_pretransposed())
    assert bool(calls) == fused and torch.allclose(yt, y, rtol=1e-4, atol=1e-4)


def test_a_cpu_kernel_with_no_gemv_bound_computes_every_product(monkeypatch):
    calls = []
    real = rq._fused_linear
    monkeypatch.setattr(rq, "_fused_linear", lambda *a, **k: calls.append(1) or real(*a, **k))
    bound = bind_fused_gemm(quantize_tensor(torch.randn(16, 64), "int8"), rq._FUSED_GEMMS[("cpu", "int8")], F32)
    quantized_linear(torch.randn(512, 64), bound)
    assert calls


def _budget(monkeypatch, free):
    monkeypatch.setattr(rq, "_free_device_bytes", lambda _device: free)


def test_the_row_tiles_are_sized_from_the_free_bytes_beside_the_product(monkeypatch):
    qw = quantize_tensor(torch.randn(100, 64), "int8")
    per_row = 64 * (4 + 2 + 4) + 50 * 4                  # fp32 + fp16 + widened row, and the fp32 column it meets
    _budget(monkeypatch, 1000 + 7 * per_row)
    tiles = rq._row_tiles(qw, F16, 50, 1000)
    assert [t.stop - t.start for t in tiles] == [7] * 14 + [2]
    _budget(monkeypatch, None)                           # a device that states no free bytes: one tile
    assert rq._row_tiles(qw, F16, 50, 1000) == [slice(0, 100)]
    _budget(monkeypatch, 10 ** 12)                       # the weight fits whole: one tile
    assert rq._row_tiles(qw, F16, 50, 1000) == [slice(0, 100)]
    _budget(monkeypatch, 0)                              # nothing free: one row at a time, never none
    assert len(rq._row_tiles(qw, F16, 50, 1000)) == 100


def test_an_int4_weight_is_one_tile_its_groups_packed_by_row(monkeypatch):
    _budget(monkeypatch, 0)
    assert rq._row_tiles(quantize_tensor(torch.randn(16, 128), "int4"), F32, 2, 0) == [slice(0, 16)]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: an int4 weight \\(16, 128\\) is dequantized whole"):
        dequantize_tensor(quantize_tensor(torch.randn(16, 128), "int4"), rows=slice(0, 4))


def test_a_row_slice_is_the_whole_dequantization_sliced_in_either_orientation():
    qw = quantize_tensor(torch.randn(24, 32), "int8")
    whole = dequantize_tensor(qw, out_dtype=F16)
    assert torch.equal(dequantize_tensor(qw, out_dtype=F16, rows=slice(5, 11)), whole[5:11])
    qt = qw.with_pretransposed()
    assert torch.equal(dequantize_tensor(qt, out_dtype=F16, rows=slice(5, 11)), whole.t()[:, 5:11])


@pytest.mark.parametrize("budget_rows", [1, 5, 24])
@pytest.mark.parametrize("op", ["linear", "mm_wt", "addmm_wt", "matmul_wt", "mm_w", "addmm_w", "matmul_w"])
def test_a_tiled_product_gives_the_product_of_the_whole_dequantized_weight(op, budget_rows, monkeypatch):
    """Every orientation a graph hands a quantized weight in: `W.T` (a linear's; its stored rows are output columns)
    and `W` (its stored rows are a slice of the reduction, summed in fp32 before the one narrowing), with and without a
    bias, scaled by alpha and beta."""
    torch.manual_seed(0)
    n, k, m = 24, 40, 3
    qw = quantize_tensor(torch.randn(n, k), "int8")
    w = dequantize_tensor(qw)
    rows_m = 2 * m if op.startswith("matmul") else m     # a batched activation is read as its rows
    per_row = k * (4 + 4 + 4) + rows_m * 4
    tiles_seen = []
    real = rq._row_tiles
    monkeypatch.setattr(rq, "_row_tiles", lambda *a: tiles_seen.append(real(*a)) or tiles_seen[-1])
    out_cols = op in ("linear",) or op.endswith("_wt")
    out_bytes = rows_m * n * 4 if out_cols else rows_m * k * (4 + 4)     # the output; accumulator + narrowed
    _budget(monkeypatch, out_bytes + budget_rows * per_row)
    qt = qw.with_pretransposed()
    if op == "linear":
        x, bias = torch.randn(m, k), torch.randn(n)
        y, ref = quantized_linear(x, qw, bias), x @ w.t() + bias
    elif op == "mm_wt":
        x = torch.randn(m, k)
        y, ref = quantized_mm(x, qt), x @ w.t()
    elif op == "addmm_wt":
        x, bias = torch.randn(m, k), torch.randn(n)
        y, ref = quantized_addmm(bias, x, qt, beta=0.5, alpha=2.0), 0.5 * bias + 2.0 * (x @ w.t())
    elif op == "matmul_wt":
        x = torch.randn(2, m, k)
        y, ref = quantized_matmul(x, qt), x @ w.t()
    elif op == "mm_w":
        x = torch.randn(m, n)
        y, ref = quantized_mm(x, qw), x @ w
    elif op == "addmm_w":
        x, bias = torch.randn(m, n), torch.randn(k)
        y, ref = quantized_addmm(bias, x, qw, beta=0.5, alpha=2.0), 0.5 * bias + 2.0 * (x @ w)
    else:
        x = torch.randn(2, m, n)
        y, ref = quantized_matmul(x, qw), x @ w
    assert y.shape == ref.shape and torch.allclose(y, ref, rtol=1e-4, atol=1e-4)
    expected = -(-n // min(budget_rows, n))
    assert len(tiles_seen[-1]) == expected


@pytest.mark.parametrize("dtype", [F32, F16, BF16])
@pytest.mark.parametrize("op", ["linear", "mm_wt", "addmm_wt", "matmul_wt", "mm_w", "addmm_w", "matmul_w"])
def test_a_weight_that_does_not_fit_is_never_dequantized_whole(op, dtype, monkeypatch):
    """The claim itself: past the budget, every dequantization a GEMM makes is a row tile within it, none is the whole
    weight (the per-GEMM whole-weight copy that made a 16 GB card refuse a placed model). A product that rebuilt the
    whole weight gives the same values, so the values cannot show it: the dequantizations are counted."""
    torch.manual_seed(0)
    n, k, m = 24, 40, 3
    qw = quantize_tensor(torch.randn(n, k).to(dtype), "int8")
    out_cols = op == "linear" or op.endswith("_wt")
    rows_m = 2 * m if op.startswith("matmul") else m
    item = torch.finfo(dtype).bits // 8
    acc = max(4, item)
    out_bytes = rows_m * n * item if out_cols else rows_m * k * (acc + item)
    per_row = k * (4 + 4 + item) + rows_m * 4
    _budget(monkeypatch, out_bytes + 5 * per_row)                           # five stored rows per tile
    calls = []
    real = rq.dequantize_tensor
    monkeypatch.setattr(rq, "dequantize_tensor", lambda w, **kw: calls.append(kw.get("rows")) or real(w, **kw))
    qt = qw.with_pretransposed()
    x2 = torch.randn(m, k if out_cols else n).to(dtype)
    x3 = torch.randn(2, m, k if out_cols else n).to(dtype)
    {"linear": lambda: quantized_linear(x2, qw, torch.randn(n).to(dtype)), "mm_wt": lambda: quantized_mm(x2, qt),
     "addmm_wt": lambda: quantized_addmm(torch.randn(n).to(dtype), x2, qt), "matmul_wt": lambda: quantized_matmul(x3, qt),
     "mm_w": lambda: quantized_mm(x2, qw), "addmm_w": lambda: quantized_addmm(torch.randn(k).to(dtype), x2, qw),
     "matmul_w": lambda: quantized_matmul(x3, qw)}[op]()
    assert len(calls) == 5 and None not in calls                             # 24 rows in tiles of 5: 5 tiles
    assert all(isinstance(r, slice) and r.stop - r.start <= 5 for r in calls)
    assert [r.start for r in calls] == [0, 5, 10, 15, 20] and calls[-1].stop == n


def test_addmm_at_beta_zero_reads_no_bias_in_tiles(monkeypatch):
    qw = quantize_tensor(torch.randn(24, 40), "int8")
    _budget(monkeypatch, 3 * 40 * (4 + 4) + 2 * (40 * 12 + 3 * 4))
    x, bias = torch.randn(3, 24), torch.full((40,), float("nan"))
    y = quantized_addmm(bias, x, qw, beta=0, alpha=1)
    assert torch.isfinite(y).all() and torch.allclose(y, x @ dequantize_tensor(qw), rtol=1e-4, atol=1e-4)


def test_a_half_tiled_reduction_is_summed_in_fp32_before_its_one_narrowing(monkeypatch):
    torch.manual_seed(0)
    qw = quantize_tensor(torch.randn(256, 8).half(), "int8")
    x = torch.randn(1, 256).half()
    _budget(monkeypatch, None)
    whole = quantized_mm(x, qw)
    _budget(monkeypatch, 1 * 8 * (4 + 2) + 16 * (8 * 10 + 4))
    tiled = quantized_mm(x, qw)
    ref = (x.float() @ dequantize_tensor(qw, out_dtype=F16).float()).half()
    assert tiled.dtype == F16 and torch.equal(tiled, ref)
    assert torch.allclose(whole.float(), ref.float(), rtol=2 ** -9, atol=2 ** -9)


def test_a_quantized_left_operand_is_dequantized_whole():
    qw = quantize_tensor(torch.randn(8, 16), "int8")
    b = torch.randn(16, 4)
    assert torch.allclose(quantized_mm(qw, b), dequantize_tensor(qw) @ b, rtol=1e-5, atol=1e-5)
    assert torch.allclose(quantized_matmul(qw, b), dequantize_tensor(qw) @ b, rtol=1e-5, atol=1e-5)


def test_the_budget_is_the_drivers_free_plus_what_the_allocator_holds_unused(monkeypatch):
    """`torch_device_memory.usable_bytes`, the one reading of a device's memory the PyTorch branch takes: the driver's
    free bytes (`card_memory`) plus the caching allocator's reserved and unused ones, on torch's own accelerator."""
    import neurobrix.pytorch.torch_device_memory as tdm
    assert tdm.usable_bytes(torch.device("cpu")) is None
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    seen = []
    module = SimpleNamespace(memory_reserved=lambda i: seen.append(("r", i)) or 300,
                             memory_allocated=lambda i: seen.append(("a", i)) or 120, current_device=lambda: 1)
    monkeypatch.setattr(tdm, "_device_module", lambda: module)
    monkeypatch.setattr(tdm, "card_memory", lambda i: seen.append(("f", i)) or (1000, 5000))
    assert tdm.usable_bytes(torch.device("cuda", 0)) == 1180 and seen == [("f", 0), ("r", 0), ("a", 0)]
    seen.clear()
    assert tdm.usable_bytes(torch.device("cuda")) == 1180 and seen[0] == ("f", 1)      # the current device
    assert tdm.usable_bytes(torch.device("xpu", 0)) is None                            # not torch's accelerator
    assert rq._free_device_bytes is tdm.usable_bytes


def _tiled(monkeypatch, rows_per_tile):
    """Tiles of `rows_per_tile` stored rows, whatever the device holds."""
    monkeypatch.setattr(rq, "_row_tiles", lambda qw, dtype, m, out: [
        slice(i, min(i + rows_per_tile, int(qw.data.shape[0]))) for i in range(0, int(qw.data.shape[0]), rows_per_tile)])


@pytest.mark.parametrize("op", ["mm_w", "mm_wt", "linear"])
def test_a_contraction_the_shapes_do_not_share_is_refused_by_name(op, monkeypatch):
    """A tile loop reads only the stored rows it slices: an activation with surplus columns would be summed short and
    look like an answer. aten::mm refuses that pair; so does the tiled product, whatever the tile count."""
    _tiled(monkeypatch, 3)
    qw = quantize_tensor(torch.randn(24, 40), "int8")
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: an activation \(2, 25\) meets a quantized int8 weight "
                                           r"\(24, 40\) over a contraction of (24|40)"):
        if op == "mm_w":
            quantized_mm(torch.randn(2, 25), qw)
        elif op == "mm_wt":
            quantized_mm(torch.randn(2, 25), qw.with_pretransposed())
        else:
            quantized_linear(torch.randn(2, 25), qw)


@pytest.mark.parametrize("pre", [False, True])
def test_a_tiled_addmm_at_alpha_zero_reads_no_activation(pre, monkeypatch):
    """aten::addmm's zero product: a non-finite activation row gives its bias, scaled; the fused route does the same."""
    _tiled(monkeypatch, 5)
    qw = quantize_tensor(torch.randn(24, 40), "int8")
    w = qw.with_pretransposed() if pre else qw
    x = torch.full((3, 40 if pre else 24), float("nan"))
    n_out = 24 if pre else 40
    y = quantized_addmm(torch.full((n_out,), 3.0), x, w, beta=2, alpha=0)
    assert torch.equal(y, torch.full((3, n_out), 6.0))


def test_a_wide_reduction_keeps_its_float64(monkeypatch):
    """The reduction accumulates at float32 or wider: a float64 product is never summed in float32."""
    _tiled(monkeypatch, 5)
    torch.manual_seed(0)
    qw = quantize_tensor(torch.randn(24, 40), "int8")
    x = torch.randn(3, 24, dtype=torch.float64)
    y = quantized_mm(x, qw)
    ref = x @ dequantize_tensor(qw, out_dtype=torch.float64)
    assert y.dtype == torch.float64 and torch.allclose(y, ref, rtol=1e-12, atol=1e-12)


def test_the_output_columns_are_written_into_one_output(monkeypatch):
    """No list of parts and no concatenation: each tile's columns land in the one output buffer."""
    _tiled(monkeypatch, 5)
    monkeypatch.setattr(torch, "cat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("concatenated")))
    qw = quantize_tensor(torch.randn(24, 40), "int8")
    x = torch.randn(3, 40)
    assert torch.allclose(quantized_linear(x, qw), x @ dequantize_tensor(qw).t(), rtol=1e-5, atol=1e-5)
