"""A `--quantize-weights` weight runs through torch's native weight-only GEMM where its device has one for the compute dtype.

The rule (`fused_gemm_for`) reads the device type, its compute capability and the compute dtype, never a model or a card name:
CPU runs `_weight_int8pack_mm` and `_weight_int4pack_mm_for_cpu` in f32/f16/bf16; CUDA runs `_weight_int8pack_mm` in fp32
(a half activation widened to it, the product back in its dtype) and the int4 tinygemm `_weight_int4pack_mm` in bf16 from
compute capability 8.0. Elsewhere an int8 weight runs the dense GEMM of its dequantized row tiles, logged with the
reason, and an int4 mode is refused by name before any weight is read.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import neurobrix.pytorch.core.dtype.quant_cache as qc
import neurobrix.pytorch.core.dtype.runtime_quant as rq
from neurobrix.pytorch.core.dtype.quant_cache import (
    eligible_linear_weight_ids,
    load_native_or_quantized,
    load_quantized_tensor,
    save_quantized_tensor,
)
from neurobrix.pytorch.core.dtype.runtime_quant import (
    QuantizedWeight,
    bind_fused_gemm,
    dequantize_tensor,
    fused_gemm_for,
    hadamard_rotate,
    quantize_tensor,
    quantized_addmm,
    quantized_linear,
    quantized_matmul,
    quantized_mm,
    tinygemm_bytes,
)

F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16


@pytest.fixture
def every_kernel_registered(monkeypatch):
    """A synthetic device's case decides on its capability and dtype alone, on any torch build (a CPU-only or macOS
    build registers no CUDA kernel): the registration query answers yes."""
    monkeypatch.setattr(rq, "_has_kernel", lambda _op, _key: True)


@pytest.mark.parametrize("device_type, capability, dtype, mode, kernel", [
    ("cpu", None, F32, "int8", "_weight_int8pack_mm"),
    ("cpu", None, F16, "int8", "_weight_int8pack_mm"),
    ("cpu", None, BF16, "int8", "_weight_int8pack_mm"),
    ("cpu", None, F16, "int4", "_weight_int4pack_mm_for_cpu"),
    ("cpu", None, BF16, "int4_hadamard", "_weight_int4pack_mm_for_cpu"),
    ("cuda", (7, 0), F32, "int8", "_weight_int8pack_mm"),
    ("cuda", (7, 0), F16, "int8", "_weight_int8pack_mm"),       # a half activation widened to the fp32 it reads
    ("cuda", (8, 0), BF16, "int8", "_weight_int8pack_mm"),
    ("cuda", (8, 0), BF16, "int4", "_weight_int4pack_mm"),
    ("cuda", (9, 0), BF16, "int4_hadamard", "_weight_int4pack_mm"),
])
def test_the_rule_names_the_native_kernel_where_the_device_has_one(device_type, capability, dtype, mode, kernel,
                                                                   every_kernel_registered):
    spec, reason = fused_gemm_for(device_type, capability, dtype, mode)
    assert spec is not None and spec.kernel == kernel and reason == ""


@pytest.mark.parametrize("device_type, capability, dtype, mode, reason", [
    ("cuda", (7, 0), F16, "int4",
     "aten::_weight_int4pack_mm is built for compute capability 8.0 and above; the device has 7.0"),
    ("cuda", (7, 5), BF16, "int4_hadamard",
     "aten::_weight_int4pack_mm is built for compute capability 8.0 and above; the device has 7.5"),
    ("cuda", (8, 6), F16, "int4", "aten::_weight_int4pack_mm on cuda reads bfloat16 activations, none of which holds "
                                  "the compute dtype float16 exactly"),
    ("mps", None, F16, "int8", "no fused int8 GEMM is admitted on mps"),
    ("mps", None, F16, "int4", "no fused int4 GEMM is admitted on mps"),
])
def test_the_rule_names_why_a_device_has_no_fused_gemm(device_type, capability, dtype, mode, reason,
                                                       every_kernel_registered):
    assert fused_gemm_for(device_type, capability, dtype, mode) == (None, reason)


def test_the_rule_reads_the_kernel_registration_of_the_torch_build(monkeypatch):
    monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda _op, _key: False)
    assert fused_gemm_for("cpu", None, F32, "int8") == (
        None, "this torch build registers no CPU kernel for aten::_weight_int8pack_mm")


# One output rounding of a |y| <= 64 result: fp32 exact to 1e-4, fp16 ulp 2^-5, bf16 ulp 2^-2 (two ulps allowed).
TOL = {F32: 1e-4, F16: 2 ** -4, BF16: 2 ** -1}


@pytest.mark.parametrize("mode", ["int8", "int4", "int4_hadamard"])
@pytest.mark.parametrize("dtype", [F32, F16, BF16])
def test_the_fused_gemm_gives_the_dequantize_then_matmul_result_on_cpu(mode, dtype):
    torch.manual_seed(0)
    w = torch.randn(96, 256).to(dtype)
    x = torch.randn(2, 5, 256).to(dtype)
    bias = torch.randn(96).to(dtype)
    qw = quantize_tensor(w, mode)
    reference = F.linear(x, dequantize_tensor(qw, out_dtype=dtype), bias)
    assert reference.float().abs().max().item() <= 64.0
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, dtype, mode)[0], dtype)
    assert bound.kernel == ("_weight_int8pack_mm" if mode == "int8" else "_weight_int4pack_mm_for_cpu")
    as_wt = bound.with_pretransposed(True)
    for y in (quantized_linear(x, bound, bias),
              quantized_addmm(bias, x.reshape(10, 256), as_wt).reshape(2, 5, 96),
              quantized_matmul(x, as_wt) + bias,
              quantized_mm(x.reshape(10, 256), as_wt).reshape(2, 5, 96) + bias):
        assert y.dtype == dtype and y.shape == (2, 5, 96)
        assert (y.float() - reference.float()).abs().max().item() <= TOL[dtype]


def test_activations_in_another_dtype_keep_their_dtype_through_the_fused_gemm():
    torch.manual_seed(1)
    qw = quantize_tensor(torch.randn(32, 128, dtype=F16), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16)
    x = torch.randn(3, 128, dtype=F32)                     # an op the precision contract keeps in fp32
    y = quantized_linear(x, bound)
    assert y.dtype == F32
    # the scales were bound in the fp16 the weight computes in: the fp32 GEMM reads them rounded to fp16
    w_fp16_scales = qw.data.float() * qw.scale.to(F16).float()
    assert (y - F.linear(x, w_fp16_scales)).abs().max().item() <= 1e-4


def test_hadamard_rotation_is_its_own_inverse_and_int4_hadamard_dequantizes_to_the_original_basis():
    torch.manual_seed(2)
    x = torch.randn(4, 128)
    assert torch.allclose(hadamard_rotate(hadamard_rotate(x, 64), 64), x, atol=1e-5)
    assert torch.allclose(hadamard_rotate(x, 64).norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    unit = torch.zeros(1, 64)
    unit[0, 0] = 1.0
    assert torch.equal(hadamard_rotate(unit, 64), torch.full((1, 64), 0.125))       # the first column of H / 8
    w = torch.randn(16, 128)
    err = (dequantize_tensor(quantize_tensor(w, "int4_hadamard"), out_dtype=F32) - w).abs().max().item()
    assert err < 0.5 * w.abs().max().item() / 7.0 * 4      # int4 step (absmax / 7) per group, rotated back


def test_an_int8_weight_with_no_fused_gemm_is_left_for_dequantize_and_an_untileable_int4_one_is_restored_dense():
    torch.manual_seed(3)
    qw8 = quantize_tensor(torch.randn(24, 64), "int8")
    assert bind_fused_gemm(qw8, None, F16) is qw8
    qw4 = quantize_tensor(torch.randn(40, 64), "int4_hadamard")      # 40 output rows: the CPU kernel packs 16
    dense = bind_fused_gemm(qw4, fused_gemm_for("cpu", None, F32, "int4_hadamard")[0], F32)
    assert isinstance(dense, torch.Tensor) and torch.equal(dense, dequantize_tensor(qw4, out_dtype=F32))
    with pytest.raises(RuntimeError, match="no fused int4 GEMM"):
        bind_fused_gemm(qw4, None, F16)


def test_a_bound_weight_in_the_k_by_n_orientation_dequantizes_int8_and_refuses_int4():
    torch.manual_seed(4)
    a = torch.randn(3, 24)
    qw8 = quantize_tensor(torch.randn(24, 64), "int8")                # read by mm as [K=24, N=64]
    bound8 = bind_fused_gemm(qw8, fused_gemm_for("cpu", None, F32, "int8")[0], F32)
    assert torch.allclose(quantized_mm(a, bound8), a @ dequantize_tensor(qw8, out_dtype=F32), atol=1e-5)
    qw4 = quantize_tensor(torch.randn(32, 64), "int4")
    bound4 = bind_fused_gemm(qw4, fused_gemm_for("cpu", None, F32, "int4")[0], F32)
    with pytest.raises(RuntimeError, match="runs only through that kernel"):
        quantized_mm(torch.randn(3, 32), bound4)


def test_int4_takes_only_weights_read_as_n_by_k():
    dag = {"ops": {
        "t0": {"op_type": "aten.t", "input_tensor_ids": ["param::w_t"], "output_tensor_ids": ["t0_out"]},
        "mm0": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t0_out"]},
        "mm1": {"op_type": "aten.mm", "input_tensor_ids": ["x", "param::w_kn"]},
        "ln": {"op_type": "aten.linear", "input_tensor_ids": ["x", "param::w_lin"]},
    }}
    assert {"w_t", "w_kn", "w_lin"} <= eligible_linear_weight_ids(dag, "int8")
    int4 = eligible_linear_weight_ids(dag, "int4_hadamard")
    assert {"w_t", "w_lin"} <= int4 and "w_kn" not in int4


def test_the_cuda_int4_packer_reads_the_even_column_in_the_high_nibble():
    w = torch.tensor([[-7.0, 7.0, 0.0, 1.0] * 16])                    # one group of 64, absmax 7: codes q + 8
    qw = quantize_tensor(w, "int4")
    assert qw.data[0, :2].tolist() == [1 | (15 << 4), 8 | (9 << 4)]   # cache: even column low
    assert tinygemm_bytes(qw)[0, :2].tolist() == [(1 << 4) | 15, (8 << 4) | 9]  # tinygemm: even column high


def test_the_nbxq1_cache_keeps_an_int4_hadamard_weight_whole(tmp_path):
    torch.manual_seed(5)
    qw = quantize_tensor(torch.randn(32, 128, dtype=F16), "int4_hadamard")
    assert qw.data.shape == (32, 64) and qw.scale.shape == (32, 2) and qw.group_size == 64
    save_quantized_tensor(tmp_path / "w.nbxq1", qw)
    back = load_quantized_tensor(tmp_path / "w.nbxq1")
    assert (back.mode, back.group_size, back.orig_shape, back.orig_dtype) == ("int4_hadamard", 64, (32, 128), F16)
    assert torch.equal(back.data, qw.data) and torch.equal(back.scale, qw.scale)


def _v100_executor(mode):
    return SimpleNamespace(quantize_weights=mode, drop_original_weights=False, host_held=None, _dag={}, device="cuda:0")


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_an_int4_mode_on_a_card_with_no_int4_kernel_is_refused_by_name_before_a_weight_is_read(mode, monkeypatch, tmp_path,
                                                                                               every_kernel_registered):
    monkeypatch.setattr(qc, "device_gemm_facts", lambda _d: ("cuda", (7, 0)))

    def _never_read(*_a, **_k):
        raise AssertionError("no weight may be read before the refusal")

    with pytest.raises(RuntimeError) as err:
        load_native_or_quantized(_v100_executor(mode), _never_read, _never_read, str(tmp_path), "model", None, None,
                                 weight_loader_cls=_never_read, torch_dtype=F16, only_keys=None)
    assert str(err.value) == (
        f"ZERO FALLBACK: --quantize-weights={mode} runs on the PyTorch branch only through a fused int4 GEMM, and cuda:0 "
        "has none: aten::_weight_int4pack_mm is built for compute capability 8.0 and above; the device has 7.0")


def test_int8_on_a_card_under_fp16_binds_the_kernel_its_scales_in_fp32(monkeypatch, caplog, every_kernel_registered):
    """The CUDA int8 kernel reads fp32 alone; an fp16 compute binds it all the same (the activation is widened to fp32
    exactly, `FusedGemm.reads`), its scales held in fp32, never dequantized at decode."""
    monkeypatch.setattr(qc, "device_gemm_facts", lambda _d: ("cuda", (7, 0)))
    qw = quantize_tensor(torch.randn(16, 64), "int8")
    weights = {"w": qw, "norm": torch.ones(16)}
    with caplog.at_level("INFO"):
        qc._bind_fused_gemms(weights, "int8", F16)
    assert weights["w"].kernel == "_weight_int8pack_mm" and weights["w"].scale.dtype == F32
    assert ("[RuntimeQuant] gemm: mode=int8 device=cpu dtype=float16 kernel=aten::_weight_int8pack_mm weights=1 "
            "dense_untileable=0") in caplog.text


def test_int8_on_a_build_with_no_kernel_keeps_the_dequantize_path_and_says_why(monkeypatch, caplog):
    monkeypatch.setattr(qc, "device_gemm_facts", lambda _d: ("cuda", (7, 0)))
    monkeypatch.setattr(rq, "_has_kernel", lambda _op, _key: False)
    qw = quantize_tensor(torch.randn(16, 64), "int8")
    weights = {"w": qw, "norm": torch.ones(16)}
    with caplog.at_level("INFO"):
        qc._bind_fused_gemms(weights, "int8", F16)
    assert weights["w"] is qw
    assert ("[RuntimeQuant] gemm: mode=int8 device=cpu dtype=float16 kernel=dequantized row tiles+aten::mm (this torch "
            "build registers no CUDA kernel for aten::_weight_int8pack_mm) weights=1 dense_untileable=0") in caplog.text


def test_a_cpu_load_binds_every_quantized_weight_to_the_cpu_kernel(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    torch.manual_seed(6)
    dag = {"ops": {
        "t0": {"op_type": "aten.t", "input_tensor_ids": ["param::w_lin"], "output_tensor_ids": ["t0_out"]},
        "mm0": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t0_out"]},
        "t1": {"op_type": "aten.t", "input_tensor_ids": ["param::w_odd"], "output_tensor_ids": ["t1_out"]},
        "mm1": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t1_out"]},
    }}
    raw = {"w_lin": torch.randn(32, 128), "w_odd": torch.randn(32, 96), "norm.weight": torch.ones(32)}

    class _Loader:
        def __init__(self, _p):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def load_component(self, _c, _dev, _dt, only=None):
            return dict(raw)

    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "manifest.json").write_text("{\"v\": 1}")
    ex = SimpleNamespace(quantize_weights="int4_hadamard", host_held=None, _dag=dag, device="cpu")
    with caplog.at_level("INFO"):
        out = load_native_or_quantized(ex, None, None, str(tmp_path / "m"), "model", None, None,
                                       weight_loader_cls=_Loader, torch_dtype=F32, only_keys=None)
    assert isinstance(out["w_lin"], QuantizedWeight) and out["w_lin"].kernel == "_weight_int4pack_mm_for_cpu"
    assert torch.equal(out["w_odd"], raw["w_odd"])                     # 96 input columns: no 64-wide group, kept dense
    assert ("[RuntimeQuant] gemm: mode=int4_hadamard device=cpu dtype=float32 kernel=aten::_weight_int4pack_mm_for_cpu "
            "weights=1 dense_untileable=0") in caplog.text


def test_a_scale_the_kernel_dtype_rounds_to_zero_is_refused_at_binding():
    """1e-6 weights give int8 scales near 7.9e-9, below fp16's smallest subnormal: bound in fp16 every row would
    compute from a zero weight. Bound in fp32 they survive."""
    qw = quantize_tensor(torch.full((16, 64), 1e-6), "int8")
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: 16 of the 16 scales of an int8 weight \(16, 64\) round to "
                                           r"zero or overflow in float16, the dtype aten::_weight_int8pack_mm reads"):
        bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16)
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F32, "int8")[0], F32)
    assert bool((bound.scale > 0).all())


def test_an_activation_narrower_than_the_bound_scales_computes_at_the_scales_width():
    """A weight bound in fp32 meets an fp16 activation: the GEMM runs in fp32 (the scales are never rounded to the
    activation's dtype) and returns fp16. Rounded to fp16, these 7.9e-9 scales would make the product zero."""
    qw = quantize_tensor(torch.full((16, 64), 1e-6), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F32, "int8")[0], F32)
    y = quantized_linear(torch.full((2, 64), 1000.0, dtype=F16), bound)
    assert y.dtype == F16 and torch.allclose(y.float(), torch.full((2, 16), 0.064), rtol=1e-2)


def test_an_activation_the_kernel_would_round_is_refused_by_name(monkeypatch):
    """The CUDA int4 kernel reads bf16 alone: an fp32 activation (an op a precision pin or the graph keeps in fp32)
    would be rounded to bf16 and computed there. Shown on the CPU kernel, made to read bf16 alone."""
    qw = quantize_tensor(torch.randn(16, 64), "int4")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, BF16, "int4")[0], BF16)
    key = ("_weight_int4pack_mm_for_cpu", "cpu")
    monkeypatch.setitem(rq._KERNELS, key, replace(rq._KERNELS[key], dtypes=(BF16,)))
    assert quantized_linear(torch.randn(2, 64, dtype=BF16), bound).dtype == BF16
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: aten::_weight_int4pack_mm_for_cpu on cpu reads bfloat16 "
                                           "activations; a float32 activation reached a weight bound for bfloat16"):
        quantized_linear(torch.randn(2, 64), bound)


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_a_sliced_activation_at_a_bf16_only_int4_kernel_runs_in_bf16_and_a_pinned_fp32_slice_is_refused(mode,
                                                                                                     monkeypatch):
    """A sliced stretch hands the bound weight a view of its activation (rows of a wider tensor, not contiguous). The
    CUDA int4 kernel reads bf16 alone, stood in by the CPU kernel made to read bf16 alone: a bf16 slice gives the whole
    op's rows, and the fp32 slice a precision pin hands it (`chunked_piece` pins a contraction narrower than its
    accumulator) is refused by name, never rounded to bf16 slice by slice."""
    qw = quantize_tensor(torch.randn(16, 128), mode)
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, BF16, mode)[0], BF16)
    key = ("_weight_int4pack_mm_for_cpu", "cpu")
    monkeypatch.setitem(rq._KERNELS, key, replace(rq._KERNELS[key], dtypes=(BF16,)))
    whole = torch.randn(6, 2, 128, dtype=BF16)
    part = whole[:, 1]                                                   # a strided view, as a slice is
    assert not part.is_contiguous()
    assert torch.equal(quantized_linear(part, bound), quantized_linear(whole, bound)[:, 1])
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: aten::_weight_int4pack_mm_for_cpu on cpu reads bfloat16 "
                                           "activations; a float32 activation reached a weight bound for bfloat16"):
        quantized_linear(whole.float()[:, 1], bound)


def test_addmm_scales_the_product_by_alpha_before_it_is_stored():
    """512 x 256 ones is 131072, past fp16's 65504: an fp16 kernel storing the product before alpha 0.25 gives inf,
    aten.addmm gives 32768."""
    qw = quantize_tensor(torch.ones(16, 256, dtype=F16), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16).with_pretransposed(True)
    y = quantized_addmm(torch.zeros(16, dtype=F16), torch.full((1, 256), 512.0, dtype=F16), bound, alpha=0.25)
    assert torch.equal(y, torch.full((1, 16), 32768.0, dtype=F16))


def test_addmm_with_beta_zero_does_not_read_the_bias():
    qw = quantize_tensor(torch.ones(16, 64), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F32, "int8")[0], F32).with_pretransposed(True)
    bias = torch.full((16,), float("nan"))
    y = quantized_addmm(bias, torch.ones(1, 64), bound, beta=0)
    assert torch.equal(y, torch.full((1, 16), 64.0))


def test_an_alpha_that_rounds_the_scales_to_zero_is_refused_by_name():
    """fp16 int8 scales of 1/127 times alpha 1e-6 fall below fp16's smallest subnormal: the kernel would return 0 where
    aten.addmm gives about 0.064. alpha 0.5 keeps them."""
    qw = quantize_tensor(torch.ones(16, 64, dtype=F16), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16).with_pretransposed(True)
    x = torch.full((1, 64), 1000.0, dtype=F16)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: 16 of the 16 scales of an int8 weight \(16, 64\) round to "
                                           r"zero or overflow scaled by alpha 1e-06"):
        quantized_addmm(torch.zeros(16, dtype=F16), x, bound, alpha=1e-6)
    assert torch.equal(quantized_addmm(torch.zeros(16, dtype=F16), x, bound, alpha=0.5),
                       torch.full((1, 16), 32000.0, dtype=F16))


def test_an_fp16_activation_the_hadamard_rotation_takes_past_fp16_is_refused_by_name():
    """A group of 64 values of 10000 rotates to a first lane of 80000, past fp16's 65504; 1000 rotates to 8000."""
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: a float16 activation rotated by the Hadamard matrix "
                                           r"\(group 64\) leaves the dtype's range \(80000\)"):
        hadamard_rotate(torch.full((1, 64), 10000.0, dtype=F16), 64)
    rotated = hadamard_rotate(torch.full((1, 64), 1000.0, dtype=F16), 64)
    assert rotated[0, 0].item() == 8000.0 and torch.equal(rotated[0, 1:], torch.zeros(63, dtype=F16))
    assert hadamard_rotate(torch.full((1, 64), 10000.0, dtype=BF16), 64)[0, 0].item() == 79872.0      # bf16 holds it


def test_a_product_past_fp16_is_refused_where_its_bias_would_have_brought_it_back():
    """128 unit int8 weights and fp16 activations of 512: the product 65536 is past fp16's 65504. A bias of -32768
    added first gives 32768 (aten.addmm); the fp16 kernel stores inf before it: refused by name. Without the overflow,
    the bias is added before the narrowing."""
    qw = quantize_tensor(torch.ones(16, 128, dtype=F16), "int8")
    plain = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16)
    bound = plain.with_pretransposed(True)
    bias = torch.full((16,), -32768.0, dtype=F16)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: aten::_weight_int8pack_mm stored a float16 product past the "
                                           "dtype's range before its bias was added"):
        quantized_addmm(bias, torch.full((1, 128), 512.0, dtype=F16), bound)
    with pytest.raises(RuntimeError, match="before its bias was added"):
        quantized_linear(torch.full((1, 128), 512.0, dtype=F16), plain, bias)
    y = quantized_addmm(bias, torch.full((1, 128), 256.0, dtype=F16), bound)
    assert torch.equal(y, torch.zeros(1, 16, dtype=F16))
    # bound in fp32, the fp16 activation computes in fp32: 65536 holds there, the bias is added before the narrowing
    wide = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F32, "int8")[0], F32).with_pretransposed(True)
    y = quantized_addmm(bias, torch.full((1, 128), 512.0, dtype=F16), wide)
    assert torch.equal(y, torch.full((1, 16), 32768.0, dtype=F16))


def test_a_finite_row_past_fp16_is_refused_beside_a_nan_row():
    """One NaN row no longer hides the overflow of another: row 0's product 65536 is past fp16 and is refused by name;
    a batch whose only non-finite products come from its NaN row keeps them (aten.addmm gives NaN there too)."""
    qw = quantize_tensor(torch.ones(16, 128, dtype=F16), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16).with_pretransposed(True)
    bias = torch.full((16,), -32768.0, dtype=F16)
    x = torch.stack([torch.full((128,), 512.0), torch.full((128,), float("nan"))]).to(F16)
    with pytest.raises(RuntimeError, match="before its bias was added"):
        quantized_addmm(bias, x, bound)
    x[0] = 256.0
    y = quantized_addmm(bias, x, bound)
    assert torch.equal(y[0], torch.zeros(16, dtype=F16)) and bool(y[1].isnan().all())


def test_a_bias_scaled_past_fp16_is_added_before_the_narrowing():
    """beta 2 takes a bias of 40000 to 80000, past fp16; the product of -256 x 128 is -32768. aten.addmm adds them
    before it narrows: 47232. Scaled in fp16 first, the bias was inf."""
    qw = quantize_tensor(torch.ones(16, 128, dtype=F16), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F16, "int8")[0], F16).with_pretransposed(True)
    y = quantized_addmm(torch.full((16,), 40000.0, dtype=F16), torch.full((1, 128), -256.0, dtype=F16), bound, beta=2)
    assert torch.equal(y, torch.full((1, 16), 47232.0, dtype=F16))


@pytest.mark.parametrize("dtype", [F16, torch.float32])
@pytest.mark.parametrize("value", [7.0, float("nan")])
def test_alpha_zero_gives_the_scaled_bias_and_no_underflow_refusal(dtype, value):
    """alpha 0 is the zero product, the activation unread: a NaN row gives its scaled bias as aten::addmm does, at an
    fp16 and an fp32 binding alike."""
    qw = quantize_tensor(torch.ones(16, 64, dtype=dtype), "int8")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, dtype, "int8")[0], dtype).with_pretransposed(True)
    y = quantized_addmm(torch.full((16,), 3.0, dtype=dtype), torch.full((1, 64), value, dtype=dtype), bound, alpha=0,
                        beta=2)
    assert torch.equal(y, torch.full((1, 16), 6.0, dtype=dtype))


def test_int4_codes_and_scales_are_the_triton_format():
    """Group 64, scale amax / 7, code q + 8, the even column in the low nibble. Group 0 (amax 7, scale 1): -7, 7, 5, 6
    are codes 1, 15, 13, 14; group 1 (amax 3.5, scale 0.5): 3.5, -3.5, 1, 0 are codes 15, 1, 10, 8."""
    w = torch.tensor([[-7.0, 7.0, 5.0, 6.0] * 16 + [3.5, -3.5, 1.0, 0.0] * 16])
    qw = quantize_tensor(w, "int4")
    assert qw.scale.tolist() == [[1.0, 0.5]] and qw.group_size == 64
    assert qw.data[0, :2].tolist() == [1 | (15 << 4), 13 | (14 << 4)]
    assert qw.data[0, 32:34].tolist() == [15 | (1 << 4), 10 | (8 << 4)]


def test_a_complete_nbxq1_cache_hit_is_bound_to_the_fused_kernel_too(tmp_path, monkeypatch):
    """The second load reads the component from its complete NBXQ1 cache (no weight file read): its weights are bound
    to the CPU int4 kernel as the first load's were."""
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    torch.manual_seed(7)
    dag = {"ops": {"t0": {"op_type": "aten.t", "input_tensor_ids": ["param::w_lin"], "output_tensor_ids": ["t0_out"]},
                   "mm0": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t0_out"]}}}
    raw = {"w_lin": torch.randn(32, 128), "norm.weight": torch.ones(32)}
    reads = []

    class _Loader:
        def __init__(self, _p):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def load_component(self, _c, _dev, _dt, only=None):
            reads.append(1)
            return dict(raw)

    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "manifest.json").write_text("{\"v\": 1}")
    ex = SimpleNamespace(quantize_weights="int4", host_held=None, _dag=dag, device="cpu")

    def load():
        return load_native_or_quantized(ex, None, None, str(tmp_path / "m"), "model", None, None,
                                        weight_loader_cls=_Loader, torch_dtype=F32, only_keys=None)
    assert load()["w_lin"].kernel == "_weight_int4pack_mm_for_cpu"
    cdir = qc.quant_cache_dir(qc.container_quant_fingerprint(str(tmp_path / "m"), "model", F32))
    torch.save({"norm.weight": raw["norm.weight"]}, cdir / "nonquant.pt")
    (cdir / "component_index.json").write_text(
        "{\"mode\": \"int4\", \"quantized_keys\": [\"w_lin\"], \"native_keys\": [\"norm.weight\"]}")
    again = load()
    assert reads == [1], "the second load is the complete cache's"
    assert isinstance(again["w_lin"], QuantizedWeight) and again["w_lin"].kernel == "_weight_int4pack_mm_for_cpu"


def test_a_bound_weight_never_moves_to_another_device_type():
    qw = quantize_tensor(torch.randn(16, 64), "int4")
    bound = bind_fused_gemm(qw, fused_gemm_for("cpu", None, F32, "int4")[0], F32)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a weight bound to aten::_weight_int4pack_mm_for_cpu on cpu "
                                           "cannot move to meta"):
        bound.to("meta")
    assert qw.to("meta").device.type == "meta"                       # unbound, its cache layout moves anywhere
