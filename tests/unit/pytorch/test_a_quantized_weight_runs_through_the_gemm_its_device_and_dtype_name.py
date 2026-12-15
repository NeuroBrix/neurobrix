"""A `--quantize-weights` weight runs through the GEMM a named rule gives for its device type and activation dtype
(pytorch/core/dtype/weight_quant.py), never through a kernel tried and caught.

int8 (`int8_gemm_route`): torch's `_weight_int8pack_mm` where the build registers it for the device and its kernel reads
the activation dtype (CPU and MPS fp32/fp16/bf16, CUDA fp32), else the gpt-fast weight-only GEMM for a half activation
(the int8 weight cast to the activation dtype, the row scales on the output), else refused by name. int4: torch's int4
pack and GEMM for the device type, packed when the weight moves there, refused by name elsewhere. Registrations are
mocked (`weight_quant._registered`): no cell probes a device; the CUDA and MPS packer cells run
only where that device is.

What these cells would do if the code were wrong:
  * a rule that ignores the activation dtype (CUDA fp16 sent to the fp32-only kernel), or a GEMM that tries the int8
    kernel and falls back to gpt-fast on an error: red at the route table and at the refused fp32 activation;
  * the gpt-fast scales dropped, moved onto the weight, or the weight cast to another dtype than the activation's:
    red at the reference and at the recorded aten calls;
  * an fp32 activation sent to the gpt-fast cast (an fp32 copy of the whole weight): red at the refusal;
  * an addmm with alpha or beta other than 1, or another op, run instead of refused: red at the names;
  * an int4 nibble order other than the packers': red at the pack round trips.
"""
from __future__ import annotations

from typing import Optional

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

import neurobrix.pytorch.core.dtype.weight_quant as wq  # noqa: E402
from neurobrix.pytorch.core.dtype.weight_quant import (  # noqa: E402
    QuantizedWeight,
    hadamard_rotate,
    int4_codes,
    int4_kernel_for,
    int4pack_bytes,
    int8_gemm_route,
    load_quantized_tensor,
    quantize_tensor,
    quantized_linear,
    save_quantized_tensor,
)
from neurobrix.pytorch.core.runtime.runtime_quant import (  # noqa: E402
    _is_eligible_linear,
    resolve_quantized_linear_op,
    wrap_compiled_op,
)

F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16


@pytest.fixture(autouse=True)
def _fresh_routes():
    int8_gemm_route.cache_clear()
    yield
    int8_gemm_route.cache_clear()


@pytest.fixture
def registered(monkeypatch):
    """Answers the registration query from the dispatch keys a test names: `registered({"CPU", "MPS"})`."""
    def _set(keys):
        monkeypatch.setattr(wq, "_registered", lambda _op, device_type: wq._DISPATCH_KEYS.get(device_type) in keys)
        int8_gemm_route.cache_clear()
    return _set


class _Calls(TorchDispatchMode):
    """The aten calls made under it, with the shape each returns."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.calls.append((func.overloadpacket.__name__, tuple(out.shape) if isinstance(out, torch.Tensor) else None))
        return out


def dequantize_tensor(qw: QuantizedWeight, *, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """The test reference: an unpacked `QuantizedWeight` restored to a dense `out_dtype` (or `orig_dtype`) weight in its original basis, as
    the graph reads it (`W.T` where `pretransposed`)."""
    if qw.kernel is not None:
        raise RuntimeError(f"ZERO FALLBACK: an {qw.mode} weight packed for aten::{qw.kernel} is read only by that kernel")
    n, k = int(qw.orig_shape[0]), int(qw.orig_shape[1])
    if qw.mode == "int8":
        w = qw.data.float() * qw.scale.float().reshape(n, 1)
    else:
        codes = int4_codes(qw).float() - 8.0
        w = (codes.reshape(n, k // qw.group_size, qw.group_size) * qw.scale.float().unsqueeze(-1)).reshape(n, k)
        if qw.mode == "int4_hadamard":
            w = hadamard_rotate(w, qw.group_size)
    w = w.to(out_dtype if out_dtype is not None else qw.orig_dtype)
    return w.t() if qw.pretransposed else w


def _weight(n=32, k=128, seed=0):
    return torch.randn(n, k, generator=torch.Generator().manual_seed(seed)) / 8


def _x(m=3, k=128, dtype=F32, seed=1):
    return torch.randn(m, k, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _reference(x, qw, bias=None):
    """The fp32 product of the activation and the dequantized weight (`x @ W.T + bias`)."""
    y = x.float() @ dequantize_tensor(qw, out_dtype=F32).t()
    return y + bias.float() if bias is not None else y


def _close(y, ref, dtype):
    tol = {F32: 1e-5, F16: 2e-3, BF16: 2e-2}[dtype]
    return float((y.float() - ref).abs().max()) <= tol * float(ref.abs().max())


# ---------------------------------------------------------------------------
# The int8 route: one rule, keyed on the device type and the activation dtype
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device_type, dtype, keys, route", [
    ("cpu", F32, {"CPU"}, "int8pack"), ("cpu", F16, {"CPU"}, "int8pack"), ("cpu", BF16, {"CPU"}, "int8pack"),
    ("mps", F32, {"MPS"}, "int8pack"), ("mps", F16, {"MPS"}, "int8pack"), ("mps", BF16, {"MPS"}, "int8pack"),
    ("cuda", F32, {"CUDA"}, "gpt_fast"),
    ("cuda", F16, {"CUDA"}, "gpt_fast"), ("cuda", BF16, {"CUDA"}, "gpt_fast"),
])
def test_the_int8_route_is_named_per_device_type_and_activation_dtype(device_type, dtype, keys, route, registered):
    registered(keys)
    assert int8_gemm_route(device_type, dtype) == route


def test_the_mps_route_is_read_from_the_registration_not_from_a_device(registered):
    registered({"MPS"})
    assert int8_gemm_route("mps", F16) == "int8pack"
    registered(set())
    assert int8_gemm_route("mps", F16) == "gpt_fast"
    assert int8_gemm_route("mps", F32) == "gpt_fast"


def test_the_cuda_int8pack_kernel_is_never_taken_even_where_torch_registers_it(registered):
    registered({"CUDA"})
    assert all(int8_gemm_route("cuda", d) == "gpt_fast" for d in (F32, F16, BF16))


def test_an_activation_no_int8_gemm_reads_is_refused_by_name_never_cast(registered):
    registered(set())
    assert int8_gemm_route("cpu", torch.float64) is None
    qw, x = quantize_tensor(_weight(), "int8"), _x(dtype=torch.float64)
    with _Calls() as seen, pytest.raises(RuntimeError) as err:
        quantized_linear(x, qw)
    assert str(err.value) == ("ZERO FALLBACK: an int8 weight has no GEMM for a float64 activation on cpu: this torch "
                              "build registers no aten::_weight_int8pack_mm reading it there")
    assert not any(name in ("_weight_int8pack_mm", "mm", "addmm", "_to_copy") for name, _ in seen.calls), seen.calls


@pytest.mark.parametrize("dtype", [F32, F16, BF16])
def test_the_int8pack_route_runs_the_int8_kernel_within_tolerance_in_the_activation_dtype(dtype, registered):
    registered({"CPU"})
    qw = quantize_tensor(_weight(), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(32).to(dtype)
    with _Calls() as seen:
        y = quantized_linear(x, qw, bias)
    assert [n for n, _ in seen.calls].count("_weight_int8pack_mm") == 1
    assert y.dtype == dtype and y.shape == (3, 32)
    assert _close(y, _reference(x, qw, bias), dtype)


@pytest.mark.parametrize("dtype", [F16, BF16])
def test_the_gpt_fast_route_casts_the_weight_to_the_activation_dtype_and_scales_the_output(dtype, registered):
    registered(set())                        # a device whose torch has no int8 kernel reading half activations
    qw = quantize_tensor(_weight(), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(32).to(dtype)
    linear_weights = []
    real_linear = F.linear

    def spy(a, w, b=None):
        linear_weights.append(w)
        return real_linear(a, w, b)

    wq.F.linear, restore = spy, wq.F.linear
    try:
        with _Calls() as seen:
            y = quantized_linear(x, qw, bias)
    finally:
        wq.F.linear = restore
    (w,) = linear_weights
    assert w.dtype == dtype and torch.equal(w, qw.data.to(dtype)), "the GEMM reads the int8 codes in the activation dtype"
    names = [n for n, _ in seen.calls]
    assert "_weight_int8pack_mm" not in names
    muls = [shape for n, shape in seen.calls if n == "mul"]
    assert muls == [(3, 32)], f"the scales multiply the [M, N] output once, never the weight: {seen.calls}"
    assert y.dtype == dtype and y.shape == (3, 32)
    assert _close(y, _reference(x, qw, bias), dtype)


@pytest.mark.parametrize("dtype, slices", [(F16, 1), (BF16, 1), (F32, 2)])
@pytest.mark.parametrize("n", [32, 33])
def test_the_gpt_fast_cast_is_taken_in_row_slices_no_wider_than_a_half_weight(dtype, slices, n, registered):
    """An fp32 activation (the CUDA route now) casts the int8 weight in row slices, each at most the bytes of the whole
    weight at a half dtype (one row more where the rows do not divide); the product equals the one unsliced cast, the
    last partial slice included (n 33)."""
    registered(set())
    assert wq.cast_slices(dtype) == slices
    qw = quantize_tensor(_weight(n=n), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(n).to(dtype)
    casts = []
    real_linear = F.linear

    def spy(a, w, b=None):
        casts.append(tuple(w.shape))
        return real_linear(a, w, b)

    wq.F.linear, restore = spy, wq.F.linear
    try:
        y = quantized_linear(x, qw, bias)
    finally:
        wq.F.linear = restore
    assert len(casts) == slices and sum(r for r, _ in casts) == n, casts
    assert max(r for r, _ in casts) == -(-n // slices), "every slice but the last takes the same rows"
    whole = (real_linear(x, qw.data.to(dtype)) * qw.scale.to(dtype) + bias)
    assert y.shape == (3, n) and _close(y, whole.float(), dtype)
    assert _close(y, _reference(x, qw, bias), dtype)


def test_a_dropped_or_misplaced_gpt_fast_scale_leaves_the_reference(registered):
    """The scales are not 1: a GEMM without them (or with them twice) is far from the reference."""
    registered(set())
    qw = quantize_tensor(_weight() * 40, "int8").to("cpu")
    x = _x(dtype=F16)
    ref = _reference(x, qw)
    assert not _close(F.linear(x, qw.data.to(F16)).float(), ref, F16)
    assert _close(quantized_linear(x, qw), ref, F16)


# ---------------------------------------------------------------------------
# The dispatch: the Triton twin's
# ---------------------------------------------------------------------------

def test_addmm_with_alpha_or_beta_other_than_one_is_refused_by_name():
    op = resolve_quantized_linear_op("addmm", torch.ops.aten.addmm)
    qw = quantize_tensor(_weight(), "int8")
    for beta, alpha in ((0.5, 1.0), (1.0, 2.0)):
        with pytest.raises(ValueError) as err:
            op(torch.zeros(32), _x(), qw, beta=beta, alpha=alpha)
        assert str(err.value) == f"ZERO FALLBACK: quantized_addmm requires alpha=1, beta=1 (got {alpha}, {beta})"
    dense = _weight().t()
    assert torch.equal(op(torch.ones(32), _x(), dense, beta=0.5, alpha=2.0),
                       torch.addmm(torch.ones(32), _x(), dense, beta=0.5, alpha=2.0))


def test_a_quantized_gemm_reads_the_activation_the_dtype_engine_casts_for_its_op(registered):
    """The dispatch sits inside the dtype engine (`wrap_compiled_op`): an op the engine pins to fp32 reaches the
    quantized GEMM in fp32 (gpt-fast forms its product before the scales: fed fp16, a pinned op would overflow), and
    the dense op the dispatch falls back to is cast the same way."""
    registered(set())
    compiled, seen = [], []
    real = wq.quantized_linear

    class _Upcasting:
        def compile_op(self, op_type, func, attrs, op_uid=None):
            compiled.append((op_type, op_uid))
            return lambda x, w, b=None: func(x.float(), w if isinstance(w, QuantizedWeight) else w.float(),
                                             None if b is None else b.float())

    def spy(x, w, bias=None):
        seen.append(x.dtype)
        return real(x, w, bias=bias)

    import neurobrix.pytorch.core.runtime.runtime_quant as rq
    rq.quantized_linear, restore = spy, rq.quantized_linear
    try:
        op = wrap_compiled_op(_Upcasting(), True, "linear", torch.ops.aten.linear, "u1", {})
        assert compiled == [("aten::linear", "u1")]
        qw = quantize_tensor(_weight(), "int8").to("cpu")
        x = _x(dtype=F16)
        assert op(x, qw).dtype == F32 and seen == [F32]
        assert op(x, _weight().to(F16)).dtype == F32 and seen == [F32]
    finally:
        rq.quantized_linear = restore
    assert wrap_compiled_op(_Upcasting(), False, "linear", torch.ops.aten.linear, "u2", {})(x, _weight().to(F16)).dtype == F32


def test_an_unsupported_op_is_refused_by_name():
    with pytest.raises(ValueError) as err:
        resolve_quantized_linear_op("bmm", torch.ops.aten.bmm)
    assert str(err.value) == "ZERO FALLBACK: unsupported quantized linear op 'bmm'"


@pytest.mark.parametrize("op_name", ["mm", "matmul", "addmm", "linear"])
def test_each_linear_op_runs_a_quantized_weight_as_x_at_w_t(op_name, registered):
    registered({"CPU"})
    qw = quantize_tensor(_weight(), "int8").to("cpu").with_pretransposed(True)
    x = _x()
    op = resolve_quantized_linear_op(op_name, getattr(torch.ops.aten, op_name))
    y = op(torch.zeros(32), x, qw) if op_name == "addmm" else op(x, qw)
    assert _close(y, _reference(x, qw.with_pretransposed(False)), F32)


# ---------------------------------------------------------------------------
# int4: torch's pack, the nibble rule, the refusals
# ---------------------------------------------------------------------------

def test_the_nibble_rule_even_column_low_and_code_minus_eight():
    w = torch.zeros(16, 64)
    w[0, 0], w[0, 1] = -1.0, 1.0                 # group scale 1/7: codes -7 and 7, stored 1 and 15
    qw = quantize_tensor(w, "int4")
    assert qw.data[0, 0].item() == 1 | (15 << 4)
    assert int4_codes(qw)[0, :2].tolist() == [1, 15]
    assert int4pack_bytes(qw)[0, 0].item() == (1 << 4) | 15          # the CUDA/MPS packer: even column high
    assert qw.scale.shape == (16, 1) and qw.scale[1, 0].item() == pytest.approx(1e-8)


def test_an_int8_weight_keeps_one_scale_a_row_and_a_zero_row_scale_of_1e_8(tmp_path):
    w = _weight(4, 64)
    w[2] = 0.0
    qw = quantize_tensor(w, "int8")
    assert qw.scale.shape == (4,) and qw.scale.dtype == F32 and qw.scale[2].item() == pytest.approx(1e-8)
    back = load_quantized_tensor(save_quantized_tensor(qw, tmp_path / "w.nbxq1"))
    assert torch.equal(back.data, qw.data) and torch.equal(back.scale, qw.scale) and back.orig_dtype == F32


def test_the_cpu_int4_pack_round_trip_equals_the_dequantized_weight():
    qw = quantize_tensor(_weight(32, 128), "int4")
    packed = qw.to("cpu")
    assert packed.kernel == "_weight_int4pack_mm_for_cpu"
    eye = torch.eye(128)
    got = torch.ops.aten._weight_int4pack_mm_for_cpu(eye, packed.data, 64, packed.scale)      # I @ W.T
    assert torch.equal(got.t(), dequantize_tensor(qw, out_dtype=F32))


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_the_device_int4_pack_round_trip_equals_the_dequantized_weight(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)):
        pytest.skip("needs a CUDA card of compute capability 8.0 or above")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("needs an MPS device")
    qw = quantize_tensor(_weight(32, 128), "int4")
    packed = qw.to(device)
    dtype = BF16 if device == "cuda" else F32
    eye = torch.eye(128, dtype=dtype, device=device)
    got = torch.ops.aten._weight_int4pack_mm(eye, packed.data, 64, packed.scale.to(dtype))
    assert torch.equal(got.t().float().cpu(), dequantize_tensor(qw, out_dtype=F32).to(dtype).float())


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
@pytest.mark.parametrize("dtype", [F32, F16, BF16])
def test_the_cpu_int4_gemm_is_within_tolerance_of_the_dequantized_product(mode, dtype):
    qw = quantize_tensor(_weight(32, 128), mode)
    x = _x(dtype=dtype)
    y = quantized_linear(x, qw.to("cpu"))
    assert y.dtype == dtype
    assert _close(y, _reference(x, qw), dtype)


@pytest.mark.parametrize("device_type, capability, keys, why", [
    ("cuda", (7, 0), {"CUDA"}, "ZERO FALLBACK: aten::_weight_int4pack_mm is built for compute capability 8.0 and "
                               "above; the device has 7.0"),
    ("cpu", None, set(), "ZERO FALLBACK: this torch build registers no CPU kernel for "
                         "aten::_convert_weight_to_int4pack_for_cpu"),
    ("xpu", None, {"XPU"}, "ZERO FALLBACK: torch has no int4 weight GEMM on xpu"),
])
def test_a_device_without_an_int4_kernel_is_refused_by_name(device_type, capability, keys, why, registered):
    registered(keys)
    with pytest.raises(RuntimeError) as err:
        int4_kernel_for(device_type, capability)
    assert str(err.value) == why


def test_an_int4_activation_the_kernel_does_not_read_is_refused_by_name(monkeypatch):
    packed = quantize_tensor(_weight(32, 128), "int4").to("cpu")
    monkeypatch.setitem(wq.INT4_GEMMS, "cpu", wq.INT4_GEMMS["cpu"]._replace(dtypes=(BF16,)))
    with pytest.raises(RuntimeError) as err:
        quantized_linear(_x(dtype=F32), packed)
    assert str(err.value) == "ZERO FALLBACK: aten::_weight_int4pack_mm_for_cpu on cpu reads bfloat16 activations, not float32"


def test_an_int4_weight_whose_rows_no_packing_tiles_stays_dense():
    assert _is_eligible_linear(torch.zeros(32, 128), "int4", 64)
    assert not _is_eligible_linear(torch.zeros(40, 128), "int4", 64)          # 40 rows: not a multiple of 16
    assert not _is_eligible_linear(torch.zeros(32, 96), "int4", 64)           # 96 columns: not a whole group
    assert _is_eligible_linear(torch.zeros(40, 96), "int8", 64)


def test_a_packed_weight_never_moves_to_another_device_type():
    packed = quantize_tensor(_weight(32, 128), "int4").to("cpu")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: an int4 weight packed for aten::_weight_int4pack_mm_for_cpu"):
        packed.to("meta")


def test_hadamard_rotation_is_its_own_inverse_and_int4_hadamard_dequantizes_to_the_original_basis():
    x = _x(4, 128)
    assert torch.allclose(hadamard_rotate(hadamard_rotate(x, 64), 64), x, atol=1e-5)
    unit = torch.zeros(1, 64)
    unit[0, 0] = 1.0
    assert torch.equal(hadamard_rotate(unit, 64), torch.full((1, 64), 0.125))       # the first column of H / 8
    w = _weight(32, 128)
    err = (dequantize_tensor(quantize_tensor(w, "int4_hadamard"), out_dtype=F32) - w).abs().max().item()
    assert err < 0.25 * w.abs().max().item()


def test_an_fp16_activation_the_hadamard_rotation_takes_past_fp16_is_refused_by_name():
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a float16 activation rotated by the Hadamard matrix"):
        hadamard_rotate(torch.full((1, 64), 10000.0, dtype=F16), 64)
    assert hadamard_rotate(torch.full((1, 64), 10000.0, dtype=BF16), 64)[0, 0].item() == 79872.0      # bf16 holds it


def test_the_nbxq1_file_round_trips_an_int4_hadamard_weight(tmp_path):
    qw = quantize_tensor(_weight(32, 128), "int4_hadamard").with_pretransposed(True)
    back = load_quantized_tensor(save_quantized_tensor(qw, tmp_path / "w.nbxq1"))
    assert isinstance(back, QuantizedWeight) and back.kernel == "_weight_int4pack_mm_for_cpu"
    assert back.mode == "int4_hadamard" and back.pretransposed and back.group_size == 64
    x = _x(dtype=F32)
    assert _close(quantized_linear(x, back), _reference(x, qw.with_pretransposed(False)), F32)
