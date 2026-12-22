"""A `--quantize-weights` weight runs through the GEMM a named rule gives for its device type and activation dtype
(pytorch/core/dtype/weight_quant.py), never through a kernel tried and caught.

int8 (`int8_gemm_route`): torch's `_weight_int8pack_mm` where the build registers it for the device and its kernel reads
the activation dtype (CPU and MPS fp32/fp16/bf16), else a gpt-fast weight-only GEMM ("cast" fp32, "cast_fp32_out" a half
GEMV of at most `int8_gemv_rows()` rows where `aten::mm.dtype` is registered, "dequantize" any other half GEMM), else
refused by name. int4: torch's int4
pack and GEMM for the device type, packed when the weight moves there, refused by name elsewhere. Registrations are
mocked (`weight_quant._registered`): no cell probes a device; the CUDA and MPS packer cells run
only where that device is.

What these cells would do if the code were wrong:
  * a rule that ignores the activation dtype (CUDA fp16 sent to the fp32-only kernel), or a GEMM that tries the int8
    kernel and falls back to gpt-fast on an error: red at the route table and at the refused fp32 activation;
  * the gpt-fast scales dropped, moved onto the weight, or the weight cast to another dtype than the activation's:
    red at the reference and at the recorded aten calls;
  * a half product formed unscaled in the half dtype, or a scale rounded to it: red at the overflow and underflow
    cases, on both half routes;
  * the GEMV cut moved by one row, or the half routes swapped: red at the cells on both sides of the cut, which bound
    the fp32 output at the cut and find none past it;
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
    """Answers the registration query from the dispatch keys a test names: `registered({"CPU", "MPS"})` for the
    int8pack kernel, `"mm.dtype@CUDA"` for `aten::mm.dtype` on that key."""
    def _set(keys):
        def _answer(op, device_type, overload="default"):
            key = wq._DISPATCH_KEYS.get(device_type)
            return (key in keys) if overload == "default" else (f"{op}.{overload}@{key}" in keys)
        monkeypatch.setattr(wq, "_registered", _answer)
        int8_gemm_route.cache_clear()
    return _set


class _Calls(TorchDispatchMode):
    """The aten calls made under it, with the shape each returns (`calls`) and the dtypes of its tensor arguments
    (`dtypes`)."""
    def __init__(self):
        super().__init__()
        self.calls, self.dtypes = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        self.calls.append((name, tuple(out.shape) if isinstance(out, torch.Tensor) else None))
        self.dtypes.append((name, tuple(a.dtype for a in args if isinstance(a, torch.Tensor))))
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
    ("cpu", F32, {"CPU"}, "int8pack"), ("cpu", F16, {"CPU"}, "dequantize"), ("cpu", BF16, {"CPU"}, "int8pack"),
    ("mps", F32, {"MPS"}, "int8pack"), ("mps", F16, {"MPS"}, "dequantize"), ("mps", BF16, {"MPS"}, "int8pack"),
    ("cpu", F16, {"CPU", "mm.dtype@CPU"}, "cast_fp32_out"),
    ("cuda", F32, {"CUDA", "mm.dtype@CUDA"}, "cast"),
    ("cuda", F16, {"CUDA", "mm.dtype@CUDA"}, "cast_fp32_out"), ("cuda", BF16, {"CUDA", "mm.dtype@CUDA"}, "cast_fp32_out"),
    ("cuda", F16, {"CUDA"}, "dequantize"), ("cpu", F16, set(), "dequantize"), ("cpu", F32, set(), "cast"),
])
def test_the_int8_route_is_named_per_device_type_and_activation_dtype(device_type, dtype, keys, route, registered):
    registered(keys)
    assert int8_gemm_route(device_type, dtype, 1) == route


def test_the_mps_route_is_read_from_the_registration_not_from_a_device(registered):
    registered({"MPS"})
    assert int8_gemm_route("mps", BF16, 1) == "int8pack"
    registered(set())
    assert int8_gemm_route("mps", BF16, 1) == "dequantize"
    assert int8_gemm_route("mps", F32, 1) == "cast"


def test_the_cuda_int8pack_kernel_is_never_taken_even_where_torch_registers_it(registered):
    registered({"CUDA", "mm.dtype@CUDA"})
    assert [int8_gemm_route("cuda", d, 1) for d in (F32, F16, BF16)] == ["cast", "cast_fp32_out", "cast_fp32_out"]


def test_an_activation_no_int8_gemm_reads_is_refused_by_name_never_cast(registered):
    registered(set())
    assert int8_gemm_route("cpu", torch.float64, 1) is None
    qw, x = quantize_tensor(_weight(), "int8"), _x(dtype=torch.float64)
    with _Calls() as seen, pytest.raises(RuntimeError) as err:
        quantized_linear(x, qw)
    assert str(err.value) == ("ZERO FALLBACK: an int8 weight has no GEMM for a float64 activation on cpu: this torch "
                              "build registers no aten::_weight_int8pack_mm reading it there")
    assert not any(name in ("_weight_int8pack_mm", "mm", "addmm", "_to_copy") for name, _ in seen.calls), seen.calls


@pytest.mark.parametrize("dtype", [F32, BF16])
def test_the_int8pack_route_runs_the_int8_kernel_within_tolerance_in_the_activation_dtype(dtype, registered):
    registered({"CPU"})
    qw = quantize_tensor(_weight(), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(32).to(dtype)
    with _Calls() as seen:
        y = quantized_linear(x, qw, bias)
    assert [n for n, _ in seen.calls].count("_weight_int8pack_mm") == 1
    assert y.dtype == dtype and y.shape == (3, 32)
    assert _close(y, _reference(x, qw, bias), dtype)


@pytest.fixture
def mm_dtype_on_cpu(monkeypatch):
    """`aten::mm.dtype` as the CUDA kernel computes it (half operands, the fp32 product), for a card-less cell: torch
    registers it for CUDA alone. Records the operand dtypes and the asked output dtype of each call."""
    calls = []
    real_mm = torch.mm

    def mm(a, b, *, out_dtype=None, **kw):
        if out_dtype is None:
            return real_mm(a, b, **kw)
        calls.append((a.dtype, b.dtype, out_dtype))
        return real_mm(a.to(out_dtype), b.to(out_dtype))
    monkeypatch.setattr(torch, "mm", mm)
    return calls


def _linear_spy(monkeypatch):
    seen = []
    real = F.linear

    def spy(a, w, b=None):
        seen.append((tuple(w.shape), w.dtype))
        return real(a, w, b)
    monkeypatch.setattr(wq.F, "linear", spy)
    return seen


@pytest.mark.parametrize("n", [32, 33])
def test_the_fp32_cast_route_casts_in_two_row_slices_and_scales_the_fp32_output(n, registered, monkeypatch):
    registered(set())
    assert wq.cast_slices("cast", F32) == 2 and wq.route_transient("cast", F32) == (2, 4, 0)
    qw = quantize_tensor(_weight(n=n), "int8").to("cpu")
    x, bias = _x(dtype=F32), torch.randn(n)
    seen = _linear_spy(monkeypatch)
    y = quantized_linear(x, qw, bias)
    assert seen == [((-(-n // 2), 128), F32), ((n - -(-n // 2), 128), F32)], seen
    assert y.dtype == F32 and y.shape == (3, n) and _close(y, _reference(x, qw, bias), F32)


@pytest.mark.parametrize("dtype", [F16, BF16])
@pytest.mark.parametrize("n", [32, 33])
def test_the_dequantize_route_scales_the_codes_in_fp32_before_the_product_in_three_slices(dtype, n, registered,
                                                                                          monkeypatch):
    """A half activation where the device has no `aten::mm.dtype`: each slice holds its fp32 scaled copy and the
    copy rounded to the activation dtype (6 bytes an element at fp16), so three slices keep it within a half weight."""
    registered(set())
    assert wq.cast_slices("dequantize", dtype) == 3 and wq.route_transient("dequantize", dtype) == (3, 6, 0)
    qw = quantize_tensor(_weight(n=n), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(n).to(dtype)
    seen = _linear_spy(monkeypatch)
    y = quantized_linear(x, qw, bias)
    rows = -(-n // 3)
    assert [s for s, _ in seen] == [(rows, 128), (rows, 128), (n - 2 * rows, 128)] and {d for _, d in seen} == {dtype}
    assert y.dtype == dtype and y.shape == (3, n) and _close(y, _reference(x, qw, bias), dtype)


@pytest.mark.parametrize("dtype", [F16, BF16])
def test_the_fp32_out_route_stores_the_half_product_in_fp32_and_scales_it_there(dtype, registered, mm_dtype_on_cpu):
    registered({"mm.dtype@CPU"})
    assert wq.route_transient("cast_fp32_out", dtype) == (1, 2, 4)
    qw = quantize_tensor(_weight(), "int8").to("cpu")
    x, bias = _x(dtype=dtype), torch.randn(32).to(dtype)
    y = quantized_linear(x, qw, bias)
    assert mm_dtype_on_cpu == [(dtype, dtype, F32)], "one GEMM of half operands, its product stored in fp32"
    assert y.dtype == dtype and y.shape == (3, 32) and _close(y, _reference(x, qw, bias), dtype)


class _Outputs(TorchDispatchMode):
    """The shape and dtype of every tensor an aten call returns under it."""
    def __init__(self):
        super().__init__()
        self.outs = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.outs.append((func.overloadpacket.__name__, tuple(out.shape), out.dtype))
        return out


def test_the_gemv_cut_is_the_triton_twin_s_word_rule():
    """M * 8 <= 32: four rows of an int8 GEMM are a matrix-vector product (the Triton twin's library cut)."""
    assert wq.int8_gemv_rows() == 4 == 32 // wq.INT8_BITS


@pytest.mark.parametrize("dtype", [F16, BF16])
@pytest.mark.parametrize("past", [0, 1])
def test_a_half_gemm_takes_fp32_out_at_the_cut_and_dequantize_one_row_past_it(dtype, past, registered,
                                                                             mm_dtype_on_cpu):
    """At the cut the GEMM stores its product in fp32, an output of at most cut x N x 4 bytes; one row past it the
    weight is scaled in fp32 before the product and no fp32 output is ever held. Both within the reference."""
    registered({"mm.dtype@CPU"})
    cut, n = wq.int8_gemv_rows(), 32
    rows = cut + past
    route = "dequantize" if past else "cast_fp32_out"
    assert int8_gemm_route("cpu", dtype, rows) == route
    qw = quantize_tensor(_weight(n=n), "int8").to("cpu")
    x = _x(m=rows, dtype=dtype)
    with _Outputs() as seen:
        y = quantized_linear(x, qw)
    widened = [shape for _, shape, dt in seen.outs if dt == F32 and shape[-1:] == (n,) and len(shape) == 2
               and shape[0] == rows]
    if past:
        assert mm_dtype_on_cpu == [] and widened == [], (mm_dtype_on_cpu, widened)
    else:
        assert mm_dtype_on_cpu == [(dtype, dtype, F32)] and widened
        assert max(r * c * 4 for r, c in widened) <= cut * n * 4
    assert y.dtype == dtype and y.shape == (rows, n) and _close(y, _reference(x, qw), dtype)


@pytest.mark.parametrize("keys, dtype, transients", [
    ({"mm.dtype@CUDA"}, F16, ((1, 2, 16), (3, 6, 0))), ({"mm.dtype@CUDA"}, BF16, ((1, 2, 16), (3, 6, 0))),
    ({"mm.dtype@CUDA"}, F32, ((2, 4, 0),)), (set(), F16, ((3, 6, 0),)), ({"CPU"}, BF16, ()),
    ({"CPU"}, F16, ((3, 6, 0),)),
])
def test_the_route_transients_prism_prices_are_read_from_the_route_and_its_cut(keys, dtype, transients, registered):
    """Prism prices every route a device takes (`int8_gemm_transients`): the GEMV's fp32 output is at most cut rows of
    4 bytes a column, the larger GEMM's none."""
    registered(keys)
    device = "cpu" if "CPU" in keys else "cuda"
    assert wq.int8_gemm_transients(device, dtype) == transients


def _within(y, ref, tol):
    """`y` within `tol` of the fp32 reference, relative to its largest magnitude (`tol` an fp16 tolerance or a
    fraction)."""
    tol = {F16: 2e-3}.get(tol, tol)
    return float((y.float() - ref).abs().max()) <= tol * float(ref.abs().max())


def _overflowing_case():
    """A row whose weights are small (its scale small) under a large activation: the real output fits fp16, the
    product of the unscaled int8 codes does not (up to 127 times the row scale's inverse)."""
    w = torch.full((8, 128), 1e-3)
    w[1:] = torch.randn(7, 128) / 8
    x = torch.full((2, 128), 40.0)
    qw = quantize_tensor(w, "int8").to("cpu")
    assert float((x.float() @ qw.data.float().t()).abs().max()) > 65504, "the unscaled product must pass fp16's range"
    return x, qw, F16


def _underflowing_case():
    """Weights of 2**-20: the row scale is clamped to 1e-8, under fp16's smallest subnormal, while the real output
    (64 ones times 2**-20, about 6.1e-5) is an fp16 normal number. The dequantized weight (95e-8) is itself an fp16
    subnormal, so the product is held to 1 % of the reference, not to fp16's normal tolerance."""
    qw = quantize_tensor(torch.full((8, 64), 2.0 ** -20), "int8").to("cpu")
    assert float(qw.scale.to(F16).max()) == 0.0, "the scale rounded to fp16 must be lost"
    return torch.ones(2, 64), qw, 1e-2


@pytest.mark.parametrize("case", [_overflowing_case, _underflowing_case])
@pytest.mark.parametrize("route_keys, rows, route", [
    (set(), 2, "dequantize"), ({"mm.dtype@CPU"}, 2, "cast_fp32_out"), ({"mm.dtype@CPU"}, 5, "dequantize")])
def test_a_half_product_never_rounds_unscaled_and_a_scale_never_rounds(case, route_keys, rows, route, registered,
                                                                      mm_dtype_on_cpu):
    """Both half routes on the overflow and the underflow (CodeRabbit) cases, "dequantize" also past the GEMV cut of
    a device that registers `aten::mm.dtype`: finite, non-zero, and the fp32 reference within fp16 tolerance. The old
    order (an fp16 product, then the scales cast to fp16) is shown wrong on each."""
    registered(route_keys)
    x, qw, tol = case()
    x = x[:1].expand(rows, -1).to(F16)
    assert int8_gemm_route("cpu", F16, rows) == route
    ref = _reference(x, qw)
    old = F.linear(x, qw.data.to(F16)) * qw.scale.to(F16)
    assert not (torch.isfinite(old).all() and _within(old, ref, tol)), "the case must break the old order"
    y = quantized_linear(x, qw)
    assert torch.isfinite(y).all() and bool((y != 0).all()) and _within(y, ref, tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="aten::mm.dtype runs on a CUDA card")
@pytest.mark.parametrize("case", [_overflowing_case, _underflowing_case])
@pytest.mark.parametrize("rows, route", [(4, "cast_fp32_out"), (5, "dequantize")])
def test_the_cuda_half_routes_hold_both_cases_on_the_card(case, rows, route):
    int8_gemm_route.cache_clear()
    x, qw, tol = case()
    x = x[:1].expand(rows, -1)
    ref = _reference(x.to(F16), qw)
    x, qw = x.to("cuda", F16), qw.to("cuda")
    assert int8_gemm_route("cuda", F16, rows) == route
    y = quantized_linear(x, qw)
    assert torch.isfinite(y).all() and _within(y.cpu(), ref, tol)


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


@pytest.mark.parametrize("op_name", ["linear", "mm", "addmm", "matmul"])
def test_the_resolver_hands_a_quantized_weight_to_its_gemm_through_the_dtype_engine(op_name, registered, monkeypatch):
    """Wired as the executor compiles an op (`CompiledOpResolver.get_op_func`, `use_quantized_weights`): a
    `QuantizedWeight` reaches the quantized dispatch; a resolver without the flag never does."""
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    registered({"CPU"})
    seen = []
    real = wq._int8_gemm
    monkeypatch.setattr(wq, "_int8_gemm", lambda x2, w: (seen.append(op_name), real(x2, w))[1])
    qw = quantize_tensor(_weight(), "int8").to("cpu").with_pretransposed(op_name != "linear")
    x = _x()

    def call(resolver):
        op = resolver.get_op_func(op_name, {}, op_uid="u")
        return op(torch.zeros(32), x, qw) if op_name == "addmm" else op(x, qw)
    y = call(CompiledOpResolver(torch.device("cpu"), torch.float32, use_quantized_weights=True))
    assert seen == [op_name] and _close(y, _reference(x, qw.with_pretransposed(False)), F32)
    with pytest.raises(Exception):
        call(CompiledOpResolver(torch.device("cpu"), torch.float32))
    assert seen == [op_name]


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
    want = dequantize_tensor(qw, out_dtype=F32).to(dtype).float()
    # torch's Metal kernel subtracts the zero point after scaling: two fp32 roundings, never a wrong nibble (one step
    # of the 4-bit grid is a million times this bound)
    rtol = 0.0 if device == "cuda" else 8 * torch.finfo(F32).eps
    assert torch.allclose(got.t().float().cpu(), want, rtol=rtol, atol=0.0)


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


def _tiny_rows(n, k, amax):
    """[n, k] weights of magnitude up to `amax` (each row a step of 0.5 to 1 x `amax`), a third of them negative: a
    small `amax` puts the row (or group) scale among fp16's subnormals or under them."""
    sign = torch.where(torch.arange(k) % 3 == 0, -1.0, 1.0)
    return (torch.linspace(0.5, 1.0, n).unsqueeze(1) * amax * sign).contiguous()


@pytest.mark.parametrize("keys", [{"CPU"}, {"CPU", "mm.dtype@CPU"}])
@pytest.mark.parametrize("rows", [1, 5])
def test_an_fp16_int8_gemm_never_reads_its_row_scale_in_fp16_where_the_int8_kernel_is_registered(keys, rows,
                                                                                              registered,
                                                                                              mm_dtype_on_cpu):
    """Weights of 1e-4 over K 4096 (fp16 normals, an fp16 checkpoint holds them): the row scale (up to 7.9e-7) is an
    fp16 subnormal, a few steps of 2^-24, so read in fp16 it is off by percents. The CPU int8 kernel reads its scales
    in the activation dtype, so an fp16 activation takes the half gpt-fast routes (fp32 scales) even where the kernel
    is registered: the output holds the fp32 reference within fp16 tolerance, where the fp16 scale does not."""
    registered(keys)
    qw = quantize_tensor(_tiny_rows(8, 4096, 1e-4), "int8").to("cpu")
    x = torch.ones(rows, 4096, dtype=F16)
    old = (x.float() @ qw.data.float().t()) * qw.scale.to(F16).float()
    assert not _within(old, _reference(x, qw), F16), "the case must break a scale read in fp16"
    assert int8_gemm_route("cpu", F16, rows) != "int8pack"
    with _Calls() as seen:
        y = quantized_linear(x, qw)
    assert "_weight_int8pack_mm" not in [n for n, _ in seen.calls]
    assert y.dtype == F16 and _within(y, _reference(x, qw), F16)


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_an_fp16_int4_gemm_runs_the_kernel_in_fp32_so_its_group_scale_never_rounds_to_fp16(mode):
    """Weights of 3e-7: each group scale (about 4e-8) is under fp16's smallest subnormal, so the kernel fed fp16 scales
    loses the weight. An fp16 activation runs the kernel in fp32 (`INT4_RUN_DTYPES`): activation and scales unrounded,
    the output rounded once to fp16, within fp16 tolerance of the fp32 reference."""
    qw = quantize_tensor(_tiny_rows(32, 4096, 3e-7), mode)
    x = torch.ones(3, 4096, dtype=F16)
    with _Calls() as seen:
        y = quantized_linear(x, qw.to("cpu"))
    kernel = [d for n, d in seen.dtypes if n == "_weight_int4pack_mm_for_cpu"]
    block = wq.int4_row_block(32, 4096, F32, rotate=mode == "int4_hadamard")
    assert len(kernel) == -(-3 // block) and {(d[0], d[-1]) for d in kernel} == {(F32, F32)}, kernel
    assert y.dtype == F16 and bool((y != 0).all()) and _within(y, _reference(x, qw), F16)


def test_an_fp16_int4_gemm_over_a_wide_activation_range_is_closer_run_in_fp32_than_in_bf16():
    """An fp16 activation over [1, 60000], K 4096: the kernel run in fp32 holds the fp32 reference within fp16
    tolerance, and nearer than the same kernel run in bf16 (8 mantissa bits for the activation, against fp16's 11):
    fp32 keeps the activation fp16 gave."""
    qw = quantize_tensor(torch.randn(32, 4096, generator=torch.Generator().manual_seed(3)) * 1e-4, "int4")
    packed = qw.to("cpu")
    x = (1 + torch.rand(4, 4096, generator=torch.Generator().manual_seed(4)) * 59999).to(F16)
    ref = _reference(x, qw)
    y = quantized_linear(x, packed)
    bf16 = torch.ops.aten._weight_int4pack_mm_for_cpu(x.to(BF16), packed.data, qw.group_size,
                                                      packed.scale.to(BF16)).to(F16)
    err = float((y.float() - ref).abs().max())
    assert _within(y, ref, F16) and err < float((bf16.float() - ref).abs().max())


def test_an_fp16_int4_gemm_runs_the_fp32_kernel_in_row_blocks_within_the_packed_codes_bytes():
    """A 300-row fp16 activation over a [64, 128] weight: each fp32 block's copy and output ([rows, K + N] x 4 bytes)
    stay within the packed codes' bytes (32 x 128), so the kernel runs ceil(300 / block) times, the output equal to
    one fp32 run rounded once."""
    qw = quantize_tensor(_weight(64, 128), "int4")
    packed = qw.to("cpu")
    x = _x(m=300, dtype=F16)
    block = wq.int4_row_block(64, 128, F32)
    assert block == (32 * 128) // (192 * 4) == 5
    with _Calls() as seen:
        y = quantized_linear(x, packed)
    shapes = [s for n, s in seen.calls if n == "_weight_int4pack_mm_for_cpu"]
    assert len(shapes) == -(-300 // block) and max(s[0] for s in shapes) * (128 + 64) * 4 <= 32 * 128, shapes
    whole = torch.ops.aten._weight_int4pack_mm_for_cpu(x.float(), packed.data, qw.group_size, packed.scale).to(F16)
    assert y.dtype == F16 and torch.equal(y, whole)


def test_an_int4_hadamard_gemm_rotates_and_runs_its_activation_in_row_blocks_within_the_packed_codes_bytes():
    """A 300-row bf16 activation over a [64, 128] int4_hadamard weight: when the run dtype equals the activation dtype,
    only the rotation's fp32 rows are bounded against the packed codes' bytes (32 x 128), so a batch that fits runs in
    one kernel call and a 300-row activation runs ceil(300 / block) times, equal to rotating whole then running once."""
    qw = quantize_tensor(_weight(64, 128), "int4_hadamard")
    packed = qw.to("cpu")
    block = wq.int4_row_block(64, 128, BF16, rotate=True, cast=False)
    assert block == (32 * 128) // (4 * 128 * 4) == 2
    x_fit = _x(m=block, dtype=BF16)
    with _Calls() as seen_fit:
        y_fit = quantized_linear(x_fit, packed)
    fit_shapes = [s for n, s in seen_fit.calls if n == "_weight_int4pack_mm_for_cpu"]
    assert len(fit_shapes) == 1 and fit_shapes[0][0] == block, fit_shapes
    assert y_fit.dtype == BF16 and torch.equal(
        y_fit, torch.ops.aten._weight_int4pack_mm_for_cpu(hadamard_rotate(x_fit, qw.group_size), packed.data,
                                                          qw.group_size, packed.scale.to(BF16)))
    x = _x(m=300, dtype=BF16)
    with _Calls() as seen:
        y = quantized_linear(x, packed)
    shapes = [s for n, s in seen.calls if n == "_weight_int4pack_mm_for_cpu"]
    assert len(shapes) == -(-300 // block) and max(s[0] for s in shapes) == block, len(shapes)
    whole = torch.ops.aten._weight_int4pack_mm_for_cpu(hadamard_rotate(x, qw.group_size), packed.data,
                                                       qw.group_size, packed.scale.to(BF16))
    assert y.dtype == BF16 and torch.equal(y, whole)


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
