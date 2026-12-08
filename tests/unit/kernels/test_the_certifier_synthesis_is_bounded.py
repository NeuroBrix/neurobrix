"""The certifier's synthesis is bounded: a key too large for the card is refused before a value
is drawn, and an operand is drawn in its own precision, not in float64.

On 2026-09-26 two certifiers sat an hour in `synthesize` holding 65 GB and 52 GB of host memory
(30 GB left on the host) for keys whose operands asked 37 GiB of a 31.7 GiB card: the operands
were drawn in float64 (plus a scaled float64 copy) before the device allocation failed and the
key was reported TOO LARGE. The Mac reported the same class on a 24 GB unified-memory machine.

What these would do on the old synthesis: the refusal test fails (the draw happens and then no
refusal is raised), and the peak test fails (the float64 draw and its scaled copy peak near five
times an fp32 operand's bytes).
"""
from __future__ import annotations

import tracemalloc

import numpy as np
from nbxtensor.dtype import convert as CV
import pytest

from neurobrix.triton.kernels import autotune_certify as AC
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.oracles import fp64 as F
import nbxtensor.memory.allocator as _nbx_allocator  # the module the moved names live in (M2 cut of tensor.py)


class _NoDraw:
    def __getattr__(self, name):
        raise AssertionError(f"a value was drawn ({name}) for a key refused as too large")


class _Tuner:
    pass


# The GEMM keys below (M up to 2^20 at fp16) are the synthesis's SIZE bound's cases; on a card whose matrix unit takes
# every M of those buckets (Volta's, since the unit carries fp16 GEMMs) no launch forms them and `_gemm_rows` refuses
# them as census defects before the bound is reached. The cells prove the bound, so they run `without_matrix_unit`
# (conftest), the fixture for the certifier's machinery — red on base from the unit's take-over to 2026-10-29.


@pytest.fixture
def fp16_out(monkeypatch):
    monkeypatch.setattr(AC.C, "output_dtype", lambda tuner, key: "fp16")


def test_a_key_larger_than_the_card_is_refused_before_any_draw(fp16_out, without_matrix_unit):
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    key = (1 << 20, 4096, 4096, True, False, "fp16", "fp16", "fp16")     # 8 GiB + 32 MiB + 8 GiB
    with pytest.raises(H.KeyTooLargeForClass) as e:
        AC.synthesize(qual, _Tuner(), key, _NoDraw(), card_bytes=16 * 2**30)
    assert e.value.asked > 16 * 2**30 and e.value.card == 16 * 2**30
    assert AC.oversize_for_class(e.value) == (e.value.asked, 16 * 2**30)


def test_a_key_that_fits_is_drawn(fp16_out):
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    made = AC.synthesize(qual, _Tuner(), (64, 32, 16, True, False, "fp16", "fp16", "fp16"),
                         np.random.default_rng(0), card_bytes=16 * 2**30)
    assert made is not None


def test_bf16_operands_are_exactly_representable_and_rounded_to_nearest_even():
    # carried as their bits since 2026-10-05 (test_the_certifier_holds_a_key_at_the_kernels_width)
    a = H.draw(np.random.default_rng(1), (257, 129), "bf16")
    assert a.key_dtype == "bf16" and a.dtype == np.uint16
    ref = np.random.default_rng(1).standard_normal((257, 129), dtype=np.float32) * np.float32(0.1)
    assert np.array_equal(CV.bf16_bits_to_f32(CV.f32_to_bf16_bits(ref)), F.values(a))


@pytest.mark.parametrize("dt,ceiling", [("fp32", 1.15), ("fp16", 1.15), ("bf16", 1.15)])
def test_the_host_peak_is_a_small_multiple_of_the_operand(dt, ceiling):
    # the operand at its own width plus one bounded chunk (a 1 MB float32 draw)
    shape = (4096, 4096)
    tracemalloc.start()
    a = H.draw(np.random.default_rng(2), shape, dt)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak <= ceiling * a.nbytes, f"{dt}: peak {peak} for {a.nbytes} operand bytes"


def test_arguments_only_draws_nothing_and_builds_no_oracle(fp16_out, without_matrix_unit):
    # A compile-only caller needs the key's arguments, never values: the library's synthesis (`H.synthesize`) gives
    # them; the certifier's own always draws, its one caller (`certify_key`) needs the values and the oracle.
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    for kernel, key in ((qual, (1 << 16, 4096, 4096, True, False, "fp16", "fp16", "fp16")),
                        ("neurobrix.triton.kernels.ops.conv.conv2d_forward_kernel",
                         (1, 128, 2048, 1024, 128, 2048, 1024, 3, 3, 1, 1, 1, 1, 1, 1, 1, "fp16", "fp16"))):
        tracemalloc.start()
        made = H.synthesize(kernel, _Tuner(), key, _NoDraw(), values=False)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        call, oracle, _ = made
        assert oracle is None and callable(call)
        assert peak < 1 << 20, f"{peak} host bytes for an argument-only synthesis"



def test_on_unified_memory_the_host_copies_count(fp16_out, without_matrix_unit):
    """The Mac's certifier (unified memory, 2026-09-27): a conv whose DEVICE bytes the bound
    admitted (~3 GB) grew past 14 GB and was killed — the host draws, the device copies and the
    oracle share one pool there. The bound on a unified device is the key's phase price (host
    draws + device copies + oracle), never the device bytes alone — and, since 2026-10-05, never
    the 10-bytes-an-element constant that refused keys the plans form."""
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    key = (1 << 18, 4096, 4096, True, False, "fp16", "fp16", "fp16")      # 1.07G + 16.8M + 1.07G elements
    device = 2 * ((1 << 18) * 4096 * 2 + 4096 * 4096)                     # A, B, the output at fp16
    peak = AC.price_key(qual, _Tuner(), key)["peak"]
    assert peak > device + 2 * ((1 << 18) * 4096 + 4096 * 4096)           # the host draws are in it
    with pytest.raises(H.KeyTooLargeForClass) as e:
        AC.synthesize(qual, _Tuner(), key, _NoDraw(), card_bytes=peak - 1, unified=True)
    assert e.value.asked == peak


def test_a_discrete_card_keeps_its_device_bound(fp16_out, monkeypatch, without_matrix_unit):
    """Same key and budget on a discrete card: the device bytes fit, no refusal from the bound."""
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    key = (1 << 18, 4096, 4096, True, False, "fp16", "fp16", "fp16")
    elems = (1 << 18) * 4096 * 2 + 4096 * 4096
    seen = {}
    monkeypatch.setattr(H, "draw", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("drawn")))
    with pytest.raises(RuntimeError, match="drawn"):
        AC.synthesize(qual, _Tuner(), key, np.random.default_rng(0), card_bytes=elems * 6)


def test_the_certifying_device_says_whether_its_memory_is_unified(monkeypatch):
    """The flag's source: the hardware profile's device (DeviceSpec.has_unified_memory)."""
    import types
    from nbxtensor import tensor as nbx_tensor
    import nbxtensor.memory.allocator as _nbx_allocator
    from nbxtensor.ops import wrappers
    monkeypatch.setattr(_nbx_allocator.DeviceAllocator, "get_device", staticmethod(lambda: 0))
    for uni in (True, False):
        # The REAL DeviceSpec, whose has_unified_memory is a property: a SimpleNamespace stub
        # with a method there kept this test green while every real profile raised
        # "'bool' object is not callable" (2026-09-27, the Mac's certify).
        from neurobrix.pytorch.prism.structure import DeviceSpec
        dev = DeviceSpec(index=0, name="d", memory_mb=24576, compute_capability="0",
                         supports_dtypes=["float16"], unified_memory=uni)
        monkeypatch.setattr(wrappers, "get_hardware_profile", lambda d=dev: types.SimpleNamespace(devices=[d]))
        assert AC._read_certifying_device()["unified"] is uni
