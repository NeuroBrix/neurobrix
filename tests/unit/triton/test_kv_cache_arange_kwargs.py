"""Device-free unit test for TritonAttentionInterceptor.intercept_arange ATen kwargs.

Caught on whisper-large-v3-turbo --triton (stat_runs 1363): ATen graphs emit
aten::arange with ATen-only kwargs such as pin_memory=False and layout=None.
Calling nbxtensor.arange directly raised TypeError because the public arange
wrapper only accepts (start, end, step, dtype, device), whereas the ATen kernel
resolved via kernel_for("aten::arange") accepts pin_memory, layout, and **kwargs.
"""
from __future__ import annotations

import inspect
import pytest


def _make_interceptor(*, is_prefill: bool, chunk_start: int = 0, position_offset: int = 0):
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    it = TritonAttentionInterceptor.__new__(TritonAttentionInterceptor)
    it._is_prefill = is_prefill
    it._chunk_start = chunk_start
    it._position_offset = position_offset
    it._device_positions = lambda *_args, **_kwargs: None
    return it


@pytest.fixture
def capture_arange_calls(monkeypatch):
    import nbxtensor.tuning as nbx_tuning

    real_resolve = nbx_tuning.resolve_op
    real_arange = real_resolve("arange")
    assert real_arange is not None
    sig = inspect.signature(real_arange)
    calls = []

    def _stub_arange(*args, **kwargs):
        sig.bind(*args, **kwargs)
        calls.append((args, kwargs))
        if len(args) == 1:
            return list(range(0, int(args[0])))
        return list(range(int(args[0]), int(args[1])))

    def _stub_resolve_op(name: str):
        if name == "arange":
            return _stub_arange
        return real_resolve(name)

    monkeypatch.setattr(nbx_tuning, "resolve_op", _stub_resolve_op)
    return calls


def test_intercept_arange_prefill_accepts_aten_kwargs(capture_arange_calls):
    it = _make_interceptor(is_prefill=True, chunk_start=0, position_offset=0)
    out = it.intercept_arange(4, pin_memory=False, layout=None, requires_grad=False)
    assert out == [0, 1, 2, 3]
    assert capture_arange_calls == [((4,), {"pin_memory": False, "layout": None, "requires_grad": False})]


def test_intercept_arange_prefill_chunk_shifts_with_aten_kwargs(capture_arange_calls):
    it = _make_interceptor(is_prefill=True, chunk_start=12, position_offset=0)
    out = it.intercept_arange(4, pin_memory=False, layout=None)
    assert out == [12, 13, 14, 15]
    assert capture_arange_calls == [((12, 16), {"pin_memory": False, "layout": None})]


def test_intercept_arange_decode_shifts_with_aten_kwargs(capture_arange_calls):
    it = _make_interceptor(is_prefill=False, chunk_start=0, position_offset=10)
    out_single = it.intercept_arange(4, pin_memory=False, layout=None)
    out_pair = it.intercept_arange(0, 1, pin_memory=False, layout=None)
    assert out_single == [10, 11, 12, 13]
    assert out_pair == [10]
    assert capture_arange_calls == [
        ((10, 14), {"pin_memory": False, "layout": None}),
        ((10, 11), {"pin_memory": False, "layout": None}),
    ]

