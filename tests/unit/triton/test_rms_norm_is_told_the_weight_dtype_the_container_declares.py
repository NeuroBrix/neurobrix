"""The Triton branch tells the library's rms_norm the dtype the container DECLARES for its weight.

The engine binds a half weight whose every consumer is an fp32-internal op (rms_norm is one) in fp32 once at load
(`fp32_constant_names`), a per-call cast saved. The kernel then saw an fp32 pointer and rounded the normalised row
once, where the reference (the PyTorch branch's `rms_norm_fp32`: `x_normed.to(weight.dtype) * weight`) rounds it to
the weight's dtype first: a bf16 Llama-family chat parted from the reference at its first layer's norm. The op's
graph entry carries the weight's dtype (`input_dtypes[1]`); the engine reads it and passes it, one value, no tensor
logic. Nothing declared: nothing passed, the library's own definition (the weight tensor's dtype) holds.

Device-free: the wrapped function is a recorder.

Run: PYTHONPATH=src python -m pytest tests/unit/triton/test_rms_norm_is_told_the_weight_dtype_the_container_declares.py
"""
from __future__ import annotations

import pytest

from nbxtensor.dtype.nbx_dtype import NBXDtype
from neurobrix.triton.dtype import TritonDtypeEngine, declared_input_dtype, with_declared_weight_dtype


def _recorder():
    seen = {}

    def rms_norm(x, weight, eps=1e-6, **kwargs):
        seen.update(kwargs)
        return x
    rms_norm._nbx_widens_on_load = False
    return rms_norm, seen


RECORD = {"op_type": "custom::rms_norm", "input_dtypes": ["float32", "bfloat16"], "output_dtypes": ["bfloat16"]}


@pytest.mark.parametrize("declared,want", [("bfloat16", NBXDtype.bfloat16), ("torch.float16", NBXDtype.float16),
                                           ("float32", NBXDtype.float32)])
def test_the_declared_weight_dtype_is_read_from_the_op_record(declared, want):
    assert declared_input_dtype({"input_dtypes": ["float32", declared]}, 1) == want


@pytest.mark.parametrize("record", [None, {}, {"input_dtypes": ["float32"]}, {"input_dtypes": ["float32", None]}],
                         ids=["no-record", "no-dtypes", "no-weight", "weight-undeclared"])
def test_nothing_declared_passes_nothing(record):
    func, seen = _recorder()
    assert with_declared_weight_dtype(func, record) is func
    func(1, 2)
    assert "weight_dtype" not in seen


def test_wrap_op_passes_the_declared_weight_dtype_to_rms_norm():
    func, seen = _recorder()
    eng = TritonDtypeEngine(NBXDtype.float32, stores_fp64=False)   # no AMP wrap: the binding alone is observed
    wrapped = eng.wrap_op("rms_norm", func, op_uid="rms_norm::0", op_record=RECORD)
    wrapped("x", "w", eps=1e-5)
    assert seen["weight_dtype"] == NBXDtype.bfloat16


def test_the_binding_keeps_the_wrappers_markers_and_an_explicit_value_wins():
    func, seen = _recorder()
    bound = with_declared_weight_dtype(func, RECORD)
    assert bound._nbx_widens_on_load is False and bound.__name__ == "rms_norm"
    bound("x", "w", weight_dtype=NBXDtype.float16)
    assert seen["weight_dtype"] == NBXDtype.float16


def test_another_op_is_not_told_a_weight_dtype():
    func, seen = _recorder()
    eng = TritonDtypeEngine(NBXDtype.float32, stores_fp64=False)
    eng.wrap_op("layer_norm", func, op_uid="layer_norm::0", op_record=RECORD)("x", "w")
    assert "weight_dtype" not in seen


def test_the_tiled_rms_norm_forwards_the_declared_weight_dtype(monkeypatch):
    """The op-level tiling interceptor of rms_norm (Triton branch: an NBXTensor input) reaches the library's rms_norm
    with the declared dtype the wrap gave it."""
    import nbxtensor.ops.norm_wrappers as NW
    from nbxtensor.tensor import NBXTensor
    from neurobrix.kernels.ops.fused_upsample_conv_torch import tiled_rms_norm_spatial
    seen = {}
    monkeypatch.setattr(NW, "rms_norm", lambda x, w, eps, **kw: seen.update(kw) or x)
    x = NBXTensor.__new__(NBXTensor)          # an NBXTensor instance, no device needed: the recorder never reads it
    tiled_rms_norm_spatial(x, "w", 1e-5, tile_factor=2, weight_dtype=NBXDtype.bfloat16)
    assert seen["weight_dtype"] == NBXDtype.bfloat16
