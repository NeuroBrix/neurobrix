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

from nbxtensor import DType
from neurobrix.triton.dtype import TritonDtypeEngine, declared_input_dtype, with_declared_weight_dtype


def _recorder():
    seen = {}

    def rms_norm(x, weight, eps=1e-6, **kwargs):
        seen.update(kwargs)
        return x
    rms_norm._nbx_widens_on_load = False
    return rms_norm, seen


RECORD = {"op_type": "custom::rms_norm", "input_dtypes": ["float32", "bfloat16"], "output_dtypes": ["bfloat16"],
          "attributes": {"kwargs": {"epsilon": 1e-5}}}


@pytest.mark.parametrize("declared,want", [("bfloat16", DType.bfloat16), ("torch.float16", DType.float16),
                                           ("float32", DType.float32)])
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
    eng = TritonDtypeEngine(DType.float32, stores_fp64=False)   # no AMP wrap: the binding alone is observed
    wrapped = eng.wrap_op("rms_norm", func, op_uid="rms_norm::0", op_record=RECORD)
    wrapped("x", "w", eps=1e-5)
    assert seen["weight_dtype"] == DType.bfloat16


def test_the_binding_keeps_the_wrappers_markers_and_an_explicit_value_wins():
    func, seen = _recorder()
    bound = with_declared_weight_dtype(func, RECORD)
    assert bound._nbx_widens_on_load is False and bound.__name__ == "rms_norm"
    bound("x", "w", weight_dtype=DType.float16)
    assert seen["weight_dtype"] == DType.float16


def test_another_op_is_not_told_a_weight_dtype():
    func, seen = _recorder()
    eng = TritonDtypeEngine(DType.float32, stores_fp64=False)
    eng.wrap_op("layer_norm", func, op_uid="layer_norm::0", op_record=RECORD)("x", "w")
    assert "weight_dtype" not in seen


def test_the_tiled_rms_norm_forwards_the_declared_weight_dtype(monkeypatch):
    """The operation split interceptor of rms_norm (Triton branch: a Tensor input) reaches the library's rms_norm
    with the declared dtype the wrap gave it."""
    import nbxtensor.nn.functional as F
    from nbxtensor import Tensor
    from neurobrix.triton.kernels.ops.fused_upsample_conv import tiled_rms_norm_spatial
    seen = {}
    monkeypatch.setattr(F, "rms_norm", lambda x, ns, w, eps, **kw: seen.update(kw) or x)
    x = Tensor.__new__(Tensor); x._device = "cuda"; x._device_idx = 0; x._shape = (1, 4, 4, 8)
    tiled_rms_norm_spatial(x, "w", 1e-5, tile_factor=2, weight_dtype=DType.bfloat16)
    assert seen["weight_dtype"] == DType.bfloat16
FUSED_RECORD = {
    "op_type": "custom::residual_rms_norm_fused",
    "input_dtypes": ["float32", "float32", "bfloat16"],
    "output_dtypes": ["bfloat16", "float32"],
    "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-6}}},
}


def _fused_recorder():
    seen = {}

    def residual_rms_norm_fused(x, residual, weight, epsilon=1e-6, **kwargs):
        seen.update(kwargs)
        return x, residual

    residual_rms_norm_fused._nbx_widens_on_load = False
    return residual_rms_norm_fused, seen


@pytest.mark.parametrize("declared,want", [("bfloat16", DType.bfloat16), ("torch.float16", DType.float16),
                                           ("float32", DType.float32)])
def test_with_declared_weight_dtype_reads_weight_index_2(declared, want):
    func, seen = _fused_recorder()
    rec = {"input_dtypes": ["float32", "float32", declared]}
    bound = with_declared_weight_dtype(func, rec, weight_index=2)
    assert bound is not func
    bound("x", "r", "w", 1e-6)
    assert seen["weight_dtype"] == want


@pytest.mark.parametrize(
    "record",
    [None, {}, {"input_dtypes": ["float32", "bfloat16"]}, {"input_dtypes": ["float32", "bfloat16", None]}],
    ids=["no-record", "no-dtypes", "too-short-for-index-2", "weight-undeclared-at-index-2"],
)
def test_with_declared_weight_dtype_weight_index_2_undeclared_passes_nothing(record):
    func, seen = _fused_recorder()
    assert with_declared_weight_dtype(func, record, weight_index=2) is func
    func("x", "r", "w", 1e-6)
    assert "weight_dtype" not in seen


def test_with_declared_weight_dtype_weight_index_2_keeps_markers_and_explicit_wins():
    func, seen = _fused_recorder()
    bound = with_declared_weight_dtype(func, FUSED_RECORD, weight_index=2)
    assert bound._nbx_widens_on_load is False and bound.__name__ == "residual_rms_norm_fused"
    bound("x", "r", "w", 1e-6, weight_dtype=DType.float16)
    assert seen["weight_dtype"] == DType.float16


@pytest.mark.parametrize("compute_dtype", [DType.float16, DType.bfloat16, DType.float32])
def test_wrap_op_passes_declared_weight_dtype_to_residual_rms_norm_fused(compute_dtype):
    func, seen = _fused_recorder()
    eng = TritonDtypeEngine(compute_dtype, stores_fp64=False)
    wrapped = eng.wrap_op("residual_rms_norm_fused", func, op_uid="custom.residual_rms_norm_fused::0",
                          op_record=FUSED_RECORD)
    wrapped("x", "r", "w", 1e-6)
    assert seen["weight_dtype"] == DType.bfloat16


def test_wrap_op_residual_rms_norm_fused_requires_epsilon_when_record_present():
    func, _ = _fused_recorder()
    eng = TritonDtypeEngine(DType.float16, stores_fp64=False)
    bad_record = {
        "op_type": "custom::residual_rms_norm_fused",
        "input_dtypes": ["float16", "float16", "bfloat16"],
        "output_dtypes": ["float16", "float16"],
        "attributes": {"kwargs": {}},
    }
    with pytest.raises(KeyError, match="custom::residual_rms_norm_fused.*epsilon"):
        eng.wrap_op("residual_rms_norm_fused", func, op_uid="custom.residual_rms_norm_fused::0", op_record=bad_record)


def test_wrap_op_residual_rms_norm_fused_without_record_passes_nothing():
    func, seen = _fused_recorder()
    eng = TritonDtypeEngine(DType.bfloat16, stores_fp64=False)
    wrapped = eng.wrap_op("residual_rms_norm_fused", func, op_uid="custom.residual_rms_norm_fused::0", op_record=None)
    wrapped("x", "r", "w", 1e-6)
    assert "weight_dtype" not in seen
