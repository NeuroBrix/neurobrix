"""Under bfloat16 compute, an AMP_FP32 op whose built output dtype is float32 keeps float32.

Real producer chain extracted from container 92b6d6207b4d9a63 (Qwen3.8-27B,
``components/model.language_model/graph.json``, ``torch_dtype="bfloat16"``)
feeding input ``g`` (index 3) of ``custom.gated_delta_rule::0``:

  - ``aten._to_copy::6``  (bfloat16 -> float32)
  - ``aten.exp::0``       (AMP_FP32_OPS, in=[float32], out=[float32])
  - ``aten.neg::0``       (in=[float32], out=[float32])
  - ``aten._to_copy::7``  (bfloat16 -> float32)
  - ``aten.add::2``       (in=[float32, bfloat16], out=[float32])
  - ``aten.softplus::0``  (AMP_FP32_OPS, in=[float32], out=[float32])
  - ``aten.mul::4``       (in=[float32, float32], out=[float32]) -> ``g``

Before the fix, under ``bfloat16`` compute on a ``bfloat16`` graph,
``TritonDtypeEngine._wrap_fp32_internal_compute_dtype_output`` cast the outputs
of ``aten.exp::0`` and ``aten.softplus::0`` back to ``bfloat16`` even though
their built ``output_dtypes`` are ``["float32"]``, narrowing ``g`` to
``bfloat16`` (which ``nbxtensor.ops.gated_delta_rule.gated_delta_rule_op``
refuses by name). Under ``float16`` compute (Volta), ``amp_fp32_output_dtype``
already honoured ``built == "float32"`` and kept ``g`` in ``float32``.

Zero torch import: runnable under the RL2 separation test (no ``torch``, no
``src/neurobrix/pytorch``).
"""
from __future__ import annotations

import pytest

from nbxtensor.dtype.nbx_dtype import NBXDtype
from nbxtensor.dtype.promotion import promoted as _promoted
from neurobrix.triton import dtype as T
from neurobrix.triton.prism.runtime_widths import (
    PrecisionContract,
    runtime_dtypes as triton_runtime_dtypes,
)


class _Fake:
    """Minimal duck-typed NBXTensor surface read by TritonDtypeEngine wrappers (CPU, no device)."""

    def __init__(self, dt: NBXDtype):
        self.nbx_dtype = dt

    def is_floating_point(self) -> bool:
        return True

    def to(self, dt: NBXDtype) -> "_Fake":
        return _Fake(dt)

    def contiguous(self) -> "_Fake":
        return self

    def is_contiguous(self) -> bool:
        return True


def _unary_same(x: _Fake, **kwargs) -> _Fake:
    return _Fake(x.nbx_dtype)


def _binary_promote(a: _Fake, b: _Fake, **kwargs) -> _Fake:
    dt = _promoted([a.nbx_dtype.name, b.nbx_dtype.name])
    return _Fake(NBXDtype[dt] if dt is not None else a.nbx_dtype)


def _to_copy_fp32(x: _Fake, **kwargs) -> _Fake:
    return _Fake(NBXDtype.float32)


# Exact real op records from container 92b6d6207b4d9a63 (Qwen3.8-27B language model)
# for the decay `g` producer chain feeding `custom.gated_delta_rule::0`.
REAL_G_PRODUCER_OPS = {
    "aten._to_copy::6": {
        "op_type": "aten::_to_copy",
        "input_tensor_ids": ["param::block.0.token_mixer.decay_log"],
        "output_tensor_ids": ["aten._to_copy::6::out_0"],
        "input_dtypes": ["bfloat16"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [{"type": "tensor", "tensor_id": "param::block.0.token_mixer.decay_log"}],
            "kwargs": {"dtype": {"type": "dtype", "value": "torch.float32"}},
            "dtype": {"type": "dtype", "value": "torch.float32"},
        },
    },
    "aten.exp::0": {
        "op_type": "aten::exp",
        "input_tensor_ids": ["aten._to_copy::6::out_0"],
        "output_tensor_ids": ["aten.exp::0::out_0"],
        "input_dtypes": ["float32"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [{"type": "tensor", "tensor_id": "aten._to_copy::6::out_0"}],
            "kwargs": {},
        },
    },
    "aten.neg::0": {
        "op_type": "aten::neg",
        "input_tensor_ids": ["aten.exp::0::out_0"],
        "output_tensor_ids": ["aten.neg::0::out_0"],
        "input_dtypes": ["float32"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [{"type": "tensor", "tensor_id": "aten.exp::0::out_0"}],
            "kwargs": {},
        },
    },
    "aten._to_copy::7": {
        "op_type": "aten::_to_copy",
        "input_tensor_ids": ["input::decay_gate"],
        "output_tensor_ids": ["aten._to_copy::7::out_0"],
        "input_dtypes": ["bfloat16"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [{"type": "tensor", "tensor_id": "input::decay_gate"}],
            "kwargs": {"dtype": {"type": "dtype", "value": "torch.float32"}},
            "dtype": {"type": "dtype", "value": "torch.float32"},
        },
    },
    "aten.add::2": {
        "op_type": "aten::add",
        "input_tensor_ids": ["aten._to_copy::7::out_0", "param::block.0.token_mixer.step_bias"],
        "output_tensor_ids": ["aten.add::2::out_0"],
        "input_dtypes": ["float32", "bfloat16"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [
                {"type": "tensor", "tensor_id": "aten._to_copy::7::out_0"},
                {"type": "tensor", "tensor_id": "param::block.0.token_mixer.step_bias"},
            ],
            "kwargs": {},
        },
    },
    "aten.softplus::0": {
        "op_type": "aten::softplus",
        "input_tensor_ids": ["aten.add::2::out_0"],
        "output_tensor_ids": ["aten.softplus::0::out_0"],
        "input_dtypes": ["float32"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [{"type": "tensor", "tensor_id": "aten.add::2::out_0"}],
            "kwargs": {},
        },
    },
    "aten.mul::4": {
        "op_type": "aten::mul",
        "input_tensor_ids": ["aten.neg::0::out_0", "aten.softplus::0::out_0"],
        "output_tensor_ids": ["aten.mul::4::out_0"],
        "input_dtypes": ["float32", "float32"],
        "output_dtypes": ["float32"],
        "attributes": {
            "args": [
                {"type": "tensor", "tensor_id": "aten.neg::0::out_0"},
                {"type": "tensor", "tensor_id": "aten.softplus::0::out_0"},
            ],
            "kwargs": {},
        },
    },
    "custom.gated_delta_rule::0": {
        "op_type": "custom::gated_delta_rule",
        "input_tensor_ids": [
            "input::q",
            "input::k",
            "input::v",
            "aten.mul::4::out_0",
            "input::beta",
        ],
        "output_tensor_ids": ["custom.gated_delta_rule::0::out_0"],
        "input_dtypes": ["bfloat16", "bfloat16", "bfloat16", "float32", "bfloat16"],
        "output_dtypes": ["bfloat16"],
        "attributes": {"args": [], "kwargs": {}},
    },
}

REAL_G_PRODUCER_DAG = {
    "torch_dtype": "bfloat16",
    "input_tensor_ids": ["input::decay_gate", "input::q", "input::k", "input::v", "input::beta"],
    "output_tensor_ids": ["custom.gated_delta_rule::0::out_0"],
    "execution_order": [
        "aten._to_copy::6",
        "aten.exp::0",
        "aten.neg::0",
        "aten._to_copy::7",
        "aten.add::2",
        "aten.softplus::0",
        "aten.mul::4",
        "custom.gated_delta_rule::0",
    ],
    "tensors": {
        "param::block.0.token_mixer.decay_log": {"dtype": "bfloat16", "shape": [48]},
        "param::block.0.token_mixer.step_bias": {"dtype": "bfloat16", "shape": [48]},
        "input::decay_gate": {"dtype": "bfloat16", "shape": [5, 129, 48]},
        "input::q": {"dtype": "bfloat16", "shape": [5, 129, 16, 128]},
        "input::k": {"dtype": "bfloat16", "shape": [5, 129, 16, 128]},
        "input::v": {"dtype": "bfloat16", "shape": [5, 129, 48, 128]},
        "input::beta": {"dtype": "bfloat16", "shape": [5, 129, 48]},
        "aten._to_copy::6::out_0": {"dtype": "float32", "shape": [48]},
        "aten.exp::0::out_0": {"dtype": "float32", "shape": [48]},
        "aten.neg::0::out_0": {"dtype": "float32", "shape": [48]},
        "aten._to_copy::7::out_0": {"dtype": "float32", "shape": [5, 129, 48]},
        "aten.add::2::out_0": {"dtype": "float32", "shape": [5, 129, 48]},
        "aten.softplus::0::out_0": {"dtype": "float32", "shape": [5, 129, 48]},
        "aten.mul::4::out_0": {"dtype": "float32", "shape": [5, 129, 48]},
        "custom.gated_delta_rule::0::out_0": {"dtype": "bfloat16", "shape": [5, 129, 48, 128]},
    },
    "ops": REAL_G_PRODUCER_OPS,
}


def _run_g_chain(compute: NBXDtype, *, safe: bool = False) -> dict[str, NBXDtype]:
    """Execute the real `g` producer chain through TritonDtypeEngine on CPU."""
    from nbxtensor.ops import wrappers as _w

    prev = _w.get_activations_fp16_safe()
    _w.set_activations_fp16_safe(safe)
    try:
        eng = T.TritonDtypeEngine(
            compute,
            has_native_bf16=(compute == NBXDtype.bfloat16),
            graph_dtype="bfloat16",
            stores_fp64=False,
        )
        eng.set_precision_contract(safe, (), ())

        env: dict[str, _Fake] = {
            "param::block.0.token_mixer.decay_log": _Fake(compute),
            "param::block.0.token_mixer.step_bias": _Fake(compute),
            "input::decay_gate": _Fake(compute),
        }
        raw_impls = {
            "_to_copy": _to_copy_fp32,
            "exp": _unary_same,
            "neg": _unary_same,
            "add": _binary_promote,
            "softplus": _unary_same,
            "mul": _binary_promote,
        }
        for uid in (
            "aten._to_copy::6",
            "aten.exp::0",
            "aten.neg::0",
            "aten._to_copy::7",
            "aten.add::2",
            "aten.softplus::0",
            "aten.mul::4",
        ):
            rec = REAL_G_PRODUCER_OPS[uid]
            bare = rec["op_type"].split("::")[-1]
            fn = eng.wrap_op(bare, raw_impls[bare], op_uid=uid, op_record=rec)
            args = [env[tid] for tid in rec["input_tensor_ids"]]
            env[rec["output_tensor_ids"][0]] = fn(*args)
        return {k: v.nbx_dtype for k, v in env.items()}
    finally:
        _w.set_activations_fp16_safe(prev)


def test_triton_dtype_engine_preserves_built_fp32_g_chain_under_bf16():
    """On bf16-native hardware (Apple, Ampere+), `exp`, `softplus`, and `g` stay float32."""
    out = _run_g_chain(NBXDtype.bfloat16)
    assert out["aten.exp::0::out_0"] == NBXDtype.float32
    assert out["aten.softplus::0::out_0"] == NBXDtype.float32
    assert out["aten.mul::4::out_0"] == NBXDtype.float32


@pytest.mark.parametrize("safe", [False, True])
def test_triton_dtype_engine_preserves_built_fp32_g_chain_under_fp16_parity(safe):
    """Volta parity: under fp16 compute (safe or not), `g` stays float32."""
    out = _run_g_chain(NBXDtype.float16, safe=safe)
    assert out["aten.exp::0::out_0"] == NBXDtype.float32
    assert out["aten.softplus::0::out_0"] == NBXDtype.float32
    assert out["aten.mul::4::out_0"] == NBXDtype.float32


def test_triton_dtype_engine_still_casts_back_bf16_built_amp_fp32_ops():
    """AMP_FP32 ops whose built output is bfloat16 (or unrecorded) still return bfloat16."""
    eng = T.TritonDtypeEngine(NBXDtype.bfloat16, has_native_bf16=True, graph_dtype="bfloat16", stores_fp64=False)
    for op in ("rms_norm", "layer_norm", "rsqrt", "softmax", "exp", "softplus"):
        rec_bf16 = {"input_dtypes": ["bfloat16"], "output_dtypes": ["bfloat16"]}
        fn_bf16 = eng.wrap_op(op, _unary_same, op_uid=f"aten.{op}::0", op_record=rec_bf16)
        assert fn_bf16(_Fake(NBXDtype.bfloat16)).nbx_dtype == NBXDtype.bfloat16, op

        fn_none = eng.wrap_op(op, _unary_same, op_uid=f"aten.{op}::1", op_record=None)
        assert fn_none(_Fake(NBXDtype.bfloat16)).nbx_dtype == NBXDtype.bfloat16, op


def test_triton_dtype_engine_narrow_op_uid_still_narrows_built_fp32_under_bf16():
    """An explicit narrow_op_uids override still narrows to bfloat16."""
    eng = T.TritonDtypeEngine(NBXDtype.bfloat16, has_native_bf16=True, graph_dtype="bfloat16", stores_fp64=False)
    eng.set_precision_contract(False, (), ("aten.exp::0",))
    fn = eng.wrap_op("exp", _unary_same, op_uid="aten.exp::0", op_record=REAL_G_PRODUCER_OPS["aten.exp::0"])
    assert fn(_Fake(NBXDtype.float32)).nbx_dtype == NBXDtype.bfloat16


@pytest.mark.parametrize("engine", ["triton", "triton_sequential"])
@pytest.mark.parametrize("compute,native_bf16", [("bfloat16", True), ("float16", False)])
def test_triton_runtime_widths_predicts_fp32_g_under_bf16_and_fp16(engine, compute, native_bf16):
    """Census predictor (triton.prism.runtime_widths) predicts float32 for `g` under both bf16 and fp16."""
    dtypes = triton_runtime_dtypes(
        REAL_G_PRODUCER_DAG,
        compute,
        engine,
        has_native_bf16=native_bf16,
        attention_operands="common",
        contract=PrecisionContract(safe=False, fp32_op_uids=frozenset(), narrow_op_uids=frozenset()),
        stores_fp64=False,
    )
    assert dtypes["aten.exp::0::out_0"] == "float32"
    assert dtypes["aten.softplus::0::out_0"] == "float32"
    assert dtypes["aten.mul::4::out_0"] == "float32"
    assert dtypes["custom.gated_delta_rule::0::out_0"] == compute


@pytest.mark.parametrize("engine", ["triton", "triton_sequential"])
def test_pytorch_prism_runtime_widths_mirrors_fp32_g_under_bf16(engine):
    """Census predictor under pytorch.prism.runtime_widths mirrors the Triton rule when present."""
    try:
        from neurobrix.pytorch.prism.runtime_widths import (
            PrecisionContract as PyPrecisionContract,
            runtime_dtypes as pytorch_runtime_dtypes,
        )
    except ModuleNotFoundError:
        pytest.skip("pytorch branch absent (RL2 separation environment)")

    dtypes = pytorch_runtime_dtypes(
        REAL_G_PRODUCER_DAG,
        "bfloat16",
        engine,
        has_native_bf16=True,
        attention_operands="common",
        contract=PyPrecisionContract(safe=False, fp32_op_uids=frozenset(), narrow_op_uids=frozenset()),
        stores_fp64=False,
    )
    assert dtypes["aten.exp::0::out_0"] == "float32"
    assert dtypes["aten.softplus::0::out_0"] == "float32"
    assert dtypes["aten.mul::4::out_0"] == "float32"
    assert dtypes["custom.gated_delta_rule::0::out_0"] == "bfloat16"
