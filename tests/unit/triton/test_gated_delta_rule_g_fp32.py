"""Unit tests for custom::gated_delta_rule FP32 precision contract in core/dtype & both DtypeEngines."""

from types import SimpleNamespace
import pytest
from nbxtensor import DType

from neurobrix.core.dtype import calibration as _cal
from neurobrix.core.runtime import precision_contract as _pc
from neurobrix.triton import gated_delta_rule as gdr_mod
from neurobrix.triton.dtype import TritonDtypeEngine


class _FakeGPUTensor:
    is_cpu = False
    device = SimpleNamespace(kind="cuda")

    def __init__(self, shape, nbx_dtype):
        self.shape = shape
        self.nbx_dtype = nbx_dtype
        self.dtype = nbx_dtype


def _sample_gdr_dag():
    return {
        "execution_order": [
            "op_q", "op_k", "op_v", "op_softplus", "op_g_mul", "op_g_view",
            "op_beta", "op_state_add", "op_gdr", "op_out_mm",
        ],
        "ops": {
            "op_q": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["t_q"]},
            "op_k": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["t_k"]},
            "op_v": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["t_v"]},
            "op_softplus": {"op_type": "aten::softplus", "input_tensor_ids": ["a"], "output_tensor_ids": ["t_sp"]},
            "op_g_mul": {"op_type": "aten::mul", "input_tensor_ids": ["t_sp", "A"], "output_tensor_ids": ["t_g_raw"]},
            "op_g_view": {"op_type": "aten::view", "input_tensor_ids": ["t_g_raw"], "output_tensor_ids": ["t_g"]},
            "op_beta": {"op_type": "aten::sigmoid", "input_tensor_ids": ["b"], "output_tensor_ids": ["t_beta"]},
            "op_state_add": {"op_type": "aten::add", "input_tensor_ids": ["s0", "s1"], "output_tensor_ids": ["t_state"]},
            "op_gdr": {
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["t_q", "t_k", "t_v", "t_g", "t_beta", "t_state"],
                "output_tensor_ids": ["t_out", "t_state_out"],
            },
            "op_out_mm": {"op_type": "aten::mm", "input_tensor_ids": ["t_out", "w"], "output_tensor_ids": ["y"]},
        },
        "tensors": {
            tid: {"dtype": "float32"}
            for tid in ("x", "a", "A", "b", "s0", "s1", "w", "t_q", "t_k", "t_v", "t_sp", "t_g_raw", "t_g", "t_beta", "t_state", "t_out", "t_state_out", "y")
        },
    }


def test_gdr_fp32_contract_pins_g_and_state_producers_and_blocks_narrowing():
    dag = _sample_gdr_dag()
    pins = _cal.fp32_contract_op_uids(dag)
    assert "op_g_mul" in pins
    assert "op_state_add" in pins
    assert "op_g_view" not in pins
    assert "op_q" not in pins
    assert "op_beta" not in pins

    narrow = _pc.narrowable_op_uids(dag)
    assert "op_softplus" not in narrow
    assert "op_g_mul" not in narrow
    assert "op_g_view" not in narrow
    assert "op_state_add" not in narrow
    assert "op_q" in narrow
    assert "op_beta" in narrow

    cal_pins = _cal.islands_from_calibration(dag, {uid: 1.0 for uid in dag["ops"]}, bound=16376.0)
    assert "op_g_mul" in cal_pins
    assert "op_state_add" in cal_pins


def test_precision_contract_resolve_pins_gdr_on_fp16_and_bf16():
    dag = _sample_gdr_dag()
    safe_fp16, pins_fp16, narrow_fp16 = _pc.resolve(None, "lm", dag, compute_dtype="float16")
    assert safe_fp16 is False
    assert {"op_g_mul", "op_state_add"}.issubset(pins_fp16)
    assert narrow_fp16 == frozenset()

    safe_bf16, pins_bf16, narrow_bf16 = _pc.resolve(None, "lm", dag, compute_dtype="bfloat16")
    assert safe_bf16 is False
    assert {"op_g_mul", "op_state_add"}.issubset(pins_bf16)
    assert narrow_bf16 == frozenset()

    # TritonDtypeEngine honours fp32_op_uids for op_g_mul and does NOT narrow op_softplus
    eng = TritonDtypeEngine(compute_dtype=DType.float16, stores_fp64=True)
    narrow_set = _pc.narrowable_op_uids(dag) - pins_fp16
    eng.set_precision_contract(True, pins_fp16, narrow_set)
    seen_wrappers = []
    orig_fp32 = eng._wrap_fp32
    orig_narrow = eng._wrap_fp32_internal_compute_dtype_output
    eng._wrap_fp32 = lambda fn: (seen_wrappers.append("fp32"), orig_fp32(fn))[1]
    eng._wrap_fp32_internal_compute_dtype_output = lambda fn, **kw: (seen_wrappers.append(("narrow", kw)), orig_narrow(fn, **kw))[1]

    eng.wrap_op("mul", lambda a, b: a, op_uid="op_g_mul")
    assert seen_wrappers == ["fp32"]

    seen_wrappers.clear()
    eng.wrap_op("softplus", lambda a: a, op_uid="op_softplus")
    assert all(not (isinstance(x, tuple) and x[0] == "narrow" and x[1].get("force_cast_back")) for x in seen_wrappers)


def test_execute_gated_delta_rule_enforces_fp32_contract_zero_fallback(monkeypatch):
    def _fake_gdr(q, k, v, g, beta, state, **kwargs):
        return v, state

    monkeypatch.setattr(gdr_mod._F, "gated_delta_rule", _fake_gdr)
    q = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    k = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    v = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    beta = _FakeGPUTensor((1, 4, 2), DType.float16)

    FACTS = {"qk_l2norm": True, "eps": 1e-6, "scale": 0.25}
    g_ok = _FakeGPUTensor((1, 4, 2), DType.float32)
    st_ok = _FakeGPUTensor((1, 2, 16, 16), DType.float32)
    out, st = gdr_mod.execute_gated_delta_rule(q, k, v, g_ok, beta, st_ok, return_state=True, **FACTS)
    assert out is v and st is st_ok

    g_bad = _FakeGPUTensor((1, 4, 2), DType.float16)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*float32 decay g"):
        gdr_mod.execute_gated_delta_rule(q, k, v, g_bad, beta, st_ok, return_state=True, **FACTS)

    st_bad = _FakeGPUTensor((1, 2, 16, 16), DType.float16)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*float32 recurrent state"):
        gdr_mod.execute_gated_delta_rule(q, k, v, g_ok, beta, st_bad, return_state=True, **FACTS)
