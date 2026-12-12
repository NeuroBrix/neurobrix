"""CPU unit tests for Triton runtime weight quantization via public nbxtensor API."""
from __future__ import annotations

import logging
from types import SimpleNamespace
import numpy as np
import pytest

from nbxtensor import QuantizedWeight, Tensor
from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.serving.engine import InferenceEngine
from neurobrix.triton.core.runtime.executor import RuntimeExecutor
from neurobrix.triton.core.runtime.runtime_quant import (
    quantize_loaded_linear_weights_triton,
    resolve_triton_quantized_linear_op,
)


def test_triton_allows_int8_int4_int4_hadamard_and_refuses_2bit():
    for mode in ("none", "int8", "int4", "int4_hadamard"):
        assert validate_weight_quant_option(mode, execution_mode="triton") == mode
        assert validate_weight_quant_option(mode, execution_mode="triton-sequential") == mode
    for bad in ("2-bit", "int2", "fp4"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad, execution_mode="triton")
    # PyTorch continues to refuse int4/int4_hadamard
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_weight_quant_option("int4", execution_mode="compiled")


def test_triton_executor_accepts_speculative_and_quantize_weights():
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.mode = "triton"
    eng._pkg = None
    eng._plan = None
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "ngram"
    eng._quantize_weights = "int4_hadamard"

    ex = SimpleNamespace(kv_quant="none", chunked_prefill_tokens=0, speculative="none", quantize_weights="none")
    built = eng._build_serving_executor(lambda *_a, **_kw: ex)
    assert built.speculative == "ngram"
    assert built.quantize_weights == "int4_hadamard"
    assert hasattr(RuntimeExecutor, "speculative")
    assert hasattr(RuntimeExecutor, "quantize_weights")


def test_triton_runtime_quant_nbxq1_cache_roundtrip_and_op_dispatch(tmp_path, caplog):
    rng = np.random.default_rng(7)
    w_np = rng.normal(0.0, 0.25, size=(16, 64)).astype(np.float16)
    w_t = Tensor.from_numpy(w_np, device="cpu")
    w_key = "model.layers.0.self_attn.q_proj.weight"
    dag = {
        "input_tensor_ids": ["x"],
        "ops": {
            "aten.t::0": {
                "op_type": "aten.t",
                "input_tensor_ids": [f"param::{w_key}"],
                "output_tensor_ids": ["w_t0"],
            },
            "aten.mm::0": {
                "op_type": "aten.mm",
                "input_tensor_ids": ["x", "w_t0"],
                "output_tensor_ids": ["out_0"],
            },
        },
    }

    with caplog.at_level(logging.INFO):
        q1, n1, qt1 = quantize_loaded_linear_weights_triton(
            {w_key: w_t}, dag, "int4_hadamard", device="cpu", model_name="m", component="lm", cache_dir=tmp_path,
        )
    assert n1 == 1
    assert qt1 >= 0.0
    assert isinstance(q1[w_key], QuantizedWeight)
    assert "quant_time_s=" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        q2, n2, _ = quantize_loaded_linear_weights_triton(
            {w_key: w_t}, dag, "int4_hadamard", device="cpu", model_name="m", component="lm", cache_dir=tmp_path,
        )
    assert n2 == 1
    assert "cache_hits=1" in caplog.text

    x_t = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(4, 64)).astype(np.float16), device="cpu")
    lin_op = resolve_triton_quantized_linear_op("linear", lambda *_a: "FALLBACK")
    out_q = lin_op(x_t, q2[w_key], None)
    assert tuple(int(d) for d in out_q.shape) == (4, 16)
    assert lin_op(x_t, w_t, None) == "FALLBACK"
