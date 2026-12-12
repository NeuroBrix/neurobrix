"""CPU unit tests for validate_weight_quant_option, NBXQ1 persistent cache, and quantized linear ops."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from neurobrix.core.state.price import ALLOWED_WEIGHT_QUANT_MODES, validate_weight_quant_option
from neurobrix.pytorch.core.dtype.quant_cache import (
    load_quantized_tensor,
    quant_cache_dir,
    quantize_loaded_linear_weights,
    save_quantized_tensor,
)
from neurobrix.pytorch.core.dtype.runtime_quant import (
    quantize_tensor,
    quantized_addmm,
    quantized_linear,
    quantized_mm,
)


def test_validate_weight_quant_option_refuses_2bit_and_unknown():
    assert ALLOWED_WEIGHT_QUANT_MODES == ("none", "int8", "int4", "int4_hadamard")
    assert validate_weight_quant_option("INT4_HADAMARD") == "int4_hadamard"
    for bad in ("2-bit", "2bit", "int2", "fp4", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad)


@pytest.mark.parametrize("mode,hadamard", [("int8", False), ("int4", False), ("int4", True)])
def test_runtime_quant_accuracy_and_nbxq1_roundtrip(tmp_path, mode, hadamard):
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.float16)
    qw = quantize_tensor(w, mode, group_size=64, hadamard=hadamard)
    assert qw.nbytes_total() < w.numel() * w.element_size()

    path = tmp_path / "test.nbxq1"
    save_quantized_tensor(path, qw)
    loaded = load_quantized_tensor(path)

    x = torch.randn(4, 64, dtype=torch.float16)
    y_ref = F.linear(x, w)
    y_q = quantized_linear(x, loaded)
    assert float(F.cosine_similarity(y_ref.float().reshape(-1), y_q.float().reshape(-1), dim=0).item()) > 0.98

    qw_t = loaded.with_pretransposed(True)
    assert torch.allclose(quantized_mm(x, qw_t), y_q, atol=1e-2, rtol=1e-2)
    bias = torch.randn(32, dtype=torch.float16)
    assert torch.allclose(quantized_addmm(bias, x, qw_t), y_q + bias, atol=1e-2, rtol=1e-2)


def test_persistent_nbxq1_cache_hits_under_neurobrix_home(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    cdir = quant_cache_dir("tinyllama_test")
    assert str(cdir).startswith(str(tmp_path / "nbx_home" / "cache" / "quant"))

    loaded = {"param::w": torch.randn(16, 64, dtype=torch.float16)}
    res1 = quantize_loaded_linear_weights(loaded, {"param::w"}, "int4_hadamard", device="cpu", fingerprint="tinyllama_test")
    assert res1["param::w"].nbytes_total() < loaded["param::w"].numel() * 2
    assert list(cdir.glob("*.nbxq1"))

    with caplog.at_level("INFO"):
        quantize_loaded_linear_weights(loaded, {"param::w"}, "int4_hadamard", device="cpu", fingerprint="tinyllama_test")
    assert "cache_hits=1" in caplog.text


def test_nbxq1_cache_refuses_shape_mismatch_and_host_held(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from neurobrix.pytorch.core.dtype.quant_cache import container_quant_fingerprint, load_native_or_quantized

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    loaded_a = {"param::w": torch.randn(16, 64, dtype=torch.float16)}
    quantize_loaded_linear_weights(loaded_a, {"param::w"}, "int8", device="cpu", fingerprint="fp_mismatch")

    loaded_b = {"param::w": torch.randn(32, 64, dtype=torch.float16)}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        quantize_loaded_linear_weights(loaded_b, {"param::w"}, "int8", device="cpu", fingerprint="fp_mismatch")

    m1 = tmp_path / "m1"
    (m1 / "components" / "model").mkdir(parents=True)
    (m1 / "components" / "model" / "weights_index.json").write_text("{\"v\": 1}")
    fp1 = container_quant_fingerprint(str(m1), "model", torch.float16)
    (m1 / "components" / "model" / "weights_index.json").write_text("{\"v\": 2}")
    fp2 = container_quant_fingerprint(str(m1), "model", torch.float16)
    assert fp1 != fp2

    ex = SimpleNamespace(quantize_weights="int8", drop_original_weights=False, host_held=object(), _dag={}, device="cpu")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_native_or_quantized(
            ex, lambda _d: {}, lambda *_a: {}, str(m1), "model",
            None, None, weight_loader_cls=lambda _p: None, torch_dtype=torch.float16, only_keys=None,
        )


def test_eligible_linear_weight_ids_matches_loader_space():
    from neurobrix.pytorch.core.dtype.quant_cache import eligible_linear_weight_ids

    dag = {
        "ops_metadata": {
            "t0": {"op_type": "aten.t", "attributes": {"args": [{"type": "tensor", "tensor_id": "param::model.q_proj.weight"}]}, "output_tensor_ids": ["t0_out"]},
            "mm0": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t0_out"]},
            "emb0": {"op_type": "aten::embedding", "input_tensor_ids": ["param::model.embed_tokens.weight", "ids"]},
        }
    }
    eligible = eligible_linear_weight_ids(dag)
    assert "model.q_proj.weight" in eligible
    assert "param::model.q_proj.weight" in eligible
    assert "model.embed_tokens.weight" not in eligible


def test_dag_ops_and_nonempty_shard_map_quantize(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace
    from neurobrix.pytorch.core.dtype.quant_cache import eligible_linear_weight_ids, load_native_or_quantized

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    dag = {
        "ops": {
            "t0": {"op_type": "aten::t", "input_tensor_ids": ["param::w_lin"], "output_tensor_ids": ["t0_out"]},
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "t0_out"]},
        }
    }
    assert "w_lin" in eligible_linear_weight_ids(dag)

    class _Loader:
        def __init__(self, _p):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            pass
        def load_component(self, _c, dev, _dt, only=None):
            assert dev == "cpu"
            return {"w_lin": torch.randn(16, 64, dtype=torch.float16)}

    ex = SimpleNamespace(quantize_weights="int8", drop_original_weights=False, host_held=None, _dag=dag, device="cpu")
    with caplog.at_level("INFO"):
        res = load_native_or_quantized(
            ex, lambda _d: {}, lambda *_a: {}, str(tmp_path / "m"), "model",
            {"w_lin": "cpu"}, None, weight_loader_cls=_Loader, torch_dtype=torch.float16, only_keys=None,
        )
    assert "quantized_tensors=1" in caplog.text
    assert res["w_lin"].nbytes_total() < 16 * 64 * 2


def test_hadamard_activation_side_matmul_and_timing_logs(tmp_path, monkeypatch, caplog):
    from neurobrix.pytorch.core.dtype.runtime_quant import quantized_matmul

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    torch.manual_seed(1)
    w = torch.randn(32, 64, dtype=torch.float16)
    qw_t = quantize_tensor(w, "int4", group_size=64, hadamard=True).with_pretransposed(True)
    x = torch.randn(2, 64, dtype=torch.float16)
    assert torch.allclose(quantized_matmul(x, qw_t), quantized_mm(x, qw_t), atol=1e-3, rtol=1e-3)

    with caplog.at_level("INFO"):
        quantize_loaded_linear_weights({"param::w": w}, {"param::w"}, "int4_hadamard", device="cpu", fingerprint="fp_t")
    assert "quant_time_s=" in caplog.text and "load_s=" in caplog.text


def test_drop_original_weights_unlinks_and_reloads_from_nbxq1(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace
    from neurobrix.pytorch.core.dtype.quant_cache import load_native_or_quantized

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    model_dir = tmp_path / "extracted_model"
    comp_dir = model_dir / "components" / "model"
    comp_dir.mkdir(parents=True)
    shard = comp_dir / "model.safetensors"
    shard.write_bytes(b"dummy")

    dag = {"ops": {"t0": {"op_type": "aten::t", "input_tensor_ids": ["param::w_lin"], "output_tensor_ids": ["t0_out"]},
                   "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "t0_out"]}}}
    weights = {"w_lin": torch.randn(16, 64, dtype=torch.float16), "emb": torch.randn(8, 16, dtype=torch.float16)}

    class _Loader:
        def __init__(self, _p):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            pass
        def load_component(self, _c, _dev, _dt, only=None):
            return dict(weights)

    class _FailLoader:
        def __init__(self, _p):
            raise AssertionError("Run 2 must reload directly from NBXQ1 without opening WeightLoader")

    ex = SimpleNamespace(quantize_weights="int8", drop_original_weights=True, host_held=None, _dag=dag, device="cpu")
    load_native_or_quantized(
        ex, lambda _d: {}, lambda *_a: {}, str(model_dir), "model",
        None, None, weight_loader_cls=_Loader, torch_dtype=torch.float16, only_keys=["w_lin", "emb"],
    )
    assert not shard.exists()

    with caplog.at_level("INFO"):
        res2 = load_native_or_quantized(
            ex, lambda _d: {}, lambda *_a: {}, str(model_dir), "model",
            None, None, weight_loader_cls=_FailLoader, torch_dtype=torch.float16, only_keys=["w_lin", "emb"],
        )
    assert "cache_hits=1" in caplog.text
    assert res2["w_lin"].nbytes_total() < 16 * 64 * 2
    assert isinstance(res2["emb"], torch.Tensor)
