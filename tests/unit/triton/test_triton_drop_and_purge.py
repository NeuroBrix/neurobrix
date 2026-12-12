"""Unit tests for Triton --drop-original-weights, inspect --json Triton scanner, and --purge-quant-cache."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from nbxtensor import DType, Tensor


def test_triton_drop_original_weights_warm_load_and_refusals(tmp_path, monkeypatch):
    import nbxtensor.device as dev_mod
    import neurobrix.triton.core.runtime.runtime_quant as rq
    from neurobrix.core.state.quant_cache_layout import inspect_quant_disk_cache, read_dropped_marker

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")

    nbx_dir = tmp_path / "models" / "tiny"
    w_dir = nbx_dir / "components" / "model" / "weights"
    w_dir.mkdir(parents=True)
    shard = w_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"S" * 128)
    (nbx_dir / "components" / "model" / "weights_index.json").write_text(
        json.dumps({"tensors": {"layers.0.q.weight": {"shard": shard.name, "shape": [8, 64], "dtype": "float16"}}}),
        encoding="utf-8",
    )
    dag = {
        "ops": {
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::layers.0.q.weight"], "output_tensor_ids": ["y"]}
        }
    }

    rng = np.random.default_rng(7)
    w_arr = rng.normal(0.0, 0.2, size=(8, 64)).astype(np.float16)
    e_arr = rng.normal(0.0, 0.2, size=(16, 8)).astype(np.float16)

    def _fake_load(_nbx_path, _comp, _dev, _dt, **_kw):
        only = _kw.get("only")
        all_t = {
            "layers.0.q.weight": Tensor.from_numpy(w_arr, device="cpu"),
            "embed_tokens.weight": Tensor.from_numpy(e_arr, device="cpu"),
        }
        return {k: v for k, v in all_t.items() if only is None or k in only}

    monkeypatch.setattr(
        rq,
        "_quantize_entry_to_cache",
        lambda orig, nbxq_path, mode, gs, dev_str, pretranspose=False: (
            (nbxq_path.write_bytes(b"NBXQ1"), SimpleNamespace(mode=mode))[1],
            64,
            0.001,
        ),
    )
    monkeypatch.setattr(rq, "load_quantized_weight", lambda p, device="cpu": SimpleNamespace(loaded_from=str(p), device=device))

    loaded = rq.load_triton_component_or_quant(
        "int8", dag, "tiny", lambda ids, *_: {"layers.0.q.weight"}, str(nbx_dir), "model",
        0, DType.float16, None, None, None, _fake_load, lambda _l, q: q,
        drop_original_weights=True,
    )
    assert "embed_tokens.weight" in loaded and "layers.0.q.weight" in loaded
    assert not shard.exists()
    marker = read_dropped_marker(str(nbx_dir), "model")
    assert marker is not None and marker["mode"] == "int8"

    # inspect_quant_disk_cache finds Triton cache under cache/quant/triton/
    info = inspect_quant_disk_cache(str(nbx_dir))
    assert info["has_original_weights"] is False
    assert info["cached_quant_modes"] == ["int8"]
    assert info["total_quant_cache_bytes"] > 0

    # qw_mode="none" refuses by name after shards dropped
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards"):
        rq.load_triton_component_or_quant(
            "none", dag, "tiny", lambda *_: set(), str(nbx_dir), "model",
            0, DType.float16, None, None, None, _fake_load, lambda _l, q: q,
        )

    # Warm quantized load succeeds with shards deleted (never calls _fake_load)
    def _forbid_load(*_a, **_kw):
        raise AssertionError("warm dropped load should not read original shards")

    warm = rq.load_triton_component_or_quant(
        "int8", dag, "tiny", lambda *_: set(), str(nbx_dir), "model",
        0, DType.float16, None, None, None, _forbid_load, lambda _l, q: q,
    )
    assert "embed_tokens.weight" in warm and "layers.0.q.weight" in warm


def test_purge_quant_caches_scopes_by_model_and_refuses_dropped(tmp_path, monkeypatch):
    from neurobrix.core.state.quant_cache_layout import dropped_marker_path, inspect_quant_disk_cache, purge_quant_caches

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    m1 = tmp_path / "cache" / "m1"
    m2 = tmp_path / "cache" / "m2"
    (m1 / "components" / "model" / "weights").mkdir(parents=True)
    (m2 / "components" / "model" / "weights").mkdir(parents=True)
    (m1 / "components" / "model" / "weights" / "a.safetensors").write_bytes(b"A" * 32)
    (m2 / "components" / "model" / "weights" / "b.safetensors").write_bytes(b"B" * 32)

    q_triton_1 = tmp_path / "nbx_home" / "cache" / "quant" / "triton" / "fp_m1"
    q_triton_2 = tmp_path / "nbx_home" / "cache" / "quant" / "triton" / "fp_m2"
    q_pt_1 = tmp_path / "nbx_home" / "cache" / "quant" / "m1_model_abc"
    for d, nbx, mode in ((q_triton_1, m1, "int4"), (q_triton_2, m2, "int8")):
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"nbx_path": str(nbx.resolve()), "mode": mode}), encoding="utf-8")
        (d / "w.nbxq1").write_bytes(b"X" * 64)
    q_pt_1.mkdir(parents=True)
    (q_pt_1 / "component_index.json").write_text(json.dumps({"nbx_path": str(m1.resolve()), "mode": "int8"}), encoding="utf-8")
    (q_pt_1 / "w.nbxq1").write_bytes(b"Y" * 64)

    info1 = inspect_quant_disk_cache(str(m1))
    assert info1["cached_quant_modes"] == ["int4", "int8"]

    res = purge_quant_caches(str(m1))
    assert res["bytes_freed"] > 0
    assert not q_triton_1.exists() and not q_pt_1.exists()
    assert q_triton_2.exists()

    # Refuses purge if original shards were dropped
    dropped_marker_path(str(m2), "model").write_text(json.dumps({"mode": "int8"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: cannot --purge-quant-cache"):
        purge_quant_caches(str(m2))
