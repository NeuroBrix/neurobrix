"""Card-less unit tests for the quant disk-cache inspector and --purge-other-quant-caches."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands.serve import accel_runtime_kwargs_from
from neurobrix.core.state.quant_cache_layout import (
    dropped_marker_path,
    inspect_quant_disk_cache,
    purge_other_quant_caches,
    quant_cache_dir,
)
from neurobrix.serving.engine import InferenceEngine


def test_inspect_quant_disk_cache_and_purge(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))

    nbx = tmp_path / "model.nbx"
    comp = nbx / "components" / "model"
    comp.mkdir(parents=True)
    shard = comp / "model-00001.safetensors"
    shard.write_bytes(b"0" * 128)

    c_int8 = quant_cache_dir("fp_model")
    c_int8.mkdir(parents=True)
    (c_int8 / "component_index.json").write_text(json.dumps({"mode": "int8"}), encoding="utf-8")
    (c_int8 / "weights.nbxq1").write_bytes(b"q" * 64)

    c_other = quant_cache_dir("fp_old")
    c_other.mkdir(parents=True)
    (c_other / "component_index.json").write_text(json.dumps({"mode": "int4"}), encoding="utf-8")
    (c_other / "weights.nbxq1").write_bytes(b"o" * 32)

    info = inspect_quant_disk_cache(str(nbx))
    assert info["has_original_weights"] is True
    assert info["original_weights_bytes"] == 128
    assert info["dropped_components"] == {}
    assert info["cached_quant_modes"] == ["int4", "int8"]
    assert info["quant_cache_bytes_by_mode"]["int8"] > 64
    assert info["quant_cache_bytes_by_mode"]["int4"] > 32
    assert info["total_quant_cache_bytes"] == (
        info["quant_cache_bytes_by_mode"]["int8"] + info["quant_cache_bytes_by_mode"]["int4"]
    )

    purged = purge_other_quant_caches("int8")
    assert purged["kept_mode"] == "int8"
    assert purged["purged_dirs"] == ["fp_old"]
    assert purged["freed_bytes"] > 32
    assert not c_other.exists()
    assert c_int8.exists()

    # Dropping shards + marker updates inspector state
    shard.unlink()
    marker = dropped_marker_path(str(nbx), "model")
    marker.write_text(json.dumps({"component": "model", "mode": "int8"}), encoding="utf-8")
    info_after = inspect_quant_disk_cache(str(nbx), fingerprints=["fp_model"])
    assert info_after["has_original_weights"] is False
    assert info_after["original_weights_bytes"] == 0
    assert info_after["dropped_components"]["model"]["mode"] == "int8"
    assert info_after["cached_quant_modes"] == ["int8"]


def test_purge_other_quant_caches_refuses_unknown_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        purge_other_quant_caches("fp4")


def test_purge_other_quant_caches_cli_and_engine_require_quantize_weights():
    with pytest.raises(ValueError, match="--purge-other-quant-caches requires --quantize-weights"):
        accel_runtime_kwargs_from(SimpleNamespace(purge_other_quant_caches=True, quantize_weights="none"))

    kw = accel_runtime_kwargs_from(SimpleNamespace(purge_other_quant_caches=True, quantize_weights="int8"))
    assert kw == {"quantize_weights": "int8", "purge_other_quant_caches": True}

    with pytest.raises(ValueError, match="--purge-other-quant-caches requires --quantize-weights"):
        InferenceEngine("TinyLlama", None, purge_other_quant_caches=True)
