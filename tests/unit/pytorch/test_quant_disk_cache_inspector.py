"""Card-less unit tests for the quant disk-cache inspector and `neurobrix inspect --json`."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands.info import cmd_inspect
from neurobrix.core.state.quant_cache_layout import (
    dropped_marker_path,
    inspect_quant_disk_cache,
    quant_cache_dir,
)


def test_inspect_quant_disk_cache_and_cli_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))

    nbx = tmp_path / "TinyLlama"
    comp = nbx / "components" / "model"
    comp.mkdir(parents=True)
    (nbx / "manifest.json").write_text(
        json.dumps({"model_name": "TinyLlama", "nbx_container_version": "0.2", "family": "llm"}),
        encoding="utf-8",
    )
    shard = comp / "model-00001.safetensors"
    shard.write_bytes(b"0" * 128)

    c_int8 = quant_cache_dir("fp_model")
    c_int8.mkdir(parents=True)
    (c_int8 / "component_index.json").write_text(json.dumps({"mode": "int8"}), encoding="utf-8")
    (c_int8 / "weights.nbxq1").write_bytes(b"q" * 64)

    info = inspect_quant_disk_cache(str(nbx))
    assert info["has_original_weights"] is True
    assert info["original_weights_bytes"] == 128
    assert info["dropped_components"] == {}
    assert info["cached_quant_modes"] == ["int8"]
    assert info["quant_cache_bytes_by_mode"]["int8"] > 64
    assert info["total_quant_cache_bytes"] == info["quant_cache_bytes_by_mode"]["int8"]

    # CLI `neurobrix inspect --json` exposes `quant_disk_cache`
    cmd_inspect(SimpleNamespace(nbx_path=str(nbx), json=True, topology=False, weights=False))
    payload = json.loads(capsys.readouterr().out)
    assert payload["quant_disk_cache"]["has_original_weights"] is True
    assert payload["quant_disk_cache"]["cached_quant_modes"] == ["int8"]

    # Dropping shards + marker updates inspector state
    shard.unlink()
    marker = dropped_marker_path(str(nbx), "model")
    marker.write_text(json.dumps({"component": "model", "mode": "int8"}), encoding="utf-8")
    info_after = inspect_quant_disk_cache(str(nbx), fingerprints=["fp_model"])
    assert info_after["has_original_weights"] is False
    assert info_after["original_weights_bytes"] == 0
    assert info_after["dropped_components"]["model"]["mode"] == "int8"


def test_inspect_quant_disk_cache_refuses_corrupt_index(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    nbx = tmp_path / "TinyLlama"
    (nbx / "components" / "model").mkdir(parents=True)
    bad_dir = quant_cache_dir("fp_bad")
    bad_dir.mkdir(parents=True)
    (bad_dir / "component_index.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        inspect_quant_disk_cache(str(nbx))
