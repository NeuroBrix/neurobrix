"""Card-less unit tests for the quant disk-cache inspector and `neurobrix inspect --json`."""
from __future__ import annotations

import json
from types import SimpleNamespace
import zipfile

import pytest

from neurobrix.cli.commands.info import cmd_inspect
from neurobrix.core.state.quant_cache_layout import (
    dropped_marker_path,
    inspect_quant_disk_cache,
    quant_cache_root,
)


def test_inspect_quant_disk_cache_two_model_isolation_and_cli_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))

    # Model A (TinyLlama) with original shards + its own int8 cache
    nbx_a = tmp_path / "TinyLlama"
    comp_a = nbx_a / "components" / "model"
    comp_a.mkdir(parents=True)
    (nbx_a / "manifest.json").write_text(
        json.dumps({"model_name": "TinyLlama", "nbx_container_version": "0.2", "family": "llm", "license": "mit"}),
        encoding="utf-8",
    )
    (nbx_a / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}}), encoding="utf-8")
    shard_a = comp_a / "model-00001.safetensors"
    shard_a.write_bytes(b"0" * 128)

    c_a = quant_cache_root("pytorch") / "TinyLlama_model_aaaa1111"
    c_a.mkdir(parents=True)
    (c_a / "manifest.json").write_text(
        json.dumps({"mode": "int8", "nbx_path": str(nbx_a)}), encoding="utf-8",
    )
    (c_a / "weights.nbxq1").write_bytes(b"q" * 64)

    # Model B (OtherModel) with its own cache AND a corrupt unrelated cache
    nbx_b = tmp_path / "OtherModel"
    (nbx_b / "components" / "model").mkdir(parents=True)
    (nbx_b / "manifest.json").write_text(
        json.dumps({"model_name": "OtherModel", "nbx_container_version": "0.2", "family": "llm", "license": "mit"}),
        encoding="utf-8",
    )
    c_b = quant_cache_root("pytorch") / "OtherModel_model_bbbb2222"
    c_b.mkdir(parents=True)
    (c_b / "manifest.json").write_text(
        json.dumps({"mode": "int4", "nbx_path": str(nbx_b)}), encoding="utf-8",
    )
    (c_b / "weights.nbxq1").write_bytes(b"b" * 200)

    c_b_bad = quant_cache_root("pytorch") / "OtherModel_model_corrupt"
    c_b_bad.mkdir(parents=True)
    (c_b_bad / "manifest.json").write_text("{not-json", encoding="utf-8")

    # Inspecting TinyLlama sees ONLY TinyLlama (ignores OtherModel int4 and OtherModel corrupt)
    info_a = inspect_quant_disk_cache(str(nbx_a))
    assert info_a["has_original_weights"] is True
    assert info_a["original_weights_bytes"] == 128
    assert info_a["dropped_components"] == {}
    assert info_a["cached_quant_modes"] == ["int8"]
    assert list(info_a["quant_cache_bytes_by_mode"]) == ["int8"]
    assert info_a["total_quant_cache_bytes"] == info_a["quant_cache_bytes_by_mode"]["int8"]

    # CLI `neurobrix inspect --json` exposes `quant_disk_cache` scoped to TinyLlama
    cmd_inspect(SimpleNamespace(nbx_path=str(nbx_a), json=True, topology=False, weights=False))
    payload = json.loads(capsys.readouterr().out)
    assert payload["quant_disk_cache"]["has_original_weights"] is True
    assert payload["quant_disk_cache"]["cached_quant_modes"] == ["int8"]

    # Dropping shards + marker updates inspector state
    shard_a.unlink()
    marker = dropped_marker_path(str(nbx_a), "model")
    marker.write_text(json.dumps({"component": "model", "mode": "int8"}), encoding="utf-8")
    info_after = inspect_quant_disk_cache(str(nbx_a))
    assert info_after["has_original_weights"] is False
    assert info_after["original_weights_bytes"] == 0
    assert info_after["dropped_components"]["model"]["mode"] == "int8"


def test_inspect_quant_disk_cache_via_nbx_archive_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    from neurobrix.nbx import cache as nbx_cache
    monkeypatch.setattr(nbx_cache, "_cache", nbx_cache.NBXCache(tmp_path / "cache"))
    nbx_file = tmp_path / "TinyLlama" / "model.nbx"
    nbx_file.parent.mkdir(parents=True)
    with zipfile.ZipFile(nbx_file, "w") as zf:
        zf.writestr("manifest.json", json.dumps({
            "model_name": "TinyLlama",
            "nbx_container_version": "0.2",
            "family": "llm", "license": "mit",
            "components": {"model": {"category": "llm"}},
        }))
        zf.writestr("topology.json", json.dumps({"flow": {"type": "autoregressive"}}))
        zf.writestr("components/model/model-00001.safetensors", b"w" * 100)

    info = inspect_quant_disk_cache(str(nbx_file))
    assert info["has_original_weights"] is True
    assert info["original_weights_bytes"] == 100

    cmd_inspect(SimpleNamespace(nbx_path=str(nbx_file), json=True, topology=False, weights=False))
    payload = json.loads(capsys.readouterr().out)
    assert payload["quant_disk_cache"]["has_original_weights"] is True
    assert payload["quant_disk_cache"]["original_weights_bytes"] == 100


def test_inspect_quant_disk_cache_refuses_corrupt_index_for_same_model(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    nbx = tmp_path / "TinyLlama"
    (nbx / "components" / "model").mkdir(parents=True)
    bad_dir = quant_cache_root("pytorch") / "TinyLlama_model_bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "manifest.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        inspect_quant_disk_cache(str(nbx))
