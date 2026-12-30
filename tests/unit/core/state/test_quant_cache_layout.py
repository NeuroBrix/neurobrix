"""Unit tests for `core/state/quant_cache_layout` (`extracted_shard_files`, `unlink_extracted_shards_under_lock`).

Guards against `--drop-original-weights` deleting `constants.safetensors` (component graph constants that are not
copied into the quantized weight cache). Pure Python, zero Torch.
"""
from __future__ import annotations

import json
from pathlib import Path

from neurobrix.core.state.quant_cache_layout import (
    _scan_original_shards,
    dropped_marker_path,
    extracted_shard_files,
    unlink_extracted_shards_under_lock,
)


def _make_component(root: Path, component: str = "model") -> Path:
    comp_dir = root / "components" / component
    (comp_dir / "weights").mkdir(parents=True, exist_ok=True)
    return comp_dir


def test_extracted_shard_files_excludes_constants_safetensors(tmp_path: Path) -> None:
    comp_dir = _make_component(tmp_path)
    w1 = comp_dir / "weights" / "model-00001-of-00002.safetensors"
    w2 = comp_dir / "weights" / "model-00002-of-00002.safetensors"
    flat = comp_dir / "extra.safetensors"
    constants = comp_dir / "constants.safetensors"
    for p, data in ((w1, b"w1"), (w2, b"w2"), (flat, b"flat"), (constants, b"CONST-DATA")):
        p.write_bytes(data)

    found = extracted_shard_files(str(tmp_path), "model")
    assert found == sorted([w1, w2, flat])
    assert constants not in found


def test_unlink_extracted_shards_under_lock_preserves_constants_byte_for_byte(tmp_path: Path) -> None:
    comp_dir = _make_component(tmp_path)
    w1 = comp_dir / "weights" / "model.safetensors"
    flat = comp_dir / "model_flat.safetensors"
    constants = comp_dir / "constants.safetensors"
    const_payload = b"\x08\x00\x00\x00\x00\x00\x00\x00{}CONSTANTS_PAYLOAD_V02"
    w1.write_bytes(b"weight-shard-1")
    flat.write_bytes(b"weight-shard-flat")
    constants.write_bytes(const_payload)

    has_orig_before, orig_bytes_before, dropped_before = _scan_original_shards(tmp_path)
    assert has_orig_before is True
    assert orig_bytes_before == len(b"weight-shard-1") + len(b"weight-shard-flat")
    assert dropped_before == {}

    dropped_count = unlink_extracted_shards_under_lock(
        str(tmp_path),
        "model",
        fingerprint="fp-test-1",
        mode="int8",
        dtype_label="float16",
    )
    assert dropped_count == 2
    assert not w1.exists()
    assert not flat.exists()
    assert constants.is_file()
    assert constants.read_bytes() == const_payload

    marker_file = dropped_marker_path(str(tmp_path), "model")
    assert marker_file.is_file()
    marker = json.loads(marker_file.read_text(encoding="utf-8"))
    assert marker["dropped_count"] == 2
    assert marker["mode"] == "int8"

    has_orig_after, orig_bytes_after, dropped_after = _scan_original_shards(tmp_path)
    assert has_orig_after is False
    assert orig_bytes_after == 0
    assert "model" in dropped_after


def test_unlink_with_only_constants_is_noop_and_preserves_constants(tmp_path: Path) -> None:
    comp_dir = _make_component(tmp_path)
    constants = comp_dir / "constants.safetensors"
    const_payload = b"ONLY_CONSTANTS"
    constants.write_bytes(const_payload)

    assert extracted_shard_files(str(tmp_path), "model") == []
    dropped_count = unlink_extracted_shards_under_lock(
        str(tmp_path),
        "model",
        fingerprint="fp-test-2",
        mode="int4",
        dtype_label="float16",
    )
    assert dropped_count == 0
    assert constants.read_bytes() == const_payload
    assert not dropped_marker_path(str(tmp_path), "model").exists()
