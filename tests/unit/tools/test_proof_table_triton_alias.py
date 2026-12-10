"""Card-less tests for Volta `3.9.0` proof stamp alias (Chantier F5)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _load_tool():
    p = REPO / "tools" / "make_the_proof_table.py"
    spec = importlib.util.spec_from_file_location("make_the_proof_table", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_volta_proof_table_holds_valid_380_and_390_stamps():
    mod = _load_tool()
    doc = json.loads((REPO / "src/neurobrix/config/autotune/nvidia/volta/ew_tile_proof.json").read_text())
    stamps = doc["stamps"]
    versions = {((b.get("stamp") or {}).get("generator") or {}).get("triton"): k for k, b in stamps.items()}
    assert "3.8.0" in versions and "3.9.0" in versions
    for triton_ver in ("3.8.0", "3.9.0"):
        k = versions[triton_ver]
        assert mod.stamp_key(stamps[k]["stamp"]) == k
