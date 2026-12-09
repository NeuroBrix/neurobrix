"""Unit tests verifying tools/make_the_proof_table.py uses the public nbxtensor.tuning export-ew-proofs CLI."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path


def _load_tool():
    tool_path = Path(__file__).resolve().parents[3] / "tools" / "make_the_proof_table.py"
    spec = importlib.util.spec_from_file_location("make_the_proof_table", tool_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod, tool_path.read_text(encoding="utf-8")


def test_export_command_uses_public_nbxtensor_tuning_cli(tmp_path: Path) -> None:
    """make_the_proof_table.export_command targets `nbxtensor.tuning export-ew-proofs` with no dead nbxtensor.ops.* paths."""
    mod, source = _load_tool()
    kept = tmp_path / "ew_tile_proof.json"
    dest = tmp_path / "shipped" / "ew_tile_proof.json"

    cmd = mod.export_command(kept, dest)
    assert cmd == [sys.executable, "-m", "nbxtensor.tuning", "export-ew-proofs", str(kept), str(dest)]
    assert "nbxtensor.ops." not in source


def test_export_command_runs_against_installed_nbxtensor(tmp_path: Path) -> None:
    """Running export_command against the pinned nbxtensor merges kept proofs and prints a one-line summary."""
    mod, _ = _load_tool()
    kept = tmp_path / "kept.json"
    dest = tmp_path / "shipped" / "ew_tile_proof.json"
    kept.write_text(
        json.dumps({
            "header": {"version": 1},
            "stamps": {
                "s1": {
                    "stamp": {"arch": "sm_70"},
                    "variants": {"v1": {"kernel": "k", "passed": [64], "independent": True}},
                }
            },
        }),
        encoding="utf-8",
    )

    res = subprocess.run(mod.export_command(kept, dest), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "1 variant(s) added" in lines[0]
    assert json.loads(dest.read_text(encoding="utf-8"))["stamps"]["s1"]["variants"]["v1"]["passed"] == [64]
