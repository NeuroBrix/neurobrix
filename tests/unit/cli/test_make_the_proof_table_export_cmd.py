"""Unit test verifying tools/make_the_proof_table.py uses the public nbxtensor.tuning export-ew-proofs CLI."""
from __future__ import annotations

import importlib.util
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
    """make_the_proof_table.export_command targets `nbxtensor.tuning export-ew-proofs` with no private _impl/ops path."""
    mod, source = _load_tool()
    kept = tmp_path / "ew_tile_proof.json"
    dest = tmp_path / "shipped" / "ew_tile_proof.json"

    cmd = mod.export_command(kept, dest)
    assert cmd == [sys.executable, "-m", "nbxtensor.tuning", "export-ew-proofs", str(kept), str(dest)]
    assert "nbxtensor.ops.ew_proof " not in source and '"nbxtensor.ops.ew_proof"' not in source
