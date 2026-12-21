"""Prism delegates the float16 weight-range scan (nbx/ for PyTorch, nbxtensor for Triton); no range constant or scan lives in solver.py."""
import ast
import json
import pathlib
import struct
from types import SimpleNamespace

import numpy as np
import pytest

SRC = pathlib.Path(__file__).resolve().parents[3] / "src" / "neurobrix"
SIDES = pytest.mark.parametrize("side", ["pytorch", "triton"])     # each branch's own Prism (RED_LINES line 16)


def _solver(side):
    return SRC / side / "prism" / "solver.py"


def _tree(side):
    return ast.parse(_solver(side).read_text())


def _write_bf16_container(root: pathlib.Path, u16_value: int) -> SimpleNamespace:
    weights_dir = root / "components" / "model" / "weights"
    weights_dir.mkdir(parents=True)
    raw = np.array([u16_value], dtype=np.uint16).tobytes()
    header = json.dumps({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, len(raw)]}}).encode("utf-8")
    with open(weights_dir / "model.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        fh.write(raw)
    return SimpleNamespace(cache_path=root)


@SIDES
def test_the_engine_keeps_no_fp16_range_constant(side):
    names = {n.id for t in ast.walk(_tree(side)) if isinstance(t, ast.Assign) for n in ast.walk(t)
             if isinstance(n, ast.Name)}
    assert "FP16_MAX" not in names
    assert "65504" not in _solver(side).read_text()


@SIDES
def test_the_engine_keeps_no_local_range_scan(side):
    src = _solver(side).read_text()
    assert "bf16_abs_maxima" not in src
    assert "finite_max" not in src


@SIDES
def test_prism_imports_the_library_range_scan(side):
    imported = [(n.module, a.name) for n in ast.walk(_tree(side)) if isinstance(n, ast.ImportFrom) for a in n.names]
    expected = (
        ("neurobrix.nbx.safetensors_scan", "fp16_range_scan")
        if side == "pytorch"
        else ("nbxtensor.io", "fp16_range_scan")
    )
    assert expected in imported


@SIDES
def test_prism_container_fits_float16_decides_from_scan(side, tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path / "cache")     # the branch's record, kept in its own store
    if side == "pytorch":
        from neurobrix.pytorch.prism.solver import PrismSolver
    else:
        from neurobrix.triton.prism.solver import PrismSolver

    ok_container = _write_bf16_container(tmp_path / "in_range", 0x477F)      # 65280.0 <= 65504.0
    bad_container = _write_bf16_container(tmp_path / "out_of_range", 0x4780) # 65536.0 > 65504.0

    assert PrismSolver()._container_fits_float16(ok_container) is True
    assert json.loads((calibration.store_dir("in_range", side) / "bf16_safety.json").read_text())["bf16_fp16_safe"] is True

    assert PrismSolver()._container_fits_float16(bad_container) is False
    assert not list(tmp_path.glob("*/bf16_safety.json")), "a record written into the extracted container"
    assert json.loads((calibration.store_dir("out_of_range", side) / "bf16_safety.json").read_text())["bf16_fp16_safe"] is False


@SIDES
def test_a_record_of_another_container_of_the_same_name_is_scanned_again(side, tmp_path, monkeypatch):
    """The record is filed by model name: /a/M (in range) and /b/M (out of range) share it. B's answer is its own
    scan, never A's record, even when B's weights are older than that record."""
    import os
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path / "store")
    if side == "pytorch":
        from neurobrix.pytorch.prism.solver import PrismSolver
    else:
        from neurobrix.triton.prism.solver import PrismSolver
    a = _write_bf16_container(tmp_path / "a" / "M", 0x477F)
    b = _write_bf16_container(tmp_path / "b" / "M", 0x4780)
    for shard in (tmp_path / "b").rglob("*.safetensors"):
        os.utime(shard, (1, 1))                                            # older than any record
    assert PrismSolver()._container_fits_float16(a) is True
    record = calibration.store_dir("M", side) / "bf16_safety.json"
    assert json.loads(record.read_text())["container"] == str((tmp_path / "a" / "M").resolve())
    assert PrismSolver()._container_fits_float16(b) is False
    assert json.loads(record.read_text())["container"] == str((tmp_path / "b" / "M").resolve())
