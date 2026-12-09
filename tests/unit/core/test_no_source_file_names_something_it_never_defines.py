"""Every name the engine's source reads is defined or imported: ruff's F821 over src/ finds none, and the
annotations of the streamed-piece runtime resolve."""
import shutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"


def _ruff():
    found = shutil.which("ruff")
    if found:
        return [found]
    probe = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True)
    return [sys.executable, "-m", "ruff"] if probe.returncode == 0 else None


def test_ruff_finds_no_undefined_name_in_the_source():
    ruff = _ruff()
    if ruff is None:
        pytest.skip("ruff is not installed here; the CI job runs it")
    done = subprocess.run(ruff + ["check", "--select", "F821", "--no-cache", str(SRC)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_streamed_piece_annotations_of_the_pytorch_engine_resolve():
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
    assert "axis" in typing.get_type_hints(ChunkedPiece.__init__)


def test_the_streamed_piece_annotations_of_the_triton_engine_resolve():
    from neurobrix.triton.strategies.chunked_piece import ChunkedPiece
    assert "axis" in typing.get_type_hints(ChunkedPiece.__init__)
