"""The PyTorch branch never calls the library of the Triton branch, so no line of it looks for that library's tensor,
and no line of the engine names a method the library has withdrawn: such a test is false for ever, and reads as a
guard (#3803)."""
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


@pytest.mark.parametrize("where, words", [(SRC, r"\bto_cuda\b|\bto_cpu\b"), (SRC / "pytorch", r"\bnbx_dtype\b|\bis_nbx_tensor\b")])
def test_no_line_looks_for_the_other_branch_s_tensor(where, words):
    found = [f"{p.relative_to(SRC)}:{n}" for p in sorted(where.rglob("*.py"))
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(words, line)]
    assert found == []
