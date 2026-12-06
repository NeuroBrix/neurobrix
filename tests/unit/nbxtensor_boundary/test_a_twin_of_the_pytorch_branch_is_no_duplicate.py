"""A PyTorch-branch twin of a library rule, held equal by a drift test, is that rule's twin, not a duplicate (red line
R34; the owner's ruling of 06/12: the PyTorch side keeps its own tiling table and page bookkeeping).

The PyTorch branch never reaches nbxtensor, so where it needs a library rule it keeps its own copy
(`pytorch/tiling_sizes.py`, `pytorch/kv_pages.py`), and a test under `tests/` imports both and holds them equal. The
duplicate rule read those copies as the library's bodies written again. A definition of a module under `pytorch/`
that imports no nbxtensor, whose body is only library bodies, each library module imported beside it by one test
file, is an R34 TWIN (`engine_slim_scan._r34_twin`).

What would this file do if the rule were wrong? No rule: the drift-held twin is a duplicate (RED). Too wide: the same
body without a drift test, beside an nbxtensor import, outside `pytorch/`, or equal to another engine body is no longer
found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_RULE = ("def band_rows(total, block, cap):\n"
         "    rows = (total // block) * block if block else 0\n"
         "    if rows <= 0 or rows > cap * block:\n"
         "        return min(cap, max(1, total)) + rows * 2\n"
         "    return max(1, min(cap, total // max(1, rows))) + rows\n")
_DRIFT = ("from neurobrix.pytorch import rules as PT\n"
          "from nbxtensor.ops import rules as LIB\n\n\n"
          "def test_equal():\n    assert PT.band_rows(9, 2, 3) == LIB.band_rows(9, 2, 3)\n")


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _duplicates(tmp_path: Path, rel: str, head: str = "import json\n", drift: bool = True,
                engine_copy: str = "") -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(lib, "ops/__init__.py", "")
    _write(lib, "ops/rules.py", _RULE)
    _write(repo, f"src/neurobrix/{rel}", head + "\n\n" + _RULE + "\n\ndef entry():\n    return band_rows(9, 2, 3)\n")
    if engine_copy:
        _write(repo, f"src/neurobrix/{engine_copy}", "import json\n\n\n" + _RULE +
               "\n\ndef entry2():\n    return band_rows(9, 2, 3)\n")
    if drift:
        mod = rel[:-3].replace("/", ".")
        _write(repo, "tests/unit/test_drift.py", _DRIFT.replace("neurobrix.pytorch import rules",
                                                                 f"neurobrix.{mod.rsplit('.', 1)[0]} import "
                                                                 f"{mod.rsplit('.', 1)[1]}"))
    return {(p, s) for k, p, s, _ in S.scan(repo, lib.parent / "nbxtensor") if k == "duplicate"}


def test_a_drift_held_twin_of_the_pytorch_branch_is_no_duplicate(tmp_path):
    assert ("src/neurobrix/pytorch/rules.py", "band_rows") not in _duplicates(tmp_path, "pytorch/rules.py")


def test_without_a_drift_test_it_is_a_duplicate(tmp_path):
    assert ("src/neurobrix/pytorch/rules.py", "band_rows") in _duplicates(tmp_path, "pytorch/rules.py", drift=False)


def test_beside_an_nbxtensor_import_it_is_a_duplicate(tmp_path):
    found = _duplicates(tmp_path, "pytorch/rules.py", head="import nbxtensor.ops\n")
    assert ("src/neurobrix/pytorch/rules.py", "band_rows") in found


def test_outside_the_pytorch_branch_it_is_a_duplicate(tmp_path):
    assert ("src/neurobrix/core/rules.py", "band_rows") in _duplicates(tmp_path, "core/rules.py")


def test_equal_to_another_engine_body_it_is_a_duplicate(tmp_path):
    found = _duplicates(tmp_path, "pytorch/rules.py", engine_copy="core/other.py")
    assert ("src/neurobrix/pytorch/rules.py", "band_rows") in found
