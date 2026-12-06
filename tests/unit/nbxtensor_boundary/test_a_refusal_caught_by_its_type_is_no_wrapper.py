"""A named refusal some code catches by its type is no wrapper: the name is the point (ruling on #125, 06/12).

The wrapper rule reads a class whose whole body is `pass` (or a docstring) as a rename of its base. A refusal class is
written so: `class Zero3GrantRefused(RuntimeError)`, a docstring for its body. When an `except` clause of the scanned
code names it (alone, in a tuple, bare or as an attribute), the class tells one refusal from every other failure of
its base: the candidate loop that catches `Zero3GrantRefused` turns that candidate down and lets any other
RuntimeError through. Raising the base instead would catch every failure. Such a class is not slimming debt
(`engine_slim_scan`, CAUGHT BY TYPE); a class no `except` names (or only a test does: tests are not proof of use) stays
a finding.

Proven on a library and an engine written here. What would this file do if the rule were wrong? No rule: the three
caught refusals are wrapper findings (RED). A rule that drops every rename: the uncaught one is no longer found (RED).
Tests read as proof: the class only a test catches is no longer found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _wrappers(tmp_path: Path) -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(repo, "src/neurobrix/refusals.py",
           'class CaughtBare(RuntimeError):\n    """Caught by its bare name."""\n\n\n'
           "class CaughtInTuple(RuntimeError):\n    pass\n\n\n"
           'class CaughtAsAttribute(ValueError):\n    """Caught through its module."""\n\n\n'
           'class NeverCaught(RuntimeError):\n    """Raised, never caught by its type."""\n\n\n'
           'class CaughtByATestOnly(RuntimeError):\n    """Only a test catches it."""\n\n\n'
           "def refuse(kind):\n"
           "    for cls in (CaughtBare, CaughtInTuple, CaughtAsAttribute, NeverCaught, CaughtByATestOnly):\n"
           "        if cls.__name__ == kind:\n"
           "            raise cls(kind)\n")
    _write(repo, "src/neurobrix/door.py",
           "from neurobrix import refusals\n"
           "from neurobrix.refusals import CaughtBare, CaughtInTuple, refuse\n\n\n"
           "def answer(kind):\n"
           "    try:\n        refuse(kind)\n    except CaughtBare:\n        return 1\n"
           "    except (KeyError, CaughtInTuple):\n        return 2\n"
           "    except refusals.CaughtAsAttribute:\n        return 3\n"
           "    return 0\n")
    _write(repo, "tests/test_door.py",
           "from neurobrix.refusals import CaughtByATestOnly, refuse\n\n\n"
           "def test_it():\n    try:\n        refuse('CaughtByATestOnly')\n"
           "    except CaughtByATestOnly:\n        pass\n")
    return {s for k, p, s, _ in S.scan(repo, lib) if k == "wrapper" and p == "src/neurobrix/refusals.py"}


def test_a_refusal_an_except_clause_names_is_no_wrapper(tmp_path):
    found = _wrappers(tmp_path)
    for name in ("CaughtBare", "CaughtInTuple", "CaughtAsAttribute"):
        assert name not in found, f"{name} is caught by its type, yet read as a rename of its base"


def test_a_rename_nothing_catches_by_its_type_stays_a_finding(tmp_path):
    found = _wrappers(tmp_path)
    assert "NeverCaught" in found, "a rename no except clause names is no longer found"
    assert "CaughtByATestOnly" in found, "a test's except clause was read as a use"
