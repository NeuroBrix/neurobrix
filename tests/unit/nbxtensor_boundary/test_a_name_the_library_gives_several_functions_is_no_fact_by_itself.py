"""A name the library gives to public functions of several of its modules names no one fact (qa 1282, B3).

nbxtensor #42 made `backend/device_facts.read` public, and the fact rule, matching the bare name, flagged every engine
function named `read` or `_read` (an io-rate reader, the espeak readers, a census table). The library itself defines
`read` in several modules (a device's facts, a device file, a certified index): the name is a verb, not a fact. Such
a name is matched only from an engine module of the same role (`engine_slim_scan._library_homes`); a name one library
module defines keeps the bare-name rule.

Proven on a library and an engine written here. What would this file do if the rule were wrong? Bare names again: the
engine's `io_rate.read` is a fact finding (RED). The role dropped too: the engine's own `device_facts.read` is no
longer found (RED). The single-home rule broken: `aligned` is no longer found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_BODY = ("    total = 0\n    for i, v in enumerate(values):\n        total += v * i + len(values)\n"
         "        if total > 99:\n            total -= v\n    return total, total * 2\n")


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _facts(tmp_path: Path) -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(lib, "backend/__init__.py", "")
    # the engine's bodies (ruling 07/12: a fact finding is the same name AND the same body)
    _write(lib, "backend/device_facts.py", "def read(values, limit):\n" + _BODY)
    _write(lib, "backend/device_files.py", "def read(values, limit):\n" + _BODY)
    _write(lib, "memory/__init__.py", "")
    _write(lib, "memory/layout.py", "def aligned(values, limit):\n" + _BODY)
    for rel, name in (("runtime/io_rate.py", "read"), ("runtime/words.py", "_read"), ("runtime/device_facts.py", "read"),
                      ("runtime/sizes.py", "aligned")):
        _write(repo, f"src/neurobrix/{rel}", f"def {name}(values, limit):\n" + _BODY +
               f"\ndef entry():\n    return {name}([1], 2)\n")
    return {(p, s) for k, p, s, _ in S.scan(repo, lib) if k == "fact"}


def test_an_ambiguous_library_name_is_a_fact_only_from_a_module_of_its_role(tmp_path):
    facts = _facts(tmp_path)
    assert ("src/neurobrix/runtime/io_rate.py", "read") not in facts, "a bare `read` was read as the device's facts"
    assert ("src/neurobrix/runtime/words.py", "_read") not in facts, "a bare `_read` was read as the device's facts"
    assert ("src/neurobrix/runtime/device_facts.py", "read") in facts, "a module of the fact's role is no longer read"


def test_a_name_one_library_module_defines_keeps_the_bare_name_rule(tmp_path):
    assert ("src/neurobrix/runtime/sizes.py", "aligned") in _facts(tmp_path)
