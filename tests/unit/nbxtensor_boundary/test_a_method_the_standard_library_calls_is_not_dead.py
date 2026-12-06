"""A method overriding one of its standard-library base class is called by the standard library: not dead (#125).

`nbx/plan_inputs.RemoteZipReader(io.RawIOBase).seekable` is named by no engine code: `zipfile` calls it
(`ZipFile.open` hands the reader to `zipfile._SharedFile`, which reads `file.seekable`), outside the scanned roots.
The dead rule reads names in the scanned code only, so it read the method as dead. A method of a class whose base is
a class of the standard library (resolved through the file's imports: `io.RawIOBase`, `from io import RawIOBase`),
overriding a method that base defines, is that base's protocol: the standard library calls it through the base's
contract (`engine_slim_scan`, STANDARD-LIBRARY PROTOCOL). A method the base does not define, or a method of a class
whose base is the engine's own, keeps the dead rule.

Proven on a library and an engine written here. What would this file do if the rule were wrong? No rule: both
overrides of `RawIOBase` are dead findings (RED). A rule on any base or any method: the reader's own `extra`, and the
engine base's `unused`, are no longer found (RED)."""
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


def _dead(tmp_path: Path) -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(repo, "src/neurobrix/readers.py",
           "import io\nimport zipfile\nfrom io import RawIOBase\n\n\n"
           "class ModuleReader(io.RawIOBase):\n"
           "    def seekable(self):\n        return True\n\n"
           "    def extra(self):\n        return 1\n\n\n"
           "class NameReader(RawIOBase):\n"
           "    def readable(self):\n        return True\n\n\n"
           "class EngineBase:\n"
           "    def seekable(self):\n        return False\n\n\n"
           "class EngineChild(EngineBase):\n"
           "    def unused(self):\n        return 2\n\n\n"
           "def open_all(path):\n"
           "    return [zipfile.ZipFile(ModuleReader()), zipfile.ZipFile(NameReader()), EngineChild()]\n")
    _write(repo, "src/neurobrix/door.py", "from neurobrix.readers import open_all\n\n\nopen_all('x')\n")
    return {s for k, p, s, _ in S.scan(repo, lib) if k == "dead" and p == "src/neurobrix/readers.py"}


def test_an_override_of_a_standard_library_base_is_not_dead(tmp_path):
    dead = _dead(tmp_path)
    assert "ModuleReader.seekable" not in dead, "io.RawIOBase.seekable, which zipfile calls, was read as dead"
    assert "NameReader.readable" not in dead, "RawIOBase.readable (imported by name) was read as dead"


def test_a_method_no_standard_library_base_defines_keeps_the_dead_rule(tmp_path):
    dead = _dead(tmp_path)
    assert "ModuleReader.extra" in dead, "a method io.RawIOBase does not define is no longer found"
    assert "EngineChild.unused" in dead, "a method of a class with an engine base is no longer found"
