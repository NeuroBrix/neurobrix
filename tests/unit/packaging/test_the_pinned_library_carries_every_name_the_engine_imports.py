"""The library the engine's pin admits carries every name the engine imports from it (maintainer 23/11: engine main
never imports what its pinned library lacks).

The engine imported `nbxtensor.memory.pin_host_buffer` while `pyproject.toml` named the floor `nbxtensor>=0.1.17`,
a version string that 0.1.17 builds without that name also carry: with such a library every Triton module failed to
import (`ImportError: cannot import name 'pin_host_buffer'`), not only the streamed pieces held in host RAM. Between
releases the pin names the library COMMIT (`tools/library_pin.py`), so the library it admits is the one that holds the
names. Every `from nbxtensor... import name` of the engine's source is read here and resolved in the installed
library, when the installed library is one the pin admits (else `test_the_engine_installs_on_any_machine` names the
mismatch). What this test does if the pin were wrong: a library the pin admits that lacks a name the engine imports
(red)."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:   # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]


def _library_pin():
    spec = importlib.util.spec_from_file_location("library_pin", ROOT / "tools" / "library_pin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _imported_names():
    """{(module, name): the first engine file importing it} for every `from nbxtensor... import name`."""
    found = {}
    for path in sorted((ROOT / "src" / "neurobrix").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "nbxtensor":
                for alias in node.names:
                    found.setdefault((node.module, alias.name), str(path.relative_to(ROOT)))
    return found


def _submodule(module, name):
    try:
        return importlib.util.find_spec(f"{module}.{name}") is not None
    except ModuleNotFoundError:          # `module` is no package: it has no submodule
        return False


def test_the_pinned_library_carries_every_name_the_engine_imports():
    lp = _library_pin()
    pin = lp.pin_of(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    if not lp.installed_matches(pin):
        pytest.skip(f"the installed nbxtensor is not one the pin {pin} admits (named by test_the_engine_installs)")
    missing = []
    for (module, name), where in sorted(_imported_names().items()):
        mod = importlib.import_module(module)
        if name != "*" and not hasattr(mod, name) and not _submodule(module, name):
            missing.append(f"{module}.{name} ({where})")
    assert not missing, f"the library the pin {pin} admits lacks what the engine imports: {missing}"


def test_every_workflow_installs_the_library_the_engine_pins():
    """A workflow that installs the library by a commit names the engine's own pin: on 2026-12-25 the Windows host tier
    still installed the commit of an older pin, so its green said nothing of the engine it was read for."""
    pin = _library_pin().pin_of(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    named = {(path.name, commit) for path in sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
             for commit in re.findall(r"nbxtensor(?:\.git)?@([0-9a-f]{7,40})\b", path.read_text(encoding="utf-8"))}
    assert named, "no workflow installs the library by a commit: this comparison reads nothing"
    assert {commit for _, commit in named} == {pin.commit}, (named, pin)
