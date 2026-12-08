"""The engine calls the tensor library only through its public, documented API.

Every name the engine reads from `nbxtensor` — a `from nbxtensor... import name`, an `import nbxtensor...`, or a
`branch_door.library("nbxtensor...", "name", ...)` read — must be:

- on a public module path (no segment starting with `_`, so never the library's private implementation);
- present in that module, and public there: listed in the module's `__all__` when the module declares one, and never
  a name starting with `_`;
- documented: a module, class or function carries a docstring (a constant or an instance has none to carry).

A name that fails is a library gap (the library adds the public, documented door) or an engine fault (the engine calls
the door that exists); it is never allowed by a list here.
"""
from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def _library_reads():
    """{(module, name or None): first "path:line" that reads it} over the engine's source."""
    reads = {}

    def add(module, name, where):
        reads.setdefault((module, name), where)

    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC.parent)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            where = f"{rel}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "nbxtensor":
                for alias in node.names:
                    add(node.module, alias.name, where)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "nbxtensor":
                        add(alias.name, None, where)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "library"
                  and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                  and node.args[0].value.split(".")[0] == "nbxtensor"):
                names = [a.value for a in node.args[1:] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                for name in names or [None]:
                    add(node.args[0].value, name, where)
    return reads


READS = _library_reads()


def test_the_scan_reads_the_engine():
    assert len(READS) > 50, f"only {len(READS)} library reads found under {SRC}: the scan reads nothing"


def _faults(module_name, name):
    faults = []
    if any(part.startswith("_") for part in module_name.split(".")):
        faults.append("private module path")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        return faults + [f"module does not import ({exc})"]
    if name is None:
        if not (module.__doc__ or "").strip():
            faults.append("module has no docstring")
        return faults
    if name.startswith("_"):
        faults.append("private name")
    if not hasattr(module, name):
        try:
            importlib.import_module(f"{module_name}.{name}")       # a submodule imported by name
        except ImportError:
            return faults + ["name not in the module"]
    public = getattr(module, "__all__", None)
    if public is not None and name not in public:
        faults.append("not in the module's __all__")
    obj = getattr(module, name, None) or importlib.import_module(f"{module_name}.{name}")
    if (inspect.ismodule(obj) or inspect.isclass(obj) or inspect.isroutine(obj)) and not (inspect.getdoc(obj) or "").strip():
        faults.append("no docstring")
    return faults


def test_every_library_name_the_engine_reads_is_public_and_documented():
    pytest.importorskip("nbxtensor", reason="the contract is read against the installed library")
    bad = []
    for (module_name, name), where in sorted(READS.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        faults = _faults(module_name, name)
        if faults:
            bad.append(f"{module_name}{'.' + name if name else ''} ({where}): {', '.join(faults)}")
    assert not bad, (f"{len(bad)} library name(s) the engine reads are not public and documented: a library gap "
                     "(add the public door) or an engine fault (call the door that exists):\n  " + "\n  ".join(bad))
