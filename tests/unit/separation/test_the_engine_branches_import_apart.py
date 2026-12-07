"""The separation of the engine's two branches, checked on every import line (owner order 2026-12-07, ROADMAP_SEPARATION).

Three rules over every `.py` file of `src/neurobrix/`, read as Python syntax (an AST walk, so a function-local import, an
import under `if TYPE_CHECKING:`, a relative import and a dynamic `importlib.import_module("...")` / `__import__("...")`
with a literal name are all seen; a grep would miss the last three):

1. the common code (everything outside `pytorch/` and `triton/`) imports neither torch, nor nbxtensor, nor triton,
   nor `neurobrix.triton`, nor `neurobrix.pytorch`: a brick both branches pass through carries no library of either;
2. `pytorch/` never imports nbxtensor, triton or `neurobrix.triton`;
3. `triton/` never imports torch or `neurobrix.pytorch`.

And a runtime smoke: with `sys.modules['nbxtensor'] = sys.modules['neurobrix.triton'] = None`,
every module of `neurobrix.pytorch` imports; with `sys.modules['torch'] = None`,
every module of `neurobrix.triton` imports; and with torch, nbxtensor and `neurobrix.triton` all set to None, every
module of the common code imports (an import chain that reaches a library through `neurobrix.pytorch` or through a
package `__init__` is invisible to a reading of the file's own lines: the lesson of release gate 5). `__main__`
modules are not imported: importing one runs the command line, and what it imports is the `neurobrix.cli` the smoke
imports anyway. A smoke is skipped only when its own branch's library is not installed
(torch for the PyTorch smoke, nbxtensor for the Triton smoke), never for a module.

There is no allowlist: a violation is fixed where it stands (moved into its branch, or its pure part extracted to the
common code), never listed here. What this test does if the code is wrong: one forbidden import anywhere in a file of
the scanned scope makes its rule red and names the file, the line and the module."""
import ast
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
PKG = SRC / "neurobrix"

TORCH = ("torch",)
TRITON_SIDE = ("nbxtensor", "triton", "neurobrix.triton")
PYTORCH_SIDE = ("torch", "neurobrix.pytorch")

# rule -> (files it reads, roots they may not import)
RULES = {
    "common": (lambda rel: rel.parts[0] not in ("pytorch", "triton"), TORCH + TRITON_SIDE + ("neurobrix.pytorch",)),
    "pytorch": (lambda rel: rel.parts[0] == "pytorch", TRITON_SIDE),
    "triton": (lambda rel: rel.parts[0] == "triton", PYTORCH_SIDE),
}


def _module_of(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _absolute(node: ast.ImportFrom, path: Path) -> str:
    """The absolute module an ImportFrom names (`from ..triton import x` inside neurobrix.core.y -> neurobrix.triton)."""
    if not node.level:
        return node.module or ""
    package = _module_of(path).split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join(base + ([node.module] if node.module else []))


def imports_of(path: Path):
    """(line, module) for every module the file imports, wherever the statement sits."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(node, path)
            yield node.lineno, module
            for alias in node.names:  # `from neurobrix import triton` imports the module neurobrix.triton
                if alias.name != "*":
                    yield node.lineno, f"{module}.{alias.name}" if module else alias.name
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if name in ("import_module", "__import__"):
                yield node.lineno, node.args[0].value


def _hits(module: str, roots) -> bool:
    return any(module == r or module.startswith(r + ".") for r in roots)


def violations(rule: str):
    applies, roots = RULES[rule]
    found = []
    for path in sorted(PKG.rglob("*.py")):
        if not applies(path.relative_to(PKG)):
            continue
        lines = {}
        for line, module in imports_of(path):  # one finding per import statement, named by its shortest module
            if _hits(module, roots) and len(module) < len(lines.get(line, module + "~")):
                lines[line] = module
        found += [f"{path.relative_to(SRC)}:{line} {module}" for line, module in sorted(lines.items())]
    return found


@pytest.mark.parametrize("rule", sorted(RULES))
def test_each_part_of_the_engine_imports_only_its_own_libraries(rule):
    found = violations(rule)
    shown = "\n".join(found[:400])
    assert not found, f"rule '{rule}': {len(found)} forbidden import(s)\n{shown}"


# --- the scanner's own teeth: each kind of import it claims to see, seen ---------------------------------------------

@pytest.mark.parametrize("source, expected", [
    ("import torch", "torch"),
    ("def f():\n    import nbxtensor.memory as m", "nbxtensor.memory"),
    ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from torch import Tensor", "torch"),
    ("from ..triton import device_ops", "neurobrix.triton"),
    ("from neurobrix import triton", "neurobrix.triton"),
    ("import importlib\nm = importlib.import_module('nbxtensor.ops')", "nbxtensor.ops"),
    ("m = __import__('torch')", "torch"),
])
def test_the_scanner_sees_every_kind_of_import(tmp_path, monkeypatch, source, expected):
    pkg = tmp_path / "neurobrix" / "core"
    pkg.mkdir(parents=True)
    probe = pkg / "probe.py"
    probe.write_text(source + "\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tmp_path)
    assert any(_hits(m, (expected,)) for _, m in imports_of(probe)), list(imports_of(probe))


# --- runtime smoke: each branch imports with the other branch's libraries absent -------------------------------------

_SMOKE = r"""
import importlib, json, pathlib, pkgutil, sys
for name in sys.argv[2].split(","):
    sys.modules[name] = None
if sys.argv[1] == "common":   # every module of src/neurobrix outside the two branches, found on disk (no package walk
    src = pathlib.Path(sys.argv[3])  # imports a branch's package to list it)
    names = []
    for f in sorted((src / "neurobrix").rglob("*.py")):
        rel = f.relative_to(src / "neurobrix")
        if rel.parts[0] in ("pytorch", "triton") or f.stem == "__main__":
            continue
        parts = ["neurobrix", *rel.with_suffix("").parts]
        names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
else:
    package = importlib.import_module(sys.argv[1])
    names = [info.name for info in pkgutil.walk_packages(package.__path__, sys.argv[1] + ".")]
failed, seen = {}, 0
for name in names:
    seen += 1
    try:
        importlib.import_module(name)
    except BaseException as exc:  # a module that cannot import is the finding, whatever it raised
        failed[name] = f"{type(exc).__name__}: {exc}"[:300]
print(json.dumps({"seen": seen, "failed": failed}))
"""


def _smoke(package: str, blocked):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(SRC), CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", _SMOKE, package, ",".join(blocked), str(SRC)], env=env, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, f"{package} does not import with {blocked} blocked:\n{out.stderr[-3000:]}"
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["seen"] > 0, f"{package}: no module found to import"
    return report["failed"]


@pytest.mark.skipif(find_spec("torch") is None, reason="torch is not installed: the PyTorch branch cannot be imported")
def test_every_module_of_the_pytorch_branch_imports_without_the_triton_libraries():
    failed = _smoke("neurobrix.pytorch", ("nbxtensor", "neurobrix.triton"))
    assert not failed, f"{len(failed)} module(s) of neurobrix.pytorch:\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())


@pytest.mark.skipif(find_spec("nbxtensor") is None, reason="nbxtensor is not installed: the Triton branch cannot be imported")
def test_every_module_of_the_triton_branch_imports_without_torch():
    failed = _smoke("neurobrix.triton", ("torch",))
    assert not failed, f"{len(failed)} module(s) of neurobrix.triton:\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())


def test_every_module_of_the_common_code_imports_without_either_branchs_libraries():
    failed = _smoke("common", ("torch", "nbxtensor", "neurobrix.triton"))
    assert not failed, f"{len(failed)} common module(s):\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())
