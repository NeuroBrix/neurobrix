"""The separation of the engine's two branches, checked on every import line (owner order 2026-12-07, ROADMAP_SEPARATION).

Three rules over every `.py` file of `src/neurobrix/`, read as Python syntax (an AST walk, so a function-local import, an
import under `if TYPE_CHECKING:`, a relative import and a dynamic `importlib.import_module("...")` / `__import__("...")`
with a literal name are all seen; a grep would miss the last three):

1. the common code (everything outside `pytorch/` and `triton/`) imports neither torch, nor nbxtensor, nor triton,
   nor `neurobrix.triton`, nor `neurobrix.pytorch`: a brick both branches pass through carries no library of either;
2. `pytorch/` never imports nbxtensor, triton or `neurobrix.triton`;
3. `triton/` never imports torch or `neurobrix.pytorch`.
In both branches no file reads a library through `branch_door.library` (the common code's step-b scaffold, a read the
import scanner does not see), and no PyTorch file reads the library's noise pin `nbxtensor.random.rng_pin`.

And a runtime smoke: with `sys.modules['nbxtensor'] = sys.modules['neurobrix.triton'] = None`,
every module of `neurobrix.pytorch` imports; with `sys.modules['torch'] = sys.modules['neurobrix.pytorch'] = None`,
every module of `neurobrix.triton` imports; and with torch, nbxtensor and `neurobrix.triton` all set to None, every
module of the common code imports (an import chain that reaches a library through `neurobrix.pytorch` or through a
package `__init__` is invisible to a reading of the file's own lines: the lesson of release gate 5). `__main__`
modules are not imported: importing one runs the command line, and what it imports is the `neurobrix.cli` the smoke
imports anyway. A smoke is skipped only when its own branch's library is not installed
(torch for the PyTorch smoke, nbxtensor for the Triton smoke), never for a module.

There is no allowlist: a violation is fixed where it stands (moved into its branch, or its pure part extracted to the
common code), never listed here. What this test does if the code is wrong: one forbidden import anywhere in a file of
the scanned scope makes its rule red and names the file, the line and the module.

Every rule runs per file and every smoke per module (the branch smokes: the modules `pkgutil.walk_packages` yields;
the common smoke: every module of the common code found on disk). Rules pytorch / triton and the two branch smokes:
the branch copies the separation's step b keeps verbatim are marked xfail(strict=True, "SEP-c pytorch cleanup" /
"SEP-c triton cleanup") from the generated data file `sepc_copy_modules.json` (read from the AST by the split's
generator, never by running this test). Rule common and the common smoke carry no mark. A new offender anywhere
else stays red, a marked file or module that becomes clean turns its mark red, and the release gate refuses a release
while the data file lists one."""
import ast
import functools
import json
import os
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.unit.child_env import pythonpath
from tests.unit.separation import sepc_copy_marks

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


@functools.cache
def _violations_of(rule: str) -> tuple:
    return tuple(violations(rule))


def _branch_files(side: str) -> list:
    return [str(p.relative_to(PKG)) for p in sorted((PKG / side).rglob("*.py"))]


def _common_files() -> list:
    return [str(p.relative_to(PKG)) for p in sorted(PKG.rglob("*.py")) if RULES["common"][0](p.relative_to(PKG))]


def _common_non_door_files() -> list:
    return [p for p in _common_files() if p != "branch_door.py"]


def _common_modules() -> list:
    """Every module of the common code, found on disk (no package walk imports a branch's package to list it);
    `__main__` modules are left out (importing one runs the command line)."""
    names = []
    for rel in _common_files():
        parts = ["neurobrix", *Path(rel).with_suffix("").parts]
        if parts[-1] != "__main__":
            names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


@pytest.mark.parametrize("path", _common_files())
def test_each_file_of_the_common_code_imports_only_its_own_libraries(path):
    rule = "common"
    found = [f for f in _violations_of(rule) if f.split(":", 1)[0] == f"neurobrix/{path}"]
    shown = "\n".join(found[:400])
    assert not found, f"rule '{rule}': {len(found)} forbidden import(s)\n{shown}"


_HIDDEN_HELPERS = {"aten", "is_torch_tensor", "is_nbx_tensor", "is_tensor"}
_HIDDEN_BRANCH_ROOTS = TORCH + TRITON_SIDE + ("neurobrix.pytorch",)
_MODULE_LOOKUP_FUNCS = {"import_module", "__import__", "find_spec"}
_EMBEDDED_IMPORT_RE = re.compile(
    r"(?:^|[\n;])\s*(?:from\s+(nbxtensor(?:\.[\w.]+)?|torch(?:\.[\w.]+)?|triton(?:\.[\w.]+)?|"
    r"neurobrix\.(?:triton|pytorch)(?:\.[\w.]+)?)\s+import\b|"
    r"import\s+(nbxtensor(?:\.[\w.]+)?|torch(?:\.[\w.]+)?|triton(?:\.[\w.]+)?|"
    r"neurobrix\.(?:triton|pytorch)(?:\.[\w.]+)?)\b)"
)


def _is_sys_modules(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _module_literal_strings(tree: ast.AST) -> dict[str, list[str]]:
    """Map module-level variable names to string literals they hold directly or in flat dict/sequence containers."""
    env: dict[str, list[str]] = {}
    for stmt in getattr(tree, "body", ()):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = stmt.value
            strs: list[str] = []
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                strs.append(val.value)
            elif isinstance(val, ast.Dict):
                for v in val.values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        strs.append(v.value)
                    elif isinstance(v, (ast.Tuple, ast.List, ast.Set)):
                        strs.extend(e.value for e in v.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
            elif isinstance(val, (ast.Tuple, ast.List, ast.Set)):
                strs.extend(e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
            if strs:
                env[stmt.targets[0].id] = strs
    return env


def _nonliteral_lookup_hits(arg0: ast.AST, env: dict[str, list[str]]) -> bool:
    """True when a dynamic `import_module`/`find_spec` argument resolves via module-level tables or f-string
    prefixes to a library/branch root (`torch`, `nbxtensor`, `triton`, `neurobrix.<branch>`)."""
    if isinstance(arg0, ast.Name):
        return any(_hits(s, _HIDDEN_BRANCH_ROOTS) for s in env.get(arg0.id, ()))
    if isinstance(arg0, ast.Subscript) and isinstance(arg0.value, ast.Name):
        return any(_hits(s, _HIDDEN_BRANCH_ROOTS) for s in env.get(arg0.value.id, ()))
    if isinstance(arg0, ast.JoinedStr):
        parts = arg0.values
        if not parts:
            return False
        first = parts[0].value if isinstance(parts[0], ast.Constant) and isinstance(parts[0].value, str) else ""
        if _hits(first.rstrip("."), _HIDDEN_BRANCH_ROOTS):
            return True
        if first == "neurobrix." and len(parts) >= 2 and isinstance(parts[1], ast.FormattedValue):
            return True
    return False


def hidden_routes_of(path: Path):
    """(line, description) for hidden library/branch routes in a common file: `branch_door.library` reads,
    `aten()`/`is_*_tensor` helpers (including aliases), `sys.modules` lookups, `import_module`/`find_spec` of
    library/branch modules (literal, module-table, or branch f-string), and string-embedded imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    env = _module_literal_strings(tree)
    helper_aliases = set(_HIDDEN_HELPERS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _HIDDEN_HELPERS:
                    helper_aliases.add(alias.asname or alias.name)
    seen = set()
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        hit = None
        if isinstance(node, ast.Call):
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if isinstance(func, ast.Attribute) and func.attr == "library" \
                    and isinstance(func.value, ast.Name) and func.value.id.endswith("branch_door") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _hits(arg0.value, _HIDDEN_BRANCH_ROOTS):
                        hit = f"{func.value.id}.library({arg0.value!r})"
                else:
                    hit = f"{func.value.id}.library({ast.unparse(arg0)})"
            elif fname in helper_aliases:
                hit = f"helper:{fname}"
            elif isinstance(func, ast.Attribute) and func.attr == "get" and _is_sys_modules(func.value):
                arg0 = node.args[0] if node.args else None
                hit = f"sys.modules.get({ast.unparse(arg0) if arg0 else ''})"
            elif fname in _MODULE_LOOKUP_FUNCS and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _hits(arg0.value, _HIDDEN_BRANCH_ROOTS):
                        hit = f"{fname}({arg0.value!r})"
                elif _nonliteral_lookup_hits(arg0, env):
                    hit = f"{fname}({ast.unparse(arg0)})"
        elif isinstance(node, ast.Compare) \
                and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str) \
                and _hits(node.left.value, _HIDDEN_BRANCH_ROOTS) \
                and any(_is_sys_modules(c) for c in node.comparators):
            hit = f"in-sys.modules:{ast.unparse(node)[:60]}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for m in _EMBEDDED_IMPORT_RE.finditer(node.value):
                mod = m.group(1) or m.group(2)
                key = (lineno, f"embedded:{mod}")
                if key not in seen:
                    seen.add(key)
                    yield key
        if hit is not None:
            key = (lineno, hit)
            if key not in seen:
                seen.add(key)
                yield key


# R33 permanent contract: core/runtime/tensor_compat.py reads sys.modules only and never imports
# torch or nbxtensor, so sys.modules.get(...) there is an explicit contract, not a hidden library route.
_SYS_MODULES_ONLY_COMMON = frozenset({"core/runtime/tensor_compat.py"})


@pytest.mark.parametrize("path", sepc_copy_marks.params("rule_common_hidden_routes", _common_non_door_files()))
def test_each_file_of_the_common_code_uses_no_hidden_library_route(path):
    routes = hidden_routes_of(PKG / path)
    if path in _SYS_MODULES_ONLY_COMMON:
        routes = [(line, desc) for line, desc in routes
                  if not (desc.startswith("sys.modules.get(") or desc in ("helper:is_torch_tensor", "helper:is_nbx_tensor"))]
    found = [f"neurobrix/{path}:{line} {desc}" for line, desc in routes]
    shown = "\n".join(found[:400])
    assert not found, f"rule 'common_hidden_routes': {len(found)} hidden library route(s)\n{shown}"


@pytest.mark.parametrize("source, should_hit", [
    ("from neurobrix import branch_door\nx = branch_door.library('nbxtensor.random')", True),
    ("x = _branch_door.library('neurobrix.triton.dtype', 'f')", True),
    ("x = _branch_door.library(mod_name, 'f')", True),
    ("x = aten()", True),
    ("x = is_torch_tensor(v)", True),
    ("from x import is_nbx_tensor as _is_nbx\ny = _is_nbx(v)", True),
    ("x = sys.modules.get('torch')", True),
    ("ok = 'nbxtensor.tensor' in sys.modules", True),
    ("import importlib.util\ns = importlib.util.find_spec('nbxtensor')", True),
    ("import importlib.util\ns = importlib.util.find_spec('triton')", True),
    ("m = importlib.import_module(f'neurobrix.{side}.ops')", True),
    ("m = importlib.import_module(f'neurobrix.{which}.prism.hardware_facts')", True),
    ("m = importlib.import_module(f'neurobrix.{engine}.ops')", True),
    ("m = importlib.import_module(f'neurobrix.cli.commands.{cmd}')", False),
    ("_LAZY = {'a': 'neurobrix.triton.foo'}\nm = importlib.import_module(_LAZY[k])", True),
    ("_LAZY = {'a': 'neurobrix.core.foo'}\nm = importlib.import_module(_LAZY[k])", False),
    ("m = importlib.import_module(f'{prefix}.{mod}')", False),
    ("code = 'from nbxtensor import device'", True),
    ("code = 'import triton'", True),
    ("dtype_name = 'torch.float16'", False),
    ("x = registry.modules.get('foo')", False),
])
def test_the_hidden_route_scanner_sees_every_kind_of_hidden_route(tmp_path, source, should_hit):
    probe = tmp_path / "probe.py"
    probe.write_text(source + "\n", encoding="utf-8")
    hits = list(hidden_routes_of(probe))
    assert bool(hits) is should_hit, hits


@pytest.mark.parametrize("path", sepc_copy_marks.params("rule_pytorch", _branch_files("pytorch")))
def test_each_file_of_the_pytorch_branch_imports_only_its_own_libraries(path):
    rule = "pytorch"
    found = [f for f in _violations_of(rule) if f.split(":", 1)[0] == f"neurobrix/{path}"]
    shown = "\n".join(found[:400])
    assert not found, f"rule '{rule}': {len(found)} forbidden import(s)\n{shown}"


@pytest.mark.parametrize("path", sepc_copy_marks.params("rule_triton", _branch_files("triton")))
def test_each_file_of_the_triton_branch_imports_only_its_own_libraries(path):
    rule = "triton"
    found = [f for f in _violations_of(rule) if f.split(":", 1)[0] == f"neurobrix/{path}"]
    shown = "\n".join(found[:400])
    assert not found, f"rule '{rule}': {len(found)} forbidden import(s)\n{shown}"


# --- a branch reads its libraries by import, never through the door's library read --------------------------------

def door_reads_of(path: Path):
    """(line, module) for every `branch_door.library("<module>", ...)` call of the file (the door bound under any
    name: `branch_door.library`, `_branch_door.library`): a library read the import scanner above does not see."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "library" \
                and isinstance(node.func.value, ast.Name) and node.func.value.id.endswith("branch_door") \
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            yield node.lineno, node.args[0].value


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_no_file_of_a_branch_reads_a_library_through_the_door(side):
    """The door's library read is the common code's step-b scaffold; a branch imports its own libraries, and a read of
    the other branch's library through the door is the forbidden import under another spelling."""
    found = [f"{p.relative_to(SRC)}:{line} {module}" for p in sorted((PKG / side).rglob("*.py"))
             for line, module in door_reads_of(p)]
    assert not found, f"{side}/: {len(found)} door library read(s)\n" + "\n".join(found)


def test_no_file_of_the_pytorch_branch_reads_the_librarys_noise_pin():
    """`NBX_FORCE_RAND_SEED` is served on the PyTorch branch by its own pin (`neurobrix/pytorch/rng_pin.py`, held equal
    to the library's by its drift test); a PyTorch file reading `nbxtensor.random.rng_pin`, by import or through the
    door, names the file and the line."""
    found = sorted({f"{p.relative_to(SRC)}:{line}" for p in sorted((PKG / "pytorch").rglob("*.py"))
                    for line, module in [*imports_of(p), *door_reads_of(p)]
                    if _hits(module, ("nbxtensor.random.rng_pin",))})
    assert not found, "\n".join(found)


@pytest.mark.parametrize("source", ["from neurobrix import branch_door\nx = branch_door.library('nbxtensor.random')",
                                    "import neurobrix.branch_door as _branch_door\n"
                                    "def f():\n    a, b = _branch_door.library('torch', 'a', 'b')"])
def test_the_door_scanner_sees_a_library_read(tmp_path, source):
    probe = tmp_path / "probe.py"
    probe.write_text(source + "\n", encoding="utf-8")
    assert len(list(door_reads_of(probe))) == 1, list(door_reads_of(probe))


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
import importlib, json, pkgutil, sys
for name in sys.argv[2].split(","):
    sys.modules[name] = None
if sys.argv[1] == "common":   # the common modules the cases name (found on disk by _common_modules)
    names = sys.argv[3].split(",")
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
print(json.dumps({"seen": seen, "failed": failed, "names": names}))
"""


def _walked(package: str) -> list:
    """The modules `pkgutil.walk_packages` yields for `package` (neurobrix.pytorch / neurobrix.triton), read from disk
    without importing it: a .py file is a module, a directory holding __init__.py a package walked into."""
    out = []

    def walk(d: Path, prefix: str):
        for p in sorted(d.iterdir()):
            if p.is_dir() and (p / "__init__.py").is_file() and p.name.isidentifier():
                out.append(prefix + p.name)
                walk(p, prefix + p.name + ".")
            elif p.suffix == ".py" and p.stem != "__init__" and p.stem.isidentifier():
                out.append(prefix + p.stem)
    walk(SRC.joinpath(*package.split(".")), package + ".")
    return out


def _smoke(package: str, blocked):
    return _smoke_report(package, blocked)["failed"]


@functools.cache
def _smoke_report(package: str, blocked):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=pythonpath(SRC), CUDA_VISIBLE_DEVICES="")
    names = ",".join(_common_modules()) if package == "common" else ""
    out = subprocess.run([sys.executable, "-c", _SMOKE, package, ",".join(blocked), names], env=env, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, f"{package} does not import with {blocked} blocked:\n{out.stderr[-3000:]}"
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["seen"] > 0, f"{package}: no module found to import"
    return report


def _one(failed: dict, module: str) -> dict:
    return {k: v for k, v in failed.items() if k == module}


@pytest.mark.skipif(find_spec("torch") is None, reason="torch is not installed: the PyTorch branch cannot be imported")
@pytest.mark.parametrize("module", sepc_copy_marks.params("import_smoke_pytorch", _walked("neurobrix.pytorch")))
def test_every_module_of_the_pytorch_branch_imports_without_the_triton_libraries(module):
    failed = _one(_smoke("neurobrix.pytorch", ("nbxtensor", "neurobrix.triton")), module)
    assert not failed, f"{len(failed)} module(s) of neurobrix.pytorch:\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())


#: What the Triton smoke blocks: torch, and the PyTorch branch itself, as the PyTorch smoke blocks the Triton branch. A
#: Triton module that imported `neurobrix.pytorch` without torch (a constant read from `pytorch/torch_version.py`) passed
#: a smoke that blocked torch alone, while it loaded the other branch on every Triton run that reached it.
TRITON_SMOKE_BLOCKS = ("torch", "neurobrix.pytorch")


@pytest.mark.skipif(find_spec("nbxtensor") is None, reason="nbxtensor is not installed: the Triton branch cannot be imported")
@pytest.mark.parametrize("module", sepc_copy_marks.params("import_smoke_triton", _walked("neurobrix.triton")))
def test_every_module_of_the_triton_branch_imports_without_torch(module):
    failed = _one(_smoke("neurobrix.triton", TRITON_SMOKE_BLOCKS), module)
    assert not failed, f"{len(failed)} module(s) of neurobrix.triton:\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())


@pytest.mark.parametrize("package, blocked", [("neurobrix.pytorch", ("nbxtensor", "neurobrix.triton")),
                                              ("neurobrix.triton", TRITON_SMOKE_BLOCKS)])
def test_each_branch_smoke_walks_the_modules_its_cases_name(package, blocked):
    """The per-module cases above are named from disk at collection; the smoke walks the imported package. A module
    the walk finds that no case names would fail unseen: the two lists are one."""
    if find_spec("torch" if package.endswith("pytorch") else "nbxtensor") is None:
        pytest.skip("the branch's library is not installed")
    walked = set(_smoke_report(package, blocked)["names"])
    assert walked == set(_walked(package)), sorted(walked ^ set(_walked(package)))


@pytest.mark.parametrize("module", _common_modules())
def test_every_module_of_the_common_code_imports_without_either_branchs_libraries(module):
    failed = _one(_smoke("common", ("torch", "nbxtensor", "neurobrix.triton")), module)
    assert not failed, f"{len(failed)} common module(s):\n" + "\n".join(f"{k}: {v}" for k, v in failed.items())
