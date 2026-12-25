"""The engine calls `nbxtensor` through its public API only (owner directive 2026-12-24).

Every file under `src/`, `tools/`, and `benchmarks/` is parsed with `ast` and checked against the installed (pinned)
`nbxtensor`:
1. Every `import nbxtensor...` and `from nbxtensor... import ...` must name a public module and a public symbol listed
   in that module's `__all__` (or a public submodule). `_impl` and any leading-underscore module or symbol are refused.
2. Every attribute access on `nbxtensor`, its submodules, and their aliases (`nbxtensor.x`, `Alias._x`, chained
   attributes, and string-named `getattr`/`setattr`/`delattr`/`hasattr` calls) must stay on the public API: no `_impl`,
   no leading-underscore attribute (outside the documented Python dunders `__version__`, `__file__`, `__members__` and
   namedtuple methods), and no module attribute outside `__all__`.

Every file under `tests/` is checked on all `import` and `from nbxtensor... import` statements with the same public-API
rule (no `_impl`, no leading-underscore module or symbol, no symbol outside `__all__`).
"""
from __future__ import annotations

import ast
import importlib
import types
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
ENGINE_ROOTS = (REPO / "src", REPO / "tools", REPO / "benchmarks")
TESTS_ROOT = REPO / "tests"

ALLOWED_DUNDERS = frozenset({"__version__", "__file__", "__members__"})
NAMEDTUPLE_METHODS = frozenset({"_asdict", "_field_defaults", "_fields", "_make", "_replace"})
_STRING_ATTR_CALLS = frozenset({"getattr", "setattr", "delattr", "hasattr"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class _ModuleRef(NamedTuple):
    path: str
    module: types.ModuleType


class _SymbolRef(NamedTuple):
    path: str
    name: str


def _is_library_path(path: str) -> bool:
    return path == "nbxtensor" or path.startswith("nbxtensor.")


def _is_private_name(name: str) -> bool:
    if name.startswith("__") and name.endswith("__"):
        return False
    return name.startswith("_") and name not in NAMEDTUPLE_METHODS


def _is_private_module_part(part: str) -> bool:
    return part.startswith("_")


def _import_module(path: str) -> Optional[types.ModuleType]:
    try:
        return importlib.import_module(path)
    except ImportError:
        return None


def _called_name(node: ast.Call) -> str:
    return getattr(node.func, "attr", getattr(node.func, "id", ""))


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Yield nodes evaluated in `scope` without entering nested function/class/comprehension bodies."""
    inner = (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef)
    if isinstance(scope, ast.Lambda):
        todo = [scope.body]
    elif isinstance(scope, _COMPREHENSIONS):
        todo = list(ast.iter_child_nodes(scope))
    else:
        todo = list(scope.body)
    while todo:
        node = todo.pop(0)
        yield node
        if isinstance(node, inner):
            if isinstance(node, _FUNCTIONS):
                args = node.args
                params = (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                todo += [d for d in (*args.defaults, *args.kw_defaults, getattr(node, "returns", None)) if d]
                todo += [p.annotation for p in params if p and p.annotation]
            if isinstance(node, ast.ClassDef):
                todo += [*node.bases, *(kw.value for kw in node.keywords)]
            todo += getattr(node, "decorator_list", ())
        else:
            todo += ast.iter_child_nodes(node)


def _check_module_member(
    rel: str,
    line: int,
    owner: _ModuleRef,
    name: str,
    violations: List[str],
    *,
    probe: bool = False,
) -> Optional[object]:
    if name in ALLOWED_DUNDERS:
        return None
    if _is_private_name(name):
        violations.append(f"{rel}:{line} private attribute {owner.path}.{name}")
        return None
    try:
        value = getattr(owner.module, name)
    except AttributeError:
        value = _import_module(f"{owner.module.__name__}.{name}")
        if value is None:
            if not probe:
                violations.append(f"{rel}:{line} missing attribute {owner.path}.{name}")
            return None
    is_submodule = isinstance(value, types.ModuleType) and value.__name__ == f"{owner.module.__name__}.{name}"
    if name not in getattr(owner.module, "__all__", ()) and not is_submodule:
        violations.append(f"{rel}:{line} outside __all__: {owner.path}.{name}")
        return None
    if isinstance(value, types.ModuleType):
        return _ModuleRef(f"{owner.path}.{name}", value)
    return _SymbolRef(owner.path, name)


def _check_module_path(rel: str, line: int, path: str, violations: List[str]) -> Optional[_ModuleRef]:
    bad = next((part for part in path.split(".") if _is_private_module_part(part)), None)
    if bad is not None:
        violations.append(f"{rel}:{line} private module path {path}")
        return None
    mod = _import_module(path)
    if mod is None:
        violations.append(f"{rel}:{line} missing module {path}")
        return None
    return _ModuleRef(path, mod)


_SELF_NAMES = ("self", "cls")


class _EngineFileChecker:
    """Scope-aware AST checker for `src/`, `tools/`, and `benchmarks/`.

    Tracks imports, local aliases, `self.x` / `cls.x` attributes, instances returned by
    library constructors/factories (`t = Tensor.empty(...); t._x`), and `branch_door.library(...)`.
    """

    def __init__(self, rel: str, violations: List[str]):
        self.rel = rel
        self.violations = violations
        self.attributes: Dict[str, object] = {}

    def _bind_target(self, target: ast.AST, ref: object, seen: Dict[str, object]) -> None:
        if isinstance(target, ast.Name):
            seen[target.id] = ref
        elif (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id in _SELF_NAMES
        ):
            self.attributes[f"{target.value.id}.{target.attr}"] = ref

    def _bind_assign_value(self, target: ast.AST, value: ast.AST, seen: Dict[str, object]) -> None:
        if (
            isinstance(value, ast.Call)
            and _called_name(value) == "library"
            and len(value.args) >= 2
            and isinstance(value.args[0], ast.Constant)
            and isinstance(value.args[0].value, str)
            and _is_library_path(value.args[0].value)
        ):
            mod = _import_module(value.args[0].value)
            if mod is not None and not any(_is_private_module_part(part) for part in value.args[0].value.split(".")):
                owner = _ModuleRef(value.args[0].value, mod)
                refs = []
                for arg in value.args[1:]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and not _is_private_name(arg.value):
                        val = getattr(mod, arg.value, None) or _import_module(f"{mod.__name__}.{arg.value}")
                        if isinstance(val, types.ModuleType):
                            refs.append(_ModuleRef(f"{owner.path}.{arg.value}", val))
                        elif val is not None:
                            refs.append(_SymbolRef(owner.path, arg.value))
                        else:
                            refs.append(None)
                    else:
                        refs.append(None)
                if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(refs):
                    for elt, r in zip(target.elts, refs):
                        if r is not None:
                            self._bind_target(elt, r, seen)
                elif len(refs) == 1 and refs[0] is not None:
                    self._bind_target(target, refs[0], seen)
            return
        ref = self._resolve_expr(value, seen)
        if ref is not None:
            self._bind_target(target, ref, seen)

    def check_scope(self, scope: ast.AST, outer: Dict[str, object]) -> None:
        bound: Dict[str, object] = {}
        nodes = list(_own_nodes(scope))
        for n in nodes:
            if isinstance(n, ast.Import):
                self._bind_import(n, bound)
            elif isinstance(n, ast.ImportFrom):
                self._bind_from(n, bound)
        seen = {**outer, **bound}
        for n in nodes:
            if isinstance(n, ast.Assign):
                for target in n.targets:
                    self._bind_assign_value(target, n.value, seen)
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                self._bind_assign_value(n.target, n.value, seen)

        checked_attr_ids = set()
        for n in nodes:
            if isinstance(n, ast.Attribute) and id(n) not in checked_attr_ids:
                self._check_attribute_chain(n, seen, checked_attr_ids)
            elif isinstance(n, ast.Call):
                self._check_call(n, seen)

        inner = (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef)
        for n in nodes:
            if isinstance(n, inner):
                self.check_scope(n, seen)

    def _bind_import(self, node: ast.Import, bound: Dict[str, object]) -> None:
        for alias in node.names:
            if not _is_library_path(alias.name):
                continue
            ref = _check_module_path(self.rel, node.lineno, alias.name, self.violations)
            if ref is None:
                continue
            if alias.asname:
                bound[alias.asname] = ref
            else:
                root = _import_module("nbxtensor")
                if root is not None:
                    bound["nbxtensor"] = _ModuleRef("nbxtensor", root)

    def _bind_from(self, node: ast.ImportFrom, bound: Dict[str, object]) -> None:
        if not node.module or not _is_library_path(node.module):
            return
        owner = _check_module_path(self.rel, node.lineno, node.module, self.violations)
        if owner is None:
            return
        for alias in node.names:
            if alias.name == "*":
                self.violations.append(f"{self.rel}:{node.lineno} star import from {node.module}")
                continue
            ref = _check_module_member(self.rel, node.lineno, owner, alias.name, self.violations)
            if ref is not None:
                bound[alias.asname or alias.name] = ref

    def _resolve_expr(self, node: ast.AST, seen: Dict[str, object]) -> Optional[object]:
        if isinstance(node, ast.Name):
            return seen.get(node.id)
        if isinstance(node, ast.Call):
            called = _called_name(node)
            if called == "import_module" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                    mod = _import_module(arg.value)
                    if mod is not None and not any(_is_private_module_part(p) for p in arg.value.split(".")):
                        return _ModuleRef(arg.value, mod)
                return None
            if called == "library" and len(node.args) == 2:
                m_arg, s_arg = node.args
                if (
                    isinstance(m_arg, ast.Constant) and isinstance(m_arg.value, str) and _is_library_path(m_arg.value)
                    and isinstance(s_arg, ast.Constant) and isinstance(s_arg.value, str) and not _is_private_name(s_arg.value)
                ):
                    mod = _import_module(m_arg.value)
                    if mod is not None and not any(_is_private_module_part(p) for p in m_arg.value.split(".")):
                        val = getattr(mod, s_arg.value, None) or _import_module(f"{mod.__name__}.{s_arg.value}")
                        if isinstance(val, types.ModuleType):
                            return _ModuleRef(f"{m_arg.value}.{s_arg.value}", val)
                        if val is not None:
                            return _SymbolRef(m_arg.value, s_arg.value)
                return None
            fn_ref = self._resolve_expr(node.func, seen)
            if isinstance(fn_ref, _SymbolRef):
                return fn_ref
            return None
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in _SELF_NAMES:
                attr_ref = self.attributes.get(f"{node.value.id}.{node.attr}")
                if attr_ref is not None:
                    return attr_ref
            base = self._resolve_expr(node.value, seen)
            if isinstance(base, _ModuleRef):
                if _is_private_name(node.attr):
                    return None
                try:
                    val = getattr(base.module, node.attr)
                except AttributeError:
                    val = _import_module(f"{base.module.__name__}.{node.attr}")
                if isinstance(val, types.ModuleType):
                    return _ModuleRef(f"{base.path}.{node.attr}", val)
                if val is not None:
                    return _SymbolRef(base.path, node.attr)
            elif isinstance(base, _SymbolRef) and not _is_private_name(node.attr):
                return _SymbolRef(base.path, f"{base.name}.{node.attr}")
        return None

    def _unwind_chain(
        self, node: ast.Attribute, seen: Dict[str, object], checked_ids: set
    ) -> Tuple[Optional[object], List[str]]:
        names: List[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            checked_ids.add(id(cur))
            if isinstance(cur.value, ast.Name) and cur.value.id in _SELF_NAMES:
                attr_ref = self.attributes.get(f"{cur.value.id}.{cur.attr}")
                if attr_ref is not None:
                    names.reverse()
                    return attr_ref, names
            names.append(cur.attr)
            cur = cur.value
        names.reverse()
        if isinstance(cur, ast.Name):
            return seen.get(cur.id), names
        if isinstance(cur, ast.Call):
            if _called_name(cur) == "import_module" and cur.args:
                arg = cur.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                    ref = _check_module_path(self.rel, cur.lineno, arg.value, self.violations)
                    return ref, names
            return self._resolve_expr(cur, seen), names
        return None, names

    def _check_attribute_chain(self, node: ast.Attribute, seen: Dict[str, object], checked_ids: set) -> None:
        ref, names = self._unwind_chain(node, seen, checked_ids)
        if ref is None:
            return
        cur = ref
        for attr in names:
            if isinstance(cur, _ModuleRef):
                cur = _check_module_member(self.rel, node.lineno, cur, attr, self.violations)
                if cur is None:
                    return
            elif isinstance(cur, _SymbolRef):
                if attr in ALLOWED_DUNDERS or attr in NAMEDTUPLE_METHODS:
                    continue
                if _is_private_name(attr):
                    self.violations.append(
                        f"{self.rel}:{node.lineno} private attribute {cur.path}.{cur.name}.{attr}"
                    )
                    return

    def _check_call(self, node: ast.Call, seen: Dict[str, object]) -> None:
        called = _called_name(node)
        if called == "import_module" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                _check_module_path(self.rel, node.lineno, arg.value, self.violations)
            return
        if called == "library" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                owner = _check_module_path(self.rel, node.lineno, arg.value, self.violations)
                if owner is not None:
                    for sym_arg in node.args[1:]:
                        if isinstance(sym_arg, ast.Constant) and isinstance(sym_arg.value, str):
                            _check_module_member(self.rel, node.lineno, owner, sym_arg.value, self.violations)
            return
        if called in _STRING_ATTR_CALLS and len(node.args) >= 2:
            name_arg = node.args[1]
            if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
                return
            target = self._resolve_expr(node.args[0], seen)
            if isinstance(target, _ModuleRef):
                probe = called == "hasattr" or (called == "getattr" and len(node.args) > 2)
                _check_module_member(self.rel, node.lineno, target, name_arg.value, self.violations, probe=probe)
            elif isinstance(target, _SymbolRef) and _is_private_name(name_arg.value):
                self.violations.append(
                    f"{self.rel}:{node.lineno} private attribute {target.path}.{target.name}.{name_arg.value}"
                )


def scan_engine_roots(roots=ENGINE_ROOTS) -> List[str]:
    """Return every violation of the public-API rule across `src/`, `tools/`, and `benchmarks/`."""
    violations: List[str] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "triton_kernels_ref" in path.parts:
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
            if "nbxtensor" not in source:
                continue
            rel = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.as_posix()
            _EngineFileChecker(rel, violations).check_scope(ast.parse(source), {})
    return violations


def scan_test_imports(root: Path = TESTS_ROOT) -> List[str]:
    """Return every non-public `nbxtensor` import across `tests/`."""
    violations: List[str] = []
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8", errors="replace")
        if "nbxtensor" not in source:
            continue
        rel = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.as_posix()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_library_path(alias.name):
                        _check_module_path(rel, node.lineno, alias.name, violations)
            elif isinstance(node, ast.ImportFrom) and node.module and _is_library_path(node.module):
                owner = _check_module_path(rel, node.lineno, node.module, violations)
                if owner is None:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(f"{rel}:{node.lineno} star import from {node.module}")
                    else:
                        _check_module_member(rel, node.lineno, owner, alias.name, violations)
    return violations


def test_engine_tools_and_benchmarks_use_only_nbxtensor_public_api():
    violations = scan_engine_roots()
    assert not violations, (
        "nbxtensor must be called through its public API (__all__) only:\n  " + "\n  ".join(violations)
    )


def test_tests_import_only_nbxtensor_public_api():
    violations = scan_test_imports()
    assert not violations, (
        "tests must import nbxtensor through its public API (__all__) only:\n  " + "\n  ".join(violations)
    )


def test_guard_rejects_private_imports_private_attributes_and_non_all_names(tmp_path):
    bad_impl = tmp_path / "src_impl"
    bad_impl.mkdir()
    (bad_impl / "a.py").write_text("from nbxtensor._impl.ops import tiles\n", encoding="utf-8")
    assert any("private module path" in v for v in scan_engine_roots((bad_impl,)))
    assert any("private module path" in v for v in scan_test_imports(bad_impl))

    bad_attr = tmp_path / "src_attr"
    bad_attr.mkdir()
    (bad_attr / "b.py").write_text(
        "from nbxtensor.backend import launcher as L\n"
        "from nbxtensor.memory.allocator import DeviceAllocator as DA\n"
        "x = L._TARGET\n"
        "y = DA._cuda_live_bytes\n",
        encoding="utf-8",
    )
    attr_violations = scan_engine_roots((bad_attr,))
    assert any("L" in v or "_TARGET" in v for v in attr_violations)
    assert any("_cuda_live_bytes" in v for v in attr_violations)

    bad_all = tmp_path / "src_non_all"
    bad_all.mkdir()
    (bad_all / "c.py").write_text(
        "from nbxtensor.backend.runtime import NoGpuRuntime\n",
        encoding="utf-8",
    )
    assert any("outside __all__" in v for v in scan_engine_roots((bad_all,)))
    assert any("outside __all__" in v for v in scan_test_imports(bad_all))

    good = tmp_path / "src_good"
    good.mkdir()
    (good / "ok.py").write_text(
        "import nbxtensor\n"
        "from nbxtensor import DType, Tensor\n"
        "from nbxtensor.memory import VALID_KV_QUANT_MODES\n"
        "v = (nbxtensor.__version__, nbxtensor.__file__, DType.__members__, Tensor, VALID_KV_QUANT_MODES)\n",
        encoding="utf-8",
    )
    assert scan_engine_roots((good,)) == []
    assert scan_test_imports(good) == []


def test_guard_rejects_self_attr_instance_private_and_branch_door_library(tmp_path):
    """QA #3980 due 3: guard catches self.d._x, instance t._x, and branch_door.library(..., _nom)."""
    bad_self = tmp_path / "src_self"
    bad_self.mkdir()
    (bad_self / "s.py").write_text(
        "from nbxtensor.memory.allocator import DeviceAllocator\n"
        "class Holder:\n"
        "    def __init__(self):\n"
        "        self.d = DeviceAllocator\n"
        "    def f(self):\n"
        "        return self.d._cuda_live_bytes\n",
        encoding="utf-8",
    )
    self_v = scan_engine_roots((bad_self,))
    assert any("_cuda_live_bytes" in v for v in self_v), f"Expected self.d._x violation, got {self_v}"

    bad_inst = tmp_path / "src_inst"
    bad_inst.mkdir()
    (bad_inst / "i.py").write_text(
        "from nbxtensor import Tensor\n"
        "def f():\n"
        "    t = Tensor.empty((1,))\n"
        "    return t._storage\n",
        encoding="utf-8",
    )
    inst_v = scan_engine_roots((bad_inst,))
    assert any("_storage" in v for v in inst_v), f"Expected instance t._x violation, got {inst_v}"

    bad_door = tmp_path / "benchmarks_door"
    bad_door.mkdir()
    (bad_door / "b.py").write_text(
        "from neurobrix import branch_door\n"
        "x = branch_door.library(\"nbxtensor.backend.launcher\", \"_TARGET\")\n"
        "y = branch_door.library(\"nbxtensor._impl.ops.tiles\", \"TileBlend\")\n",
        encoding="utf-8",
    )
    door_v = scan_engine_roots((bad_door,))
    assert any("_TARGET" in v for v in door_v), f"Expected branch_door.library private attr violation, got {door_v}"
    assert any("private module path" in v for v in door_v), f"Expected branch_door.library private module violation, got {door_v}"


def test_engine_slim_scan_drift_pairs_only_expands_symbols_actually_read(tmp_path):
    """QA #3980 due 2: importing one symbol from a wide public door must not mark sibling internal modules as drift-tested."""
    import sys
    sys.path.insert(0, str(REPO / "tools"))
    import engine_slim_scan as ess

    lib = tmp_path / "nbxtensor"
    (lib / "_impl" / "ops").mkdir(parents=True)
    (lib / "_impl" / "ops" / "tiles.py").write_text("class TileBlend: pass\n", encoding="utf-8")
    (lib / "_impl" / "ops" / "conv_contract.py").write_text("def causal_conv1d_contract(): return 1\n", encoding="utf-8")
    (lib / "tuning.py").write_text(
        "from nbxtensor._impl.ops.tiles import TileBlend\n"
        "def conv_helper():\n"
        "    from nbxtensor._impl.ops.conv_contract import causal_conv1d_contract\n"
        "    return causal_conv1d_contract()\n",
        encoding="utf-8",
    )
    fake_repo = tmp_path / "repo"
    (fake_repo / "tests").mkdir(parents=True)
    (fake_repo / "tests" / "test_tiles_drift.py").write_text(
        "from neurobrix.pytorch.core.dtype import engine\n"
        "from nbxtensor.tuning import TileBlend\n",
        encoding="utf-8",
    )

    pairs = ess._drift_pairs(fake_repo, library=lib)
    assert ("neurobrix.pytorch.core.dtype.engine", "nbxtensor._impl.ops.tiles") in pairs
    assert ("neurobrix.pytorch.core.dtype.engine", "nbxtensor._impl.ops.conv_contract") not in pairs
