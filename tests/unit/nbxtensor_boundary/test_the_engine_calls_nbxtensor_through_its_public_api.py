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

    Tracks imports, local aliases (forgetting overwritten names), per-class `self.x` / `cls.x`
    attributes collected before inspecting methods, class-body attributes, parameter annotations,
    instances returned by library constructors/factories (`t = Tensor.empty(...); t._x`), and
    `branch_door.library(...)`.
    """

    def __init__(self, rel: str, violations: List[str]):
        self.rel = rel
        self.violations = violations
        self._library_aliases: set = {"library"}

    def _is_library_call(self, node: ast.Call) -> bool:
        return _called_name(node) in self._library_aliases

    def _library_call_args(self, node: ast.Call) -> Tuple[Optional[str], List[str]]:
        mod_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "module"), None)
        if not (isinstance(mod_node, ast.Constant) and isinstance(mod_node.value, str) and _is_library_path(mod_node.value)):
            return None, []
        sym_nodes = list(node.args[1:]) if node.args else []
        syms = [a.value for a in sym_nodes if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        return mod_node.value, syms

    def _bind_target(
        self,
        target: ast.AST,
        ref: Optional[object],
        seen: Dict[str, object],
        class_attrs: Optional[Dict[str, object]],
        *,
        allow_forget: bool = True,
        ever_seen: Optional[Dict[str, object]] = None,
    ) -> None:
        if isinstance(target, ast.Name):
            if ref is None:
                if allow_forget:
                    seen.pop(target.id, None)
            else:
                seen[target.id] = ref
                if ever_seen is not None:
                    ever_seen[target.id] = ref
        elif (
            class_attrs is not None
            and ref is not None
            and isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id in _SELF_NAMES
        ):
            class_attrs[f"self.{target.attr}"] = ref
            class_attrs[f"cls.{target.attr}"] = ref

    def _bind_assign_value(
        self,
        target: ast.AST,
        value: ast.AST,
        seen: Dict[str, object],
        class_attrs: Optional[Dict[str, object]],
        *,
        allow_forget: bool = True,
        ever_seen: Optional[Dict[str, object]] = None,
    ) -> None:
        if isinstance(value, ast.Call) and self._is_library_call(value):
            mod_path, syms = self._library_call_args(value)
            if mod_path is not None and syms:
                mod = _import_module(mod_path)
                if mod is not None and not any(_is_private_module_part(part) for part in mod_path.split(".")):
                    owner = _ModuleRef(mod_path, mod)
                    refs = []
                    for sym in syms:
                        if not _is_private_name(sym):
                            val = getattr(mod, sym, None) or _import_module(f"{mod.__name__}.{sym}")
                            if isinstance(val, types.ModuleType):
                                refs.append(_ModuleRef(f"{owner.path}.{sym}", val))
                            elif val is not None:
                                refs.append(_SymbolRef(owner.path, sym))
                            else:
                                refs.append(None)
                        else:
                            refs.append(None)
                    if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(refs):
                        for elt, r in zip(target.elts, refs):
                            self._bind_target(elt, r, seen, class_attrs, allow_forget=allow_forget, ever_seen=ever_seen)
                    elif len(refs) == 1:
                        self._bind_target(target, refs[0], seen, class_attrs, allow_forget=allow_forget, ever_seen=ever_seen)
                return
        ref = self._resolve_expr(value, seen, class_attrs)
        self._bind_target(target, ref, seen, class_attrs, allow_forget=allow_forget, ever_seen=ever_seen)

    def _collect_class_attrs(self, cls_node: ast.ClassDef, outer_seen: Dict[str, object]) -> Dict[str, object]:
        """Pre-collect class-body attributes and `self.x` / `cls.x` assignments across all methods of `cls_node`."""
        attrs: Dict[str, object] = {}
        cls_seen = dict(outer_seen)
        cls_nodes = list(_own_nodes(cls_node))
        for n in cls_nodes:
            if isinstance(n, ast.Import):
                self._bind_import(n, cls_seen)
            elif isinstance(n, ast.ImportFrom):
                self._bind_from(n, cls_seen)
        for n in cls_nodes:
            if isinstance(n, ast.Assign):
                ref = self._resolve_expr(n.value, cls_seen, attrs)
                if ref is not None:
                    for tgt in n.targets:
                        if isinstance(tgt, ast.Name):
                            cls_seen[tgt.id] = ref
                            attrs[f"self.{tgt.id}"] = ref
                            attrs[f"cls.{tgt.id}"] = ref
            elif isinstance(n, ast.AnnAssign) and n.value is not None and isinstance(n.target, ast.Name):
                ref = self._resolve_expr(n.value, cls_seen, attrs)
                if ref is not None:
                    cls_seen[n.target.id] = ref
                    attrs[f"self.{n.target.id}"] = ref
                    attrs[f"cls.{n.target.id}"] = ref
        # Scan every method of this class for self.x / cls.x assignments before checking any method body
        for stmt in cls_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_seen = dict(cls_seen)
                m_nodes = list(_own_nodes(stmt))
                for n in m_nodes:
                    if isinstance(n, ast.Import):
                        self._bind_import(n, m_seen)
                    elif isinstance(n, ast.ImportFrom):
                        self._bind_from(n, m_seen)
                for n in m_nodes:
                    if isinstance(n, ast.Assign):
                        for tgt in n.targets:
                            self._bind_assign_value(tgt, n.value, m_seen, attrs)
                    elif isinstance(n, ast.AnnAssign) and n.value is not None:
                        self._bind_assign_value(n.target, n.value, m_seen, attrs)
                    elif isinstance(n, ast.NamedExpr):
                        self._bind_assign_value(n.target, n.value, m_seen, attrs)
                    elif isinstance(n, (ast.With, ast.AsyncWith)):
                        for item in n.items:
                            if item.optional_vars is not None:
                                self._bind_assign_value(item.optional_vars, item.context_expr, m_seen, attrs)
        return attrs

    def _collect_global_bindings(self, mod_node: ast.Module, base_seen: Dict[str, object]) -> Dict[str, object]:
        """Pre-collect module-level names assigned via `global x; x = ...` inside functions."""
        found: Dict[str, object] = {}
        scratch = _EngineFileChecker(self.rel, [])
        scratch._library_aliases = set(self._library_aliases)
        for fn in ast.walk(mod_node):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            fn_nodes = list(_own_nodes(fn))
            gnames = {name for n in fn_nodes if isinstance(n, ast.Global) for name in n.names}
            if not gnames:
                continue
            fn_seen = dict(base_seen)
            for n in fn_nodes:
                if isinstance(n, ast.Import):
                    scratch._bind_import(n, fn_seen)
                elif isinstance(n, ast.ImportFrom):
                    scratch._bind_from(n, fn_seen)
            for n in fn_nodes:
                if isinstance(n, ast.Assign):
                    for tgt in n.targets:
                        scratch._bind_assign_value(tgt, n.value, fn_seen, None, allow_forget=False)
                elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
                    scratch._bind_assign_value(n.target, n.value, fn_seen, None, allow_forget=False)
                elif isinstance(n, (ast.With, ast.AsyncWith)):
                    for item in n.items:
                        if item.optional_vars is not None:
                            scratch._bind_assign_value(item.optional_vars, item.context_expr, fn_seen, None, allow_forget=False)
            for name in gnames:
                if name in fn_seen and (name not in base_seen or fn_seen[name] != base_seen.get(name)):
                    found[name] = fn_seen[name]
        return found

    def check_scope(
        self,
        scope: ast.AST,
        outer: Dict[str, object],
        class_attrs: Optional[Dict[str, object]] = None,
    ) -> None:
        bound: Dict[str, object] = {}
        nodes = list(_own_nodes(scope))
        for n in nodes:
            if isinstance(n, ast.Import):
                self._bind_import(n, bound)
            elif isinstance(n, ast.ImportFrom):
                if n.module and n.module.endswith("branch_door"):
                    for alias in n.names:
                        if alias.name == "library":
                            self._library_aliases.add(alias.asname or "library")
                self._bind_from(n, bound)
        seen = {**outer, **bound}
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = scope.args
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                if arg is not None and arg.annotation is not None:
                    ann_ref = self._resolve_expr(arg.annotation, seen, class_attrs)
                    if isinstance(ann_ref, _SymbolRef):
                        seen[arg.arg] = ann_ref

        ever_seen = dict(seen)
        raw_body = getattr(scope, "body", ())
        direct_stmts = {id(stmt) for stmt in raw_body} if isinstance(raw_body, list) else set()
        base_events = []

        def _end_key(node: ast.AST):
            return (node.end_lineno or node.lineno, node.end_col_offset or node.col_offset, 1, 0, 0)

        for n in nodes:
            if isinstance(n, ast.Assign):
                is_direct = id(n) in direct_stmts
                for target in n.targets:
                    base_events.append((_end_key(n), "b", target, n.value, is_direct))
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
                base_events.append((_end_key(n), "b", n.target, n.value, id(n) in direct_stmts))
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for item in n.items:
                    if item.optional_vars is not None:
                        base_events.append((_end_key(item.optional_vars), "b", item.optional_vars, item.context_expr, False))
            if isinstance(n, (ast.Attribute, ast.Call)):
                base_events.append(((n.lineno, n.col_offset, 0, -(n.end_lineno or 0), -(n.end_col_offset or 0)), "c", n, None, False))

        events = list(base_events)
        for n in nodes:
            if isinstance(n, (ast.For, ast.AsyncFor, ast.While)) and n.body:
                body_start = (n.body[0].lineno, n.body[0].col_offset)
                last = n.body[-1]
                body_end = (last.end_lineno or last.lineno, last.end_col_offset or last.col_offset)
                loop_events = sorted(
                    (e for e in base_events if body_start <= (e[0][0], e[0][1]) <= body_end),
                    key=lambda e: e[0],
                )
                if loop_events:
                    replay_key = (body_end[0], body_end[1], 2, -body_start[0], -body_start[1])
                    events.append((replay_key, "replay", loop_events, None, False))

        def _run_events(ev_list) -> None:
            checked = set()
            for _, kind, n, val, allow_forget in ev_list:
                if kind == "b":
                    self._bind_assign_value(n, val, seen, class_attrs, allow_forget=allow_forget, ever_seen=ever_seen)
                elif kind == "replay":
                    before = len(self.violations)
                    _run_events(n)
                    if len(self.violations) > before:
                        existing = set(self.violations[:before])
                        self.violations[before:] = [v for v in self.violations[before:] if v not in existing]
                elif isinstance(n, ast.Attribute):
                    if id(n) not in checked:
                        self._check_attribute_chain(n, seen, checked, class_attrs)
                else:
                    self._check_call(n, seen, class_attrs)

        _run_events(sorted(events, key=lambda e: e[0]))

        nested_seen = ever_seen
        if isinstance(scope, ast.Module):
            global_bindings = self._collect_global_bindings(scope, ever_seen)
            if global_bindings:
                nested_seen = {**ever_seen, **global_bindings}
        inner = (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef)
        for n in nodes:
            if isinstance(n, ast.ClassDef):
                attrs = self._collect_class_attrs(n, nested_seen)
                self.check_scope(n, nested_seen, class_attrs=attrs)
            elif isinstance(n, inner):
                self.check_scope(n, nested_seen, class_attrs=class_attrs)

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

    def _resolve_expr(
        self,
        node: ast.AST,
        seen: Dict[str, object],
        class_attrs: Optional[Dict[str, object]] = None,
    ) -> Optional[object]:
        if isinstance(node, ast.Name):
            return seen.get(node.id)
        if isinstance(node, ast.IfExp):
            return self._resolve_expr(node.body, seen, class_attrs) or self._resolve_expr(node.orelse, seen, class_attrs)
        if isinstance(node, ast.BoolOp):
            for val in node.values:
                r = self._resolve_expr(val, seen, class_attrs)
                if r is not None:
                    return r
            return None
        if isinstance(node, ast.Call):
            called = _called_name(node)
            if called == "import_module" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                    mod = _import_module(arg.value)
                    if mod is not None and not any(_is_private_module_part(p) for p in arg.value.split(".")):
                        return _ModuleRef(arg.value, mod)
                return None
            if self._is_library_call(node):
                mod_path, syms = self._library_call_args(node)
                if mod_path is not None and not syms:
                    mod = _import_module(mod_path)
                    if mod is not None and not any(_is_private_module_part(p) for p in mod_path.split(".")):
                        return _ModuleRef(mod_path, mod)
                    return None
                if mod_path is not None and len(syms) == 1 and not _is_private_name(syms[0]):
                    mod = _import_module(mod_path)
                    if mod is not None and not any(_is_private_module_part(p) for p in mod_path.split(".")):
                        val = getattr(mod, syms[0], None) or _import_module(f"{mod.__name__}.{syms[0]}")
                        if isinstance(val, types.ModuleType):
                            return _ModuleRef(f"{mod_path}.{syms[0]}", val)
                        if val is not None:
                            return _SymbolRef(mod_path, syms[0])
                return None
            fn_ref = self._resolve_expr(node.func, seen, class_attrs)
            if isinstance(fn_ref, _SymbolRef):
                return fn_ref
            return None
        if isinstance(node, ast.Attribute):
            if class_attrs is not None and isinstance(node.value, ast.Name) and node.value.id in _SELF_NAMES:
                attr_ref = class_attrs.get(f"{node.value.id}.{node.attr}")
                if attr_ref is not None:
                    return attr_ref
            base = self._resolve_expr(node.value, seen, class_attrs)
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
        self,
        node: ast.Attribute,
        seen: Dict[str, object],
        checked_ids: set,
        class_attrs: Optional[Dict[str, object]] = None,
    ) -> Tuple[Optional[object], List[str]]:
        names: List[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            checked_ids.add(id(cur))
            if class_attrs is not None and isinstance(cur.value, ast.Name) and cur.value.id in _SELF_NAMES:
                attr_ref = class_attrs.get(f"{cur.value.id}.{cur.attr}")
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
            return self._resolve_expr(cur, seen, class_attrs), names
        return None, names

    def _check_attribute_chain(
        self,
        node: ast.Attribute,
        seen: Dict[str, object],
        checked_ids: set,
        class_attrs: Optional[Dict[str, object]] = None,
    ) -> None:
        ref, names = self._unwind_chain(node, seen, checked_ids, class_attrs)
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

    def _check_call(
        self,
        node: ast.Call,
        seen: Dict[str, object],
        class_attrs: Optional[Dict[str, object]] = None,
    ) -> None:
        called = _called_name(node)
        if called == "import_module" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_library_path(arg.value):
                _check_module_path(self.rel, node.lineno, arg.value, self.violations)
            return
        if self._is_library_call(node):
            mod_path, syms = self._library_call_args(node)
            if mod_path is not None:
                owner = _check_module_path(self.rel, node.lineno, mod_path, self.violations)
                if owner is not None:
                    for sym in syms:
                        _check_module_member(self.rel, node.lineno, owner, sym, self.violations)
            return
        if called in _STRING_ATTR_CALLS and len(node.args) >= 2:
            name_arg = node.args[1]
            if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
                return
            target = self._resolve_expr(node.args[0], seen, class_attrs)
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


def test_guard_collects_class_attrs_before_methods_isolates_classes_and_forgets_reassigned(tmp_path):
    """QA #3990 blocker 2: method before __init__, class-body attr, class isolation, reassignment, param annotation."""
    # Method reading self.d._x and self.m._TARGET placed BEFORE __init__
    before_init = tmp_path / "before_init"
    before_init.mkdir()
    (before_init / "m.py").write_text(
        "from nbxtensor.memory.allocator import DeviceAllocator\n"
        "from nbxtensor.backend import launcher as L\n"
        "class Holder:\n"
        "    def read_early(self):\n"
        "        return self.d._cuda_live_bytes, self.m._TARGET\n"
        "    def __init__(self):\n"
        "        self.d = DeviceAllocator\n"
        "        self.m = L\n",
        encoding="utf-8",
    )
    v1 = scan_engine_roots((before_init,))
    assert any("_cuda_live_bytes" in v for v in v1), f"Missed self.d._x before __init__: {v1}"
    assert any("_TARGET" in v for v in v1), f"Missed self.m._TARGET before __init__: {v1}"

    # Class-body attribute `d = DeviceAllocator` read via `self.d._x`
    cls_body = tmp_path / "cls_body"
    cls_body.mkdir()
    (cls_body / "c.py").write_text(
        "from nbxtensor.memory.allocator import DeviceAllocator\n"
        "class Holder:\n"
        "    d = DeviceAllocator\n"
        "    def read(self):\n"
        "        return self.d._cuda_live_bytes\n",
        encoding="utf-8",
    )
    v2 = scan_engine_roots((cls_body,))
    assert any("_cuda_live_bytes" in v for v in v2), f"Missed class-body d = DeviceAllocator: {v2}"

    # Class isolation: ClassA sets self.d = DeviceAllocator; ClassB has plain self.d -> 0 violations
    iso = tmp_path / "iso"
    iso.mkdir()
    (iso / "iso.py").write_text(
        "from nbxtensor.memory.allocator import DeviceAllocator\n"
        "class ClassA:\n"
        "    def __init__(self):\n"
        "        self.d = DeviceAllocator\n"
        "class ClassB:\n"
        "    def __init__(self, plain):\n"
        "        self.d = plain\n"
        "    def read(self):\n"
        "        return self.d._internal_ok\n",
        encoding="utf-8",
    )
    assert scan_engine_roots((iso,)) == []

    # Reassigned local name forgets previous library binding
    rebind = tmp_path / "rebind"
    rebind.mkdir()
    (rebind / "r.py").write_text(
        "from nbxtensor import Tensor\n"
        "def f(plain):\n"
        "    t = Tensor.empty((1,))\n"
        "    t = plain\n"
        "    return t._internal_ok\n",
        encoding="utf-8",
    )
    assert scan_engine_roots((rebind,)) == []

    # Parameter annotation `t: Tensor` catches `t._storage`
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "a.py").write_text(
        "from nbxtensor import Tensor\n"
        "def f(t: Tensor):\n"
        "    return t._storage\n",
        encoding="utf-8",
    )
    v_ann = scan_engine_roots((ann,))
    assert any("_storage" in v for v in v_ann), f"Missed annotated param t: Tensor: {v_ann}"


def test_engine_slim_scan_class_defined_in_door_does_not_leak_method_imports(tmp_path):
    """QA #3990 blocker 1: a class defined in a door whose method imports a sibling module must not add that sibling to _drift_pairs."""
    import sys
    sys.path.insert(0, str(REPO / "tools"))
    import engine_slim_scan as ess

    lib = tmp_path / "nbxtensor"
    (lib / "memory").mkdir(parents=True)
    (lib / "memory" / "pool.py").write_text("def range_add(): return 1\n", encoding="utf-8")
    (lib / "memory" / "allocator.py").write_text(
        "class DeviceAllocator:\n"
        "    def alloc(self):\n"
        "        from nbxtensor.memory.pool import range_add\n"
        "        return range_add()\n"
        "def thin_range_add():\n"
        "    from nbxtensor.memory.pool import range_add\n"
        "    return range_add()\n",
        encoding="utf-8",
    )
    fake_repo = tmp_path / "repo"
    (fake_repo / "tests").mkdir(parents=True)
    (fake_repo / "tests" / "test_alloc.py").write_text(
        "import neurobrix.pytorch\n"
        "from nbxtensor.memory.allocator import DeviceAllocator\n",
        encoding="utf-8",
    )
    pairs = ess._drift_pairs(fake_repo, library=lib)
    assert ("neurobrix.pytorch", "nbxtensor.memory.allocator") in pairs
    assert ("neurobrix.pytorch", "nbxtensor.memory.pool") not in pairs

    # Whereas a thin `return call(...)` wrapper DOES resolve to its target module
    (fake_repo / "tests" / "test_thin.py").write_text(
        "import neurobrix.pytorch\n"
        "from nbxtensor.memory.allocator import thin_range_add\n",
        encoding="utf-8",
    )
    pairs2 = ess._drift_pairs(fake_repo, library=lib)
    assert ("neurobrix.pytorch", "nbxtensor.memory.pool") in pairs2


def test_guard_source_order_nested_functions_and_branches(tmp_path):
    """Decision 3990 tour 3: all 8 QA source-order forms + 3 nested/branch forms are caught."""
    cases = {
        "qa1_m_then_none.py": "import nbxtensor\nm = nbxtensor\ny = m._x\nm = None\n",
        "qa2_m_self_assign.py": "import nbxtensor\nm = nbxtensor\nm = m._x\n",
        "qa3_t_self_assign.py": "from nbxtensor import Tensor\ndef f():\n    t = Tensor.empty((1,))\n    t = t._x()\n",
        "qa4_y_then_rebind.py": "from nbxtensor import Tensor\ndef f(o):\n    t = Tensor.empty((1,))\n    y = t._x\n    t = o\n",
        "qa5_if_then_rebind.py": "from nbxtensor import Tensor\ndef f(c, g, o):\n    t = Tensor.empty((1,))\n    if c:\n        g(t._x)\n    t = o\n",
        "qa6_free_then_none.py": "from nbxtensor import Tensor\ndef f():\n    t = Tensor.empty((1,))\n    t._free()\n    t = None\n",
        "qa7_loop_self_assign.py": "from nbxtensor import Tensor\ndef f(x):\n    t = Tensor.empty((1,))\n    for _ in range(2):\n        t = t._add(x)\n",
        "qa8_ann_self_assign.py": "from nbxtensor import Tensor\ndef f(t: Tensor):\n    t = t._x()\n",
        "d1_nested_fn_before_none.py": "import nbxtensor\nm = nbxtensor\ndef g():\n    return m._x\nm = None\n",
        "d2_if_else_branch.py": "import nbxtensor\nm = nbxtensor\ndef f(c):\n    if c:\n        m = None\n    else:\n        return m._x\n",
        "d3_if_then_after.py": "import nbxtensor\ndef f(c):\n    m = nbxtensor\n    if c:\n        m = None\n    return m._x\n",
    }
    for fname, code in cases.items():
        d = tmp_path / fname.replace(".py", "")
        d.mkdir()
        (d / fname).write_text(code, encoding="utf-8")
        v = scan_engine_roots((d,))
        assert v, f"{fname}: expected violation, got []"


def test_guard_tracks_single_arg_library_loops_globals_and_kills_mutants(tmp_path):
    """ORCH 30391 & 30410: single-arg branch_door.library, loop replay, global bindings, and mutant killers."""
    cases = {
        # ORCH 30391: 1-arg branch_door.library('nbxtensor.tuning') -> _ModuleRef
        "o30391_single_arg_alias.py": (
            "from neurobrix import branch_door\n"
            "z = branch_door.library('nbxtensor.tuning')\n"
            "x = z._x\n"
        ),
        "o30391_single_arg_chained.py": (
            "from neurobrix import branch_door\n"
            "x = branch_door.library('nbxtensor.tuning')._x\n"
        ),
        # ORCH 30410 (1): loop body replayed twice with end-of-iteration state
        "o30410_for_mod_read_before_bind.py": (
            "import nbxtensor\n"
            "def f(r):\n"
            "    for i in r:\n"
            "        if i:\n"
            "            m._x\n"
            "        m = nbxtensor\n"
        ),
        "o30410_for_inst_read_before_bind.py": (
            "from nbxtensor import Tensor\n"
            "def f(r):\n"
            "    for i in r:\n"
            "        if i:\n"
            "            t._storage\n"
            "        t = Tensor.empty((1,))\n"
        ),
        "o30410_while_read_before_bind.py": (
            "import nbxtensor\n"
            "def f(cond):\n"
            "    while cond:\n"
            "        if cond:\n"
            "            m._x\n"
            "        m = nbxtensor\n"
        ),
        # ORCH 30410 (2): global binding in one function read by another (before and after)
        "o30410_global_read_after.py": (
            "m = None\n"
            "def init():\n"
            "    global m\n"
            "    import nbxtensor\n"
            "    m = nbxtensor\n"
            "def use():\n"
            "    return m._x\n"
        ),
        "o30410_global_read_before.py": (
            "m = None\n"
            "def use():\n"
            "    return m._x\n"
            "def init():\n"
            "    global m\n"
            "    import nbxtensor\n"
            "    m = nbxtensor\n"
        ),
        # ORCH 30410 (3): kill surviving mutants (with allow_forget=False; ever_seen=dict(seen))
        "o30410_mutant_with_cannot_forget.py": (
            "import nbxtensor\n"
            "def f(c, ctx):\n"
            "    m = nbxtensor\n"
            "    if c:\n"
            "        with ctx as m:\n"
            "            pass\n"
            "    return m._x\n"
        ),
        "o30410_mutant_ever_seen_seeded_from_import.py": (
            "import nbxtensor as m\n"
            "def g():\n"
            "    return m._x\n"
            "m = None\n"
        ),
    }
    for fname, code in cases.items():
        d = tmp_path / fname.replace(".py", "")
        d.mkdir()
        (d / fname).write_text(code, encoding="utf-8")
        v = scan_engine_roots((d,))
        assert v, f"{fname}: expected violation, got []"
