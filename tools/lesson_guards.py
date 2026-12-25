"""Automatic guards for the five recurring error families from brick_lessons (#3934).

Each guard reports exact `file:line: <reason>` findings and reuses `tools/brick_ratchet.py`
(`_TWIN`, `code_lines`, and its downward-only baseline philosophy - never a silent whitelist).
Baseline entries are keyed by `(file, function, symbol/key/exception)` with an exact count so
adding comments or shifting line numbers never breaks the baseline or hides a new offender.

Families covered:
  1. porte_perd_une_option    (`--check-flags`): bidirectional parity between
                              `request_options.FLAGS` and `config/families/*.yml`.
                              Real-door parity tests live in
                              `tests/unit/guards/test_guard_1_porte_perd_une_option.py`.
  2. chemin_voisin_oublie     (`--check-neighbors`, `--check-twins --base REF`):
                              - undefined names across all of `src/neurobrix/` (`symtable`),
                                at both module level and inside functions/classes,
                              - missing internal `neurobrix.*` modules/symbols across all of
                                `src/neurobrix/` (including unexecuted branches),
                              - advisory (non-blocking) twin signal: modified or deleted functions
                                in `pytorch/` or `triton/` whose twin function exists in the other
                                branch and was not updated. Heuristic (cannot distinguish
                                legitimate branch-specific fixes from forgotten twins; 5/40
                                accepted merges on `main` flagged), so signaled without refusing.
  3. cle_absente_muette       (`--check-container-gets`):
                              - `.get(...)` on a container dict outside `container_contract.py`
                                (intraprocedural dataflow from `component_config`, `read_member`,
                                `load_manifest`, `read_manifest`, and `pkg.defaults` / `*.pkg.defaults`
                                / `*._pkg.defaults`, through assignments, tuple unpacks, annotated
                                assignments, aliases, and subscripts; known out-of-scope limits:
                                interprocedural dicts passed to helper functions, dicts stored in
                                containers/attributes, and dynamic `getattr(cfg, "get")`),
                              - `read_fact(...) if ... else <non-None constant>` (silent fallback
                                rewritten without `.get`),
                              - `except` handlers catching `ContractRefusal`, or broad `except
                                RuntimeError` / `except Exception` / `except BaseException` / bare
                                `except:` around a container reader, without unconditionally
                                re-raising it.
  4. etat_garde_entre_demandes: warm multi-request tests (with -> without -> with) for LoRA,
                              stateful detail/options, and long-context method switching live in
                              `tests/unit/guards/test_guard_4_etat_garde_entre_demandes.py`.
  5. chemin_neuf_sans_essai   (`--untested-diff --base REF -- <pytest args>`):
                              runs pytest under stdlib `sys.settrace` + `threading.settrace`
                              (filtering non-target frames on `"call"` for low overhead) and lists
                              every added bytecode-executable line in `src/neurobrix/` hit by 0 tests.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import os
import re
import subprocess
import symtable
import sys
import tempfile
import types
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PKG = SRC / "neurobrix"
FAMILIES_DIR = PKG / "config" / "families"
BASELINE = Path(__file__).with_name("lesson_guards.baseline.json")

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import brick_ratchet  # noqa: E402

_BUILTINS = set(dir(builtins)) | {
    "__file__", "__name__", "__package__", "__doc__", "__spec__",
    "__loader__", "__annotations__", "__builtins__",
}
_CONTAINER_READERS = {"component_config", "read_member", "load_manifest", "read_manifest"}
_PKG_NAMES = {"pkg", "_pkg", "package", "container"}
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

Occurrences = Dict[str, List[Tuple[int, str]]]


def _rel(path: Path, root: Path = REPO) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_baseline(path: Path = BASELINE) -> dict:
    if not path.is_file():
        return {"internal_imports": {}, "container_gets": {}, "swallowed_contract_refusal": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_baseline(data: dict, path: Path = BASELINE) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _iter_scopes(tree: ast.Module) -> Iterable[Tuple[str, ast.AST]]:
    """Yield `(qualname, node)` for module level and every function/method in `tree`."""
    yield "<module>", tree

    def _visit(body: Sequence[ast.stmt], prefix: str) -> Iterable[Tuple[str, ast.AST]]:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cls_prefix = f"{prefix}.{stmt.name}" if prefix else stmt.name
                yield from _visit(stmt.body, cls_prefix)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{stmt.name}" if prefix else stmt.name
                yield qn, stmt
                yield from _visit(stmt.body, f"{qn}.<locals>")

    yield from _visit(tree.body, "")


def _walk_own_scope(node: ast.AST) -> Iterable[ast.AST]:
    """Yield AST nodes belonging directly to `node` without descending into nested functions/classes."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop(0)
        yield cur
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(cur))


# ---------------------------------------------------------------------------
# Family 1: porte_perd_une_option (FLAGS <-> config/families/*.yml)
# ---------------------------------------------------------------------------

def _iter_yaml_flags(items) -> Iterable[str]:
    for item in (items or []):
        if isinstance(item, str):
            yield item
        elif isinstance(item, list):
            yield from _iter_yaml_flags(item)
        elif isinstance(item, dict) and "flag" in item:
            yield str(item["flag"])


def _find_line(path: Path, needle: str) -> int:
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if needle in line:
            return idx
    return 1


def _load_flags_from_ast(options_file: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Parse `FLAGS` and `_option_of` aliases statically via AST (zero runtime/numpy import)."""
    tree = ast.parse(options_file.read_text(encoding="utf-8"), filename=str(options_file))
    flags: Optional[Dict[str, str]] = None
    extra_aliases: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "FLAGS":
                    flags = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "_option_of":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if k is not None and isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                            if isinstance(k.value, str) and isinstance(v.value, str):
                                extra_aliases[k.value] = v.value
    if flags is None:
        raise ValueError(f"Could not find literal FLAGS dict in {options_file}")
    flag_options = {flag: option for option, raw in flags.items() for flag in raw.split("/")}
    flag_options.update(extra_aliases)
    return flags, flag_options


def check_flags_and_families(
    flags: Optional[Dict[str, str]] = None,
    flag_options: Optional[Dict[str, str]] = None,
    families_dir: Path = FAMILIES_DIR,
    options_file: Optional[Path] = None,
) -> List[str]:
    """Return `file:line: <reason>` findings for FLAGS <-> config/families/*.yml mismatches."""
    import yaml

    opt_path = options_file or (PKG / "core" / "runtime" / "request_options.py")
    if flags is None or flag_options is None:
        parsed_flags, parsed_flag_options = _load_flags_from_ast(opt_path)
        flags = parsed_flags if flags is None else flags
        flag_options = parsed_flag_options if flag_options is None else flag_options
    findings: List[str] = []
    seen_opts: Set[str] = set()

    for yml in sorted(families_dir.glob("*.yml")):
        data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        inp = data.get("inputs") or {}
        declared = list(_iter_yaml_flags(inp.get("required"))) + list(_iter_yaml_flags(inp.get("optional")))
        for raw_flag in declared:
            for part in raw_flag.split("/"):
                if part in flag_options:
                    seen_opts.add(flag_options[part])
                else:
                    lineno = _find_line(yml, raw_flag)
                    findings.append(
                        f"{_rel(yml)}:{lineno}: flag {raw_flag!r} declared in family config but absent from FLAGS"
                    )

    for opt in sorted(set(flags) - seen_opts):
        lineno = _find_line(opt_path, chr(34) + opt + chr(34))
        findings.append(
            f"{_rel(opt_path)}:{lineno}: option {opt!r} ({flags[opt]}) in FLAGS but absent from config/families/*.yml"
        )
    return findings


# ---------------------------------------------------------------------------
# Family 2: chemin_voisin_oublie (undefined names, internal imports, twins)
# ---------------------------------------------------------------------------

def _name_line(tree: ast.AST, owner: Optional[str], name: str) -> int:
    if owner is None:
        for sub in _walk_own_scope(tree):
            if isinstance(sub, ast.Name) and sub.id == name:
                return sub.lineno
        return 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == owner:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == name:
                    return sub.lineno
            return node.lineno
    return 1


def check_undefined_names(pkg_root: Path = PKG, repo_root: Path = REPO) -> List[str]:
    """Walk every .py file under `pkg_root` with Python symtable for unbound global reads (module + scopes)."""
    findings: List[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        top = symtable.symtable(source, str(path), "exec")
        module_names = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
        known = module_names | _BUILTINS
        tree: Optional[ast.AST] = None

        for sym in top.get_symbols():
            if sym.is_referenced() and sym.is_global() and sym.get_name() not in known:
                if tree is None:
                    tree = ast.parse(source, filename=str(path))
                lineno = _name_line(tree, None, sym.get_name())
                findings.append(
                    f"{_rel(path, repo_root)}:{lineno}: unbound name {sym.get_name()!r} at module level"
                )

        def _walk(table: symtable.SymbolTable, owner: str) -> None:
            nonlocal tree
            for sym in table.get_symbols():
                if sym.is_referenced() and sym.is_global() and sym.get_name() not in known:
                    if tree is None:
                        tree = ast.parse(source, filename=str(path))
                    lineno = _name_line(tree, owner, sym.get_name())
                    findings.append(
                        f"{_rel(path, repo_root)}:{lineno}: unbound name {sym.get_name()!r} in {owner}"
                    )
            for child in table.get_children():
                _walk(child, owner)

        for child in top.get_children():
            if child.get_type() in ("function", "class"):
                _walk(child, child.get_name())
    return sorted(set(findings))


def _module_exports(path: Path) -> Tuple[Set[str], bool]:
    """Return (top-level defined/imported names, has_dynamic_getattr_or_star)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: Set[str] = set()
    dynamic = False

    def _collect(stmts: Sequence[ast.stmt]) -> None:
        nonlocal dynamic
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if node.name == "__getattr__":
                    dynamic = True
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name):
                            names.add(sub.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "*":
                        dynamic = True
                    else:
                        names.add(a.asname or a.name)
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _collect(node.body)
                _collect(getattr(node, "orelse", []))
            elif isinstance(node, ast.Try):
                _collect(node.body)
                for h in node.handlers:
                    _collect(h.body)
                _collect(node.orelse)
                _collect(node.finalbody)

    _collect(tree.body)
    return names, dynamic


def check_internal_imports(src_root: Path = SRC, pkg_name: str = "neurobrix", repo_root: Path = REPO) -> Occurrences:
    """Return `{rel::qualname::target: [(line, reason), ...]}` for missing internal module/symbol imports.

    Limitation: modules defining module-level `__getattr__` (lazy exports) are treated as
    dynamically exporting any attribute, so `from lazy_pkg import unknown` is not flagged.
    """
    pkg_dir = src_root / pkg_name
    py_files = sorted(pkg_dir.rglob("*.py"))
    mod_map: Dict[str, Path] = {}
    for p in py_files:
        parts = list(p.relative_to(src_root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod_map[".".join(parts)] = p

    exports = {m: _module_exports(p) for m, p in mod_map.items()}
    findings: Occurrences = {}

    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        rel_path = _rel(p, repo_root)
        rel_parts = list(p.relative_to(src_root).with_suffix("").parts)
        pkg_parts = rel_parts[:-1]
        for qualname, scope_node in _iter_scopes(tree):
            for node in _walk_own_scope(scope_node):
                if isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        base = pkg_parts[: len(pkg_parts) - node.level + 1]
                        mod = ".".join(base + ([node.module] if node.module else []))
                    else:
                        mod = node.module or ""
                    if not mod.startswith(pkg_name):
                        continue
                    if mod not in mod_map:
                        key = f"{rel_path}::{qualname}::{mod}"
                        findings.setdefault(key, []).append((node.lineno, f"missing module {mod}"))
                        continue
                    names, dynamic = exports[mod]
                    if dynamic:
                        continue
                    for a in node.names:
                        if a.name == "*":
                            continue
                        if a.name not in names and f"{mod}.{a.name}" not in mod_map:
                            key = f"{rel_path}::{qualname}::{mod}.{a.name}"
                            findings.setdefault(key, []).append((node.lineno, f"{a.name} not in {mod}"))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.startswith(pkg_name) and a.name not in mod_map:
                            key = f"{rel_path}::{qualname}::{a.name}"
                            findings.setdefault(key, []).append((node.lineno, f"missing module {a.name}"))
    return findings


def _parse_diff_added_lines(diff_text: str) -> Dict[str, Set[int]]:
    """Parse `git diff -U0` output into {rel_path: {added_or_modified_line_numbers}}."""
    changed: Dict[str, Set[int]] = {}
    current: Optional[str] = None
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
            changed.setdefault(current, set())
        elif line.startswith("@@ ") and current is not None:
            m = _HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = 1 if m.group(2) is None else int(m.group(2))
                if count > 0:
                    changed[current].update(range(start, start + count))
    return changed


def _parse_diff_changed_lines(diff_text: str) -> Dict[str, Set[int]]:
    """Parse `git diff -U0` into {rel_path: {line_numbers}}, including pure deletions (`+N,0`)."""
    changed: Dict[str, Set[int]] = {}
    current: Optional[str] = None
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
            changed.setdefault(current, set())
        elif line.startswith("@@ ") and current is not None:
            m = _HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = 1 if m.group(2) is None else int(m.group(2))
                if count > 0:
                    changed[current].update(range(start, start + count))
                else:
                    changed[current].add(max(1, start))
    return changed


def _functions_in_file(path: Path) -> Dict[str, Tuple[int, int]]:
    """Return {qualname: (lineno, end_lineno)} for top-level and class methods."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: Dict[str, Tuple[int, int]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = (node.lineno, node.end_lineno or node.lineno)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{sub.name}"] = (sub.lineno, sub.end_lineno or sub.lineno)
    return out


def _twin_path(rel_path: str) -> Optional[str]:
    """Reuse brick_ratchet._TWIN to map triton/<brick>/<rest> <-> pytorch/<brick>/<rest>."""
    m = brick_ratchet._TWIN.match(rel_path)
    if m:
        return f"{m.group('head')}pytorch/{m.group('rest')}"
    m_pt = re.match(r"^(?P<head>(?:.*/)?)pytorch/(?P<rest>[^/]+/.+)$", rel_path)
    if m_pt:
        return f"{m_pt.group('head')}triton/{m_pt.group('rest')}"
    return None


def check_twin_divergence_from_diff(diff_text: str, repo_root: Path = REPO) -> List[str]:
    """Signal any function changed (added, modified, or deleted lines) without its twin function updated.

    Known limitation (advisory, non-blocking):
      This rule matches solely by `(mirror_path, function_qualname)` and cannot tell whether a
      change is legitimately branch-specific (for example PyTorch-only `copied_by_torch` while
      Triton already tracks `storage.copied`, Triton-only `_casts` in `LayerPartitioner.__init__`,
      or one branch delegating to a shared helper). Measured on the 40 latest first-parent merges
      of `main`: 5/40 accepted merges are signaled (including verified branch-specific fixes).
      Therefore this guard is reported as an advisory signal in pre-gate and CLI runs without
      refusing (exit 0).
    """
    changed = _parse_diff_changed_lines(diff_text)
    changed_funcs: Dict[str, Dict[str, int]] = {}
    for rel_path, lines in changed.items():
        if not rel_path.endswith(".py") or not lines:
            continue
        full = repo_root / rel_path
        if not full.is_file():
            continue
        funcs = _functions_in_file(full)
        hit = {fn: lo for fn, (lo, hi) in funcs.items() if any(lo <= ln <= hi for ln in lines)}
        if hit:
            changed_funcs[rel_path] = hit

    findings: List[str] = []
    for rel_path, funcs in sorted(changed_funcs.items()):
        twin_rel = _twin_path(rel_path)
        if not twin_rel:
            continue
        twin_full = repo_root / twin_rel
        if not twin_full.is_file():
            continue
        twin_funcs = _functions_in_file(twin_full)
        twin_changed = changed_funcs.get(twin_rel, {})
        for fn, lineno in sorted(funcs.items()):
            if fn in twin_funcs and fn not in twin_changed:
                twin_line = twin_funcs[fn][0]
                findings.append(
                    f"{rel_path}:{lineno}: function {fn!r} changed without its twin {twin_rel}:{twin_line}"
                )
    return findings


# ---------------------------------------------------------------------------
# Family 3: cle_absente_muette (.get on container dicts & swallowed ContractRefusal)
# ---------------------------------------------------------------------------

def _call_name(node: ast.Call) -> Optional[str]:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_pkg_defaults_expr(expr: ast.expr) -> bool:
    """True for `pkg.defaults`, `ctx.pkg.defaults`, `self._pkg.defaults`, `package.defaults`, `container.defaults`."""
    if not isinstance(expr, ast.Attribute) or expr.attr != "defaults":
        return False
    owner = expr.value
    if isinstance(owner, ast.Name) and owner.id in _PKG_NAMES:
        return True
    if isinstance(owner, ast.Attribute) and owner.attr in _PKG_NAMES:
        return True
    return False


def _is_tainted_expr(expr: ast.expr, tainted: Set[str]) -> bool:
    """True when `expr` evaluates to a container dict (direct reader, pkg.defaults, alias, or subscript)."""
    if isinstance(expr, ast.Name):
        return expr.id in tainted
    if isinstance(expr, ast.Call):
        return _call_name(expr) in _CONTAINER_READERS
    if isinstance(expr, ast.Subscript):
        return _is_tainted_expr(expr.value, tainted)
    if isinstance(expr, ast.Attribute):
        return _is_pkg_defaults_expr(expr)
    return False


def _bind_tainted_target(target: ast.expr, value: ast.expr, tainted: Set[str]) -> bool:
    """Propagate taint from `value` to `target`. Returns True if `tainted` grew."""
    before = len(tainted)
    if isinstance(target, ast.Name):
        if _is_tainted_expr(value, tainted):
            tainted.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)) and target.elts:
        if isinstance(value, ast.Call) and _call_name(value) in _CONTAINER_READERS:
            if isinstance(target.elts[0], ast.Name):
                tainted.add(target.elts[0].id)
    return len(tainted) > before


def _read_fact_key(expr: ast.AST) -> Optional[str]:
    """Return the key expression of a `read_fact(...)` call inside `expr`, else None."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and _call_name(sub) == "read_fact":
            if len(sub.args) >= 2:
                return ast.unparse(sub.args[1])
            for kw in sub.keywords:
                if kw.arg == "key":
                    return ast.unparse(kw.value)
            return "?"
    return None


def _is_non_none_constant(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and expr.value is not None:
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return isinstance(expr.operand, ast.Constant) and expr.operand.value is not None
    return False


def check_container_gets(pkg_root: Path = PKG, repo_root: Path = REPO) -> Occurrences:
    """Return `{rel::qualname::key: [(line, reason), ...]}` for `.get(...)` on container dicts outside `read_fact`.

    Covered (intraprocedural):
      - direct calls to `component_config`, `read_member`, `load_manifest`, `read_manifest`
        (including tuple unpack `cfg, _ = component_config(...)` and subscript `component_config(...)[0].get(...)`),
      - package defaults (`pkg.defaults`, `ctx.pkg.defaults`, `self._pkg.defaults`, `container.defaults`),
      - aliases (`d = cfg`), annotated assignments (`cfg: dict = ...`), and nested subscripts (`cfg["vae"].get(...)`).
    Known out-of-scope limits (not flagged to avoid false positives):
      - interprocedural dicts passed as arguments to another function,
      - dicts stored inside lists/other dicts/instance attributes,
      - dynamic `getattr(cfg, "get")`.
    """
    findings: Occurrences = {}
    for path in sorted(pkg_root.rglob("*.py")):
        if path.name == "container_contract.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel_path = _rel(path, repo_root)
        for qualname, scope_node in _iter_scopes(tree):
            nodes = list(_walk_own_scope(scope_node))
            tainted: Set[str] = set()
            changed = True
            while changed:
                changed = False
                for node in nodes:
                    if isinstance(node, ast.Assign):
                        for t in node.targets:
                            if _bind_tainted_target(t, node.value, tainted):
                                changed = True
                    elif isinstance(node, ast.AnnAssign) and node.value is not None:
                        if _bind_tainted_target(node.target, node.value, tainted):
                            changed = True
            for node in nodes:
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    if _is_tainted_expr(node.func.value, tainted):
                        key_expr = ast.unparse(node.args[0]) if node.args else "?"
                        recv_expr = ast.unparse(node.func.value)
                        sem_key = f"{rel_path}::{qualname}::{key_expr}"
                        findings.setdefault(sem_key, []).append(
                            (node.lineno, f"{recv_expr}.get({key_expr}) on container dict outside read_fact")
                        )
                elif isinstance(node, ast.IfExp):
                    rf_key = _read_fact_key(node.body)
                    fallback = node.orelse
                    if rf_key is None:
                        rf_key = _read_fact_key(node.orelse)
                        fallback = node.body
                    if rf_key is not None and _is_non_none_constant(fallback):
                        sem_key = f"{rel_path}::{qualname}::{rf_key}"
                        findings.setdefault(sem_key, []).append(
                            (node.lineno, f"read_fact({rf_key}) with non-None constant fallback {ast.unparse(fallback)} (red line 23)")
                        )
    return findings


def _catches_contract_refusal(exc_type: Optional[ast.expr]) -> bool:
    if exc_type is None:
        return False
    if isinstance(exc_type, ast.Name):
        return exc_type.id == "ContractRefusal"
    if isinstance(exc_type, ast.Attribute):
        return exc_type.attr == "ContractRefusal"
    if isinstance(exc_type, ast.Tuple):
        return any(_catches_contract_refusal(elt) for elt in exc_type.elts)
    return False


def _always_raises(stmts: Sequence[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.If):
            if _always_raises(stmt.body) and _always_raises(stmt.orelse):
                return True
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            if _always_raises(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if _always_raises(stmt.finalbody):
                return True
            body_or_else = _always_raises(stmt.body) or _always_raises(stmt.orelse)
            if body_or_else and all(_always_raises(h.body) for h in stmt.handlers):
                return True
    return False


_CONTRACT_RAISING_READERS = _CONTAINER_READERS | {"read_fact", "read_count"}
_BROAD_EXCEPTIONS = {"RuntimeError", "Exception", "BaseException"}


def _catches_broad_exception(exc_type: Optional[ast.expr]) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name):
        return exc_type.id in _BROAD_EXCEPTIONS
    if isinstance(exc_type, ast.Tuple):
        return any(_catches_broad_exception(elt) for elt in exc_type.elts)
    return False


def _body_calls_container_reader(stmts: Sequence[ast.stmt]) -> bool:
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call) and _call_name(sub) in _CONTRACT_RAISING_READERS:
                return True
    return False


def check_swallowed_contract_refusal(pkg_root: Path = PKG, repo_root: Path = REPO) -> Occurrences:
    """Return `{rel::qualname::exc: [(line, reason), ...]}` for `except` catching ContractRefusal without re-raising.

    Flags both explicit `except ContractRefusal` handlers and broad `except RuntimeError`,
    `except Exception`, `except BaseException`, or bare `except:` handlers wrapping a container
    reader (`component_config`, `read_member`, `load_manifest`, `read_manifest`, `read_fact`,
    `read_count`) without unconditionally re-raising (unless an earlier handler in the same
    `try` already catches and re-raises `ContractRefusal`).
    """
    findings: Occurrences = {}
    for path in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel_path = _rel(path, repo_root)
        for qualname, scope_node in _iter_scopes(tree):
            for node in _walk_own_scope(scope_node):
                if not isinstance(node, ast.Try):
                    continue
                wraps_reader = _body_calls_container_reader(node.body)
                refusal_reraised = False
                for handler in node.handlers:
                    if _catches_contract_refusal(handler.type):
                        if _always_raises(handler.body):
                            refusal_reraised = True
                        else:
                            exc_expr = ast.unparse(handler.type)
                            sem_key = f"{rel_path}::{qualname}::{exc_expr}"
                            findings.setdefault(sem_key, []).append(
                                (handler.lineno, f"except {exc_expr} swallows ContractRefusal without re-raising")
                            )
                    elif wraps_reader and not refusal_reraised and _catches_broad_exception(handler.type):
                        if not _always_raises(handler.body):
                            exc_expr = ast.unparse(handler.type) if handler.type is not None else "<bare>"
                            sem_key = f"{rel_path}::{qualname}::{exc_expr}"
                            findings.setdefault(sem_key, []).append(
                                (handler.lineno, f"except {exc_expr} around container reader swallows ContractRefusal without re-raising")
                            )
    return findings


# ---------------------------------------------------------------------------
# Family 5: chemin_neuf_sans_essai (added executable lines hit by 0 tests)
# ---------------------------------------------------------------------------

def _bytecode_lines(source: str, filename: str) -> Set[int]:
    """Return exact line numbers that Python bytecode can emit a `"line"` event for."""
    code = compile(source, filename, "exec")
    lines: Set[int] = set()
    stack = [code]
    while stack:
        co = stack.pop()
        for _, _, lineno in co.co_lines():
            if lineno is not None:
                lines.add(lineno)
        for const in co.co_consts:
            if isinstance(const, types.CodeType):
                stack.append(const)
    return lines


def diff_executable_lines(diff_text: str, repo_root: Path = REPO, path_prefix: str = "src/neurobrix/") -> Dict[str, Set[int]]:
    """Return {rel_path: {added bytecode-executable lines}} using brick_ratchet.code_lines + bytecode co_lines."""
    raw = _parse_diff_added_lines(diff_text)
    out: Dict[str, Set[int]] = {}
    for rel_path, lines in raw.items():
        if not rel_path.endswith(".py") or not rel_path.startswith(path_prefix) or not lines:
            continue
        full = repo_root / rel_path
        if not full.is_file():
            continue
        source = full.read_text(encoding="utf-8")
        exec_lines = brick_ratchet.code_lines(source) & _bytecode_lines(source, str(full))
        kept = lines & exec_lines
        if kept:
            out[rel_path] = kept
    return out


_LINE_WATCH_RUNNER = """
import json, os, sys, threading, pytest

targets = {os.path.realpath(p) for p in json.loads(os.environ["NBX_LINE_WATCH_TARGETS"])}
hits = {}
_cache = {}

def _local_hook(frame, event, arg):
    if event == "line":
        fn = _cache.get(frame.f_code)
        if fn:
            hits.setdefault(fn, set()).add(frame.f_lineno)
    return _local_hook

def _call_hook(frame, event, arg):
    if event == "call":
        co = frame.f_code
        fn = _cache.get(co)
        if fn is None and co not in _cache:
            rp = os.path.realpath(co.co_filename)
            fn = rp if rp in targets else False
            _cache[co] = fn
        if fn:
            return _local_hook
    return None

sys.settrace(_call_hook)
threading.settrace(_call_hook)
try:
    rc = pytest.main(sys.argv[1:])
finally:
    threading.settrace(None)
    sys.settrace(None)

with open(os.environ["NBX_LINE_WATCH_OUT"], "w", encoding="utf-8") as fh:
    json.dump({k: sorted(v) for k, v in hits.items()}, fh)
sys.exit(rc)
"""


def find_untested_diff_lines(
    diff_text: str,
    pytest_args: Sequence[str],
    *,
    repo_root: Path = REPO,
    path_prefix: str = "src/neurobrix/",
    python_exe: Optional[str] = None,
) -> Tuple[int, List[str]]:
    """Run pytest under stdlib sys.settrace + threading.settrace and list added executable lines hit by 0 tests."""
    targets_by_rel = diff_executable_lines(diff_text, repo_root=repo_root, path_prefix=path_prefix)
    if not targets_by_rel:
        return 0, []

    abs_map = {os.path.realpath(str(repo_root / rel)): rel for rel in targets_by_rel}
    with tempfile.TemporaryDirectory() as td:
        out_file = Path(td) / "hits.json"
        env = os.environ.copy()
        env["NBX_LINE_WATCH_TARGETS"] = json.dumps(list(abs_map.keys()))
        env["NBX_LINE_WATCH_OUT"] = str(out_file)
        src_str = str(repo_root / "src")
        env["PYTHONPATH"] = f"{src_str}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str
        proc = subprocess.run(
            [python_exe or sys.executable, "-c", _LINE_WATCH_RUNNER, *pytest_args],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        hits_raw = json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else {}

    untested: List[str] = []
    for abs_path, rel_path in sorted(abs_map.items(), key=lambda kv: kv[1]):
        hit_set = set(hits_raw.get(abs_path, []))
        lines_text = (repo_root / rel_path).read_text(encoding="utf-8").splitlines()
        for ln in sorted(targets_by_rel[rel_path] - hit_set):
            snippet = lines_text[ln - 1].strip() if 1 <= ln <= len(lines_text) else ""
            untested.append(f"{rel_path}:{ln}: untested added line: {snippet}")
    return proc.returncode, untested


# ---------------------------------------------------------------------------
# Downward-only ratchet comparison (keyed by file::qualname::symbol + count)
# ---------------------------------------------------------------------------

def compare_against_baseline(now: Occurrences, base_section: Dict[str, dict]) -> Tuple[List[str], List[str]]:
    """Return (new_offenders, fixed_stale_entries). Never allows growth; insists on shrinking."""
    new_offenders: List[str] = []
    for sem_key, occs in sorted(now.items()):
        base_entry = base_section.get(sem_key)
        base_count = int(base_entry["count"]) if base_entry is not None else 0
        if len(occs) > base_count:
            rel_path = sem_key.split("::", 1)[0]
            for lineno, reason in occs:
                new_offenders.append(f"{rel_path}:{lineno}: {reason}")
    stale: List[str] = []
    for sem_key, entry in sorted(base_section.items()):
        old_count = int(entry["count"])
        cur_count = len(now.get(sem_key, []))
        if cur_count < old_count:
            stale.append(f"{sem_key} ({old_count} -> {cur_count}; fixed! run tools/lesson_guards.py --update)")
    return new_offenders, stale


def shrink_baseline_section(now: Occurrences, base_section: Dict[str, dict]) -> Dict[str, dict]:
    """Return a shrunk copy of `base_section` (only reduces counts or removes fixed entries)."""
    out: Dict[str, dict] = {}
    for sem_key, entry in base_section.items():
        cur_count = len(now.get(sem_key, []))
        if cur_count > 0:
            updated = dict(entry)
            updated["count"] = min(int(entry["count"]), cur_count)
            out[sem_key] = updated
    return out


def _git_diff_against_base(base_ref: str, repo_root: Path = REPO, path_filter: Optional[str] = None) -> Optional[str]:
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        return None
    cmd = ["git", "diff", "-U0", f"{base_ref}...HEAD"]
    if path_filter:
        cmd.extend(["--", path_filter])
    return subprocess.check_output(cmd, cwd=str(repo_root), text=True)


def run_pregate_guards(base_ref: str = "origin/main", repo_root: Path = REPO) -> Tuple[List[str], List[str]]:
    """Run all fast guards wired into `tools/brick_ratchet.py` (pre-gate before QA).

    Returns `(refusals, advisories)`:
      - `refusals`: exact guards that block `land` (exit 1).
      - `advisories`: non-blocking heuristic signals (twin divergence, or missing `base_ref` notice).
    """
    base = load_baseline()
    failures: List[str] = []
    advisories: List[str] = []
    failures.extend(f"[porte_perd_une_option] {f}" for f in check_flags_and_families())
    failures.extend(f"[chemin_voisin_oublie:unbound] {f}" for f in check_undefined_names())
    for label, now, sec in (
        ("chemin_voisin_oublie:import", check_internal_imports(), "internal_imports"),
        ("cle_absente_muette", check_container_gets(), "container_gets"),
        ("cle_absente_muette:swallowed_refusal", check_swallowed_contract_refusal(), "swallowed_contract_refusal"),
    ):
        new_off, stale = compare_against_baseline(now, base.get(sec, {}))
        failures.extend(f"[{label}] {f}" for f in new_off)
        failures.extend(f"[{label}:stale_baseline] {f}" for f in stale)
    diff_text = _git_diff_against_base(base_ref, repo_root=repo_root)
    if diff_text is None:
        advisories.append(f"AVIS jumeau: base {base_ref} introuvable, controle non joue")
    else:
        advisories.extend(
            f"AVIS jumeau: {f}"
            for f in check_twin_divergence_from_diff(diff_text, repo_root=repo_root)
        )
    return failures, advisories


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Automatic guards for recurring error families (#3934).")
    parser.add_argument("--check-flags", action="store_true", help="Family 1: FLAGS <-> config/families/*.yml")
    parser.add_argument("--check-neighbors", action="store_true", help="Family 2: undefined names + internal imports")
    parser.add_argument("--check-twins", action="store_true", help="Family 2 (advisory): changed functions without twin update")
    parser.add_argument("--check-container-gets", action="store_true", help="Family 3: .get on container dicts & swallowed ContractRefusal")
    parser.add_argument("--untested-diff", action="store_true", help="Family 5: added lines hit by 0 tests")
    parser.add_argument("--base", default="origin/main", help="Git base ref for diff-based guards")
    parser.add_argument("--update", action="store_true", help="Shrink baseline when existing offenders are fixed")
    parser.add_argument("pytest_args", nargs="*", help="Pytest arguments (after --) for --untested-diff")
    args = parser.parse_args(argv)

    run_all = not any((args.check_flags, args.check_neighbors, args.check_twins, args.check_container_gets, args.untested_diff))
    base = load_baseline()
    failures: List[str] = []
    advisories: List[str] = []

    if run_all or args.check_flags:
        failures.extend(f"[porte_perd_une_option] {f}" for f in check_flags_and_families())

    if run_all or args.check_neighbors:
        failures.extend(f"[chemin_voisin_oublie:unbound] {f}" for f in check_undefined_names())
        now_imp = check_internal_imports()
        new_imp, stale_imp = compare_against_baseline(now_imp, base.get("internal_imports", {}))
        failures.extend(f"[chemin_voisin_oublie:import] {f}" for f in new_imp)
        if not args.update:
            failures.extend(f"[chemin_voisin_oublie:stale_baseline] {f}" for f in stale_imp)
        elif not new_imp:
            base["internal_imports"] = shrink_baseline_section(now_imp, base.get("internal_imports", {}))

    if run_all or args.check_container_gets:
        now_gets = check_container_gets()
        new_gets, stale_gets = compare_against_baseline(now_gets, base.get("container_gets", {}))
        failures.extend(f"[cle_absente_muette] {f}" for f in new_gets)
        if not args.update:
            failures.extend(f"[cle_absente_muette:stale_baseline] {f}" for f in stale_gets)
        elif not new_gets:
            base["container_gets"] = shrink_baseline_section(now_gets, base.get("container_gets", {}))
        now_sw = check_swallowed_contract_refusal()
        new_sw, stale_sw = compare_against_baseline(now_sw, base.get("swallowed_contract_refusal", {}))
        failures.extend(f"[cle_absente_muette:swallowed_refusal] {f}" for f in new_sw)
        if not args.update:
            failures.extend(f"[cle_absente_muette:stale_baseline] {f}" for f in stale_sw)
        elif not new_sw:
            base["swallowed_contract_refusal"] = shrink_baseline_section(now_sw, base.get("swallowed_contract_refusal", {}))

    if run_all or args.check_twins:
        diff_text = _git_diff_against_base(args.base)
        if diff_text is None:
            if args.check_twins:
                failures.append(f"[chemin_voisin_oublie:twin] unknown git base ref {args.base!r}")
            else:
                advisories.append(f"AVIS jumeau: base {args.base} introuvable, controle non joue")
        else:
            advisories.extend(
                f"AVIS jumeau: {f}"
                for f in check_twin_divergence_from_diff(diff_text)
            )

    if args.untested_diff:
        diff_text = _git_diff_against_base(args.base, path_filter="src/neurobrix/")
        if diff_text is None:
            failures.append(f"[chemin_neuf_sans_essai] unknown git base ref {args.base!r}")
        else:
            rc, untested = find_untested_diff_lines(diff_text, args.pytest_args)
            if rc != 0:
                failures.append(f"[chemin_neuf_sans_essai] pytest exited with code {rc}")
            failures.extend(f"[chemin_neuf_sans_essai] {f}" for f in untested)

    for line in advisories:
        print(line)

    if args.update and not failures:
        save_baseline(base)
        print("lesson_guards baseline updated (downward only).")
        return 0

    if failures:
        for line in failures:
            print(line)
        return 1
    print("lesson_guards: all requested guards passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
