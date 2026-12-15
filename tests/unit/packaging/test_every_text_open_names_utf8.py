"""Every text file open/read_text/write_text in src/neurobrix names encoding= and avoids %Z timestamps.

Guards against Windows locale bugs (e.g. cp1252 vs UTF-8, issue #131) where text I/O without explicit
encoding or localized %Z timezone names fails on non-English locales.

Scope: scans shipped wheel code under `src/neurobrix/` only; `tools/` holds maintainer scripts not
packaged in the wheel and is intentionally out of scope.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = ROOT / "src" / "neurobrix"
CHAT_TEMPLATE_PATH = SRC_ROOT / "core" / "module" / "tokenizer" / "chat_template.py"

#: Non-filesystem receivers whose `.open(...)` method does not take a text encoding.
_NON_FS_OPEN_RECEIVERS = frozenset({
    "os",
    "wave",
    "tarfile",
    "webbrowser",
    "Image",
    "_PILImage",
})

#: ZipFile variable names allowed when `zipfile` is imported in the same module.
_ZIP_RECEIVERS = frozenset({"z", "zf", "zft", "self._zip"})


def _enclosing_functions(tree: ast.AST) -> Dict[ast.AST, ast.AST]:
    """Map each AST node to its nearest enclosing function/async-function node."""
    parents: Dict[ast.AST, ast.AST] = {}
    stack: List[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        if stack:
            parents[node] = stack[-1]
        is_fn = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if is_fn:
            stack.append(node)
        for child in ast.iter_child_nodes(node):
            _visit(child)
        if is_fn:
            stack.pop()

    _visit(tree)
    return parents


def _assigned_str_values(fn_node: Optional[ast.AST], var_name: str) -> Optional[Set[str]]:
    """Return all constant string values assigned to `var_name` inside `fn_node`, or None if non-constant."""
    if fn_node is None:
        return None
    values: Set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        values.add(node.value.value)
                    else:
                        return None
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == var_name:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                values.add(node.value.value)
            else:
                return None
    return values or None


def _is_binary_mode(call: ast.Call, fn_node: Optional[ast.AST]) -> bool:
    """Return True when an `open`/`io.open`/`os.fdopen`/`Path.open` call opens in binary mode.

    The positional mode is the second argument of `open(file, mode)`, `io.open(file, mode)` and
    `os.fdopen(fd, mode)`, and the FIRST of a path's own `p.open(mode)`: `shard_path.open("rb")` opens bytes."""
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    mode_node = kw.get("mode")
    func = call.func
    path_method = (isinstance(func, ast.Attribute) and func.attr == "open"
                   and ast.unparse(func.value) not in ("io", "os", "codecs"))
    mode_pos = 0 if path_method else 1
    if mode_node is None and len(call.args) > mode_pos:
        mode_node = call.args[mode_pos]
    if mode_node is None:
        return False
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return "b" in mode_node.value
    if isinstance(mode_node, ast.Name):
        vals = _assigned_str_values(fn_node, mode_node.id)
        return bool(vals) and all("b" in v for v in vals)
    return False


def _imports_module(tree: ast.Module, module_name: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == module_name for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == module_name:
            return True
    return False


def _is_non_filesystem_open(call: ast.Call, rel: Path, has_zipfile: bool) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr != "open":
        return False
    receiver = ast.unparse(func.value)
    if receiver in _NON_FS_OPEN_RECEIVERS:
        return True
    if has_zipfile and receiver in _ZIP_RECEIVERS:
        return True
    if rel == Path("pytorch/core/io/weight_loader.py") and receiver == "self" and not call.args and not call.keywords:
        return True
    if rel.parts[:1] == ("serving",) and receiver in ("self._door", "self._ops", "daemon._ops"):
        return True
    return False


def _is_distribution_read_text(call: ast.Call, rel: Path, has_metadata: bool) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr != "read_text":
        return False
    # importlib.metadata's Distribution.read_text(filename) reads a metadata file and takes no encoding: a receiver
    # that is a `distribution(...)` call is one wherever it is written (core/paths.py direct_url, c0be2fd50)
    if isinstance(func.value, ast.Call) and ast.unparse(func.value.func).split(".")[-1] == "distribution":
        return len(call.args) == 1 and not call.keywords
    return has_metadata and rel == Path("cli/update_check.py") and len(call.args) == 1 and not call.keywords


def _find_missing_encoding_calls() -> List[Tuple[str, int, str]]:
    violations: List[Tuple[str, int, str]] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_zipfile = _imports_module(tree, "zipfile")
        has_metadata = _imports_module(tree, "importlib.metadata")
        fn_map = _enclosing_functions(tree)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            check_mode = False
            if isinstance(func, ast.Name) and func.id == "open":
                check_mode = True
            elif isinstance(func, ast.Attribute) and func.attr == "open":
                receiver = ast.unparse(func.value)
                if receiver == "os":
                    continue
                if _is_non_filesystem_open(node, rel, has_zipfile):
                    continue
                check_mode = True
            elif isinstance(func, ast.Attribute) and func.attr == "fdopen":
                if ast.unparse(func.value) != "os":
                    continue
                check_mode = True
            elif isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
                if _is_distribution_read_text(node, rel, has_metadata):
                    continue
            else:
                continue

            if check_mode and _is_binary_mode(node, fn_map.get(node)):
                continue
            if not any(k.arg == "encoding" for k in node.keywords):
                violations.append((str(rel), node.lineno, ast.unparse(node)))
    return violations


def test_every_text_open_names_utf8():
    violations = _find_missing_encoding_calls()
    assert not violations, (
        f"{len(violations)} text I/O call(s) omit encoding=:\n"
        + "\n".join(f"  {p}:{ln}: {expr}" for p, ln, expr in violations[:40])
    )


def test_no_localized_timezone_format_outside_chat_template():
    violations: List[Tuple[str, int, str]] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if path == CHAT_TEMPLATE_PATH:
            continue
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_strftime = (
                (isinstance(func, ast.Attribute) and func.attr == "strftime")
                or (isinstance(func, ast.Name) and func.id == "strftime")
            )
            if not is_strftime:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "%Z" in sub.value:
                    violations.append((str(rel), node.lineno, ast.unparse(node)))
                    break
    assert not violations, (
        f"{len(violations)} timestamp format call(s) use localized %Z:\n"
        + "\n".join(f"  {p}:{ln}: {expr}" for p, ln, expr in violations)
    )
