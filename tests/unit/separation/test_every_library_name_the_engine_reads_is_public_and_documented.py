"""The engine calls the tensor library only through its public, documented API.

Every name the engine reads from `nbxtensor` - a `from nbxtensor... import name`, an `import nbxtensor...`, a
`branch_door.library("nbxtensor...", "name", ...)` read, or an attribute read on a name one of those binds
(`nt.memory.pin_host_buffer`, `Tensor.cat`) - in the engine's source and its tools, must be:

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

ROOT = Path(__file__).resolve().parents[3]
SCANNED = (ROOT / "src" / "neurobrix", ROOT / "tools")


def _library_call(node):
    """The (module, [names]) of a `<x>.library("nbxtensor...", "name", ...)` call, else None."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "library"
            and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
            and node.args[0].value.split(".")[0] == "nbxtensor"):
        return node.args[0].value, [a.value for a in node.args[1:] if isinstance(a, ast.Constant)
                                    and isinstance(a.value, str)]
    return None


def _bindings(tree):
    """{local name: (module, name or None)} of the names a file binds from the library: `import nbxtensor as nt`,
    `from nbxtensor.x import y as z`, `x = <door>.library("m", "y")`, `a, b = <door>.library("m", "a", "b")`. A name
    the file also binds to anything else is left out: its attribute reads are not certainly the library's."""
    bound, other = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "nbxtensor":
                    if a.asname:
                        bound[a.asname] = (a.name, None)
                    else:
                        bound["nbxtensor"] = ("nbxtensor", None)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            lib = (node.module or "").split(".")[0] == "nbxtensor"
            for a in node.names:
                (bound.__setitem__(a.asname or a.name, (node.module, a.name)) if lib
                 else other.add(a.asname or a.name))
        elif isinstance(node, ast.Assign):
            call = _library_call(node.value)
            targets = node.targets[0].elts if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) \
                else node.targets
            names = [x.id for x in targets if isinstance(x, ast.Name)]
            if call and len(names) == len(targets):
                module, members = call
                if not members:
                    bound.update({n: (module, None) for n in names})
                elif len(members) == len(names):
                    bound.update({n: (module, m) for n, m in zip(names, members)})
                continue
            for x in targets:
                other.update(n.id for n in ast.walk(x) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            other.add(node.name)
        elif isinstance(node, ast.arg):
            other.add(node.arg)
        elif isinstance(node, (ast.For, ast.comprehension, ast.With, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            for x in ([node.target] if hasattr(node, "target") else [i.optional_vars for i in node.items]):
                if x is not None:
                    other.update(n.id for n in ast.walk(x) if isinstance(n, ast.Name))
    return {k: v for k, v in bound.items() if k not in other}


def _library_reads():
    """{(module, name or None, attribute path): first "path:line" that reads it} over the engine's source and tools;
    the attribute path is () for an import or door read, ("cat",) for `Tensor.cat`, ("memory", "x") for `nt.memory.x`."""
    reads = {}

    def add(module, name, attrs, where):
        reads.setdefault((module, name, attrs), where)

    for root in SCANNED:
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(ROOT)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            bound = _bindings(tree)
            inner = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            for node in ast.walk(tree):
                where = f"{rel}:{getattr(node, 'lineno', 0)}"
                call = _library_call(node)
                if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "nbxtensor":
                    for alias in node.names:
                        add(node.module, alias.name, (), where)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == "nbxtensor":
                            add(alias.name, None, (), where)
                elif call:
                    for name in call[1] or [None]:
                        add(call[0], name, (), where)
                elif isinstance(node, ast.Attribute) and id(node) not in inner:
                    chain, base = [], node                # the outermost attribute of a chain: a.b.c read once
                    while isinstance(base, ast.Attribute):
                        chain.append(base.attr)
                        base = base.value
                    if isinstance(base, ast.Name) and base.id in bound:
                        module, name = bound[base.id]
                        add(module, name, tuple(reversed(chain)), where)
    return reads


READS = _library_reads()


def test_the_scan_reads_the_engine():
    assert len(READS) > 50, f"only {len(READS)} library reads found under {SCANNED}: the scan reads nothing"


def _documented(obj):
    """A module, class or routine carries a docstring; any other object (a constant, an instance) has none to carry."""
    return not (inspect.ismodule(obj) or inspect.isclass(obj) or inspect.isroutine(obj)) or bool(
        (inspect.getdoc(obj) or "").strip())


def _member(owner, owner_name, name):
    """(the member `name` of `owner`, its faults); the member is None when it cannot be read."""
    faults = []
    if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
        faults.append("private name")
    if not hasattr(owner, name):
        try:                                                # a submodule read by name
            obj = importlib.import_module(f"{owner_name}.{name}") if inspect.ismodule(owner) else None
        except ImportError:
            obj = None
        if obj is None:
            return None, faults + ["name not in the module" if inspect.ismodule(owner) else "no such attribute"]
    else:
        obj = getattr(owner, name)
    public = getattr(owner, "__all__", None) if inspect.ismodule(owner) else None
    is_submodule = inspect.ismodule(obj) and getattr(obj, "__name__", None) == f"{owner_name}.{name}"
    if public is not None and name not in public and not name.startswith("__") and not is_submodule:
        faults.append("not in the module's __all__")
    if not name.startswith("__") and not _documented(obj):
        faults.append("no docstring")
    return obj, faults


def _faults(module_name, name, attrs=()):
    faults = []
    if any(part.startswith("_") for part in module_name.split(".")):
        faults.append("private module path")
    try:
        obj = importlib.import_module(module_name)
    except ImportError as exc:
        return faults + [f"module does not import ({exc})"]
    owner_name = module_name
    if name is None and not attrs and not _documented(obj):
        faults.append("module has no docstring")
    for step in ((name,) if name else ()) + tuple(attrs):
        if not (inspect.ismodule(obj) or inspect.isclass(obj)):
            break                                           # an instance's attributes are not read here
        obj, more = _member(obj, owner_name, step)
        faults += more
        if obj is None:
            break
        owner_name = f"{owner_name}.{step}"
    return faults


def test_every_library_name_the_engine_reads_is_public_and_documented():
    pytest.importorskip("nbxtensor", reason="the contract is read against the installed library")
    bad = []
    for (module_name, name, attrs), where in sorted(READS.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2])):
        faults = _faults(module_name, name, attrs)
        if faults:
            dotted = ".".join(([name] if name else []) + list(attrs))
            bad.append(f"{module_name}{'.' + dotted if dotted else ''} ({where}): {', '.join(faults)}")
    assert not bad, (f"{len(bad)} library name(s) the engine reads are not public and documented: a library gap "
                     "(add the public door) or an engine fault (call the door that exists):\n  " + "\n  ".join(bad))


def test_member_allows_public_submodule_and_refuses_foreign_private_and_unexported():
    import types

    pkg = types.ModuleType("fake_pkg")
    pkg.__doc__ = "Fake package."
    pkg.__all__ = []

    pub_sub = types.ModuleType("fake_pkg.sub")
    pub_sub.__doc__ = "Public submodule."
    pub_sub.__all__ = ["exported"]
    pub_sub.exported = lambda: None
    pub_sub.exported.__doc__ = "Exported."
    pub_sub.hidden = lambda: None
    pub_sub.hidden.__doc__ = "Not in __all__."
    pkg.sub = pub_sub

    priv_sub = types.ModuleType("fake_pkg._priv")
    priv_sub.__doc__ = "Private submodule."
    pkg._priv = priv_sub

    foreign = types.ModuleType("other_pkg.mod")
    foreign.__doc__ = "Foreign module."
    pkg.foreign = foreign

    # 1. Public child submodule passes even when parent package declares __all__ = []
    sub_obj, faults = _member(pkg, "fake_pkg", "sub")
    assert sub_obj is pub_sub and not faults, faults

    # 2. Foreign module imported by the package (different __name__) is refused
    _, faults = _member(pkg, "fake_pkg", "foreign")
    assert "not in the module's __all__" in faults, faults

    # 3. Private child submodule is refused
    _, faults = _member(pkg, "fake_pkg", "_priv")
    assert "private name" in faults, faults

    # 4. Name absent from the public submodule's __all__ is still refused
    _, faults = _member(pub_sub, "fake_pkg.sub", "hidden")
    assert "not in the module's __all__" in faults, faults

    # 5. Name present in the public submodule's __all__ passes
    _, faults = _member(pub_sub, "fake_pkg.sub", "exported")
    assert not faults, faults
