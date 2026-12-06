"""Every import of the Triton side outside the Triton branch, listed by an AST scan and held to its classification.

Red line R34: a PyTorch run (`--compiled`, `--sequential`) imports neither `nbxtensor` nor `neurobrix.triton`; the
library is an optional dependency. Code outside `src/neurobrix/triton/` may still import them, inside a function, when
only the Triton branch reaches that import. This tool lists every such import (a `from X import ...` or `import X` with
X under `nbxtensor` or `neurobrix.triton`, at any depth of a file of `src/neurobrix` outside `triton/`) and holds each
one to a row of the classification files, which say why a PyTorch run never reaches it:

  door           the import sits under a test of the branch this process runs (the mode, `branch_door`, the side):
                 `where` cites that test (file:line and its text);
  triton-caller  the function that holds the import is called by the Triton branch alone, or reads a value only the
                 Triton branch makes (an NBXTensor): `where` names the caller or the value;
  moved          the import left this place (to the Triton side, or replaced by the PyTorch branch's own twin):
                 `where` names where it went. A `moved` row's site is absent from the scan, or the scan refuses it.

A site is keyed by (path, function, module): its line moves with every edit, its function and module do not. A
function importing the same module twice is one key; the scan prints each line.

  python tools/r34_import_sites.py            the sites, one per line: path, line, function, module (TSV)
  python tools/r34_import_sites.py --check    exit 1 naming every site without a row, every row without a site
                                              (a `moved` row with a site still standing)

The classification files are `tools/r34_import_sites/*.tsv`, one per owner of a part of the tree; each line
`path<TAB>function<TAB>module<TAB>group<TAB>where`, `#` lines comments. The test
`tests/unit/nbxtensor_boundary/test_every_triton_import_outside_the_triton_branch_is_classified.py` runs `--check`.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "src" / "neurobrix"
ROWS = REPO / "tools" / "r34_import_sites"
ROOTS = ("nbxtensor", "neurobrix.triton")
GROUPS = ("door", "triton-caller", "moved")

Site = Tuple[str, int, str, str]          # path (under src/neurobrix), line, function ("<module>" at the top), module


def _is_triton_side(module: str) -> bool:
    return any(module == r or module.startswith(r + ".") for r in ROOTS)


def _imported(node: ast.AST) -> List[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        return [node.module]
    return []


def _walk(node: ast.AST, scope: List[str]) -> Iterator[Tuple[ast.AST, str]]:
    """Every node under `node` with the qualified name of the def/class holding it ("<module>" for none)."""
    for child in ast.iter_child_nodes(node):
        inner = scope + [child.name] if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else scope
        yield child, ".".join(inner) or "<module>"
        yield from _walk(child, inner)


def sites(engine: Path = ENGINE) -> List[Site]:
    """Every import of `nbxtensor` / `neurobrix.triton` in `engine` outside its `triton/` package, in file order."""
    found: List[Site] = []
    for p in sorted(engine.rglob("*.py")):
        rel = p.relative_to(engine)
        if rel.parts[0] == "triton":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node, scope in _walk(tree, []):
            found += [(rel.as_posix(), node.lineno, scope, m) for m in _imported(node) if _is_triton_side(m)]
    return sorted(found, key=lambda s: (s[0], s[1], s[3]))


def rows(folder: Path = ROWS) -> Dict[Tuple[str, str, str], Tuple[str, str, str]]:
    """{(path, function, module): (group, where, file:line of the row)} over every classification file; a malformed
    row, an unknown group or a key written twice is refused by name."""
    out: Dict[Tuple[str, str, str], Tuple[str, str, str]] = {}
    for f in sorted(folder.glob("*.tsv")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            at = f"{f.relative_to(REPO)}:{n}"
            if len(cols) != 5 or not all(c.strip() for c in cols):
                raise ValueError(f"{at}: a row is path, function, module, group, where (5 tab-separated columns)")
            path, func, module, group, where = (c.strip() for c in cols)
            if group not in GROUPS:
                raise ValueError(f"{at}: group {group!r} is not one of {GROUPS}")
            if (path, func, module) in out:
                raise ValueError(f"{at}: {path} {func} {module} is classified twice (also {out[(path, func, module)][2]})")
            out[(path, func, module)] = (group, where, at)
    return out


def check(found: List[Site], classified) -> List[str]:
    """What the classification lacks or holds wrong: a site with no row, a row whose site is gone (unless `moved`),
    a `moved` row whose site still stands."""
    keys = {(p, f, m) for p, _, f, m in found}
    problems = [f"UNCLASSIFIED {p}:{line} {f} imports {m}" for p, line, f, m in found if (p, f, m) not in classified]
    for key, (group, _, at) in sorted(classified.items()):
        if group == "moved" and key in keys:
            problems.append(f"STILL HERE {at}: {' '.join(key)} is classified moved and the scan still finds it")
        elif group != "moved" and key not in keys:
            problems.append(f"STALE {at}: {' '.join(key)} is classified {group} and the scan finds no such import")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--check", action="store_true", help="hold every site to its classification row")
    a = ap.parse_args(argv)
    found = sites()
    if not a.check:
        for s in found:
            print("\t".join(map(str, s)))
        return 0
    problems = check(found, rows())
    for p in problems:
        print(p)
    print(f"{len(found)} site(s), {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
