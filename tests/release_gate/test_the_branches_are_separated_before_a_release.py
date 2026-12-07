"""Release gate: no release while the separation's step b scaffolding stands.

Step b of the separation splits every mixed module mechanically: the torch-bound code is copied verbatim into both
branches, reached from the common path through a door stub, and what the copies still do wrong is recorded, not fixed.
Six records hold that debt, and each is driven to zero by step c (SEP-c):
  (a) the brick ratchet's `sep_c_copy` section (tools/brick_ratchet.baseline.json): the copies' findings it accepts;
  (b) tests/unit/separation/sepc_copy_modules.json: the copies the guards mark xfail(strict) per guard;
  (c) the door stubs: a `forward(...)` of neurobrix.branch_door anywhere in src/neurobrix outside branch_door.py;
  (d) the door's library reads: a `library(...)` of neurobrix.branch_door outside branch_door.py (the function-local
      library reads of the common code, P3 of step b);
  (e) the PyTorch-only common files' marks: the common files and modules sepc_copy_modules.json's `census_shadow_common`
      key marks xfail(strict) on rule common and the common smoke (their module-level torch reads; only the PyTorch
      paths read them, after the engine choice: moving them into the PyTorch branch clears them);
  (f) the door bindings that replaced a function-local import: sepc_copy_modules.json's `door_bindings_of_local_imports`
      key (the slim scanner reads each as the function's body, as its import was).
This test is RED while any of them holds anything, with each count named. It is not part of the unit suite (it lives
outside tests/unit and carries no mark): the release workflow (.github/workflows/publish.yml) runs it before anything
is published.

Run: python -m pytest tests/release_gate
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "neurobrix"
DOOR = "neurobrix.branch_door"
CENSUS = "census_shadow_common"
LOCAL = "door_bindings_of_local_imports"


def sep_c_copy_entries() -> int:
    baseline = json.loads((REPO / "tools" / "brick_ratchet.baseline.json").read_text())
    return sum(len(v) for pkg in baseline.values() if isinstance(pkg, dict)
               for v in pkg.get("sep_c_copy", {}).values())


def _marks_data() -> dict:
    return json.loads((REPO / "tests" / "unit" / "separation" / "sepc_copy_modules.json").read_text())


def copy_modules_marked() -> int:
    return sum(len(g["items"]) for k, g in _marks_data().items() if isinstance(g, dict) and k not in (CENSUS, LOCAL))


def local_import_bindings() -> int:
    return len(_marks_data().get(LOCAL, {}).get("items", []))


def census_shadow_marks() -> int:
    census = _marks_data().get(CENSUS, {})
    return sum(len(census.get(guard, [])) for guard in ("rule_common", "import_smoke_common"))


def _door_calls(tree: ast.AST, package: str, member: str = "forward") -> int:
    """Calls of the door's `member`: imported by name (absolute or relative), or read off the door module."""
    names, doors = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - n.level + 1] + ([n.module] if n.module else []))
            if base == DOOR:
                names |= {a.asname or a.name for a in n.names if a.name == member}
            elif base == "neurobrix":
                doors |= {a.asname or a.name for a in n.names if a.name == "branch_door"}
        elif isinstance(n, ast.Import):
            doors |= {a.asname for a in n.names if a.name == DOOR and a.asname}
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        (isinstance(n.func, ast.Name) and n.func.id in names)
        or (isinstance(n.func, ast.Attribute) and n.func.attr == member and isinstance(n.func.value, ast.Name)
            and n.func.value.id in doors)))


def door_stubs(member: str = "forward") -> int:
    total = 0
    for p in sorted(SRC.rglob("*.py")):
        if "__pycache__" in p.parts or p == SRC / "branch_door.py":
            continue
        rel = p.relative_to(SRC.parent).with_suffix("").parts
        package = ".".join(rel if rel[-1] == "__init__" else rel[:-1]).removesuffix(".__init__")
        total += _door_calls(ast.parse(p.read_text(encoding="utf-8")), package, member)
    return total


def test_no_separation_scaffolding_is_left_at_a_release():
    counts = {"brick ratchet sep_c_copy entries": sep_c_copy_entries(),
              "copy modules marked in sepc_copy_modules.json": copy_modules_marked(),
              "door stubs (forward) outside branch_door.py": door_stubs(),
              "door library reads (library) outside branch_door.py": door_stubs("library"),
              "PyTorch-only common file marks in sepc_copy_modules.json": census_shadow_marks(),
              "door bindings of function-local imports in sepc_copy_modules.json": local_import_bindings()}
    assert not any(counts.values()), ("the separation's step b scaffolding still stands (SEP-c drives each to zero): "
                                      + "; ".join(f"{k}: {v}" for k, v in counts.items()))
