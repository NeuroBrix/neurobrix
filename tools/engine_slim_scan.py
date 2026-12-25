"""The engine's slimming scan: what the engine carries that it should not, now that it imports nbxtensor.

The rule: the engine imports nbxtensor and keeps only its own job - no duplication, no dead
function, no adaptation layer. This scan lists, in `src/neurobrix` (both branches), four kinds of finding:

  dead        a definition nothing in the repository refers to (tests are not proof of use): a module-level function or
              class, or a method, whose name appears in no other code as a name, an attribute, an imported name, a
              keyword or a string (a string reaches `getattr` and the registries), in no config or packaging file, and
              that no decorator registers;
  duplicate   a function whose normalised body (docstring dropped, its parameters and locals renamed in order of
              appearance) is the body of another function of the engine or of nbxtensor;
  wrapper     a function that only hands its parameters on to another callable, a class that only renames its base,
              a module-level alias of an imported name, a name the engine imports from nbxtensor for other modules to
              import from it (a re-export), and a parameter no call site ever passes (it is always its default);
  fact        engine code computing a fact nbxtensor exposes: a definition carrying the name of a public nbxtensor fact
              function (or one of its synonyms, `SYNONYMS`) AND computing it, and a literal table of dtype sizes.
              Ruling 07/12: same name and same body, or a declared equivalence; an equal name alone is a collision.
              The same body is the engine definition's normalised body (`fact_body_key`: `body_key`'s canonical form
              with no MIN_DUPLICATE_NODES floor, a one-line fact recomputed identically still counts) equal to the
              library function's; a recomputation written differently counts when the pair is declared in
              `DECLARED_FACT_EQUIVALENTS` (`_recomputes_the_fact`); every exception below still applies. A name the library
              itself gives to public functions of more than one of its modules (`read`: backend/device_facts.py,
              backend/device_files.py, ops/certified_index.py) names no one fact, only a verb: it is matched from
              an engine module of the same role only, one whose stem is the stem of the fact's module (an engine
              `device_facts.py` defining `read`), never by the bare name alone (`AMBIGUOUS FACT NAMES`, below);
              R34 TORCH READER: a module under `pytorch/` that imports torch and never nbxtensor computes its facts
              from torch, because the PyTorch branch never reaches the library (red line R34): its definitions are the
              facts' torch twins, not findings (`_torch_branch_reader`);
              R34 TWIN, the one reading of `duplicate` and `fact` for the PyTorch branch: a definition in a module under
              `pytorch/` that imports no nbxtensor, whose body ONLY library definitions also hold (or whose name matches
              a library fact of `facts[lib]`), is the branch's own copy of a library rule (the one cure the rule asks,
              importing the library's, is the one R34 forbids: `pytorch/prism/hardware_facts._value` beside the
              library's `device_files._at`, the PyTorch tiling table beside `nbxtensor.ops.tiling_sizes`,
              `pytorch/kv_session.chunk_rows` beside `nbxtensor.memory.kv_session`) when a test under `tests/` imports
              both the module and each library module it copies, the drift test holding them equal (`_r34_twin` /
              `_r34_twin_modules`). Without that test, beside an nbxtensor import, outside `pytorch/`, or equal to
              another engine body, it stays a finding;
and, beside them, `pending`: a CALLER PENDING marker the stale rule no longer holds (CALLER PENDING, below).

Two readings keep a definition the code uses through no name of the scanned code out of the findings (ruling on #125,
06/12; each proven red-first in tests/unit/nbxtensor_boundary/):
  CAUGHT BY TYPE: a class that only renames its base is no wrapper when an `except` clause of the scanned code (tests
              excluded) names it, alone or in a tuple, bare or as an attribute (`_Refs.caught`): a named refusal
              its catcher tells from every other failure of the base (`except Zero3GrantRefused` turns one candidate
              down; `except RuntimeError` would turn down every failure). A rename nothing catches stays a finding;
  STANDARD-LIBRARY PROTOCOL: a method overriding one that a standard-library base of its class defines (the base
              resolved through its file's imports, `io.RawIOBase` or `from io import RawIOBase`) is not dead: the
              standard library calls it through that base's contract, from code outside the scanned roots
              (`RemoteZipReader(io.RawIOBase).seekable`, read by `zipfile`). A method no such base defines, or one
              of a class whose base is not the standard library's, keeps the dead rule (`_overrides_stdlib`).

Every finding ends deleted, or stays with its reason in one sentence: the engine's list of them is
`tools/engine_slim_list.tsv` (kind, path, symbol, why it stays), whose header records the nbxtensor release it was scanned
against, the engine's code-line count and the number of findings. The findings count can only go down
(`tests/unit/nbxtensor_boundary/test_the_engine_only_slims.py`); the code-line count is a measure, never a refusal
(ruling 17/11 16:11). The list is the output of `--write-list`, which keeps every reason already written and refuses
to write a findings count above its header. The library read is the INSTALLED package
(the release `pyproject.toml` pins), never a copy inside this repository.

THE TWO BRANCHES (RED_LINES.md lines 16-22): a doubled brick lives at `src/neurobrix/pytorch/<brick>/` and
`src/neurobrix/triton/<brick>/`. The scan reads that layout by PATH and NAME only, never from a maintained list:
  * a TWIN: a definition in `triton/<brick>/<rel>.py` is the twin of the definition of the same qualified name in
    `pytorch/<brick>/<rel>.py`, or, where the PyTorch side keeps that brick deeper, in `pytorch/core/<brick>/<rel>.py`
    or `pytorch/core/module/<brick>/<rel>.py` (cfg, flow, scheduler). A twin is not a duplicate of its original, a reference from the other side of its
    brick does not keep a definition alive, and a twin's finding that its original carries too (same kind, same symbol,
    the side's name in an import read as `pytorch`) is the original's finding: it is folded into it, never counted
    twice. A twin finding its original lacks is its own finding;
  * the BRANCH DOOR: `branch_door.names("<brick>", "<sub>", "<m>", ...)` names the members `<m>` of
    `neurobrix.pytorch.<brick>[.<sub>]` AND of `neurobrix.triton.<brick>[.<sub>]` (only string literals written at
    the call; a package's member followed to the submodule its `__init__` imports it from): a member named through
    the door is alive on both sides.
`scan(..., twin_aware=False)` is the raw scan (twins counted separately, the door ignored): `--counts` prints both.

CALLER PENDING (ruling 24/11 11:24). A definition written one hand-in before its caller is declared IN THE CODE, by
one comment on the line(s) directly above its `def`/`class` (above its decorators, if any), never in the list:

    # CALLER PENDING: <the card id whose hand-in brings its caller> <YYYY-MM-DD>

e.g. `# CALLER PENDING: 1365 2026-11-24`. The card id is digits (the harness's card ids), never all zeros (0000 is a
placeholder); any other `# CALLER PENDING` comment is refused by name. A comment is not code: it is no reference
(the definition stays dead to every other rule) and no code line (the measure is unchanged). A marked definition with
no caller is PENDING, not dead: not a finding, not counted. `--write-list` writes every pending entry (path, symbol,
the hand-in, the date; a twin folded into its original's entry as findings are) into the list's one section
`## CALLER PENDING`, below the findings; the test holds that section to the markers of the code. The section is
EMPTY at the release gate: `--release` exits non-zero while one entry stands.
THE STALE RULE: a pending entry stops being pending, and is a finding of kind `pending` (counted, so the suite turns
red until the marker goes), when
  * its definition HAS a caller (some other code refers to it: the hand-in that brings the caller has landed, the
    marker is left behind), or
  * its FIRST date is more than PENDING_DAYS days before the scan's day (the named hand-in did not bring the caller
    in time: land the caller, or delete the definition), or
  * its marker's date differs from the date the list's CALLER PENDING section recorded for it (a marker is never
    re-dated). The list's section is the record of each entry's first date: `--write-list` writes an entry's date
    once, from the code's marker, and from then on keeps the date it recorded; the scan reads the marker against it.
The first is exact (the scan's own reference rule decides it); the second bounds a promise no caller kept, with a
date the code states and the list keeps, never a git history the tool would have to interpret.

CALL SITES, MODULE-AWARE. The parameter rule of `wrapper` reads the call sites of a MODULE-LEVEL function `f` of
module M as module plus name (`_calls_module`): a bare `f(...)` counts; an attribute call counts only when its receiver
resolves to M through the calling file's imports (`m.f(...)`, `pkg.m.f(...)`), or is the calling module itself
(`sys.modules[__name__].f(...)`, or a name assigned it); a name the calling module imports back from M
(`from M import f`) and reads off itself is M's `f`. `self.f(...)` or `obj.f(...)` of another class never keeps a
parameter of M's `f` alive: a coincidence of names hid `mark(sync)` behind tools/container_judge.py's own `self.mark`.
A method's (or a nested function's) call sites are still read by name: its receiver is an object, not a module.
A function HANDED ON AS A VALUE (an argument of a call, read as its call sites are: module-aware for a module-level
function) is called by its callee under the callee's own parameter name (`fuse(..., fuse_one_fn=_fuse_one)`, then
`fuse_one_fn(..., choice_plan=plan)`): its call sites are not all readable, so the parameter rule asks nothing of it.

    python tools/engine_slim_scan.py            # the findings, one per line: kind, path, symbol, detail
    python tools/engine_slim_scan.py --lines    # the engine's code-line count
    python tools/engine_slim_scan.py --counts   # findings and code lines both ways: raw, and twin/door-aware
    python tools/engine_slim_scan.py --write-list   # rewrite tools/engine_slim_list.tsv (refused if the findings rose)
    python tools/engine_slim_scan.py --release  # the release gate: non-zero while a CALLER PENDING entry stands

Standard library only (ast). A scan, not a proof: its rules are syntactic, so a finding is a question a person answers
(delete it, or write why it stays) - never deleted on the scan's word alone.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import functools
import hashlib
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "src" / "neurobrix"
LIBRARY = Path(importlib.util.find_spec("nbxtensor").origin).resolve().parent    # the installed library
#: the engine's own list of its findings, each with why it stays (its header: the findings count, which only goes
#: down, and the code-line count, a measure)
LIST = Path(__file__).with_name("engine_slim_list.tsv")
#: the code whose references prove a definition is used (tests excluded, by the order); the library's own code (the
#: installed package, read beside these roots) counts: a library that calls an engine definition back is a use the scan
#: must not call dead
#: and the benchmark harness outside the library (benchmarks/) is a reader: 81641a40 deleted classification.is_triton_op,
#: which only the harness called, before benchmarks/ was a root
USAGE_ROOTS = ("src", "tools", "benchmarks")
#: the receiver by which a module names itself (`_module_bindings`)
_SELF_MODULE = "sys.modules[__name__]"
#: non-Python files a name is reached from (entry points, registries written as data)
DATA_GLOBS = ("pyproject.toml", "src/**/*.yml", "src/**/*.yaml", "src/**/*.json", "src/**/*.toml")
#: a duplicate body shorter than this many AST nodes is a coincidence of idiom, not a duplicated function
#: (`return self._x`, `raise NotImplementedError`): the smallest body the scan compares
MIN_DUPLICATE_NODES = 25
#: the library's fact modules: every public function there names a fact the engine must read, not recompute
#: memory/guarded.py is NOT here: guarded() and place() are OPERATIONS of the element-wise proof (a buffer ending at an
#: unmapped guard, a placement before it), not facts; an engine helper that shares the name is no finding (qa 1326-1).
#: A memory module is named here when it holds facts; a new one is added by name, never swept in by its package.
_MEMORY_FACTS = (
    "memory/__init__.py",
    "memory/allocator.py",
    "memory/arena.py",
    "memory/block_upload.py",
    "memory/chunk_rule.py",
    "memory/deferred_frees.py",
    "memory/device_memory.py",
    "memory/device_transfer.py",
    "memory/expert_slots.py",
    "memory/fixed_state.py",
    "memory/host_spill.py",
    "memory/kv_host_pages.py",
    "memory/kv_host_tier.py",
    "memory/kv_session.py",
    "memory/layout.py",
    "memory/memory_pool.py",
    "memory/metal.py",
    "memory/oom_advice.py",
    "memory/paged_kv.py",
    "memory/pages.py",
    "memory/pointer_tables.py",
    "memory/pool.py",
    "memory/shadow.py",
    "memory/slab.py",
    "memory/slot_stores.py",
    "memory/step_stabilizer.py",
    "memory/to_device_census.py",
    "memory/trace_replay.py",
    "memory/vmm.py")
FACT_MODULES = ("dtype", "shape") + _MEMORY_FACTS + ("backend/device_facts.py", "ops/_cost.py")
#: DECLARED FACT EQUIVALENTS (ruling 07/12): {(engine path relative to the repository, engine qualname or name): the
#: library "module.function" it computes}. An entry is a recomputation of a library fact WRITTEN DIFFERENTLY (its
#: normalised body is not the library's) that must still count as a `fact` finding; a body equal to the library's
#: needs no entry. Each entry is added with the reason it computes that fact, never to silence a finding.
DECLARED_FACT_EQUIVALENTS: Dict[Tuple[str, str], str] = {}
#: other names under which the engine has written a library fact (read in the engine before this scan, 2026-10-29)
SYNONYMS = {
    "element_size": "itemsize", "bytes_per_element": "itemsize", "dtype_bytes": "itemsize", "dtype_nbytes": "itemsize",
    "num_elements": "numel", "prod_shape": "numel", "shape_numel": "numel",
    "strides_of": "contiguous_strides", "row_major_strides": "contiguous_strides", "default_strides": "contiguous_strides",
    "broadcast_shape": "broadcast_shapes", "broadcasted_shape": "broadcast_shapes",
    "wider_dtype": "binary_result", "promote_dtypes": "binary_result", "result_dtype": "binary_result",
    "result_type": "binary_result",
}
#: dtype names a literal size table is recognised by
DTYPE_NAMES = {"float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "bool",
               "fp16", "fp32", "fp64", "bf16", "half", "float", "double", "complex64", "complex128"}

Finding = Tuple[str, str, str, str]          # (kind, path relative to the repository, symbol, detail)
#: a CALLER PENDING marker: one comment directly above a definition (the module docstring)
PENDING_PREFIX = re.compile(r"^\s*#\s*CALLER PENDING\b")
#: its one valid form: a card id (digits, never all zeros: 0000 is a placeholder) and a day
PENDING_MARKER = re.compile(r"^\s*#\s*CALLER PENDING:\s*(?P<card>[0-9]+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s*$")
#: the days a CALLER PENDING marker holds after its date; past them the entry is a finding (the stale rule)
PENDING_DAYS = 14
#: the list's one section of pending entries, written by --write-list below the findings
PENDING_SECTION = "## CALLER PENDING"


# ─────────────────────────────── reading the code ───────────────────────────────

def _py_files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _rel(p: Path, repo: Path = REPO, library: Path = LIBRARY) -> str:
    """A path of the repository, relative to it; a file of the library, as `nbxtensor/...` (its package's path)."""
    return str(p.relative_to(library.parent) if p.is_relative_to(library) else p.relative_to(repo))


class ScanRefused(RuntimeError):
    """A file the scan must read and cannot (named): a file skipped would read as 'nothing found'."""


def installed_library(repo: Path = REPO, library: Path = LIBRARY) -> Path:
    """The library package the scan reads: the installed release, refused when it resolves inside the repository."""
    if library.is_relative_to(repo):
        raise ScanRefused(f"nbxtensor resolves to {library}, inside this repository: the scan reads the installed "
                          f"release only; install the version pyproject.toml pins and take that path off PYTHONPATH")
    return library


def library_version(library: Path = LIBRARY) -> str:
    """The `__version__` the installed package declares, read from its source (the scan imports nothing of it)."""
    for n in ast.parse((library / "__init__.py").read_text()).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets):
            return str(ast.literal_eval(n.value))
    raise ScanRefused(f"{library / '__init__.py'} declares no __version__: the list records the release it was "
                      f"scanned against")


def _load_library_pin():
    spec = importlib.util.spec_from_file_location("library_pin", Path(__file__).with_name("library_pin.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: the ONE reading of the engine's nbxtensor pin and of the imported library's commit (tools/library_pin.py)
LIBRARY_PIN = _load_library_pin()


def library_stamp(library: Path = LIBRARY, repo: Path = REPO) -> str:
    """What the list records it was scanned against, in the form `repo`'s pyproject.toml pins the library
    (tools/library_pin.py): at a release (`nbxtensor>=X.Y.Z`) the RELEASE the installed package declares, whatever
    commit it was built from; between releases (a commit pin) the imported library's commit when it states one (a
    checkout, a git install), else its released version. A repository with no pyproject.toml pins nothing: the
    released version."""
    pyproject = repo / "pyproject.toml"
    pin = LIBRARY_PIN.pin_of(tomllib.loads(pyproject.read_text())["project"]["dependencies"]) \
        if pyproject.is_file() else None
    if pin is None or pin.release is not None:
        return library_version(library)
    return (LIBRARY_PIN.installed_commit() if library == LIBRARY else None) or library_version(library)


def read_list(path: Path = LIST) -> Tuple[Dict[str, str], Dict[Tuple[str, str, str], str]]:
    """({header name: value}, {(kind, path, symbol): why it stays}) of the engine's list."""
    head, rows = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("# ") and ": " in line and " " not in line[2:].split(": ", 1)[0]:
            k, v = line[2:].split(": ", 1)
            head[k] = v
        elif line.strip() and not line.startswith("#") and not line.startswith("kind\t") \
                and not line.startswith("pending\t"):
            kind, rel, symbol, why = (line.split("\t") + [""])[:4]
            rows[(kind, rel, symbol)] = why
    return head, rows


def read_pending(path: Path = LIST) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """{(path, symbol): (the card that brings its caller, the FIRST date the list recorded)} of the list's CALLER
    PENDING section ({} when there is no list)."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith("pending\t"):
            _, rel, symbol, handin, date = (line.split("\t") + ["", ""])[:5]
            out[(rel, symbol)] = (handin, date)
    return out


def write_list(repo: Path = REPO, library: Path = LIBRARY, path: Path = LIST,
               today: Optional[datetime.date] = None) -> int:
    """Rewrite the list from a fresh scan, every reason already written kept; refused if the findings rose over its
    header (the code-line count is written as a measure, never refused). The CALLER PENDING section is written from
    the code's markers (`pending`), on the day `today` (default: the day of the scan)."""
    library = installed_library(repo, library)
    recorded = read_pending(path)
    scanned = {(k, p, s) for k, p, s, _ in scan(repo, library, today=today, recorded=recorded)}
    head, why = read_list(path) if path.exists() else ({}, {})
    found = sorted(scanned)
    lines = engine_lines(repo)
    if "findings" in head and len(found) > int(head["findings"]):
        raise ScanRefused(f"{path.name}: findings rose from {head['findings']} to {len(found)}; the engine only slims: "
                          f"delete what was added, never raise the list")
    out = ["# The engine's slimming findings (tools/engine_slim_scan.py --write-list): kind, path, symbol, why it stays.",
           "# A new finding is written into the engine: delete it, or move it into nbxtensor. Rule (ruling 17/11 16:11):",
           "# the findings count, and the scatter count of scatter_list.tsv, only go down; engine_lines is a measure:",
           "# the test prints the current count against it and never fails on it.",
           f"# nbxtensor: {library_stamp(library, repo)}", f"# engine_lines: {lines}", f"# findings: {len(found)}",
           "kind\tpath\tsymbol\twhy it stays"]
    out += ["\t".join((k, p, s, why.get((k, p, s), ""))) for k, p, s in found]
    out += [f"{PENDING_SECTION}: a definition whose caller a named hand-in brings (written from the code's markers,",
            "## never by hand; not a finding; EMPTY at the release gate: --release). pending, path, symbol, hand-in, date"]
    out += ["\t".join(("pending", p, s, h, d))
            for (p, s), (h, d) in sorted(pending(repo, library, today, recorded=recorded).items())]
    path.write_text("\n".join(out) + "\n")
    return len(found)


def pending_marker(lines: List[str], node, where: str = "?") -> Optional[Tuple[str, str]]:
    """(card id, date) of the CALLER PENDING comment directly above `node` (above its decorators), else None: the
    comment block that ends on the line before the definition is read, upward, to its first non-comment line. A
    CALLER PENDING comment not of the form `# CALLER PENDING: <card id: digits> <YYYY-MM-DD>`, or whose card id is
    all zeros (a placeholder), is refused by name."""
    i = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 2
    while i >= 0 and lines[i].lstrip().startswith("#"):
        if PENDING_PREFIX.match(lines[i]):
            m = PENDING_MARKER.match(lines[i])
            if m is None or not m["card"].strip("0"):
                raise ScanRefused(f"{where}:{i + 1}: {lines[i].strip()!r} is not a CALLER PENDING marker: write "
                                  f"`# CALLER PENDING: <card id> <YYYY-MM-DD>`, the card id in digits and not a "
                                  f"placeholder (0000)")
            return m["card"], m["date"]
        i -= 1
    return None


def _definitions(t: ast.Module):
    """The definitions the dead rule reads: (node, owning class or None) - module-level ones and methods."""
    defs = [(n, None) for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for c in [n for n in t.body if isinstance(n, ast.ClassDef)]:
        defs += [(m, c) for m in c.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return defs


def pending(repo: Path = REPO, library: Path = LIBRARY, today: Optional[datetime.date] = None,
            twin_aware: bool = True, recorded: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None
            ) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """{(path, symbol): (hand-in, date)} of the definitions that are CALLER PENDING today: marked, no caller, inside
    PENDING_DAYS of their date (a marker past the stale rule is a finding of `scan`, not an entry here). A twin entry
    its original carries too is folded into the original's, as findings are."""
    out: Dict[Tuple[str, str], Tuple[str, str]] = {}
    scan(repo, library, twin_aware, today, out, recorded)
    if not twin_aware:
        return out
    twins = Twins(repo / "src" / "neurobrix")
    folded = {}
    for (rel, symbol), entry in out.items():
        orig = twins.original_of(repo / rel)
        if orig is None or (_rel(orig, repo, library), symbol) not in out:
            folded[(rel, symbol)] = entry
    return folded


def _parse(p: Path) -> ast.Module:
    try:
        return ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    except (SyntaxError, UnicodeDecodeError) as e:
        raise ScanRefused(f"{p}: not readable as Python ({type(e).__name__}: {e}) - the scan reads every file of its "
                          f"roots, a skipped one would hide its findings") from None


def _module_name(p: Path, repo: Path = REPO, library: Path = LIBRARY) -> str:
    """`src/neurobrix/core/x.py` -> `neurobrix.core.x` (a package's `__init__` is the package)."""
    for root in (repo / "src", library.parent):
        if p.is_relative_to(root):
            parts = list(p.relative_to(root).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            return ".".join(parts)
    return _rel(p, repo, library)


def engine_lines(repo: Path = REPO) -> int:
    """The engine's CODE lines under src/neurobrix - no docstring, comment-only or blank line: the brick ratchet's own
    count (`tools/brick_ratchet.code_lines`), one definition for both ratchets, so cutting a catch-all into named
    pieces with their one-sentence docstrings, or writing a reason in a comment, never reads as growth."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("brick_ratchet", Path(__file__).with_name("brick_ratchet.py"))
    bricks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bricks)
    return sum(len(bricks.code_lines(p.read_text(encoding="utf-8"))) for p in _py_files(repo / "src" / "neurobrix"))


def engine_lines_twin_aware(repo: Path = REPO) -> Tuple[int, List[Tuple[str, int, int]]]:
    """(the engine's code lines with every twin file counted only for what it holds past its original's lines, the
    twin files that grew past their original: [(twin path, original's lines, twin's lines)]). The raw count is
    `engine_lines`: the two differ by what the twins repeat of their originals."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("brick_ratchet", Path(__file__).with_name("brick_ratchet.py"))
    bricks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bricks)
    engine = repo / "src" / "neurobrix"
    twins = Twins(engine)
    count = lambda q: len(bricks.code_lines(q.read_text(encoding="utf-8")))
    total, grew = 0, []
    for p in _py_files(engine):
        orig = twins.original_of(p)
        if orig is None:
            total += count(p)
            continue
        n, base = count(p), count(orig)
        total += max(0, n - base)
        if n > base:
            grew.append((_rel(p, repo), base, n))
    return total, grew


# ─────────────────────────────── the two branches ───────────────────────────────

#: the two branches of the engine, each a directory of src/neurobrix holding its side of every doubled brick
SIDES = ("pytorch", "triton")
#: where the PyTorch side keeps a doubled brick that the Triton side keeps at `triton/<brick>/`, the shallowest first
ORIGINAL_ROOTS = ("pytorch", "pytorch/core", "pytorch/core/module")


class Twins:
    """The engine's doubled bricks, read from its tree by path: a brick is doubled when a directory of the same name
    stands under `triton/` and under `pytorch/`, `pytorch/core/` or `pytorch/core/module/` (`ORIGINAL_ROOTS`); a file
    `triton/<brick>/<rel>` is the twin of `<that root>/<brick>/<rel>` when that file exists, the first root that holds
    it. No list: the layout is the relation."""

    def __init__(self, engine: Path, enabled: bool = True):
        self.engine = engine
        #: (the PyTorch directory, the Triton directory) of each doubled brick, the first root first. Disabled (the raw
        #: scan): no brick is doubled, no file is a twin
        self.bricks: List[Tuple[Path, Path]] = []
        triton = engine / "triton"
        if enabled and triton.is_dir():
            for root in (engine / r for r in ORIGINAL_ROOTS):
                self.bricks += [(d, triton / d.name) for d in (sorted(root.iterdir()) if root.is_dir() else ())
                                if d.is_dir() and d.name != "__pycache__" and (triton / d.name).is_dir()]

    def other_side(self, p: Path) -> List[Path]:
        """The directories of the other side of `p`'s brick (none outside a doubled brick)."""
        return [b for pair in self.bricks for a, b in (pair, pair[::-1]) if p.is_relative_to(a)]

    def original_of(self, p: Path) -> Optional[Path]:
        """For a file of a brick's Triton side, the PyTorch file it twins (same brick, same relative path), when it
        exists; else None."""
        return next((o for pytorch, triton in self.bricks if p.is_relative_to(triton)
                     for o in [pytorch / p.relative_to(triton)] if o.is_file()), None)

    def twin_pair(self, p: Path, q: Path) -> bool:
        """`p` and `q` are a twin and its original, in either order."""
        return self.original_of(p) == q or self.original_of(q) == p


#: the receiver text a door call is recognised by (`_branch_door.names`, `branch_door.module`,
#: `importlib.import_module("neurobrix.branch_door").module`)
DOOR = "branch_door"


def door_references(tree: ast.AST) -> Set[Tuple[str, str]]:
    """Every (module, member) a branch-door call names, on BOTH sides: `names(brick, sub, *members)` gives
    (`neurobrix.<side>.<brick>[.<sub>]`, member) for each member; `module(brick, sub)` gives (that module, "").
    Only string literals written at the call are read: a name computed at run time is not resolved."""
    out: Set[Tuple[str, str]] = set()
    for c in ast.walk(tree):
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in ("names", "module")
                and DOOR in ast.unparse(c.func.value)):
            continue
        args = list(c.args)
        if any(isinstance(a, ast.Starred) for a in args):
            continue
        kw = {k.arg: k.value for k in c.keywords if k.arg}
        brick = args[0] if args else kw.get("brick")
        sub = args[1] if len(args) > 1 else kw.get("sub")
        lit = lambda n: n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None
        if lit(brick) is None or (sub is not None and lit(sub) is None):
            continue
        members = [lit(a) for a in args[2:]] if c.func.attr == "names" else [""]
        for side in SIDES:
            mod = f"neurobrix.{side}.{lit(brick)}" + (f".{lit(sub)}" if sub is not None and lit(sub) else "")
            out.update((mod, m) for m in members if m is not None)
    return out


def _package_reexports(trees: Dict[Path, ast.Module], repo: Path, library: Path) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """{(package, exported name): (module it is imported from, its name there)} of the engine's `__init__` files: a
    member a door names on a package is followed to the submodule that defines it."""
    out = {}
    for p, t in trees.items():
        if p.name != "__init__.py":
            continue
        pkg = _module_name(p, repo, library)
        for n in t.body:
            if not isinstance(n, ast.ImportFrom):
                continue
            base = pkg.split(".")[: len(pkg.split(".")) - (n.level - 1)] if n.level else []
            src = ".".join(base + ([n.module] if n.module else [])) if n.level else (n.module or "")
            for a in n.names:
                out[(pkg, a.asname or a.name)] = (src, a.name)
    return out


def _twin_symbol(symbol: str) -> str:
    """A finding's symbol read on the PyTorch side: an import of `neurobrix.triton.<x>` names `neurobrix.pytorch.<x>`
    (a twin imports its own side where its original imports the other)."""
    return symbol.replace("neurobrix.triton.", "neurobrix.pytorch.")


class _Refs(ast.NodeVisitor):
    """Every name a module refers to: identifiers, attributes, imported names, keyword names, string constants."""

    def __init__(self):
        self.names: Set[str] = set()
        self.calls: Dict[str, List[ast.Call]] = defaultdict(list)
        #: name -> the expressions that hand a definition of that name on AS A VALUE (an argument of a call,
        #: `fuse(..., fuse_one_fn=_fuse_one)`): the callee calls it under its own parameter's name
        self.handed: Dict[str, List[ast.expr]] = defaultdict(list)
        #: the class names an `except` clause catches by type (CAUGHT BY TYPE, the module docstring)
        self.caught: Set[str] = set()

    def visit_ExceptHandler(self, n):
        for e in (n.type.elts if isinstance(n.type, ast.Tuple) else [n.type] if n.type is not None else []):
            if isinstance(e, (ast.Name, ast.Attribute)):
                self.caught.add(e.id if isinstance(e, ast.Name) else e.attr)
        self.generic_visit(n)

    def visit_Name(self, n):
        self.names.add(n.id)

    def visit_Attribute(self, n):
        self.names.add(n.attr)
        self.generic_visit(n)

    def visit_alias(self, n):
        self.names.add(n.name.split(".")[-1])
        if n.asname:
            self.names.add(n.asname)

    def visit_keyword(self, n):
        if n.arg:
            self.names.add(n.arg)
        self.generic_visit(n)

    def visit_Constant(self, n):
        if isinstance(n.value, str):
            self.names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", n.value))

    def visit_Call(self, n):
        f = n.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name:
            self.calls[name].append(n)
        for v in list(n.args) + [k.value for k in n.keywords]:
            v = v.value if isinstance(v, ast.Starred) else v
            if isinstance(v, (ast.Name, ast.Attribute)):
                self.handed[v.id if isinstance(v, ast.Name) else v.attr].append(v)
        self.generic_visit(n)


def _definition_refs(tree: ast.Module) -> Dict[int, Set[str]]:
    """Per definition node (by id), the names its own body refers to - a definition that only names itself (a recursive
    call) is not used by that."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            r = _Refs()
            for child in node.body:
                r.visit(child)
            out[id(node)] = r.names
    return out


# ─────────────────────────────── the four kinds ───────────────────────────────

def _docstring_dropped(body: List[ast.stmt]) -> List[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


class _Canon(ast.NodeTransformer):
    """Parameters and locals renamed in order of appearance; positions dropped (ast.dump without attributes)."""

    def __init__(self, params: Iterable[str]):
        self.map: Dict[str, str] = {}
        for p in params:
            self._name(p)

    def _name(self, s: str) -> str:
        if s not in self.map:
            self.map[s] = f"v{len(self.map)}"
        return self.map[s]

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Store) or n.id in self.map:
            return ast.copy_location(ast.Name(id=self._name(n.id), ctx=n.ctx), n)
        return n

    def visit_arg(self, n):
        n.arg = self._name(n.arg)
        return n


def _params(fn) -> List[str]:
    a = fn.args
    return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs] + \
           ([a.vararg.arg] if a.vararg else []) + ([a.kwarg.arg] if a.kwarg else [])


def _canonical_body(fn) -> Optional[ast.Module]:
    """`fn`'s body, docstring dropped, parameters and locals renamed in order of appearance; None when empty."""
    body = _docstring_dropped(fn.body)
    if not body:
        return None
    mod = ast.Module(body=[ast.parse(ast.unparse(s)).body[0] for s in body], type_ignores=[])
    return _Canon(_params(fn)).visit(mod)


def _digest(mod: ast.Module) -> str:
    return hashlib.sha256(ast.dump(mod, include_attributes=False).encode()).hexdigest()[:16]


def body_key(fn) -> Optional[str]:
    """The normalised body of `fn`, or None when it is shorter than MIN_DUPLICATE_NODES."""
    mod = _canonical_body(fn)
    if mod is None or sum(1 for _ in ast.walk(mod)) < MIN_DUPLICATE_NODES:
        return None
    return _digest(mod)


def fact_body_key(fn) -> Optional[str]:
    """The normalised body of `fn` as `body_key` writes it, with NO size floor: a one-line fact recomputed
    identically is a recomputation (the fact rule, ruling 07/12); None for an empty body."""
    mod = _canonical_body(fn)
    return None if mod is None else _digest(mod)


def _door_binding(st: ast.stmt) -> bool:
    """`x = branch_door.library("m")` / `a, b = ...library("m", "a", "b")` / `...library("a.b")`: the branch door's
    pass-through read of a library, i.e. the import it replaces (the brick ratchet reads it the same way)."""
    call = st.value if isinstance(st, (ast.Assign, ast.Expr)) else None
    if not isinstance(call, ast.Call):
        return False
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    return name == "library" and bool(call.args) and all(isinstance(a, ast.Constant) and isinstance(a.value, str)
                                                         for a in call.args)


#: the separation's data file and its key listing the door bindings that replaced a FUNCTION-LOCAL import
LOCAL_BINDINGS = ("tests/unit/separation/sepc_copy_modules.json", "door_bindings_of_local_imports")


def local_bindings(repo: Path) -> Dict[Tuple[str, str], Set[str]]:
    """{(path, qualified function): the binding statements} of the door bindings the separation recorded as standing
    where the function's own import stood (`<path>::<function>::<statement>`); empty without the data file."""
    data = repo / LOCAL_BINDINGS[0]
    if not data.is_file():
        return {}
    out: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for item in json.loads(data.read_text(encoding="utf-8")).get(LOCAL_BINDINGS[1], {}).get("items", []):
        path, fn, stmt = item.split("::", 2)
        out[(path, fn)].add(stmt)
    return out


def _qualnames(tree: ast.AST) -> Dict[int, str]:
    """{id(function node): its qualified name}: functions and classes nest, any other statement is transparent."""
    out: Dict[int, str] = {}

    def walk(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[id(n)] = prefix + n.name
                walk(n.body, prefix + n.name + ".")
            elif isinstance(n, ast.ClassDef):
                walk(n.body, prefix + n.name + ".")
            else:
                walk([c for c in ast.iter_child_nodes(n) if isinstance(c, (ast.stmt, ast.excepthandler))], prefix)
    walk(getattr(tree, "body", []), "")
    return out


def pass_through(fn, body_bindings: Iterable[str] = ()) -> Optional[str]:
    """The callable `fn` only hands its parameters on to (its whole body, docstring and door bindings aside, is
    `return g(params...)` or `g(params...)`, every parameter passed once and nothing else computed), or None. A door
    binding is an import, not body: a module-level import moved into the function as one changes nothing here. A
    binding in `body_bindings` (its statement, as `ast.unparse` writes it) stands where the function's OWN import
    stood: that import was body, and so is the binding."""
    kept = set(body_bindings)
    body = [st for st in _docstring_dropped(fn.body) if not _door_binding(st) or ast.unparse(st) in kept]
    if len(body) != 1:
        return None
    st = body[0]
    call = st.value if isinstance(st, (ast.Return, ast.Expr)) else None
    if not isinstance(call, ast.Call):
        return None
    params = [p for p in _params(fn) if p not in ("self", "cls")]
    passed = [a.id for a in call.args if isinstance(a, ast.Name)] + \
             [a.value.id for a in call.args if isinstance(a, ast.Starred) and isinstance(a.value, ast.Name)] + \
             [k.value.id for k in call.keywords if isinstance(k.value, ast.Name)]
    others = [a for a in call.args if not isinstance(a, (ast.Name, ast.Starred, ast.Constant))] + \
             [k for k in call.keywords if not isinstance(k.value, (ast.Name, ast.Constant))]
    if others or sorted(passed) != sorted(params):
        return None
    return ast.unparse(call.func)


def _is_registered(node) -> bool:
    """A definition a decorator registers (anything but the three built-in method decorators) is reached through
    that registry, not by its name."""
    for d in getattr(node, "decorator_list", []):
        name = d.id if isinstance(d, ast.Name) else d.attr if isinstance(d, ast.Attribute) else \
            (d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else
             d.func.attr if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) else None)
        if name not in ("staticmethod", "classmethod", "property", "cached_property", "lru_cache", "wraps",
                        "contextmanager", "abstractmethod"):
            return True
    return False


def _dtype_size_table(node: ast.Dict) -> bool:
    keys = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    vals = [v for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, int)]
    return len(set(keys) & DTYPE_NAMES) >= 3 and len(vals) == len(node.values) and len(vals) >= 3


def _library_homes(library: Path = LIBRARY) -> Dict[str, Set[str]]:
    """{public module-level function name: the stems of every library module defining one} - the library's whole
    package, fact module or not.

    AMBIGUOUS FACT NAMES (qa 1282, B3): a fact is named by its function, and the scan reads a definition of that name
    in the engine as the fact recomputed. When the library gives the name to public functions of MORE THAN ONE of its
    modules, the name is a verb the library uses for several things (`read`: a device's facts, a device file, a
    certified index; `softmax`: a cost declaration and the operation's wrapper), and a bare-name match says nothing
    of which. Such a name is matched only from an engine module of the same role: its file's stem is the stem of one
    of the modules defining it (an `__init__.py`: its package's name). A name one library module defines (`itemsize`, `numel`, `aligned`) keeps the bare-name
    rule. The rule reads the library, never a list of names."""
    homes: Dict[str, Set[str]] = {}
    for p in _py_files(library):
        tree = _parse(p)
        for n in (tree.body if tree else []):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
                homes.setdefault(n.name, set()).add(_role(p))
    return homes


def _torch_branch_reader(p: Path, t: ast.Module, engine: Path) -> bool:
    """Whether `p` is a TORCH READER of the PyTorch branch (red line R34): a module under `pytorch/` that imports torch
    and never nbxtensor. The PyTorch branch never reaches the library, not even through a fact; a fact it needs is read
    from torch itself (`pytorch/torch_dtypes.py`: a weight's width from `torch.dtype.itemsize`), so a definition there
    carrying a library fact's name is that fact's torch twin, not the fact recomputed. A module under `pytorch/` that
    also imports nbxtensor, or imports no torch, keeps the fact rule (`R34 TORCH READER`, module docstring)."""
    if not p.is_relative_to(engine / "pytorch"):
        return False
    roots = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            roots |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            roots.add(n.module.split(".")[0])
    return "torch" in roots and "nbxtensor" not in roots


def _resolve_relative_import(mod: str, is_pkg: bool, level: int, target: Optional[str]) -> Optional[str]:
    """Resolve a relative import inside `mod` to an absolute `nbxtensor.*` module path."""
    parts = mod.split(".")
    pkg_parts = parts if is_pkg else parts[:-1]
    if level > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    if target:
        base = base + target.split(".")
    resolved = ".".join(base)
    return resolved if resolved.startswith("nbxtensor.") else None


def _door_symbol_targets(mod: str, library: Path, cache: Dict[str, Dict[str, Set[str]]]) -> Dict[str, Set[str]]:
    """Map each symbol name defined or re-exported by library door `mod` to the exact `nbxtensor.*`
    implementation module(s) that define or implement that symbol (never all imports of `mod`)."""
    if mod in cache:
        return cache[mod]
    parts = mod.split(".")[1:]
    if not parts:
        cache[mod] = {}
        return {}
    rel = Path(*parts)
    src = library / f"{rel}.py"
    is_pkg = False
    if not src.is_file():
        src = library / rel / "__init__.py"
        is_pkg = True
    mapping: Dict[str, Set[str]] = {}
    t = _parse(src) if src.is_file() else None
    if t is None:
        cache[mod] = mapping
        return mapping

    top_alias_mod: Dict[str, str] = {}
    for stmt in t.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.name.startswith("nbxtensor."):
                    bound = a.asname or a.name.split(".")[0]
                    top_alias_mod[bound] = a.name
                    if a.asname:
                        mapping.setdefault(a.asname, set()).add(a.name)
        elif isinstance(stmt, ast.ImportFrom):
            target_mod = (
                _resolve_relative_import(mod, is_pkg, stmt.level, stmt.module)
                if stmt.level else (stmt.module if (stmt.module or "").startswith("nbxtensor.") else None)
            )
            if not target_mod:
                continue
            for a in stmt.names:
                if a.name == "*":
                    continue
                bound = a.asname or a.name
                top_alias_mod[bound] = target_mod
                mapping.setdefault(bound, set()).add(target_mod)
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                            continue
                        if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.startswith("nbxtensor."):
                            mapping.setdefault(k.value, set()).add(v.value)
                        elif (
                            isinstance(v, (ast.Tuple, ast.List))
                            and v.elts
                            and isinstance(v.elts[0], ast.Constant)
                            and isinstance(v.elts[0].value, str)
                            and v.elts[0].value.startswith("nbxtensor.")
                        ):
                            mapping.setdefault(k.value, set()).add(v.elts[0].value)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Only follow thin delegating wrappers whose body reduces to (optional docstring + imports +) `return call(...)`.
            # Full functions and classes defined in the door belong to the door itself, not to every module they import.
            body = list(stmt.body)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            if body and isinstance(body[-1], ast.Return) and isinstance(body[-1].value, ast.Call):
                prefix = body[:-1]
                if all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in prefix):
                    local_alias_mod = dict(top_alias_mod)
                    for imp in prefix:
                        if isinstance(imp, ast.Import):
                            for a in imp.names:
                                if a.name.startswith("nbxtensor."):
                                    local_alias_mod[a.asname or a.name.split(".")[0]] = a.name
                        elif isinstance(imp, ast.ImportFrom):
                            sub_mod = (
                                _resolve_relative_import(mod, is_pkg, imp.level, imp.module)
                                if imp.level else (imp.module if (imp.module or "").startswith("nbxtensor.") else None)
                            )
                            if sub_mod:
                                for a in imp.names:
                                    if a.name != "*":
                                        local_alias_mod[a.asname or a.name] = sub_mod
                    func_node = body[-1].value.func
                    while isinstance(func_node, ast.Attribute):
                        func_node = func_node.value
                    if isinstance(func_node, ast.Name) and func_node.id in local_alias_mod:
                        mapping.setdefault(stmt.name, set()).add(local_alias_mod[func_node.id])
        elif isinstance(stmt, ast.Assign):
            rhs_mods: Set[str] = set()
            for sub in ast.walk(stmt.value):
                if isinstance(sub, ast.Name) and sub.id in top_alias_mod:
                    rhs_mods.add(top_alias_mod[sub.id])
            if rhs_mods:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        mapping.setdefault(tgt.id, set()).update(rhs_mods)

    cache[mod] = mapping
    return mapping


def _expand_symbol_targets(
    door_mod: str,
    sym: str,
    library: Path,
    cache: Dict[str, Dict[str, Set[str]]],
) -> Set[str]:
    """Resolve `(door_mod, sym)` to its defining `nbxtensor.*` module(s), following direct re-export chains."""
    found: Set[str] = set()
    frontier = [(door_mod, sym)]
    seen = set(frontier)
    while frontier:
        cur_mod, cur_sym = frontier.pop()
        targets = _door_symbol_targets(cur_mod, library, cache).get(cur_sym, set())
        for tgt in targets:
            found.add(tgt)
            if (tgt, cur_sym) not in seen:
                seen.add((tgt, cur_sym))
                frontier.append((tgt, cur_sym))
    return found


def _drift_pairs(repo: Path, library: Optional[Path] = None) -> Set[Tuple[str, str]]:
    """{(neurobrix module, nbxtensor module)} that one test file under `repo/tests` imports together: the drift tests
    an R34 twin is held equal by (`from a.b import c` read as both `a.b` and `a.b.c`, and a public library door
    expanded ONLY to the library modules that define the symbols actually read through that door)."""
    pairs: Set[Tuple[str, str]] = set()
    root = repo / "tests"
    door_cache: Dict[str, Dict[str, Set[str]]] = {}
    for p in (_py_files(root) if root.is_dir() else []):
        t = _parse(p)
        if t is None:
            continue
        mods: Set[str] = set()
        alias_to_mod: Dict[str, str] = {}
        symbol_reads: Set[Tuple[str, str]] = set()
        for n in ast.walk(t):
            if isinstance(n, ast.Import):
                for a in n.names:
                    mods.add(a.name)
                    if a.name == "nbxtensor" or a.name.startswith("nbxtensor."):
                        alias_to_mod[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                mods.add(n.module)
                for a in n.names:
                    if a.name == "*":
                        continue
                    mods.add(f"{n.module}.{a.name}")
                    if n.module == "nbxtensor" or n.module.startswith("nbxtensor."):
                        symbol_reads.add((n.module, a.name))
                        alias_to_mod[a.asname or a.name] = f"{n.module}.{a.name}"
        for n in ast.walk(t):
            if isinstance(n, ast.Attribute):
                chain: List[str] = []
                cur: ast.AST = n
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id in alias_to_mod:
                    chain.reverse()
                    base = alias_to_mod[cur.id]
                    # Record every prefix (door_mod, attr) along the attribute chain
                    for idx, attr in enumerate(chain):
                        prefix = ".".join([base, *chain[:idx]])
                        if prefix == "nbxtensor" or prefix.startswith("nbxtensor."):
                            symbol_reads.add((prefix, attr))
        lib_mods = {l for l in mods if l.startswith("nbxtensor.")}
        if library is not None:
            for door_mod, sym in symbol_reads:
                lib_mods |= _expand_symbol_targets(door_mod, sym, library, door_cache)
        pairs |= {(e, l) for e in mods if e.startswith("neurobrix.") for l in lib_mods}
    return pairs


def _r34_twin_modules(p: Path, t: ast.Module, lib_modules, engine: Path, library: Path, repo: Path, drift) -> bool:
    """Whether `p` under `pytorch/` imports no nbxtensor and every library module in `lib_modules` is held to `p`'s
    module by a drift test in `drift` (`_drift_pairs`)."""
    if not p.is_relative_to(engine / "pytorch"):
        return False
    for n in ast.walk(t):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "nbxtensor" for a in n.names):
            return False
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "nbxtensor" and not n.level:
            return False
    mine = _module_name(p, repo, library)
    return all((mine, lib_mod) in drift for lib_mod in lib_modules)


def _r34_twin(p: Path, t: ast.Module, others, engine: Path, library: Path, repo: Path, drift) -> bool:
    """Whether a definition of `p` whose body equals `others` [(path, name)] is an R34 TWIN (module docstring)."""
    if not all(q.is_relative_to(library) for q, _ in others):
        return False
    return _r34_twin_modules(p, t, [_module_name(q, repo, library) for q, _ in others],
                             engine, library, repo, drift)


def _role(p: Path) -> str:
    """A module's role, as its file names it: its stem, or its package's name for an `__init__.py`."""
    return p.parent.name if p.stem == "__init__" else p.stem


def _names_the_fact(lib_name: str, engine_file: Path, homes: Dict[str, Set[str]]) -> bool:
    """Whether an engine definition in `engine_file` matching the library fact `lib_name` names that fact: always for
    a name one library module defines; for an ambiguous one, only from a module of the same stem (`_library_homes`)."""
    stems = homes.get(lib_name, set())
    return len(stems) <= 1 or _role(engine_file) in stems


def _library_facts(repo: Path = REPO, library: Path = LIBRARY) -> Dict[str, str]:
    """{public fact function name: its library module} from FACT_MODULES and every `*_cost` declaration."""
    return {name: module for name, (module, _) in _library_fact_bodies(repo, library).items()}


def _library_fact_bodies(repo: Path = REPO, library: Path = LIBRARY) -> Dict[str, Tuple[str, Set[str]]]:
    """{public fact function name: (its library module, the `fact_body_key`s of its definitions)}, read as
    `_library_facts` reads them (the module is the last one read, its bodies every one read)."""
    out: Dict[str, Tuple[str, Set[str]]] = {}

    def keep(n, p):
        key = fact_body_key(n)
        out[n.name] = (_module_name(p, repo, library),
                       (out[n.name][1] if n.name in out else set()) | ({key} if key else set()))
    for spec in FACT_MODULES:
        target = library / spec
        if not target.exists():
            continue
        files = [target] if target.suffix == ".py" else _py_files(target)
        for p in files:
            tree = _parse(p)
            if tree is None:
                continue
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
                    keep(n, p)
    for p in (_py_files(library / "ops") if (library / "ops").is_dir() else []):
        tree = _parse(p)
        for n in (tree.body if tree else []):
            if isinstance(n, ast.FunctionDef) and n.name.endswith("_cost") and not n.name.startswith("_"):
                keep(n, p)
    return out


def _recomputes_the_fact(node, rel: str, qualname: str, lib: str, module: str, bodies: Set[str]) -> bool:
    """Whether the engine definition `node` (at `rel`, qualified `qualname`) computes the library fact `module.lib`:
    its `fact_body_key` is one of the fact's `bodies`, or the pair is in DECLARED_FACT_EQUIVALENTS (ruling 07/12)."""
    declared = {DECLARED_FACT_EQUIVALENTS.get((rel, qualname)), DECLARED_FACT_EQUIVALENTS.get((rel, node.name))}
    return f"{module}.{lib}" in declared or fact_body_key(node) in bodies


def scan(repo: Path = REPO, library: Path = LIBRARY, twin_aware: bool = True, today: Optional[datetime.date] = None,
         pending_out: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
         recorded: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None) -> List[Finding]:
    """Every finding of the repository at `repo` against the library package at `library` (the installed one by
    default), sorted (kind, path, symbol). `twin_aware` (the default) reads the two branches (the module docstring);
    False gives the raw scan: twins counted separately, the door ignored. `today` (default: the day of the scan) is the
    day the CALLER PENDING stale rule counts from; `pending_out`, when given, receives the pending entries (card, first
    date); `recorded` is the list's CALLER PENDING section (default: the one of `repo`'s list), each entry's FIRST date."""
    today = today or datetime.date.today()
    if recorded is None:
        recorded = read_pending(repo / "tools" / LIST.name)
    ENGINE, LIBRARY = repo / "src" / "neurobrix", library
    twins = Twins(ENGINE, enabled=twin_aware)
    usage_files = [p for r in [repo / u for u in USAGE_ROOTS] + [library] if r.is_dir() for p in _py_files(r)]
    trees = {p: _parse(p) for p in usage_files}
    lib_trees = {p: t for p, t in trees.items() if p.is_relative_to(LIBRARY)}
    eng_trees = {p: t for p, t in trees.items() if p.is_relative_to(ENGINE) and t is not None}

    # every reference of the usage corpus, per file, and the data files' words
    refs: Dict[Path, _Refs] = {}
    for p, t in trees.items():
        if t is not None:
            r = _Refs()
            r.visit(t)
            refs[p] = r
    data_words: Set[str] = set()
    for g in DATA_GLOBS:
        for p in repo.glob(g):
            if p.is_file():
                data_words.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p.read_text(encoding="utf-8", errors="replace")))
    naming: Dict[str, Set[Path]] = defaultdict(set)    # name -> the files referring to it
    for p, r in refs.items():
        for n in r.names:
            naming[n].add(p)
    door: Set[Tuple[str, str]] = set()
    if twin_aware:
        for t in trees.values():
            door |= door_references(t)
        reexp = _package_reexports(eng_trees, repo, library)
        todo = list(door)
        while todo:
            key = todo.pop()
            target = reexp.get(key)
            if target and target not in door:
                door.add(target)
                todo.append(target)
    caught: Set[str] = set().union(*(r.caught for r in refs.values()))   # the classes an except clause names
    calls: Dict[str, List[Tuple[Path, ast.Call]]] = defaultdict(list)     # name -> (file, call site)
    handed: Dict[str, List[Tuple[Path, ast.expr]]] = defaultdict(list)   # name -> (file, the value handed on)
    for q, r in refs.items():
        for k, v in r.calls.items():
            calls[k].extend((q, c) for c in v)
        for k, v in r.handed.items():
            handed[k].extend((q, e) for e in v)

    bindings: Dict[Path, Dict[str, str]] = {}

    def bound_of(q: Path) -> Dict[str, str]:
        """The import bindings of usage file `q` (`_module_bindings`), read once per file."""
        if q not in bindings:
            bindings[q] = _module_bindings(trees[q], _module_name(q, repo, library))
        return bindings[q]

    # A module-level function called under an alias (`from m import f as _g; _g(...)`): {"m.f": [(file, call)]}, so
    # the parameter rule reads the alias's calls as the function's own call sites
    aliased: Dict[str, List[Tuple[Path, ast.Call]]] = defaultdict(list)
    for q, r in refs.items():
        for alias, target in bound_of(q).items():
            if alias in r.calls and alias != target.rsplit(".", 1)[-1]:
                aliased[target].extend((q, c) for c in r.calls[alias])

    findings: List[Finding] = []

    # 1. dead
    for p, t in eng_trees.items():
        own = _Refs()
        own.visit(t)
        self_refs = _definition_refs(t)
        lines = p.read_text(encoding="utf-8").splitlines()
        for node, owner in _definitions(t):
            name = node.name
            symbol = f"{owner.name}.{name}" if owner is not None else name
            marker = pending_marker(lines, node, _rel(p, repo, library))
            if marker is not None:
                orig = twins.original_of(p)
                first = recorded.get((_rel(p, repo, library), symbol)) or \
                    (recorded.get((_rel(orig, repo, library), symbol)) if orig is not None else None)
                _date(marker[1], p, symbol)
                if first is not None and first[1] != marker[1]:
                    findings.append(("pending", _rel(p, repo, library), symbol,
                                     f"its CALLER PENDING marker is dated {marker[1]}, the list recorded it first on "
                                     f"{first[1]}: a marker is never re-dated"))
                    continue
                marker = (marker[0], first[1] if first is not None else marker[1])
            if marker is not None and _is_dead(p, t, node, owner, own, self_refs, naming, door, data_words, twins,
                                               repo, library):
                due = _date(marker[1], p, symbol) + datetime.timedelta(days=PENDING_DAYS)
                if today <= due:
                    if pending_out is not None:
                        pending_out[(_rel(p, repo, library), symbol)] = marker
                else:
                    findings.append(("pending", _rel(p, repo, library), symbol,
                                     f"its CALLER PENDING marker ({marker[0]}, {marker[1]}) is past {due}: no caller "
                                     f"came; land the caller or delete the definition"))
                continue
            if marker is not None:
                findings.append(("pending", _rel(p, repo, library), symbol,
                                 f"its CALLER PENDING marker ({marker[0]}, {marker[1]}) stands and it has a caller: "
                                 f"delete the marker"))
                continue
            if _is_dead(p, t, node, owner, own, self_refs, naming, door, data_words, twins, repo, library):
                findings.append(("dead", _rel(p, repo, library), symbol, "no reference outside its own body (tests excluded)"))

    # 2. duplicate
    groups: Dict[str, List[Tuple[Path, str, str]]] = defaultdict(list)
    for p, t in list(eng_trees.items()) + [(p, t) for p, t in lib_trees.items() if t is not None]:
        for node, qual in _functions_qualified(t):
            k = body_key(node)
            if k:
                groups[k].append((p, node.name, qual))
    drift = None                    # the drift tests' module pairs, read once an R34 twin candidate appears
    for k, members in groups.items():
        if len(members) < 2:
            continue
        for p, name, qual in members:
            if p.is_relative_to(ENGINE):
                # a twin and its original (same name in twin files, whatever each branch calls the class that holds it:
                # `VLMEngine._decoder`, `TritonVLMEngine._decoder`) are one definition written per branch
                others = [(q, m) for q, m, qq in members if (q, qq) != (p, qual)
                          and not (m == name and twins.twin_pair(p, q))]
                # R34 TWIN: the PyTorch branch's own copy of a library rule, held equal by a drift test
                if others and p.is_relative_to(ENGINE / "pytorch"):
                    drift = _drift_pairs(repo, library) if drift is None else drift
                    if _r34_twin(p, eng_trees[p], others, ENGINE, LIBRARY, repo, drift):
                        continue
                if others:
                    findings.append(("duplicate", _rel(p, repo, library), name,
                                     "same body as " + ", ".join(f"{_rel(q, repo, library)}::{m}" for q, m in others)))

    # 3. wrapper
    local = local_bindings(repo)
    lib_classes: Dict[str, Set[str]] = {
        _module_name(q, repo, library): {n.name for n in ast.walk(qt) if isinstance(n, ast.ClassDef)}
        for q, qt in lib_trees.items() if qt is not None
    }
    lib_names_by_module: Dict[str, Set[str]] = {}
    for p, t in eng_trees.items():
        mod = _module_name(p, repo, library)
        imported_from_lib: Set[str] = set()
        for n in t.body:
            if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "nbxtensor":
                imported_from_lib.update(a.asname or a.name for a in n.names)
        lib_names_by_module[mod] = imported_from_lib
        module_level = {id(n) for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        qual = _qualnames(t)
        for node in ast.walk(t):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                target = pass_through(node, local.get((_rel(p, repo, library), qual.get(id(node), "")), ()))
                if target:
                    findings.append(("wrapper", _rel(p, repo, library), node.name, f"only hands its parameters to {target}"))
                sites = calls.get(node.name, [])
                given = [(q, e) for q, e in handed.get(node.name, [])
                         if _hands_this(e, node.name, mod, _module_name(q, repo, library), bound_of(q),
                                        id(node) in module_level)]
                if id(node) in module_level:
                    sites = [(q, c) for q, c in sites if _calls_module(c, mod, bound_of(q))] + \
                        aliased.get(f"{mod}.{node.name}", [])
                if given:
                    continue     # handed on as a value: its callee calls it under another name, sites unreadable
                for param, default in _defaulted(node):
                    if _never_passed(node, param, [c for _, c in sites]):
                        findings.append(("wrapper", _rel(p, repo, library), f"{node.name}({param})",
                                         f"no call site passes it: always its default {default}"))
            if isinstance(node, ast.ClassDef):
                body = _docstring_dropped(node.body)
                if len(node.bases) == 1 and all(isinstance(s, ast.Pass) for s in body) and node.name not in caught:
                    engine_dir = repo / "src" / "neurobrix"
                    if p.is_relative_to(engine_dir / "pytorch") and not any(twins.twin_pair(p, q) for q in eng_trees):
                        drift = _drift_pairs(repo, library) if drift is None else drift
                        paired = [l for e, l in drift if e == mod and node.name in lib_classes.get(l, ())]
                        if paired and _r34_twin_modules(p, t, paired, engine_dir, library, repo, drift):
                            continue
                    findings.append(("wrapper", _rel(p, repo, library), node.name, f"only renames {ast.unparse(node.bases[0])}"))
        for n in t.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and isinstance(n.value, (ast.Name, ast.Attribute)) and n.targets[0].id != "__all__":
                rhs = ast.unparse(n.value)
                root = rhs.split(".")[0]
                if root in imported_from_lib or root in _imported_names(t):
                    findings.append(("wrapper", _rel(p, repo, library), n.targets[0].id, f"an alias of {rhs}"))
    # re-exports: a library name another engine file imports from this engine module
    for p, t in eng_trees.items():
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom) and n.module in lib_names_by_module and n.module.startswith("neurobrix"):
                for a in n.names:
                    if a.name in lib_names_by_module[n.module]:
                        findings.append(("wrapper", _rel(p, repo, library), f"from {n.module} import {a.name}",
                                         "a library name imported through an engine module (a re-export)"))

    # 4. fact
    fact_bodies, homes = _library_fact_bodies(repo, library), _library_homes(library)
    facts = {name: module for name, (module, _) in fact_bodies.items()}
    for p, t in eng_trees.items():
        if _torch_branch_reader(p, t, ENGINE):
            continue
        qual = _qualnames(t)
        for node in ast.walk(t):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bare = node.name.lstrip("_")
                lib = bare if bare in facts else SYNONYMS.get(bare)
                rel, qn = _rel(p, repo, library), qual.get(id(node), "")
                if lib and lib in facts and _names_the_fact(lib, p, homes) and pass_through(
                        node, local.get((rel, qn), ())) is None \
                        and _recomputes_the_fact(node, rel, qn, lib, facts[lib], fact_bodies[lib][1]):
                    engine_dir = repo / "src" / "neurobrix"
                    if p.is_relative_to(engine_dir / "pytorch") and not any(twins.twin_pair(p, q) for q in eng_trees):
                        drift = _drift_pairs(repo, library) if drift is None else drift
                        if _r34_twin_modules(p, t, (facts[lib],), engine_dir, library, repo, drift):
                            continue
                    findings.append(("fact", _rel(p, repo, library), node.name, f"nbxtensor exposes {facts[lib]}.{lib}"))
            if isinstance(node, ast.Dict) and _dtype_size_table(node):
                findings.append(("fact", _rel(p, repo, library), f"dtype size table at line {node.lineno}",
                                 "nbxtensor.dtype exposes itemsize / itemsize_table"))
    if twin_aware:
        findings = _fold_twins(findings, twins, repo, library)
    return sorted(set(findings))


def _date(text: str, p: Path, symbol: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise ScanRefused(f"{p}: {symbol}'s CALLER PENDING marker dates it {text!r}, not a day (YYYY-MM-DD)") from None


def _is_dead(p, t, node, owner, own, self_refs, naming, door, data_words, twins, repo, library) -> bool:
    """The dead rule (the module docstring): `node` of file `p` is referred to by nothing outside its own body."""
    name = node.name
    if name.startswith("__") and name.endswith("__"):
        return False
    if _is_registered(node) or name in data_words:
        return False
    if owner is None and (_module_name(p, repo, library), name) in door:
        return False                                   # named through the branch door: alive on both sides
    if owner is not None and _overrides_stdlib(t, owner, name):
        return False                                   # the standard library calls it through its base's protocol
    # used elsewhere: another file names it (the other side of its brick is not a use); or this file names it
    # outside its own body
    other = twins.other_side(p)
    if [q for q in naming.get(name, ()) if q != p and not any(q.is_relative_to(d) for d in other)]:
        return False
    body_names = self_refs.get(id(node), set())
    return not (name in own.names and (name not in body_names or _count_name(t, name) > _count_name(node, name)))


@functools.lru_cache(maxsize=None)
def _import_bindings(t: ast.Module) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    """The names the imports of file `t` bind, read once per file tree: (name -> module, name -> (module, attribute))."""
    modules: Dict[str, str] = {}                 # a name the file binds -> the module it is (`import a.b`: `a` -> `a`)
    names: Dict[str, Tuple[str, str]] = {}       # a name the file binds -> (module, attribute)
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            for a in n.names:
                modules[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                names[a.asname or a.name] = (n.module, a.name)
    return modules, names


@functools.lru_cache(maxsize=None)
def _stdlib_bases(t: ast.Module, cls: ast.ClassDef) -> List[type]:
    """The bases of `cls` that are classes of the standard library, resolved through the imports of its file `t`
    (`import io` then `io.RawIOBase`; `from io import RawIOBase [as B]` then `RawIOBase`). A base the file does not
    import from a standard-library module (the engine's own, the library's, a third party's) is not one."""
    if not cls.bases:
        return []
    modules, names = _import_bindings(t)
    out = []
    for b in cls.bases:
        dotted = ast.unparse(b).split(".")
        if len(dotted) == 1 and dotted[0] in names:
            mod, attr = names[dotted[0]]
        elif len(dotted) > 1 and dotted[0] in modules:
            mod, attr = ".".join([modules[dotted[0]]] + dotted[1:-1]), dotted[-1]
        else:
            continue
        if mod.split(".")[0] not in sys.stdlib_module_names:
            continue
        try:
            base = getattr(importlib.import_module(mod), attr)
        except (ImportError, AttributeError):
            continue
        if isinstance(base, type):
            out.append(base)
    return out


def _overrides_stdlib(t: ast.Module, cls: ast.ClassDef, name: str) -> bool:
    """STANDARD-LIBRARY PROTOCOL (#125, `RemoteZipReader(io.RawIOBase).seekable`, read by `zipfile`): method `name`
    of `cls` overrides a method a standard-library base of `cls` defines (`_stdlib_bases`). The standard library calls
    it through that base's contract, from code outside the scanned roots: not dead. A method no such base defines
    keeps the dead rule."""
    return any(callable(getattr(base, name, None)) for base in _stdlib_bases(t, cls))


def _fold_twins(findings: List[Finding], twins: Twins, repo: Path, library: Path) -> List[Finding]:
    """Every twin finding its original carries too (same kind, same symbol read on the PyTorch side) folded into the
    original's: the original's entry covers its twin, never listed twice."""
    keys = {(k, p, _twin_symbol(s)) for k, p, s, _ in findings}
    out = []
    for k, p, s, d in findings:
        orig = twins.original_of(repo / p)
        if orig is not None and (k, _rel(orig, repo, library), _twin_symbol(s)) in keys:
            continue
        out.append((k, p, s, d))
    return out


def _functions_qualified(tree: ast.AST) -> List[Tuple[ast.AST, str]]:
    """Every function of `tree` (nested ones included) with its qualified name (`Class.method`, `outer.inner`)."""
    out = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    out.append((child, qual))
                walk(child, qual + ".")
            else:
                walk(child, prefix)
    walk(tree, "")
    return out


def _count_name(node, name: str) -> int:
    c = 0
    for n in ast.walk(node):
        if (isinstance(n, ast.Name) and n.id == name) or (isinstance(n, ast.Attribute) and n.attr == name):
            c += 1
    return c


def _imported_names(t: ast.Module) -> Set[str]:
    out = set()
    for n in t.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in n.names)
    return out


def _defaulted(fn) -> List[Tuple[str, str]]:
    a = fn.args
    pos = a.posonlyargs + a.args
    out = [(arg.arg, ast.unparse(d)) for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults)]
    out += [(arg.arg, ast.unparse(d)) for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
    return out


def findings(repo: Path = REPO, library: Path = LIBRARY, path: Path = LIST) -> Set[Tuple[str, str, str]]:
    """What the list must hold: the scan's findings (kind, path, symbol), read against the list's CALLER PENDING dates."""
    return {(k, p, s) for k, p, s, _ in scan(repo, library, recorded=read_pending(path))}


def _module_bindings(t: ast.Module, here: str) -> Dict[str, str]:
    """{a name this file binds: the module (or module member) it names} from its imports, relative ones resolved
    against `here` (the file's module): `import a.b as x` -> x: a.b; `import a.b` -> a.b: a.b; `from a import b` ->
    b: a.b. A module naming itself is read too: `sys.modules[__name__]` is `here`, and so is a name assigned it
    (`me = sys.modules[__name__]`, at any depth of the file)."""
    out = {_SELF_MODULE: here}
    pkg = here.split(".")
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and ast.unparse(n.value) == _SELF_MODULE:
            out.update((x.id, here) for x in n.targets if isinstance(x, ast.Name))
        elif isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name] = a.name
        elif isinstance(n, ast.ImportFrom):
            base = ".".join(pkg[: len(pkg) - n.level] + ([n.module] if n.module else [])) if n.level else n.module or ""
            for a in n.names:
                out[a.asname or a.name] = f"{base}.{a.name}" if base else a.name
    return out


def _hands_this(e: ast.expr, name: str, mod: str, here: str, bound: Dict[str, str], module_level: bool) -> bool:
    """Whether the value `e`, handed on in module `here`, is THIS function `mod.name`, not a namesake. A bare name is
    it only where it is bound to it: in its own module, or imported from it (`from mod import name`); a method is never
    a bare name. An attribute is a module-level function when its receiver names `mod` (`_calls_module`), and a method
    when it is read on an object (`self.name`, `obj.name`). A local or a parameter of the same name elsewhere (`mark`,
    `cache_dir`) is not it."""
    if isinstance(e, ast.Name):
        return module_level and (here == mod or bound.get(name) == f"{mod}.{name}")
    if module_level:
        return _calls_module(ast.Call(func=e, args=[], keywords=[]), mod, bound)
    return True


def _calls_module(c: ast.Call, mod: str, bound: Dict[str, str]) -> bool:
    """A call site of a MODULE-LEVEL function of module `mod`: a bare name (`f(...)`), or an attribute whose receiver
    names that module through the file's imports (`m.f(...)`, `pkg.m.f(...)`) or is the calling module itself
    (`sys.modules[__name__].f(...)`, or a name assigned it). `self.f(...)` or `obj.f(...)` of another class is not a
    call of `mod.f`: an attribute call is read as module plus name, never by name alone."""
    if isinstance(c.func, ast.Name):
        return True
    if not isinstance(c.func, ast.Attribute):
        return False
    recv = ast.unparse(c.func.value)
    if recv in bound and bound[recv] == bound[_SELF_MODULE] and bound.get(c.func.attr) == f"{mod}.{c.func.attr}":
        return True      # read off the calling module itself, which imports the name back from `mod`: `mod`'s own
    if recv in bound:
        return bound[recv] == mod
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", recv):
        return False
    root, _, rest = recv.partition(".")
    return root in bound and bound[root] + ("." + rest if rest else "") == mod


def _never_passed(fn, param: str, sites: List[ast.Call]) -> bool:
    """No call site of `fn`'s name passes `param` (by keyword, or positionally at its index); False when there is no
    call site (dead, the first kind) or one forwards *args / **kwargs (unknowable)."""
    if not sites:
        return False
    pos = [x.arg for x in fn.args.posonlyargs + fn.args.args]
    idx = pos.index(param) if param in pos else None
    offset = 1 if pos and pos[0] in ("self", "cls") else 0
    for c in sites:
        if any(isinstance(a, ast.Starred) for a in c.args) or any(k.arg is None for k in c.keywords):
            return False
        if any(k.arg == param for k in c.keywords):
            return False
        if idx is not None and len(c.args) + offset > idx:
            return False
    return True


def release_gate(repo: Path = REPO, library: Path = LIBRARY, today: Optional[datetime.date] = None) -> int:
    """`--release`: 0 when no CALLER PENDING entry stands, else 1, every entry printed (the section is EMPTY at the
    release gate)."""
    left = pending(repo, library, today)
    for (path, symbol), (handin, date) in sorted(left.items()):
        print(f"CALLER PENDING\t{path}\t{symbol}\t{handin}\t{date}")
    print(f"release gate: {len(left)} CALLER PENDING entr{'y' if len(left) == 1 else 'ies'}"
          + ("" if not left else ": the section is empty at the release gate (land the caller, or delete the "
             "definition)"))
    return 1 if left else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the engine's slimming scan")
    ap.add_argument("--lines", action="store_true", help="print the engine's Python line count")
    ap.add_argument("--write-list", action="store_true", help=f"rewrite {LIST.name} (refused if the findings rose)")
    ap.add_argument("--release", action="store_true",
                    help="the release gate: exit non-zero while a CALLER PENDING entry stands")
    ap.add_argument("--counts", action="store_true",
                    help="print the findings and code lines both ways: raw (twins counted separately, the door "
                         "ignored) and twin/door-aware")
    a = ap.parse_args(argv)
    if a.lines:
        print(engine_lines())
        return 0
    if a.counts:
        lib = installed_library()
        # counted as the list counts them: distinct (kind, path, symbol)
        raw = {f[:3] for f in scan(REPO, lib, twin_aware=False)}
        aware = {f[:3] for f in scan(REPO, lib)}
        lines, (lines_aware, grew) = engine_lines(), engine_lines_twin_aware()
        by_kind = lambda f: ", ".join(f"{k} {sum(1 for x in f if x[0] == k)}"
                                      for k in ("dead", "duplicate", "wrapper", "fact", "pending"))
        print(f"findings: raw {len(raw)} ({by_kind(raw)}); twin/door-aware {len(aware)} ({by_kind(aware)}); "
              f"the list's header: {read_list()[0].get('findings')}")
        print(f"engine_lines: raw {lines}; twin-aware {lines_aware} (a twin counted past its original's lines); "
              f"the list's header: {read_list()[0].get('engine_lines')}")
        for rel, base, n in grew:
            print(f"twin grew past its original: {rel} {n} code lines (its original: {base})")
        return 0
    if a.write_list:
        print(f"{LIST.name}: {write_list()} findings")
        return 0
    if a.release:
        return release_gate(REPO, installed_library())
    for kind, path, symbol, detail in scan(REPO, installed_library()):
        print(f"{kind}\t{path}\t{symbol}\t{detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
