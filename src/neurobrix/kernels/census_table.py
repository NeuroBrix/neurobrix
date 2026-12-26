"""THE census table - one per vendor profile and memory class, committed, the single source of truth.

The owner's method (2026-09-28 20:06): the census extracts from every container every kernel key its
runs will form, the certifier certifies exactly that list, and a confirmation run is served from the
certified directory alone. This module is the one reader and writer of the list:

    config/census/<vendor>/<profile>/<memory class>g.jsonl

one JSON object per line, one line per (model, mode, kernel, key), sorted, with these columns:

    model      the container's name
    container  the sha the census computed over the container's graph.json files - a rebuild changes
               it, and the model's rows are replaced, never added to
    mode       the served mode that formed the key (triton, triton-sequential)
    rungs_mb   the memory budgets the shadow planned under when it formed the key, ascending (a key
               formed only at small rungs is a tiled plan's shape class; its reason to exist); None
               for the profile's own budget
    ops        the graph ops that formed it (op uids), sorted; a None among them for a key formed
               outside any graph op (a flow's own call) or consolidated from a census taken before the
               shadow recorded ops. One row per key with the LIST, never one row per (op, key): a
               transformer forms one key in every layer, and a row per op made a class table ~15 MB.
               In the file the numbered uids of one name are ONE entry, `aten.mm::0-14,100` for
               `aten.mm::0` to `aten.mm::14` and `aten.mm::100` (a list of them passed 100 MB a class
               table); None and a uid without a number are written as they are. `write` codes the
               list and `read` gives the uids back: no caller sees an entry
    kernel     the kernel's qualified name
    key        the key tuple as the certifier reads it (`key_repr`) - the bucketed shape class
    dtype      the dtypes the key names, in order
    tool       the census tool's tree revision

The census tool writes it, the certifier reads it and nothing else, and a confirmation run's refusal
(`autotune_certified.census_row`) names the row that should have held a missing key. No torch, no
device: a table is data.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

COLUMNS = ("model", "container", "mode", "rungs_mb", "ops", "kernel", "key", "dtype", "tool")

#: The table's root inside the engine package, beside the certified directory. Tests redirect it.
ROOT = Path(__file__).resolve().parents[1] / "config" / "census"


def table_path(vendor: str, profile: str, memory_class: int, root: Optional[Path] = None) -> Path:
    return (root or ROOT) / vendor / profile / f"{int(memory_class)}g.jsonl"


def key_line(kernel_qual: str, key_repr_text: str) -> str:
    """The key as one line - the form the certifier reads and the census records."""
    return f"{kernel_qual}::{key_repr_text}"


def dtypes_of(key_repr_text: str) -> str:
    """The dtype names a key carries, in order ('fp16,fp16,fp32'), read from its repr."""
    import ast
    try:
        tup = ast.literal_eval(key_repr_text)
    except (ValueError, SyntaxError):
        return ""
    return ",".join(x for x in tup if isinstance(x, str))


def _required(path: Path) -> Path:
    """`path`, or FileNotFoundError naming it - never read as an empty table (0.6.10 shipped without its tables and
    Prism planned as if no model had a chunk record, in silence)."""
    if not path.exists():
        raise FileNotFoundError(f"census file missing: {path} - the package carries every census table of the "
                                 f"hardware it names; a missing one is a broken install (reinstall neurobrix) or a "
                                 f"census not taken yet (python tools/derived_census.py table)")
    return path


def census_declared(vendor: str, profile: str) -> bool:
    """Whether this hardware has a census at all, read from what the package ships whatever its census files: a
    certified directory (`config/autotune/<vendor>/<profile>/`) is certified FROM a census, so its hardware has one.
    A profile without one is a fact, said by the caller; a declared one with a census file missing is a broken install
    (FileNotFoundError). Read from the census directory itself, 0.6.10's wheel - shipped without its census files,
    hence without that directory - would again have read as "no census for this hardware"."""
    return (ROOT.parent / "autotune" / vendor / profile).is_dir()


def read(path: Path) -> List[Dict]:
    """Every row of a table file; a missing file is FileNotFoundError, an unreadable line an error."""
    _required(path)
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{n}: not a table row ({exc})") from exc
        if "op" in row and "ops" not in row:
            raise ValueError(f"{path}:{n}: a row of the one-row-per-op schema - convert the table once with "
                             f"`python tools/census_table.py migrate {path}`")
        missing = [c for c in COLUMNS if c not in row]
        if missing:
            raise ValueError(f"{path}:{n}: a row without {missing}")
        if not ops_are_coded(row["ops"]):
            raise ValueError(f"{path}:{n}: an ops column that lists every uid of a name - convert the table once with "
                             f"`python tools/census_table.py migrate {path}`")
        row["ops"] = decode_ops(row["ops"])
        rows.append(row)
    return rows


def _sort_key(row: Dict) -> Tuple:
    return (row["model"], row["mode"], row["kernel"], row["key"])


def _ops(ops: Iterable[Optional[str]]) -> List[Optional[str]]:
    """The ops column's canonical form: distinct, None first, then by uid."""
    return sorted(set(ops), key=lambda o: (o is not None, o or ""))


#: A numbered entry of the ops column: a uid's name, then its numbers as ascending ranges.
_NUMBERS = r"(?:0|[1-9][0-9]*)"
_ENTRY = re.compile(rf"(.*)::({_NUMBERS}(?:-{_NUMBERS})?(?:,{_NUMBERS}(?:-{_NUMBERS})?)*)", re.DOTALL)


def encode_ops(ops: Iterable[Optional[str]]) -> List[Optional[str]]:
    """The ops column as the file holds it: one entry per uid name, its numbers as ranges, in `_ops` order."""
    numbers: Dict[str, List[int]] = {}
    out: List[Optional[str]] = []
    for op in set(ops):
        entry = _ENTRY.fullmatch(op) if op is not None else None
        if entry is None:
            out.append(op)
        elif entry[2].isdigit():
            numbers.setdefault(entry[1], []).append(int(entry[2]))
        else:
            raise ValueError(f"an op uid that reads as a range of uids: {op!r}")
    for name, held in numbers.items():
        spans: List[List[int]] = []
        for n in sorted(held):
            if spans and n == spans[-1][1] + 1:
                spans[-1][1] = n
            else:
                spans.append([n, n])
        out.append(f"{name}::" + ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans))
    return _ops(out)


def ops_are_coded(entries: Iterable[Optional[str]]) -> bool:
    """Whether a file's ops column holds one entry per numbered name; two of one name are the list of uids."""
    names = [m[1] for m in (_ENTRY.fullmatch(e) for e in entries if e is not None) if m]
    return len(names) == len(set(names))


def decode_ops(entries: Iterable[Optional[str]]) -> List[Optional[str]]:
    """The op uids of a file's ops column, in `_ops` order (`encode_ops` read back)."""
    out: List[Optional[str]] = []
    for e in entries:
        entry = _ENTRY.fullmatch(e) if e is not None else None
        if entry is None:
            out.append(e)
            continue
        for span in entry[2].split(","):
            first, _, last = span.partition("-")
            out.extend(f"{entry[1]}::{n}" for n in range(int(first), int(last or first) + 1))
    return _ops(out)


def write(path: Path, rows: Iterable[Dict]) -> int:
    """Write the table, sorted, one row per (model, mode, kernel, key) - the ops and the rungs of
    duplicate rows merged into one list each - atomically, readable by all. Returns the row count."""
    merged: Dict[Tuple, Dict] = {}
    for r in rows:
        row = {c: r.get(c) for c in COLUMNS}
        if row["ops"] is None or isinstance(row["ops"], str):
            raise ValueError(f"a row's ops must be a list of op uids (None for no op): {row['ops']!r}")
        row["ops"] = _ops(row["ops"])
        ident = (row["model"], row["mode"], row["kernel"], row["key"])
        prev = merged.get(ident)
        if prev is None:
            merged[ident] = row
            continue
        prev["ops"] = _ops(prev["ops"] + row["ops"])
        if prev["rungs_mb"] is not None and row["rungs_mb"] is not None:
            prev["rungs_mb"] = sorted(set(prev["rungs_mb"]) | set(row["rungs_mb"]))
        else:
            prev["rungs_mb"] = None     # formed under the profile's own budget too: no rung is its reason
    out = sorted(merged.values(), key=_sort_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in out:
                fh.write(json.dumps({**row, "ops": encode_ops(row["ops"])}, sort_keys=True,
                                    separators=(",", ":")) + "\n")    # a git host refuses a file past 100 MB
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        # the table stays what it was; the half-written temporary never outlives the failure
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return len(out)


@contextlib.contextmanager
def locked(path: Path):
    """The table's exclusive lock, taken on the table's DIRECTORY (an flock on its descriptor): every
    read-modify-write of a table holds it - `replace_model` and every whole-table rewrite (consolidate,
    migrate). No file is created for it: a sidecar `<table>.lock` was left in the package directory by every
    write and shipped empty (the packaging test, 2026-11-08). Readers need none: `write` replaces the file
    atomically."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def replace_model(path: Path, model: str, rows: Iterable[Dict], keyless_ops: int = 0, former=()) -> Tuple[int, int]:
    """The model's rows replaced by `rows` (a new census of that container), every other model's kept:
    a rebuild replaces, never adds, and `former` names (container_renames) too. Returns (removed, written).

    `keyless_ops` is the derivation's PROOF that a model forms no key: the count of kernel-bearing ops it
    placed whose launcher key function returned no key (a profile's matrix unit carries its tile in the
    profile, never in an autotune key: volta-tensor-cores, 2026-10-08). Only with that proof may the
    rows be replaced by none.

    Under an exclusive lock beside the table: many census processes (one per model, the maintainer's
    2026-09-28 21:56) write one class table, and an unlocked read-modify-write lets the last writer
    drop the rows the others wrote in between."""
    rows = list(rows)
    if any(r.get("model") != model for r in rows):
        raise ValueError(f"replace_model({model!r}) was handed rows of another model")
    if not rows and keyless_ops <= 0:
        # A door, not a census: a census that formed no key (no mode asked, an empty key record, a
        # shadow that ran nothing) is not the knowledge that the model forms none - replacing its
        # rows by nothing unserved it silently (the tools audit, 2026-09-29).
        raise EmptyCensus(f"replace_model({model!r}): no rows - a census that formed no key is not the "
                          f"knowledge that the model forms none (no keyless op placed); its rows in {path.name} "
                          f"are kept")
    with locked(path):
        old = read(path) if path.exists() else []          # the writer creating the table's first rows
        kept = [r for r in old if r["model"] not in {model, *former}]
        write(path, kept + rows)
    return len(old) - len(kept), len(rows)


def inputs_path(path: Path) -> Path:
    """The table's input record beside it (`<cls>g.inputs.jsonl`): one line per model, what its rows were
    derived FROM - the plan of every derivation, the code the derivation executed and the files it read, each
    with its hash (tools/derived_census.py `table --only-moved` re-derives a model only where one moved)."""
    return path.with_name(path.name[:-len(".jsonl")] + ".inputs.jsonl")


def container_sha(cache_dir: Path) -> str:
    """The census's container hash (its `container` column): sha256 over every component's graph.json, the file name
    then its bytes, in sorted path order, 16 hex digits - a rebuild changes it. One function: the derived census
    writes it, Prism reads a model's chunk record against it."""
    import hashlib
    h = hashlib.sha256()
    for gp in sorted((Path(cache_dir) / "components").glob("*/graph.json")):
        h.update(gp.name.encode())
        h.update(gp.read_bytes())
    return h.hexdigest()[:16]


def chunks_path(path: Path) -> Path:
    """The table's prefill-chunk record beside it (`<cls>g.chunks.jsonl`): one line per (model, mode), the keys one
    session prefill chunk forms at every candidate size (`core/state/price.prefill_chunk_candidates`) - its graph at
    the chunk's rows and its attention over the cache at every whole-page key length - each with the certified file
    dtype it is served from and its op count. Derived by tools/derived_census.py; Prism prices the candidates from it
    (`pytorch/prism/prefill_chunk.py`)."""
    return path.with_name(path.name[:-len(".jsonl")] + ".chunks.jsonl")


def read_chunks(path: Path) -> Dict[Tuple[str, str], Dict]:
    """{(model, mode): its chunk record} of the table at `path`; a missing file is FileNotFoundError."""
    cp = _required(chunks_path(path))
    out = {}
    for n, line in enumerate(cp.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{cp}:{n}: not a chunk record ({exc})") from exc
            out[(rec["model"], rec["mode"])] = rec
    return out


def read_inputs(path: Path) -> Dict[str, Dict]:
    """{model: its input record} of the table at `path`; a missing record file is FileNotFoundError."""
    ip = _required(inputs_path(path))
    out = {}
    for n, line in enumerate(ip.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ip}:{n}: not an input record ({exc})") from exc
            out[rec["model"]] = rec
    return out


def replace_inputs(path: Path, model: str, record: Dict) -> None:
    """The model's input record replaced, every other model's kept, under the TABLE's lock (the rows and their
    record are written by the same writers), atomically."""
    if record.get("model") != model:
        raise ValueError(f"replace_inputs({model!r}) was handed the record of {record.get('model')!r}")
    ip = inputs_path(path)
    with locked(path):
        recs = read_inputs(path) if ip.exists() else {}    # the writer creating the record file
        recs[model] = record
        fd, tmp = tempfile.mkstemp(dir=str(ip.parent), prefix=ip.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for m in sorted(recs):
                    fh.write(json.dumps(recs[m], sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o644)
            os.replace(tmp, ip)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


class EmptyCensus(ValueError):
    """A model's rows would be replaced by none."""


_INDEX: Dict[Path, Tuple[float, Dict[str, List[Dict]]]] = {}


def rows_for(kernel_qual: str, key_repr_text: str, vendor: str, profile: str, memory_class: int,
             root: Optional[Path] = None) -> Tuple[Path, List[Dict]]:
    """(the table's path, its rows holding this key) - read once per file version."""
    path = table_path(vendor, profile, memory_class, root)
    mtime = path.stat().st_mtime if path.exists() else -1.0
    cached = _INDEX.get(path)
    if cached is None or cached[0] != mtime:
        index: Dict[str, List[Dict]] = {}
        for row in read(path):
            index.setdefault(key_line(row["kernel"], row["key"]), []).append(row)
        _INDEX[path] = (mtime, index)
    return path, _INDEX[path][1].get(key_line(kernel_qual, key_repr_text), [])

