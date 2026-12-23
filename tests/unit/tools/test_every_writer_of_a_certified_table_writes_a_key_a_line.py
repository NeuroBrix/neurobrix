"""Every program that writes a certified table writes it through the library's one writer, one line for each key
(`nbxtensor.ops.autotune_certified.write_document`): a table written otherwise turns a change of one key into a change of
thousands of lines, which no reader of a change can follow.

What would these do if the code were wrong? A writer that goes back to its own `json.dumps` -> its case RED (each is run as
it is called, on a small table); a new program that writes one its own way -> the reading of the sources RED."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
from nbxtensor.ops import autotune_certified as C

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
K1, K2 = "(1, 'fp32')", "(2, 'fp32')"
OLD, NEW = "5690465c1234567", "content-0c61dc742284af40"


def _entry(n, mem=16, epoch=C.BITS_EPOCH):
    return {"config": {"kwargs": {"BLOCK": 1}, "num_warps": 4, "num_stages": 2, "num_ctas": 1, "maxnreg": None}, "excluded": [],
            "proof": {"date": "2026-11-01T00:00:00+00:00", "engine_version": "0", "shape": [n, "fp32"], "deviation": 0.0,
                      "backend": {"triton": "3.8.0", "name": "cuda", "backend_hash": OLD}, "tolerance": 1e-4, "oracle": "fp64",
                      "machine": {"device": {"memory_mb": mem * 1024}, "clocks_mhz": {"0": {"graphics": 1290}}},
                      "built": {"gpu": True}, **({"bits_epoch": epoch} if epoch else {})}}


def _table(root, entries, kernel="toy_kernel", dtype="fp32"):
    path = root / "nvidia" / "volta" / f"{kernel}.{dtype}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format": C.FORMAT, "vendor": "nvidia", "profile": "volta", "kernel": kernel, "dtype": dtype,
                                "entries": entries}, indent=1), encoding="utf-8")
    return path


def _tool(name, *args):
    run = subprocess.run([sys.executable, str(REPO / "tools" / name), *map(str, args)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def _certifier(tmp_path):
    from neurobrix.triton.kernels import autotune_certify
    path = _table(tmp_path, {K1: _entry(1)})
    autotune_certify._write_file(path, "nvidia", "volta", "toy_kernel", "fp32", {K2: _entry(2)})
    return path


def _epoch_replacement(tmp_path):
    import certified_epoch_stamp as S
    path = _table(tmp_path / "shipped", {K1: _entry(1, epoch=None), K2: _entry(2, epoch=None)})
    _table(tmp_path / "draft", {K1: _entry(1), K2: _entry(2)})
    (tmp_path / "draft" / S.LEDGER).write_text("file\tkey\tmemory_class\toutcome\tseconds\treason\tdate\n")
    done = S.run(tmp_path / "shipped", tmp_path / "draft", tmp_path / "t.tsv", tmp_path / "r.tsv", apply=True, say=lambda *_: None)
    assert done["replaced"] == ["nvidia/volta/toy_kernel.fp32.json"]
    return path


def _epoch_addition(tmp_path):
    import certified_epoch_stamp as S
    path = _table(tmp_path / "shipped", {K1: _entry(1)})
    _table(tmp_path / "draft", {K2: _entry(2)})
    assert S.add(tmp_path / "shipped", [tmp_path / "draft"], tmp_path / "t.tsv", apply=True, say=lambda *_: None)["written"]
    return path


def _class_merge(tmp_path):
    src, path = _table(tmp_path / "src", {K2: _entry(2, 32)}), _table(tmp_path / "dst", {K1: _entry(1)})
    _tool("merge_certified_class.py", "--from", src.parent, "--into", path.parent, "--class", 32, "--apply")
    return path


def _generator_rename(tmp_path):
    path = _table(tmp_path, {K1: _entry(1), K2: _entry(2)})
    _tool("certified_rename_generator.py", "--dir", path.parent, "--from", OLD, "--to", NEW, "--evidence", "test")
    assert NEW in path.read_text(encoding="utf-8")
    return path


def _retirement(tmp_path):
    path, table = _table(tmp_path, {K1: _entry(1), K2: _entry(2), "(3, 'fp32')": _entry(3)}), tmp_path / "16g.jsonl"
    table.write_text("".join(json.dumps({"model": "m", "kernel": "toy_kernel", "key": k}) + "\n" for k in (K1, K2)))
    _tool("census_retire_unreachable.py", "--certified-dir", path.parent, "--table", table, "--record-dir", tmp_path / "rec",
          "--record-doc", tmp_path / "doc.md")
    return path


def _key_migration(tmp_path):
    import migrate_conv_fp16_key as M
    key = (*range(16), False, "fp16")
    path = _table(tmp_path, {C.key_repr(key): _entry(1), K2: _entry(2)}, kernel=M.KERNEL, dtype="fp16")
    assert M.migrate_directory(path.parent, dry=False) == 1
    return path


@pytest.mark.parametrize("written", [_certifier, _epoch_replacement, _epoch_addition, _class_merge, _generator_rename,
                                     _retirement, _key_migration], ids=lambda f: f.__name__.strip("_"))
def test_a_table_is_written_with_a_key_a_line(written, tmp_path):
    text = written(tmp_path).read_text(encoding="utf-8")
    doc = json.loads(text)
    assert len(doc["entries"]) == 2 and text == C.document_text(doc)


def test_what_a_key_holds_keeps_its_order_and_its_lines_end_alike_on_every_system(tmp_path):
    """The order inside a key is the certifier's, never the alphabet's; a value json does not know is written as its text."""
    path = tmp_path / "k.fp32.json"
    C.write_document(path, {"format": C.FORMAT, "entries": {K1: {"proof": {"z": 1, "a": Path("b")}, "config": {}}}})
    raw = path.read_bytes()
    assert b"\r" not in raw and list(json.loads(raw)["entries"][K1]) == ["proof", "config"]
    assert list(json.loads(raw)["entries"][K1]["proof"].items()) == [("z", 1), ("a", "b")]


#: the indented json that the programs that know the certified tables write, none of it a table: (file, function) -> what it is
OTHER_JSON = {
    ("tools/catalogue_state_report.py", "blind_axes"): "the report's own cache",
    ("tools/cell_missing_keys.py", "main"): "the report of the keys a cell misses",
    ("tools/census_retire_unreachable.py", "main_outside_the_table"): "the record of what was retired",
    ("tools/census_retire_unreachable.py", "main"): "the same record, and the census",
    ("tools/certified_census.py", "write_json_atomic"): "a census",
}


def _indented_json(tree):
    """The functions of a module that call `json.dump` or `json.dumps` with an indent and write what it gives."""
    for node in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            written = [call] if call.func.attr == "dump" else [
                n for a in call.args for n in ast.walk(a) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "dumps"
            ] if call.func.attr in ("write_text", "write") else []
            if any(k.arg == "indent" for n in written for k in n.keywords):
                yield node.name


def test_no_other_program_writes_a_table_its_own_way():
    found = set()
    for top in ("src/neurobrix", "tools"):
        for path in sorted((REPO / top).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if "autotune_certified" in source:
                found |= {(path.relative_to(REPO).as_posix(), name) for name in _indented_json(ast.parse(source))}
    assert found == set(OTHER_JSON), "a certified table is written by autotune_certified.write_document; any other json is named here"
