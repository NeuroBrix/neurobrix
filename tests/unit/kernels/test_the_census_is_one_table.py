"""The census is ONE table per vendor profile and memory class: rows with fixed columns, sorted,
de-duplicated, a model's rows replaced - never added to - when its container is censused again.

What each test would do if the code were wrong: a writer that appended would keep a rebuilt model's
old rows (the replace test fails); a reader that accepted a row without a column would let a table
lose the container sha or the mode unnoticed (the refusal test fails); two tables written for two
classes in one file would answer a 16 GB question with a 32 GB row (the path test fails); a writer
keeping one row per (op, key) would grow a transformer's table by its layer count (the ops test
fails); a reader accepting the old schema would let an unconverted table pass for a converted one, and
a migration that dropped an op or a rung would lose what the census measured (the migration tests fail).
(Seen red: the write identity with the op put back.)
"""
from __future__ import annotations

import pytest

from neurobrix.kernels import census_table as T
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402


def _row(model, key, container="aaaa", mode="triton", rung=16384):
    return {"model": model, "container": container, "mode": mode, "rungs_mb": [rung], "ops": [None],
            "kernel": "matmul", "key": key, "tool": "t"}


K1 = "(19, 2048, 2048, True, True, 'fp16', 'fp16', 'fp16')"
K2 = "(64, 2048, 2048, True, True, 'fp16', 'fp16', 'fp16')"


def test_one_table_per_profile_and_class(tmp_path):
    assert T.table_path("nvidia", "volta", 16, tmp_path) != T.table_path("nvidia", "volta", 32, tmp_path)
    assert T.table_path("nvidia", "volta", 16, tmp_path).name == "16g.jsonl"


def test_rows_are_sorted_and_deduplicated(tmp_path):
    p = tmp_path / "t.jsonl"
    n = T.write(p, [_row("B", K1), _row("A", K2, rung=8192), _row("A", K2)])
    assert n == 2
    assert [r["rungs_mb"] for r in T.read(p)] == [[8192, 16384], [16384]]
    assert [r["model"] for r in T.read(p)] == ["A", "B"]


def test_a_model_censused_again_replaces_its_rows(tmp_path):
    p = tmp_path / "t.jsonl"
    T.write(p, [_row("A", K1, container="old"), _row("B", K1)])
    removed, written = T.replace_model(p, "A", [_row("A", K2, container="new")])
    rows = T.read(p)
    assert (removed, written) == (1, 1)
    assert {(r["model"], r["key"], r["container"]) for r in rows} == {("A", K2, "new"), ("B", K1, "aaaa")}


def test_a_row_without_a_column_is_refused(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"model": "A", "kernel": "k", "key": "(1,)"}\n')
    with pytest.raises(ValueError, match="without"):
        T.read(p)


def test_a_column_the_table_no_longer_holds_is_refused_by_name_and_migrated_once(workshop_configuration, tmp_path):
    """The `dtype` column repeated what the key names (6.4 MB of a table a git host refuses past 100 MB)."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    p = tmp_path / "16g.jsonl"
    T.write(p, [_row("A", K1), _row("A", K2)])
    now = p.read_bytes()
    p.write_text("".join(json.dumps(dict(json.loads(line), dtype="fp16")) + "\n" for line in now.decode().splitlines()))
    with pytest.raises(ValueError, match=r"a row with \['dtype'\].*migrate"):
        T.read(p)
    tool = Path(__file__).resolve().parents[3] / "tools" / "census_table.py"
    said = [subprocess.run([sys.executable, str(tool), "migrate", str(p)], capture_output=True, text=True, check=True).stdout
            for _ in range(2)]
    assert p.read_bytes() == now
    assert "2 of 2 rows converted" in said[0] and "already converted (2 rows)" in said[1]


def test_a_key_is_found_by_its_line(tmp_path):
    T.write(T.table_path("nvidia", "volta", 16, tmp_path), [_row("A", K1)])
    path, rows = T.rows_for("matmul", K1, "nvidia", "volta", 16, tmp_path)
    assert [r["model"] for r in rows] == ["A"]
    assert T.rows_for("matmul", K2, "nvidia", "volta", 16, tmp_path)[1] == []


def test_consolidation_reads_a_logs_dir_and_skips_foreign_json(tmp_path, monkeypatch):
    """The Mac's campaigns (2026-09-28 20:51): key files straight in a logs directory, beside JSON lists
    that are not census documents. Consolidation must read the former and step over the latter."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    with the_workshop_configuration():
        import census_table as CT
    src = tmp_path / "logs_x"
    src.mkdir()
    (src / "perf_keys.json").write_text(json.dumps(["not", "a", "census"]))
    (src / "census.json").write_text(json.dumps({"models": {"M": {"graph_sha": "abc"}}}))
    (src / "M.triton.walk.keys").write_text(f"matmul::{K1}\n")
    by_model, unhashed = CT.rows_of_source(src, "t")
    assert list(by_model) == ["M"] and by_model["M"][0]["mode"] == "triton" and not unhashed


def _replace_many(args):
    path, model = args
    from pathlib import Path
    from neurobrix.kernels import census_table as TT
    TT.replace_model(Path(path), model, [_row(model, K1), _row(model, K2)])


def test_many_writers_lose_no_model(tmp_path):
    """One census process per model writing one class table (2026-09-28 21:56): every model's rows
    survive. Without the lock, a read-modify-write that raced another dropped its rows."""
    import multiprocessing as mp
    p = tmp_path / "t.jsonl"
    models = [f"M{i:02d}" for i in range(24)]
    with mp.Pool(8) as pool:
        pool.map(_replace_many, [(str(p), m) for m in models])
    assert sorted({r["model"] for r in T.read(p)}) == models


def test_one_row_per_key_with_every_op_that_formed_it(tmp_path):
    p = tmp_path / "t.jsonl"
    a, b, c = _row("A", K1), _row("A", K1, rung=8192), _row("A", K1)
    a["ops"], b["ops"], c["ops"] = ["aten.mm::9"], ["aten.mm::7"], [None]
    assert T.write(p, [a, b, c]) == 1
    (row,) = T.read(p)
    assert row["ops"] == [None, "aten.mm::7", "aten.mm::9"]
    assert row["rungs_mb"] == [8192, 16384]
    with pytest.raises(ValueError, match="ops must be a list"):
        T.write(p, [dict(a, ops="aten.mm::9")])


def _old_row(model, key, op, rung):
    r = _row(model, key, rung=rung)
    del r["ops"]
    r["op"] = op
    return r


def test_an_old_schema_table_is_refused_by_name_and_migrated_once(workshop_configuration, tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    p = tmp_path / "16g.jsonl"
    old = [_old_row("A", K1, "aten.mm::7", 16384), _old_row("A", K1, "aten.mm::9", 8192),
           _old_row("A", K2, None, 16384), _old_row("B", K1, "aten.mm::7", 16384)]
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in old))
    with pytest.raises(ValueError, match="census_table.py migrate"):
        T.read(p)
    tool = Path(__file__).resolve().parents[3] / "tools" / "census_table.py"
    for _ in range(2):                                   # the second run finds nothing to convert
        r = subprocess.run([sys.executable, str(tool), "migrate", str(p)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    rows = T.read(p)
    got = [(r["model"], r["key"][:4], r["ops"], r["rungs_mb"]) for r in rows]
    assert got == [("A", "(19,", ["aten.mm::7", "aten.mm::9"], [8192, 16384]),
                   ("A", "(64,", [None], [16384]),
                   ("B", "(19,", ["aten.mm::7"], [16384])]


def test_a_census_replaces_the_rows_under_the_container_s_former_name(tmp_path):
    """A census of a renamed container replaces its rows under the names it held before (tools/container_renames):
    a table holds today's names only. What it would do if the code were wrong: the former name's rows kept beside
    the new ones - one model under two names (SANA-Video_2B_720p, 76 / 112 rows on the V100 tables, 2026-11-03) - RED."""
    p = tmp_path / "16g.jsonl"
    T.write(p, [_row("Old-Diffusers", K1), _row("New", K1), _row("B", K2)])
    removed, written = T.replace_model(p, "New", [_row("New", K2)], former=["Old-Diffusers"])
    assert (removed, written) == (2, 1)
    assert {(r["model"], r["key"]) for r in T.read(p)} == {("New", K2), ("B", K2)}


def test_the_ops_column_holds_one_entry_per_name_with_its_numbers_as_ranges(tmp_path):
    """What it would do if the code were wrong: a list of every uid in the file (150 MB a class table), a range one
    short or one long, a None or a number-less uid lost or read as a range - RED."""
    import json
    ops = [None, "a::0", "a::1", "a::2", "a::9", "a::10", "a::100", "b::7", "flow", "c::x", "c::007", "d::e::3", "d::e::4"]
    p = tmp_path / "t.jsonl"
    T.write(p, [dict(_row("A", K1), ops=ops)])
    held = json.loads(p.read_text())["ops"]
    assert held == [None, "a::0-2,9-10,100", "b::7", "c::007", "c::x", "d::e::3-4", "flow"]
    (row,) = T.read(p)
    assert row["ops"] == sorted(ops, key=lambda o: (o is not None, o or ""))


@pytest.mark.parametrize("uid", ["aten.mm::1-4", "aten.mm::1,3"])
def test_a_uid_that_reads_as_a_range_is_refused(uid, tmp_path):
    """Written as it is, it would come back as uids no graph holds."""
    p = tmp_path / "t.jsonl"
    with pytest.raises(ValueError, match="reads as a range"):
        T.write(p, [dict(_row("A", K1), ops=[uid])])
    assert not p.exists()


def test_a_table_that_lists_every_uid_is_refused_and_migrated_once(workshop_configuration, tmp_path):
    """The column before the ranges: no double reading, the error names the conversion, which loses no uid."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    p = tmp_path / "16g.jsonl"
    listed = [dict(_row("A", K1), ops=[None, "m::1-2,4"]), dict(_row("A", K2), ops=["n::3", "n::5"])]
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in listed))
    with pytest.raises(ValueError, match="census_table.py migrate"):
        T.read(p)
    tool = Path(__file__).resolve().parents[3] / "tools" / "census_table.py"
    said = []
    for _ in range(2):
        r = subprocess.run([sys.executable, str(tool), "migrate", str(p)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        said.append(r.stdout)
    assert "1 of 2 rows converted" in said[0] and "already converted" in said[1]
    assert [r["ops"] for r in T.read(p)] == [[None, "m::1", "m::2", "m::4"], ["n::3", "n::5"]]


def _committed_tables():
    return sorted(p for p in T.ROOT.glob("*/*/*g.jsonl"))


def test_the_committed_tables_are_found():
    assert {"/".join(p.parts[-3:]) for p in _committed_tables()} >= {
        "apple/apple_m4_pro/18g.jsonl", "nvidia/volta/16g.jsonl", "nvidia/volta/32g.jsonl"}


@pytest.mark.parametrize("table", _committed_tables(), ids=lambda p: "/".join(p.parts[-3:]))
def test_a_committed_table_is_what_the_writer_writes(table, tmp_path):
    """Every committed table reads, and written again it is the same file byte for byte: the column goes both ways on
    every row the catalogue holds. A git host refuses a file past 100 MB."""
    again = tmp_path / table.name
    T.write(again, T.read(table))
    assert again.read_bytes() == table.read_bytes()
    assert table.stat().st_size < 100_000_000
