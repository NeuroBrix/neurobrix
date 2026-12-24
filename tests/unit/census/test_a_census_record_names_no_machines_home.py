"""A census input record names the files it read relative to the engine's home (`home:`), the catalogue (`cache:`) or
the repository (`repo:`), never by a machine's home directory: the committed records held 266 paths under
~/.neurobrix and 49 under ~/.neurobrix, shipped in the wheel (the owner, 2026-11-07). The reader
resolves `home:` against this machine's engine home, so a record moves only where a file did.

A file under no root (the image of a request, read where the campaign keeps it) is recorded by its name and its
fingerprint; the reader cannot find it again, so its model is derived again.

What this test would do if the code were wrong: a file under ~/.neurobrix recorded absolute (red), `home:` not resolved
back (red), a file under no root recorded by its path or read as unmoved (red), a committed record naming a file by a
path (red)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))

import census_inputs as CI                     # noqa: E402


def test_a_file_of_the_engine_home_is_recorded_relative_and_read_back(monkeypatch, tmp_path, workshop_roles):
    home = tmp_path / "engine_home"
    (home / "calibration" / "M").mkdir(parents=True)
    f = home / "calibration" / "M" / "transformer.json"
    f.write_text("{}")
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    from neurobrix.core import paths
    monkeypatch.setattr(paths, "neurobrix_home", lambda: home)
    monkeypatch.setattr(paths, "cache_dir", lambda: home / "cache")
    workshop_roles("communication")    # the fourth root a record knows (`comm:`), no file of this cell's: pinned here
    assert CI._rel(f) == "home:calibration/M/transformer.json"
    assert CI._abs("home:calibration/M/transformer.json") == f


def test_a_file_under_no_root_is_recorded_by_its_name_and_is_derived_again(monkeypatch, tmp_path, workshop_roles):
    workshop_roles("communication")
    f = tmp_path / "assets" / "bridge.png"
    f.parent.mkdir()
    f.write_bytes(b"a picture")
    _units, files = CI.units_and_files({"codes": [], "mods": [], "reads": [str(f)]})
    assert files == {"file:bridge.png": CI._file_sha(f)}
    monkeypatch.chdir(f.parent)
    assert "file:bridge.png" in CI.static_move({"units": {}, "files": files})


def test_every_file_of_a_committed_record_is_under_a_root_the_reader_finds():
    for p in (REPO / "src" / "neurobrix" / "config" / "census").rglob("*.inputs.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            assert not [n for n in r["files"] if n.partition(":")[0] not in ("lib", "repo", "cache", "home", "comm")], (
                p, r["model"])
