"""Replay caches under the campaign roots merge into one census, the machine's first."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402
with the_workshop_configuration():
    import autotune_census_merge as M  # noqa: E402


def test_the_gates_own_sweeps_join_the_census(tmp_path, monkeypatch):
    machine = tmp_path / "machine"; machine.mkdir()
    (machine / M.CACHE_FILE).write_text(json.dumps({"k::a": {"cfg": 1}, "k::b": {"cfg": 2}}))
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(machine))          # the machine's cache, as the engine reads it
    gate = tmp_path / "campaign" / "Sana" / "autotune_replay"; gate.mkdir(parents=True)
    (gate / M.CACHE_FILE).write_text(json.dumps({"k::b": {"cfg": 9}, "k::4k": {"cfg": 3}}))
    paths = M.find_caches([tmp_path / "campaign"])
    assert paths[0] == machine / M.CACHE_FILE and len(paths) == 2
    census, added = M.merge(paths)
    assert set(census) == {"k::a", "k::b", "k::4k"} and census["k::b"] == {"cfg": 2}          # first seen keeps
    assert added[str(gate / M.CACHE_FILE)] == 1
    out = tmp_path / "census.json"
    assert M.main(["--out", str(out), "--roots", str(tmp_path / "campaign")]) == 0
    assert set(json.loads(out.read_text())) == {"k::a", "k::b", "k::4k"}


def test_the_machine_cache_is_the_engine_s_override_first_then_the_default(tmp_path, monkeypatch):
    """A merge with no --roots reads the cache the engine wrote: $NEUROBRIX_REPLAY_CACHE wherever it points, else the
    engine home's .cache/triton/replay_cache."""
    override, home = tmp_path / "anywhere", tmp_path / "home"
    default = home / ".cache" / "triton" / "replay_cache"
    for d, key in ((override, "k::override"), (default, "k::default")):
        d.mkdir(parents=True)
        (d / M.CACHE_FILE).write_text(json.dumps({key: {"cfg": 1}}))
    monkeypatch.setenv("NBX_ATELIER_ENGINE_HOME", str(home))
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(override))
    assert M.find_caches([]) == [override / M.CACHE_FILE]
    monkeypatch.delenv("NEUROBRIX_REPLAY_CACHE")
    assert M.find_caches([]) == [default / M.CACHE_FILE]
