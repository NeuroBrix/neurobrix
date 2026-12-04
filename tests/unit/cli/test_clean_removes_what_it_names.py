"""`neurobrix clean` removes what it names, counts what it removes, and touches nothing held.

The desktop app's Settings > Storage calls `neurobrix clean --store|--cache|--all`. Before this brick:

  * `--store` removed only `*.nbx`: the partial of a broken download (`*.nbx.part`) and an archive kept aside as
    unverified (`*.nbx.unverified`) stayed, so "free the store" left the broken download it was asked about;
  * `--cache` counted the installed models but removed EVERY directory under the cache — another import's staging
    tree, the processors' folder — and stated a size that was not what it freed;
  * nothing asked whether an import or a serve held what was about to be removed;
  * there was no record for a client and no preview.

Every test here was red on the code before it (no `--json` / `--dry-run` flag, the partials left, the staging tree
and the processors' folder removed, a held lock or a running serve not refused). All in tmp dirs: no home, no GPU.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

import neurobrix.cli.commands.registry as reg
from neurobrix.cli import create_parser


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    store, cache = tmp_path / "store", tmp_path / "cache"
    store.mkdir()
    cache.mkdir()
    monkeypatch.setattr(reg, "STORE_DIR", store)
    monkeypatch.setattr(reg, "CACHE_DIR", cache)
    from neurobrix.serving.client import DaemonClient
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: False))
    return store, cache


def _file(path: Path, size: int, age_s: float = 3600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    then = time.time() - age_s
    os.utime(path, (then, then))
    return path


def _model(cache: Path, name: str, size: int) -> Path:
    d = cache / name
    _file(d / "manifest.json", 10)
    _file(d / "weights" / "w.bin", size)
    return d


def _clean(capsys, *argv, answer=None, monkeypatch=None):
    """Run `clean` in-process: (rc, stdout, stderr)."""
    if answer is not None:
        monkeypatch.setattr("builtins.input", lambda *_: answer)
    args = create_parser().parse_args(["clean", *argv])
    rc = 0
    try:
        reg.cmd_clean(args)
    except SystemExit as e:
        rc = int(e.code or 0)
    out, err = capsys.readouterr()
    return rc, out, err


def _store_leftovers(store):
    return (_file(store / "a.nbx", 100), _file(store / "b.nbx.part", 40), _file(store / "c.nbx.unverified", 7))


def test_store_removes_the_leftovers_of_a_broken_download(dirs, capsys):
    store, _ = dirs
    a, part, unverified = _store_leftovers(store)
    mine = _file(store / "notes.txt", 3)
    rc, out, _ = _clean(capsys, "--store", "-y")
    assert rc == 0
    assert not a.exists() and not part.exists() and not unverified.exists()
    assert mine.exists()                                     # not a kind clean names: left
    assert "1 archives" in out and "1 partials" in out and "1 unverified" in out


def test_cache_removes_only_installed_models_and_counts_exactly_them(dirs, capsys):
    _, cache = dirs
    m1, m2 = _model(cache, "M1", 1000), _model(cache, "M2", 500)
    staging = _model(cache, "M3.installing.otherhost.4242", 300)      # another import's tree, manifest and all
    processors = _file(cache / "processors" / "tok.bin", 50)
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    assert rc == 0
    assert not m1.exists() and not m2.exists()
    assert staging.exists() and processors.exists()
    rec = json.loads(out)
    assert rec["cache"] == {"dir": str(cache), "models": 2, "bytes": 1010 + 510}
    assert rec["freed_bytes"] == 1520 and rec["store"] is None and rec["dry_run"] is False


def test_the_skipped_install_artefacts_are_named(dirs, capsys):
    _, cache = dirs
    _model(cache, "M1", 10)
    _model(cache, "M3.installing.otherhost.4242", 30)
    rc, out, _ = _clean(capsys, "--cache", "-y")
    assert rc == 0 and "M3.installing.otherhost.4242" in out


def test_a_held_install_lock_refuses_and_deletes_nothing(dirs, capsys, caplog):
    store, cache = dirs
    m1 = _model(cache, "M1", 10)
    a, part, unverified = _store_leftovers(store)
    lock = cache / "M2.lock"
    lock.mkdir()
    (lock / "owner.json").write_text(json.dumps({"host": "another-host", "pid": 7, "started": time.time()}))
    rc, out, _ = _clean(capsys, "--all", "-y", "--json")
    assert rc == 1
    assert m1.exists() and a.exists() and part.exists() and unverified.exists()
    rec = json.loads(out)
    assert "M2" in rec["error"] and "another-host" in rec["error"]
    assert "nothing was deleted" in caplog.text            # the human refusal, on the log (stderr)


def test_a_partial_being_written_refuses_the_store(dirs, capsys):
    store, _ = dirs
    a = _file(store / "a.nbx", 100)
    live = _file(store / "big.nbx.part", 40, age_s=1)
    rc, out, _ = _clean(capsys, "--store", "-y", "--json")
    assert rc == 1 and a.exists() and live.exists()
    assert "big.nbx.part" in json.loads(out)["error"]


def test_a_running_serve_refuses_the_cache_not_the_store(dirs, capsys, monkeypatch):
    store, cache = dirs
    m1 = _model(cache, "M1", 10)
    a = _file(store / "a.nbx", 100)
    from neurobrix.serving.client import DaemonClient
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 4242))
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    assert rc == 1 and m1.exists()
    assert "neurobrix serve" in json.loads(out)["error"] and "4242" in json.loads(out)["error"]
    rc, _, _ = _clean(capsys, "--store", "-y")
    assert rc == 0 and not a.exists()


def test_a_dry_run_previews_the_record_and_deletes_nothing(dirs, capsys):
    store, cache = dirs
    m1 = _model(cache, "M1", 1000)
    a, part, unverified = _store_leftovers(store)
    rc, out, err = _clean(capsys, "--all", "--dry-run", "--json")
    assert rc == 0
    assert m1.exists() and a.exists() and part.exists() and unverified.exists()
    rec = json.loads(out)                                    # ONE record: the whole stdout parses
    assert rec["schema"] == "neurobrix.clean/1"
    del rec["schema"], rec["engine"]
    assert rec == {"dry_run": True,
                   "store": {"dir": str(store), "archives": 1, "partials": 1, "unverified": 1, "bytes": 147},
                   "cache": {"dir": str(cache), "models": 1, "bytes": 1010},
                   "freed_bytes": 0}
    assert "dry run" in err                                  # the human lines went to stderr


def test_a_run_records_what_it_removed(dirs, capsys):
    store, _ = dirs
    _store_leftovers(store)
    rc, out, _ = _clean(capsys, "--store", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and rec["dry_run"] is False and rec["cache"] is None
    assert rec["store"]["bytes"] == 147 and rec["freed_bytes"] == 147
    assert not any(store.iterdir())


def test_json_without_yes_or_dry_run_is_refused(dirs, capsys):
    store, _ = dirs
    a = _file(store / "a.nbx", 100)
    rc, out, _ = _clean(capsys, "--store", "--json")
    assert rc == 1 and a.exists() and "error" in json.loads(out)


def test_without_yes_the_prompt_still_guards(dirs, capsys, monkeypatch):
    store, _ = dirs
    a = _file(store / "a.nbx", 100)
    rc, out, _ = _clean(capsys, "--store", answer="n", monkeypatch=monkeypatch)
    assert rc == 0 and a.exists() and "Cancelled." in out
