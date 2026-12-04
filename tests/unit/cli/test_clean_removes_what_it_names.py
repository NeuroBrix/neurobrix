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

The second half was red on the first version of this brick, each on a fault a review found in it:

  * the survey was taken once, before the prompt: whatever started or changed while a person sat at it (an import
    that took its lock, a model swapped for a new copy) was deleted on the strength of the old survey;
  * a cache entry that is a symbolic link was counted as a model (its target's bytes too) and crashed the run;
  * a delete that failed midway left a model without its manifest under its own name, and reported nothing;
  * an OS error (a home that is missing or unreadable) printed no record under `--json`;
  * a partial was judged live by its mtime (a slow download can keep one unchanged for minutes), a reused daemon pid
    with its socket file left read as a running serve, a lock with no owner file refused forever, a dry run created
    the store and the cache, a relative home gave a relative `dir`.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

import neurobrix.cli.commands.registry as reg
from neurobrix.cli import create_parser
from neurobrix.serving.client import DaemonClient

_IS_RUNNING = DaemonClient.__dict__["is_running"]          # the real check, before the fixture stubs it


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    store, cache = tmp_path / "store", tmp_path / "cache"
    store.mkdir()
    cache.mkdir()
    monkeypatch.setattr(reg, "STORE_DIR", store)
    monkeypatch.setattr(reg, "CACHE_DIR", cache)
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
    assert rec["cache"] == {"dir": str(cache), "models": 2, "leftovers": 0, "bytes": 1010 + 510}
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


def _marker(store: Path, archive: str, pid: int) -> Path:
    """The marker a download holds beside its archive: `<archive>.download.lock/owner.json`, this host."""
    lock = store / f"{archive}.download.lock"
    lock.mkdir()
    (lock / "owner.json").write_text(json.dumps({"host": socket.gethostname(), "pid": pid, "started": time.time()}))
    return lock


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_a_download_holding_its_marker_refuses_the_store_whatever_the_partial_mtime(dirs, capsys):
    store, _ = dirs
    a = _file(store / "a.nbx", 100)
    live = _file(store / "big.nbx.part", 40, age_s=3600)     # a slow download: unchanged for an hour, still live
    _marker(store, "big.nbx", os.getpid())
    rc, out, _ = _clean(capsys, "--store", "-y", "--json")
    assert rc == 1 and a.exists() and live.exists()
    assert "big.nbx.part" in json.loads(out)["error"]


def test_a_dead_download_marker_leaves_its_partial_to_clean(dirs, capsys):
    store, _ = dirs
    part = _file(store / "big.nbx.part", 40, age_s=1)          # fresh, but nothing downloads it any more
    _marker(store, "big.nbx", _dead_pid())
    rc, out, _ = _clean(capsys, "--store", "-y", "--json")
    assert rc == 0 and not part.exists()
    assert json.loads(out)["store"]["partials"] == 1


def test_the_import_holds_the_marker_while_it_downloads_and_releases_it_even_on_failure(dirs, monkeypatch):
    store, _ = dirs
    from neurobrix.nbx.atomic_install import live_holder
    marker = store / "m.nbx.download.lock"
    seen = []

    def fake_download(url, dest, **kw):
        seen.append(live_holder(marker))
        raise reg.IncompleteDownload("cut")
    monkeypatch.setattr(reg, "download_resumable", fake_download)
    args = create_parser().parse_args(["import", "acme/m"])
    with pytest.raises(SystemExit):
        reg._download_container(args, "http://x", store / "m.nbx", 10, "", "acme/m")
    assert seen and seen[0] is not None                       # held during the transfer
    assert not marker.exists()                                # released when it failed


def test_a_running_serve_refuses_the_cache_not_the_store(dirs, capsys, monkeypatch):
    store, cache = dirs
    m1 = _model(cache, "M1", 10)
    a = _file(store / "a.nbx", 100)
    monkeypatch.setattr(DaemonClient, "answers", staticmethod(lambda: True), raising=False)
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
                   "cache": {"dir": str(cache), "models": 1, "leftovers": 0, "bytes": 1010},
                   "freed_bytes": 0, "kept": [], "failed": []}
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


# ---- the survey is taken again after the confirmation -----------------------------------------------------------

def _while_prompting(monkeypatch, change):
    """`input` that changes the cache while the person reads the prompt, then answers yes."""
    def answer(*_):
        change()
        return "y"
    monkeypatch.setattr("builtins.input", answer)


def test_an_import_started_at_the_prompt_refuses_after_it_and_deletes_nothing(dirs, capsys, monkeypatch, caplog):
    _, cache = dirs
    m1 = _model(cache, "M1", 1000)

    def import_starts():
        lock = cache / "M1.lock"
        lock.mkdir()
        (lock / "owner.json").write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                                     "started": time.time()}))
        os.rename(m1, cache / "M1.replaced.x.1")
        _model(cache, "M1", 3)                                   # the import's new copy
    _while_prompting(monkeypatch, import_starts)
    rc, out, err = _clean(capsys, "--cache")
    assert rc == 1
    assert (cache / "M1" / "manifest.json").exists()
    assert "after the confirmation, nothing was deleted" in caplog.text and "M1" in caplog.text
    assert "B freed." not in out


def test_a_model_replaced_at_the_prompt_is_kept_and_named_and_not_counted(dirs, capsys, monkeypatch):
    _, cache = dirs
    m1, m2 = _model(cache, "M1", 1000), _model(cache, "M2", 500)

    def swapped():                                               # a finished import swapped M1 for a new copy
        os.rename(m1, cache / "old")
        _model(cache, "M1", 3)
        import shutil
        shutil.rmtree(cache / "old")
    _while_prompting(monkeypatch, swapped)
    rc, out, _ = _clean(capsys, "--cache")
    assert rc == 0
    assert (cache / "M1" / "manifest.json").exists() and not m2.exists()
    assert "M1" in out and "changed" in out
    assert "510 B freed" in out                                   # what was removed, not what was surveyed


# ---- symbolic links are never followed --------------------------------------------------------------------------

def test_a_symlinked_cache_entry_is_kept_named_and_not_counted(dirs, capsys, tmp_path):
    store, cache = dirs
    elsewhere = _model(tmp_path / "elsewhere", "Big", 5000)
    (cache / "Linked").symlink_to(elsewhere, target_is_directory=True)
    m2 = _model(cache, "M2", 500)
    a = _file(store / "a.nbx", 100)
    rc, out, _ = _clean(capsys, "--all", "-y", "--json")
    assert rc == 0, out
    rec = json.loads(out)
    assert (elsewhere / "manifest.json").exists() and (cache / "Linked").is_symlink()
    assert not m2.exists() and not a.exists()
    assert rec["cache"]["models"] == 1 and rec["cache"]["bytes"] == 510
    assert any(k["path"] == str(cache / "Linked") and "link" in k["why"] for k in rec["kept"])


# ---- a delete that fails midway --------------------------------------------------------------------------------

def test_a_model_whose_delete_fails_is_gone_from_its_name_and_reported(dirs, capsys):
    store, cache = dirs
    m1 = _model(cache, "M1", 1000)
    a = _file(store / "a.nbx", 100)
    os.chmod(m1 / "weights", 0o555)
    try:
        rc, out, _ = _clean(capsys, "--all", "-y", "--json")
        rec = json.loads(out)
        assert rc == 1
        assert not m1.exists()                                   # no half model under the real name
        assert not a.exists() and rec["store"]["archives"] == 1 and rec["store"]["bytes"] == 100
        [failed] = rec["failed"]
        assert ".removing." in failed["path"] and failed["error"]
        assert failed["path"] in rec["error"]
        assert rec["cache"]["models"] == 0
        assert rec["freed_bytes"] == 100 + rec["cache"]["bytes"]
        leftover = Path(failed["path"])
    finally:
        for d in cache.glob("M1*/weights"):
            os.chmod(d, 0o755)
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")      # the leftover is ours: a later clean removes it
    assert rc == 0 and not leftover.exists()
    assert json.loads(out)["cache"]["leftovers"] == 1


def test_a_store_file_that_cannot_be_removed_is_reported_and_the_others_go(dirs, capsys):
    store, cache = dirs
    _file(store / "a.nbx", 100)
    os.chmod(store, 0o555)
    try:
        m1 = _model(cache, "M1", 10)
        rc, out, _ = _clean(capsys, "--all", "-y", "--json")
    finally:
        os.chmod(store, 0o755)
    rec = json.loads(out)
    assert rc == 1 and (store / "a.nbx").exists() and not m1.exists()
    assert [f["path"] for f in rec["failed"]] == [str(store / "a.nbx")]
    assert rec["store"]["archives"] == 0 and rec["cache"]["models"] == 1 and rec["freed_bytes"] == 20


# ---- every OS error is a record ----------------------------------------------------------------------------------

def test_an_unreadable_cache_is_an_error_record(dirs, capsys):
    _, cache = dirs
    os.chmod(cache, 0)
    try:
        rc, out, _ = _clean(capsys, "--all", "--dry-run", "--json")
    finally:
        os.chmod(cache, 0o755)
    assert rc == 1 and json.loads(out)["error"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The real path resolution (no STORE_DIR / CACHE_DIR override) against a tmp home; never ~/.neurobrix."""
    import neurobrix.core.paths as paths
    monkeypatch.setattr(reg, "STORE_DIR", None)
    monkeypatch.setattr(reg, "CACHE_DIR", None)
    monkeypatch.setattr(paths, "CONFIG_FILE", tmp_path / "no-paths.json")
    for var in ("NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: False))
    return tmp_path / "home"


def test_a_missing_home_is_an_error_record(home, capsys, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))              # never created
    rc, out, _ = _clean(capsys, "--all", "--dry-run", "--json")
    assert rc == 1 and str(home) in json.loads(out)["error"]


def test_a_dry_run_creates_nothing_and_states_absolute_dirs(home, capsys, monkeypatch):
    home.mkdir()
    monkeypatch.chdir(home.parent)
    monkeypatch.setenv("NEUROBRIX_HOME", "home")                 # relative
    rc, out, _ = _clean(capsys, "--all", "--dry-run", "--json")
    rec = json.loads(out)
    assert rc == 0 and not (home / "store").exists() and not (home / "cache").exists()
    assert rec["store"]["dir"] == str(home / "store") and rec["cache"]["dir"] == str(home / "cache")


# ---- what is kept, and what is judged held -----------------------------------------------------------------------

def test_the_processors_folder_is_kept_by_name(dirs, capsys):
    _, cache = dirs
    _model(cache, "processors", 50)                              # even with a manifest it is not a model
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and (cache / "processors").exists() and rec["cache"]["models"] == 0
    assert any(k["path"] == str(cache / "processors") and "processors" in k["why"] for k in rec["kept"])


def test_a_lock_with_no_owner_holds_only_while_it_is_young(dirs, capsys):
    _, cache = dirs
    m1 = _model(cache, "M1", 10)
    lock = cache / "M2.lock"
    lock.mkdir()                                                 # an install between its mkdir and its owner file
    rc, _, _ = _clean(capsys, "--cache", "-y", "--json")
    assert rc == 1 and m1.exists()
    then = time.time() - 3600
    os.utime(lock, (then, then))                                 # an hour later: an install that died there
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and not m1.exists()
    [kept] = [k for k in rec["kept"] if k["path"] == str(lock)]
    assert "no owner" in kept["why"] and f"rm -r {lock}" in kept["why"]


def test_a_reused_daemon_pid_with_a_stale_socket_is_not_a_running_serve(dirs, capsys, monkeypatch, tmp_path):
    _, cache = dirs
    m1 = _model(cache, "M1", 10)
    import neurobrix.serving.client as client
    pid, sock = tmp_path / "daemon.pid", tmp_path / "daemon.sock"
    pid.write_text(str(os.getpid()))                             # alive, and not a daemon
    sock.write_text("")                                          # the file a dead daemon left
    monkeypatch.setattr(client, "PID_PATH", pid)
    monkeypatch.setattr(client, "SOCKET_PATH", sock)
    monkeypatch.setattr(DaemonClient, "is_running", _IS_RUNNING)
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    assert rc == 0 and not m1.exists(), out


def _when_reached(monkeypatch, name: str, act):
    """Run `act` at the moment the delete reaches the entry `name`: a holder that appears during a long delete."""
    real = reg._unchanged

    def unchanged(entry, tally):
        if entry.path.name == name:
            act()
        return real(entry, tally)
    monkeypatch.setattr(reg, "_unchanged", unchanged)


def test_an_import_started_during_the_delete_keeps_its_model(dirs, capsys, monkeypatch):
    """The holders are read again before EACH model goes: an import that starts installing a model while the earlier
    models are being deleted keeps that model, named; the others still go."""
    store, cache = dirs
    m1, m2 = _model(cache, "M1", 10), _model(cache, "M2", 10)

    def import_starts():
        lock = cache / "M2.lock"
        lock.mkdir()
        (lock / "owner.json").write_text(json.dumps({"host": "another-host", "pid": 7, "started": time.time()}))
    _when_reached(monkeypatch, "M2", import_starts)
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and not m1.exists() and m2.exists() and rec["cache"]["models"] == 1
    assert any(k["path"] == str(m2) and "import started installing" in k["why"] for k in rec["kept"])


def test_a_serve_started_during_the_delete_keeps_the_models_not_yet_removed(dirs, capsys, monkeypatch):
    store, cache = dirs
    m1, m2 = _model(cache, "M1", 10), _model(cache, "M2", 10)
    started = []
    monkeypatch.setattr(DaemonClient, "answers", staticmethod(lambda: bool(started)), raising=False)
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 4242))
    _when_reached(monkeypatch, "M2", lambda: started.append(1))
    rc, out, _ = _clean(capsys, "--cache", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and not m1.exists() and m2.exists() and rec["cache"]["models"] == 1
    assert any(k["path"] == str(m2) and "4242" in k["why"] for k in rec["kept"])


def test_a_download_started_during_the_delete_keeps_its_partial(dirs, capsys, monkeypatch):
    store, cache = dirs
    a, part = _file(store / "a.nbx", 100), _file(store / "b.nbx.part", 40)
    _when_reached(monkeypatch, "b.nbx.part", lambda: _marker(store, "b.nbx", os.getpid()))
    rc, out, _ = _clean(capsys, "--store", "-y", "--json")
    rec = json.loads(out)
    assert rc == 0 and not a.exists() and part.exists()
    assert any(k["path"] == str(part) and "downloading" in k["why"] for k in rec["kept"])
