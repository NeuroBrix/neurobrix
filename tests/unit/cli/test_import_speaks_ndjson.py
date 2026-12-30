"""`neurobrix import --json` is a lifecycle a client reads: one NDJSON event
per phase on stdout - info, download with the real byte counts,
downloaded, extracting, installed, done - or a terminal `error`; every human
line on stderr; the model visible under its name only after the extraction
succeeded (it extracts into `<name>.installing` and renames in one motion).
`remove --json` answers with one record of what it removed.
All network is faked (`requests.get`), no GPU (Studio requests 5 and 6).

Injections: with the staging rename replaced by a direct extraction the
visibility test failed (a manifest under the final name before the end);
with `_die` printing instead of emitting, the refusal test read no `error`.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import requests

import neurobrix.cli.commands.registry as reg

ORG, NAME, REGISTRY = "acme", "tiny-1b", "https://registry.test"


class _Resp:
    def __init__(self, payload=None, status=200, body=b"", headers=None):
        self._payload, self.status_code, self._body = payload, status, body
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]


def _archive(tmp_path: Path, manifest=None) -> bytes:
    p = tmp_path / "src.nbx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest or {"model_name": NAME, "name": NAME, "family": "llm"}))
        zf.writestr("components/x/graph.json", "{}")
        zf.writestr("topology.json", json.dumps({"flow": {"type": "autoregressive_generation"}}))
    return p.read_bytes()


def _wire(monkeypatch, tmp_path, body: bytes, gated=False, status_info=200, stated_sha=None):
    import hashlib
    sha = stated_sha or hashlib.sha256(body).hexdigest()       # the hub states the container's sha256
    def fake_get(url, **kw):
        if url.endswith(f"/api/models/{ORG}/{NAME}"):
            return _Resp({"model": {"fileSize": len(body), "category": "LLM", "license": "mit",
                                    "licenseName": "MIT", "gated": gated, "sha256": sha}}, status=status_info)
        if url.endswith("/download"):
            return _Resp({"url": f"{REGISTRY}/blob", "fileName": f"{NAME}.nbx", "sha256": sha})
        if url.endswith("/blob"):
            return _Resp(body=body, headers={"content-length": str(len(body))})
        raise AssertionError(url)
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(reg, "license_acceptances_file", lambda: tmp_path / "acc.json")
    monkeypatch.setattr(reg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reg, "STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    import neurobrix.core.paths as paths
    monkeypatch.setattr(paths, "CONFIG_FILE", tmp_path / "paths.json")      # the settings: this test's, never the machine's


def _args(**kw):
    base = dict(model_ref=f"{ORG}/{NAME}", registry=REGISTRY, force=False, keep=False, no_keep=False,
                accept_license=False, json=True)
    base.update(kw)
    return argparse.Namespace(**base)


def _run(capsys, args):
    code = 0
    try:
        reg.cmd_import(args)
    except SystemExit as e:
        code = int(e.code or 0)
    out, err = capsys.readouterr()
    events = [json.loads(line) for line in out.splitlines() if line.strip()]
    return code, events, err


def test_the_lifecycle_is_one_event_per_phase_and_nothing_else_on_stdout(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    code, events, err = _run(capsys, _args())
    assert code == 0
    names = [e["event"] for e in events]
    assert names[0] == "info" and names[-1] == "done"
    assert [n for n in names if n not in ("download", "verify", "extract")] == [
        "info", "downloaded", "extracting", "installed", "done"]
    assert all(e["schema"] == "neurobrix.import/1" for e in events)
    dl = [e for e in events if e["event"] == "download"]
    assert dl[-1]["bytes"] == dl[-1]["total"] == len(_archive(tmp_path))
    assert f"Installed {ORG}/{NAME} · run: " in err          # the human lines went to stderr
    assert (tmp_path / "cache" / NAME / "manifest.json").exists()
    assert not reg.installing_path(tmp_path / "cache" / NAME).exists()


def test_what_the_model_reads_with_is_installed_after_it(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    seen = []
    monkeypatch.setattr(reg, "_install_what_it_reads_with", lambda args, path: seen.append((path, (path / "manifest.json").is_file())))
    assert _run(capsys, _args())[0] == 0 and seen == [(tmp_path / "cache" / NAME, True)]


def test_the_model_is_visible_under_its_name_only_after_extraction_succeeded(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    final = tmp_path / "cache" / NAME
    seen = {}
    real = reg.extract_container

    def spy(store_path, cache_path, **kw):
        seen["target"] = Path(cache_path)
        seen["final_visible_during"] = final.exists()
        real(store_path, cache_path, **kw)
        seen["final_visible_after_extract"] = final.exists()
    monkeypatch.setattr(reg, "extract_container", spy)
    code, events, _ = _run(capsys, _args())
    assert code == 0
    assert seen["target"] == reg.installing_path(final)
    assert seen["final_visible_during"] is False and seen["final_visible_after_extract"] is False
    assert (final / "manifest.json").exists()


def test_a_failed_extraction_leaves_no_half_model_behind(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    final = tmp_path / "cache" / NAME

    def boom(store_path, cache_path, **kw):
        # `exist_ok=True`, like the real `extract_container` it stands in for:
        # the staging directory is created by the install brick before the
        # extractor is called, not by the extractor itself.
        Path(cache_path).mkdir(parents=True, exist_ok=True)
        (Path(cache_path) / "manifest.json").write_text("{}")
        raise ValueError("member refused")
    monkeypatch.setattr(reg, "extract_container", boom)
    with pytest.raises(ValueError):
        reg.cmd_import(_args())
    assert not final.exists() and not reg.installing_path(final).exists()


def test_a_refusal_is_one_error_event_and_exit_1(tmp_path, monkeypatch, capsys, engine_log):
    _wire(monkeypatch, tmp_path, _archive(tmp_path), status_info=404)
    code, events, err = _run(capsys, _args())
    assert code == 1
    assert [e["event"] for e in events] == ["error"]
    assert "not found on registry" in events[0]["message"]
    assert "not found on registry" in engine_log()      # and said to the human, on stderr


def test_a_gated_model_under_json_imports_directly_and_accept_license_notes_on_stderr(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path), gated=True)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("a client was prompted"))
    code, events, err = _run(capsys, _args(accept_license=False))
    assert code == 0 and events[0]["event"] == "info" and events[0]["license"] == "mit" and events[-1]["event"] == "done"
    assert "Note: --accept-license is ignored" not in err
    code, events, err = _run(capsys, _args(accept_license=True, force=True))
    assert code == 0 and events[-1]["event"] == "done"
    assert all(e["schema"] == "neurobrix.import/1" for e in events)
    assert "Note: --accept-license is ignored" in err


def test_a_model_being_installed_is_not_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(reg, "CACHE_DIR", tmp_path / "cache")
    for d in ("ready", "half.installing"):
        (tmp_path / "cache" / d).mkdir(parents=True)
        (tmp_path / "cache" / d / "manifest.json").write_text(json.dumps({"name": d, "family": "llm"}))
    names = [m["name"] for m in reg.list_record(argparse.Namespace())["models"]]
    assert "ready" in names and not any(n.endswith(".installing") for n in names)


def test_remove_answers_with_one_record(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    _run(capsys, _args(keep=True))                      # an archive kept by choice, for `--all` to remove with the model
    try:
        reg.cmd_remove(argparse.Namespace(model_name=NAME, store=False, all=True, json=True))
    except SystemExit:
        pass
    out, err = capsys.readouterr()
    rec = json.loads(out)
    assert rec["schema"] == "neurobrix.remove/1" and rec["found"] is True
    assert sorted(r["kind"] for r in rec["removed"]) == ["cache", "store"]
    assert all(r["bytes"] > 0 for r in rec["removed"])
    assert f"Removed {NAME} (" in err


def test_the_progress_bar_speaks_ndjson_at_most_once_per_interval_and_at_close(capsys):
    from neurobrix.cli.json_out import NdjsonProgress
    t = [0.0]
    bar = NdjsonProgress(total=100, initial=10, desc="x.nbx", every=1.0, clock=lambda: t[0])
    bar.update(5); t[0] = 0.5; bar.update(5)          # inside the interval: silent
    t[0] = 1.5; bar.update(10)                         # past it: one event
    bar.close()                                        # always at close
    events = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [e["bytes"] for e in events] == [10, 30, 30]
    assert events[0]["total"] == 100 and events[0]["file"] == "x.nbx"


def test_a_download_whose_sha256_is_not_the_hubs_is_refused_and_never_installed(monkeypatch, tmp_path, capsys):
    """Whatever host serves the bytes (the hub's storage, a CDN), the archive installed is the one the hub states: a
    different sha256 is refused by name, the file kept as `.unverified`, nothing extracted (hub review, 2026-11-13)."""
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body, stated_sha="0" * 64)
    code, events, _err = _run(capsys, _args())
    assert code == 1
    assert events[-1]["event"] == "error" and "0" * 64 in events[-1]["message"]
    assert not (tmp_path / "cache" / NAME).exists()
    assert (tmp_path / "store" / f"{NAME}.nbx.unverified").read_bytes() == body
    assert not (tmp_path / "store" / f"{NAME}.nbx").exists()


def _blob_gets(monkeypatch):
    """Count the GETs of the archive itself on top of `_wire`'s fake."""
    gets, wired = [], requests.get

    def counting(url, **kw):
        if url.endswith("/blob"):
            gets.append(kw.get("headers"))
        return wired(url, **kw)
    monkeypatch.setattr(requests, "get", counting)
    return gets


def test_an_archive_already_finished_in_the_store_is_verified_and_reused_never_fetched_again(
        tmp_path, monkeypatch, capsys):
    """A run that reached 100 % and stopped while verifying or extracting left the finished archive under its final
    name: the next import verifies it (its sha256 is the hub's) and extracts it, with no byte downloaded again."""
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body)
    gets = _blob_gets(monkeypatch)
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / f"{NAME}.nbx").write_bytes(body)
    code, events, _err = _run(capsys, _args())
    assert code == 0 and gets == []
    done = [e for e in events if e["event"] == "downloaded"][0]
    assert done["reused"] is True and done["bytes"] == len(body)
    assert (tmp_path / "cache" / NAME / "manifest.json").exists()


def test_an_older_archive_left_in_the_store_is_replaced_by_the_hubs_never_refused(tmp_path, monkeypatch, capsys):
    """The hub's file name does not change between container versions and an archive kept by choice stays in the
    store: an older archive found under that name is the normal update path, never an error. It is checked, found to
    be another version, and the hub's archive is downloaded once and installed (and kept, as asked)."""
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body)
    gets = _blob_gets(monkeypatch)
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / f"{NAME}.nbx").write_bytes(body + b"an older version")
    code, events, _err = _run(capsys, _args(keep=True))
    assert code == 0 and len(gets) == 1
    done = [e for e in events if e["event"] == "downloaded"][0]
    assert "reused" not in done and done["bytes"] == len(body)
    assert (tmp_path / "store" / f"{NAME}.nbx").read_bytes() == body
    assert not (tmp_path / "store" / f"{NAME}.nbx.unverified").exists()
    assert (tmp_path / "cache" / NAME / "manifest.json").exists()


def test_after_the_download_the_verification_and_the_extraction_are_seen_progressing(tmp_path, monkeypatch, capsys):
    """Past 100 % the sha256 of the archive and its extraction take minutes on a large container: under --json each
    reports its byte counts as `verify` and `extract` events, the way `download` does."""
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body)
    code, events, _err = _run(capsys, _args())
    assert code == 0
    names = [e["event"] for e in events]
    verify, extract = ([e for e in events if e["event"] == n] for n in ("verify", "extract"))
    assert verify and verify[-1]["bytes"] == verify[-1]["total"] == len(body)
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        unpacked = sum(i.file_size for i in zf.infolist())
    assert extract and extract[-1]["bytes"] == extract[-1]["total"] == unpacked
    assert names.index("verify") < names.index("downloaded") < names.index("extracting") < names.index("extract")


def test_a_person_sees_a_line_before_the_sha256_check(tmp_path, monkeypatch, capsys, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="neurobrix")      # what a person's terminal shows without -v
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    reg.cmd_import(_args(json=False))                   # a person's run: human lines, no events
    assert any(r.getMessage().startswith(f"Verifying {NAME}.nbx (sha256, ") for r in caplog.records)


# One copy per model: once the archive is verified (the hub's sha256) and installed (the entry renamed into place with
# its manifest), the archive the import downloaded leaves the store, unless the person keeps it - `--keep` on the
# import, or the setting `keep_archive` (`neurobrix config set keep_archive true`); `--no-keep` drops it whatever the
# setting says. A container the person gave (`--container`) is theirs and never deleted, wherever it lies.

def _done(events):
    return [e for e in events if e["event"] == "done"][-1]


def test_a_downloaded_archive_leaves_the_store_once_the_model_is_installed(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    code, events, err = _run(capsys, _args())
    archive = tmp_path / "store" / f"{NAME}.nbx"
    assert code == 0 and (tmp_path / "cache" / NAME / "manifest.json").exists()
    assert not archive.exists()
    assert _done(events)["archive_kept"] is False and _done(events)["archive_removed"] == str(archive)
    assert _done(events)["store"] is None
    assert f"Removed the downloaded archive {NAME}.nbx (" in err and "--keep" in err and "keep_archive" in err


def test_keep_on_the_import_keeps_the_archive(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    code, events, _ = _run(capsys, _args(keep=True))
    archive = tmp_path / "store" / f"{NAME}.nbx"
    assert code == 0 and archive.exists()
    assert _done(events)["archive_kept"] is True and _done(events)["archive_removed"] is None
    assert _done(events)["store"] == str(archive)


def test_the_keep_archive_setting_keeps_the_archive_and_no_keep_overrides_it(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    (tmp_path / "paths.json").write_text(json.dumps({"keep_archive": True}))
    code, events, _ = _run(capsys, _args())
    assert code == 0 and (tmp_path / "store" / f"{NAME}.nbx").exists() and _done(events)["archive_kept"] is True
    code, events, _ = _run(capsys, _args(force=True, no_keep=True))
    assert code == 0 and not (tmp_path / "store" / f"{NAME}.nbx").exists() and _done(events)["archive_kept"] is False


def test_a_hand_written_bad_setting_never_fails_an_import_that_installed(tmp_path, monkeypatch, capsys):
    """The setting is read once the model is installed: a value of the wrong type written by hand keeps the archive,
    says so in one line, and the import still ends as the success it is."""
    _wire(monkeypatch, tmp_path, _archive(tmp_path))
    (tmp_path / "paths.json").write_text(json.dumps({"keep_archive": "yes"}))
    code, events, err = _run(capsys, _args())
    assert code == 0 and _done(events)["archive_kept"] is True
    assert (tmp_path / "store" / f"{NAME}.nbx").exists() and (tmp_path / "cache" / NAME / "manifest.json").exists()
    assert "keep_archive" in err and "the archive is kept" in err


@pytest.mark.parametrize("in_store", [False, True])
def test_a_container_the_person_gave_is_never_deleted(tmp_path, monkeypatch, capsys, in_store):
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body)
    where = tmp_path / ("store" if in_store else "mine")
    where.mkdir()
    given = where / f"{NAME}.nbx"
    given.write_bytes(body)
    for extra in ({}, {"no_keep": True, "force": True}):
        code, events, _ = _run(capsys, _args(container=str(given), **extra))
        assert code == 0 and given.read_bytes() == body
        assert _done(events)["archive_kept"] is True and _done(events)["archive_removed"] is None
    assert (tmp_path / "cache" / NAME / "manifest.json").exists()


def test_a_failed_extraction_keeps_the_archive_for_the_next_try(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, tmp_path, _archive(tmp_path))

    def boom(store_path, cache_path, **kw):
        raise ValueError("member refused")
    monkeypatch.setattr(reg, "extract_container", boom)
    with pytest.raises(ValueError):
        reg.cmd_import(_args())
    assert (tmp_path / "store" / f"{NAME}.nbx").read_bytes() == _archive(tmp_path)


@pytest.mark.parametrize("keep", [True, False])
def test_an_archive_reused_from_the_store_is_kept_as_asked_or_removed_once_installed(
        tmp_path, monkeypatch, capsys, keep):
    body = _archive(tmp_path)
    _wire(monkeypatch, tmp_path, body)
    gets = _blob_gets(monkeypatch)
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / f"{NAME}.nbx").write_bytes(body)
    code, events, _ = _run(capsys, _args(keep=keep))
    assert code == 0 and gets == [] and [e for e in events if e["event"] == "downloaded"][0]["reused"] is True
    assert (tmp_path / "store" / f"{NAME}.nbx").exists() is keep and _done(events)["archive_kept"] is keep
    assert (tmp_path / "cache" / NAME / "manifest.json").exists()
