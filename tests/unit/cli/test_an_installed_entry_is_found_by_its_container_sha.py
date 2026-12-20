"""An entry installed under its container's own name (the manifest's model_name) is found by the container's sha256,
never by downloading the archive to read its manifest (reste_apres_064 point 13; agreed with the hub 2026-11-09 19:41).
Three rack entries (SANA-Video_2B_720p, Wan2.1-T2V-1.3B, Wan2.1-VACE-1.3B) are installed under names the hub record
never gives (slug, record name and file stem all end in _diffusers / -Diffusers): import would have downloaded the
archive to learn the name. Now: the name record carries the hub's container sha256; `--container FILE.nbx` verifies a
local copy against it and records the name with no download.

All network faked; a request for the download is an assertion error. What this test would do if the code were wrong:
a download for an entry already installed from the same container (red), a local file of other bytes accepted (red),
the user's own file deleted by --no-keep (red), the sha not recorded (red), an entry found by sha not recognised (red).

An entry found installed with no record is named only once its content is proven to be the hub's container, compared
member by member with the file given (2026-12-20: a rebuilt tree under the model's
directory name was recorded with the hub's name and sha256). Injections: `_name_installed_entry` recording without
comparing - the other-content and missing-file tests go red; a member missing from the entry ignored - the missing-file tests go red; the comparison skipping the CRC - the same-size-other-bytes test goes
red; the unrecorded entry named with no file given - the not-named test goes red."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import requests

import neurobrix.cli.commands.registry as reg
from neurobrix.nbx import names

ORG, NAME, ENTRY, REGISTRY = "acme", "Wan-Diffusers", "Wan", "https://registry.test"


MEMBERS = {"manifest.json": json.dumps({"model_name": ENTRY, "name": ENTRY, "family": "video"}),
           "components/x/graph.json": "{}"}


def _archive(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for member, text in MEMBERS.items():
            zf.writestr(member, text)
    return path


@pytest.fixture
def hub(tmp_path, monkeypatch):
    nbx = _archive(tmp_path / "copy_on_the_nas.nbx")
    sha = hashlib.sha256(nbx.read_bytes()).hexdigest()

    def fake_get(url, **kw):
        if url.endswith(f"/api/models/{ORG}/{NAME}"):
            return type("R", (), {"status_code": 200, "raise_for_status": lambda s: None,
                                  "json": lambda s: {"model": {"slug": f"{ORG}/{NAME}", "name": NAME, "sha256": sha,
                                                               "fileUrl": f"{REGISTRY}/f/{NAME}.20261009T000000.nbx",
                                                               "fileSize": nbx.stat().st_size}}})()
        raise AssertionError(f"downloaded: {url}")
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(reg, "_ACCEPTANCES_FILE", tmp_path / "acc.json")
    monkeypatch.setattr(reg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reg, "STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    return nbx, sha, tmp_path / "cache"


def _installed(cache: Path, record=None, members=None) -> Path:
    """An entry as the hub's container unpacks (MEMBERS), or of the content `members` gives."""
    e = cache / ENTRY
    for member, text in (members or MEMBERS).items():
        (e / member).parent.mkdir(parents=True, exist_ok=True)
        (e / member).write_text(text)
    if record:
        (e / names.RECORD).write_text(json.dumps(record))
    return e


def _import(**kw):
    args = argparse.Namespace(model_ref=f"{ORG}/{NAME}", registry=REGISTRY, force=False, no_keep=False,
                              accept_license=True, json=False, container=None)
    for k, v in kw.items():
        setattr(args, k, v)
    try:
        reg.cmd_import(args)
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def test_a_local_container_records_the_name_and_its_sha_with_no_download(hub):
    nbx, sha, cache = hub
    entry = _installed(cache)
    assert _import(container=str(nbx), no_keep=True) == 0
    rec = json.loads((entry / names.RECORD).read_text())
    assert rec["name"] == f"{ORG}/{NAME}" and rec["container_sha256"] == sha
    assert nbx.is_file(), "the user's own container was deleted"


def test_a_local_container_of_other_bytes_is_refused_naming_both(hub, caplog):
    nbx, sha, cache = hub
    entry = _installed(cache)
    other = nbx.parent / "other.nbx"
    other.write_bytes(nbx.read_bytes() + b"x")
    assert _import(container=str(other)) == 1
    said = caplog.text                                   # a refusal is a log record (registry._die)
    assert sha in said and hashlib.sha256(other.read_bytes()).hexdigest() in said
    assert not (entry / names.RECORD).exists()


def test_an_entry_recorded_with_the_hub_sha_is_found_by_it(hub, capsys):
    nbx, sha, cache = hub
    _installed(cache, record={"name": f"{ORG}/{NAME}", "container_sha256": sha})
    assert _import() == 0
    assert "already installed" in capsys.readouterr().out


def test_a_local_container_not_installed_is_installed_from_the_file(hub):
    nbx, sha, cache = hub
    assert _import(container=str(nbx), no_keep=True) == 0
    rec = json.loads((cache / ENTRY / names.RECORD).read_text())
    assert rec == {**rec, "name": f"{ORG}/{NAME}", "container_sha256": sha} and nbx.is_file()


def test_entry_of_container(tmp_path):
    e = _installed(tmp_path, record={"name": "a/b", "container_sha256": "f" * 64})
    assert names.entry_of_container(tmp_path, "f" * 64) == e and names.entry_of_container(tmp_path, "0" * 64) is None


def test_a_local_container_of_other_bytes_is_refused_even_when_the_entry_is_named(hub, caplog):
    """The rack, 2026-11-09 20:15: Wan2.1-VACE's container given for the Wan2.1-T2V slug, its entry already named, was
    answered "already installed" and the file never checked. A container the user gives is verified first."""
    nbx, sha, cache = hub
    _installed(cache, record={"name": f"{ORG}/{NAME}", "container_sha256": sha})
    (cache.parent / "cache" / NAME).mkdir(parents=True, exist_ok=True)
    other = nbx.parent / "other.nbx"
    other.write_bytes(nbx.read_bytes() + b"x")
    assert _import(container=str(other)) == 1
    assert sha in caplog.text



def _other(**change):
    return {**MEMBERS, **change}


def test_a_verified_container_does_not_name_an_entry_of_other_content(hub, caplog):
    nbx, sha, cache = hub
    entry = _installed(cache, members=_other(**{"components/x/graph.json": '{"rebuilt": 1}'}))
    assert _import(container=str(nbx)) == 1
    assert sha in caplog.text and "components/x/graph.json" in caplog.text
    assert not (entry / names.RECORD).exists()


def test_a_verified_container_does_not_name_an_entry_missing_one_of_its_files(hub, caplog):
    """An incomplete or rebuilt tree with one file fewer than the hub's container (QA 3659 M7)."""
    nbx, sha, cache = hub
    entry = _installed(cache, members={"manifest.json": MEMBERS["manifest.json"]})
    assert _import(container=str(nbx)) == 1
    assert sha in caplog.text and "missing from the installed entry" in caplog.text
    assert not (entry / names.RECORD).exists()


def test_same_sizes_other_bytes_are_told_apart(tmp_path):
    archive = _archive(tmp_path / "a.nbx")
    entry = _installed(tmp_path / "c", members=_other(**{"components/x/graph.json": "[]"}))
    assert "other bytes" in names.entry_differs_from_container(entry, archive)
    assert names.entry_differs_from_container(_installed(tmp_path / "d"), archive) is None
    short = _installed(tmp_path / "g", members={"manifest.json": MEMBERS["manifest.json"]})   # one file fewer
    assert "components/x/graph.json is in the container and missing from the installed entry" == \
        names.entry_differs_from_container(short, archive)
    extra = _installed(tmp_path / "e", members=_other(**{"components/x/extra.bin": "x"}))
    assert "not in the container" in names.entry_differs_from_container(extra, archive)
    named = _installed(tmp_path / "f", record={"name": "a/b"})   # the local name record is not container content
    assert names.entry_differs_from_container(named, archive) is None
    (named / f".{names.RECORD}.123").write_text("tmp")   # record_name's temporary file, at the root: not content
    assert names.entry_differs_from_container(named, archive) is None
    deep = _installed(tmp_path / "h", members=_other(**{f"components/x/.{names.RECORD}.payload": "x"}))
    assert "not in the container" in names.entry_differs_from_container(deep, archive)   # deeper: content


def test_a_container_file_named_like_the_record_s_temporary_is_compared(tmp_path):
    deep = {**MEMBERS, f"components/x/.{names.RECORD}.payload": "x"}
    with zipfile.ZipFile(archive := tmp_path / "a.nbx", "w") as zf:
        for member, text in deep.items():
            zf.writestr(member, text)
    assert names.entry_differs_from_container(_installed(tmp_path / "c", members=deep), archive) is None



def test_an_unrecorded_entry_is_not_named_without_the_hub_s_file(hub, capsys):
    """No file given: found installed under the hub's name, nothing downloaded (the fixture's hub refuses any
    download), nothing recorded."""
    nbx, sha, cache = hub
    entry = _installed(cache).rename(cache / NAME)
    assert _import() == 0
    out = capsys.readouterr().out
    assert "not recorded" in out and "--container" in out and "--force" in out
    assert not (entry / names.RECORD).exists()
