"""`neurobrix list --json` and `neurobrix info --json` carry, for each installed model, the `specialties`
its manifest declares (`[]` when it declares none), read through the one core reader. Run through the real
CLI entry point on a temporary cache holding two extracted models, one with the key and one without.

What it would do if the code were wrong: the key dropped from one surface (red: KeyError on that test);
a model given another model's list (red on the per-name comparison); a malformed value's warning on
stdout (red: stdout no longer one JSON record)."""
from __future__ import annotations

import json
import sys

import pytest

from neurobrix.cli import main


@pytest.fixture
def cache(tmp_path, monkeypatch):
    c = tmp_path / "cache"
    for entry, extra in (("coder-model", {"specialties": ["code", "reasoning"]}), ("plain-model", {})):
        (c / entry).mkdir(parents=True)
        (c / entry / "manifest.json").write_text(json.dumps({"model_name": entry, "family": "llm", **extra}))
    monkeypatch.setenv("NEUROBRIX_CACHE", str(c))
    (tmp_path / "store").mkdir()
    monkeypatch.setenv("NEUROBRIX_STORE", str(tmp_path / "store"))
    return c


def _record(argv, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["neurobrix"] + argv)
    try:
        main()
    except SystemExit as e:
        assert not e.code
    out, err = capsys.readouterr()
    return json.loads(out), err


def _by_name(models, key):
    return {m[key]: m["specialties"] for m in models}


def test_list_json_carries_each_model_s_specialties(cache, monkeypatch, capsys):
    rec, _ = _record(["list", "--json"], monkeypatch, capsys)
    assert _by_name(rec["models"], "entry") == {"coder-model": ["code", "reasoning"], "plain-model": []}


def test_info_json_carries_each_model_s_specialties(cache, monkeypatch, capsys):
    rec, _ = _record(["info", "--json"], monkeypatch, capsys)
    assert _by_name(rec["models"], "name") == {"coder-model": ["code", "reasoning"], "plain-model": []}


@pytest.mark.parametrize("command", ["list", "info"])
def test_a_malformed_declaration_is_empty_and_said_on_stderr_only(cache, monkeypatch, capsys, command):
    (cache / "plain-model" / "manifest.json").write_text(
        json.dumps({"model_name": "plain-model", "family": "llm", "specialties": "code"}))
    rec, err = _record([command, "--json"], monkeypatch, capsys)      # stdout still parses as one record
    key = "entry" if command == "list" else "name"
    assert _by_name(rec["models"], key)["plain-model"] == []
    assert len([ln for ln in err.splitlines() if "plain-model" in ln and "specialties" in ln]) == 1


@pytest.mark.parametrize("command", ["list", "info"])
def test_a_damaged_manifest_is_said_and_never_stops_the_listing(cache, monkeypatch, capsys, command):
    (cache / "plain-model" / "manifest.json").write_bytes(b"\xff\xfe not utf-8")
    rec, err = _record([command, "--json"], monkeypatch, capsys)      # no UnicodeDecodeError, one record on stdout
    key = "entry" if command == "list" else "name"
    got = _by_name(rec["models"], key)
    assert got["coder-model"] == ["code", "reasoning"]
    assert got.get("plain-model", []) == []
    assert any("plain-model" in ln for ln in err.splitlines())
