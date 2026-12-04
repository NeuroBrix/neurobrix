"""`neurobrix config get|set <key> [<value>] [--json]` reads and writes the engine's settings a person chooses, in the
engine's one configuration file (`core.paths.CONFIG_FILE`, beside the paths it already holds) — the contract a client
(Studio) calls: `{"key", "value", "default"}` for get and for set (the record after writing), and a refusal with
`{"error": ...}` and a non-zero exit for a key the engine does not know or a value its type refuses.

Seen red before the command existed (no `config` subcommand: argparse refused it, exit 2, no record).
"""
from __future__ import annotations

import json

import pytest

import neurobrix.core.paths as paths
from neurobrix.cli import create_parser


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    f = tmp_path / "paths.json"
    monkeypatch.setattr(paths, "CONFIG_FILE", f)
    return f


def _run(capsys, *argv):
    from neurobrix.cli import _run_called
    args = create_parser().parse_args(["config", *argv])
    code = 0
    try:
        _run_called("config", args)
    except SystemExit as e:
        code = int(e.code or 0)
    out, err = capsys.readouterr()
    return code, out, err


def test_get_answers_the_default_when_nothing_was_set(config_file, capsys):
    code, out, _ = _run(capsys, "get", "keep_archive", "--json")
    rec = json.loads(out)
    assert code == 0 and rec["schema"] == "neurobrix.config/1"
    assert (rec["key"], rec["value"], rec["default"]) == ("keep_archive", False, False)
    assert not config_file.exists()                       # a read writes nothing


def test_set_writes_the_value_beside_the_paths_and_answers_the_record(config_file, capsys):
    config_file.write_text(json.dumps({"cache": "/some/cache"}))
    code, out, _ = _run(capsys, "set", "keep_archive", "true", "--json")
    rec = json.loads(out)
    assert code == 0 and (rec["key"], rec["value"], rec["default"]) == ("keep_archive", True, False)
    assert json.loads(config_file.read_text()) == {"cache": "/some/cache", "keep_archive": True}
    code, out, _ = _run(capsys, "get", "keep_archive", "--json")
    assert json.loads(out)["value"] is True
    code, out, _ = _run(capsys, "set", "keep_archive", "false", "--json")
    assert json.loads(out)["value"] is False and json.loads(config_file.read_text())["keep_archive"] is False


def test_a_person_reads_one_line(config_file, capsys):
    code, out, _ = _run(capsys, "set", "keep_archive", "true")
    assert code == 0 and out.strip() == "keep_archive = true (default: false)"


@pytest.mark.parametrize("argv", [("get", "no_such_key", "--json"), ("set", "no_such_key", "true", "--json"),
                                  ("set", "keep_archive", "maybe", "--json"), ("set", "keep_archive", "--json")])
def test_an_unknown_key_or_a_bad_value_is_refused_with_an_error_record(config_file, capsys, argv):
    code, out, _ = _run(capsys, *argv)
    rec = json.loads(out)
    assert code != 0 and isinstance(rec["error"], str) and rec["error"]
    assert not config_file.exists()                       # nothing was written


def test_a_hand_written_value_of_the_wrong_type_is_refused_by_name(config_file, capsys):
    config_file.write_text(json.dumps({"keep_archive": "yes"}))
    code, out, _ = _run(capsys, "get", "keep_archive", "--json")
    assert code != 0 and str(config_file) in json.loads(out)["error"]


def test_writing_a_setting_keeps_the_files_mode(config_file, capsys):
    """The configuration file is replaced in one motion; the new file keeps the mode the person gave the old one."""
    import os
    config_file.write_text(json.dumps({"cache": "/some/cache"}))
    os.chmod(config_file, 0o644)
    code, _out, _ = _run(capsys, "set", "keep_archive", "true", "--json")
    assert code == 0 and (config_file.stat().st_mode & 0o777) == 0o644
