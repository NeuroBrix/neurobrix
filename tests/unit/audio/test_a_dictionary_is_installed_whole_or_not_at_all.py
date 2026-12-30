"""The dictionaries of the text brick (`core/components/dictionaries`): the archive their authors publish, checked, put in
place in one move, when a container that asks for one is installed or by `neurobrix setup`; never by a request.

What would turn a cell red: a dictionary taken from another archive, a folder left half written, a failed download that
costs the model just installed, a container that asks for none downloading one, a size said after the download."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import registry, setup
from neurobrix.core.components import dictionaries

NAME = "unidic-3.1.0"
FILES = {"dicrc": b"rc", "sys.dic": b"words" * 100, "licenses/BSD": b"free", "licenses/of/others/GPL": b"free"}


def _topology(languages=("a", "j")):
    return {"flow": {"text_front_end": {"languages": list(languages), "versions": {"misaki": "0.9.4", "unidic": "3.1.0"}}}}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """The authors' address: what it serves, and the addresses asked."""
    monkeypatch.setattr(dictionaries, "find_spec", lambda name: object())       # its reader, wherever this runs
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        for name, content in {**FILES, "lex.csv": b"not kept"}.items():
            archive.writestr(f"unidic/{name}", content)
    served = SimpleNamespace(content=held.getvalue(), asked=[], cut=None)

    class Answer(io.BytesIO):
        def read(self, size=-1):
            if served.cut is not None and self.tell() >= served.cut:
                raise ConnectionResetError("cut")
            return super().read(served.cut or size)

    def urlopen(request, timeout, context=None):
        served.asked.append(request.full_url)
        return Answer(served.content)
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(dictionaries.urllib.request, "urlopen", urlopen)
    entry = {"url": "https://authors/unidic.zip", "sha256": hashlib.sha256(served.content).hexdigest(),
             "archive_bytes": len(served.content), "installed_bytes": 1000, "root": "unidic", "files": list(FILES)}
    monkeypatch.setattr(dictionaries, "published", lambda: {NAME: entry})
    return served


def _left(tmp_path):
    folder = tmp_path / "home" / "store" / "dictionaries"
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


def test_it_is_installed_whole_with_its_licenses_and_once(tmp_path, site):
    told = []
    folder = dictionaries.install(NAME, told.append)
    assert folder == dictionaries.installed(NAME) == tmp_path / "home" / "store" / "dictionaries" / NAME
    assert _left(tmp_path) == sorted(f"{NAME}/{name}" for name in (*FILES, "mecabrc"))
    assert (folder / "sys.dic").read_bytes() == FILES["sys.dic"] and sum(told) == len(site.content)
    assert not (folder / "given").exists() and dictionaries.missing([NAME, "other-1"]) == ["other-1"]
    assert dictionaries.install(NAME) == folder and site.asked == ["https://authors/unidic.zip"]


@pytest.mark.parametrize("wrong", ["another archive", "cut"])
def test_another_archive_or_a_cut_leaves_nothing_and_the_next_install_starts_again(tmp_path, site, wrong):
    good = site.content
    if wrong == "cut":
        site.cut = 100
    else:
        site.content = good + b"x"
    with pytest.raises((RuntimeError, ConnectionResetError), match="not the one published|cut"):
        dictionaries.install(NAME)
    assert _left(tmp_path) == []
    with pytest.raises(RuntimeError, match=f"neurobrix setup --dictionary {NAME}"):
        dictionaries.installed(NAME)
    site.content, site.cut = good, None
    killed = tmp_path / "home" / "store" / "dictionaries" / f"{NAME}.installing.a-dead-one.1"
    killed.mkdir(parents=True)
    (killed / "archive.zip").write_bytes(b"half")
    dictionaries.install(NAME)
    assert dictionaries.installed(NAME).is_dir() and not killed.exists()


def test_a_disk_too_small_is_refused_before_any_byte(site, monkeypatch):
    monkeypatch.setattr(dictionaries.shutil, "disk_usage", lambda path: SimpleNamespace(free=len(site.content) + 999))
    with pytest.raises(RuntimeError, match="GB free"):
        dictionaries.install(NAME)
    assert site.asked == []
    monkeypatch.setattr(dictionaries.shutil, "disk_usage", lambda path: SimpleNamespace(free=len(site.content) + 1000))
    assert dictionaries.install(NAME).is_dir()


def test_asking_whether_one_is_there_writes_nothing(tmp_path, site):
    assert dictionaries.missing([NAME]) == [NAME] and list((tmp_path / "home").iterdir()) == []


def test_a_name_the_engine_does_not_install_is_refused(site):
    with pytest.raises(RuntimeError, match="'other-1'; it installs unidic-3.1.0"):
        dictionaries.install("other-1")


def test_a_container_asks_for_the_dictionary_of_its_languages_only():
    assert dictionaries.asked_by(_topology()) == [NAME]
    assert dictionaries.asked_by(_topology("ab")) == [] == dictionaries.asked_by({"flow": {"type": "audio"}})


def _installed_model(folder, topology):
    folder.mkdir(parents=True)
    (folder / "topology.json").write_text(json.dumps(topology))
    (folder / "manifest.json").write_text("{}")
    return folder


ARGS = SimpleNamespace(json=False, dictionary=None, plan_only=False)


def test_installing_a_model_installs_what_it_reads_with_its_size_said_first(tmp_path, site, caplog):
    caplog.set_level(logging.INFO)
    registry._install_what_it_reads_with(ARGS, _installed_model(tmp_path / "speaks", _topology()))
    said = [r.getMessage() for r in caplog.records if NAME in r.getMessage()]
    assert "to download" in said[0] and "on the disk" in said[0]
    assert len(site.asked) == 1 and dictionaries.installed(NAME)


def test_the_bar_is_closed_whatever_happens(site, monkeypatch):
    log = []
    monkeypatch.setattr(registry, "_bar", lambda args, event: lambda **k: SimpleNamespace(
        update=lambda n: log.append(n), close=lambda: log.append("closed")))
    site.cut = 10
    assert len(registry.install_dictionaries(ARGS, [NAME])) == 1 and log[-1] == "closed"


def test_a_model_stays_installed_when_its_dictionary_cannot_be_fetched(tmp_path, site, capsys):
    site.cut = 10
    model = _installed_model(tmp_path / "speaks", _topology())
    registry._install_what_it_reads_with(ARGS, model)
    said = capsys.readouterr().err
    assert "WARNING" in said and "neurobrix setup" in said and (model / "manifest.json").is_file()
    registry._install_what_it_reads_with(SimpleNamespace(**{**vars(ARGS), "json": True}), model)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1]["event"] == "warning" and f"the dictionary {NAME} is not installed" in events[-1]["message"]


def test_setup_installs_what_the_models_already_there_read_with(tmp_path, site, monkeypatch, capsys):
    cache = tmp_path / "cache"
    _installed_model(cache / "english", _topology("ab"))
    monkeypatch.setattr(registry, "_cache_dir", lambda: cache)
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: 0)
    assert setup.cmd_setup(ARGS) == 0 and site.asked == []
    _installed_model(cache / "speaks", _topology())
    for quiet in ("json", "plan_only"):
        assert setup.cmd_setup(SimpleNamespace(**{**vars(ARGS), quiet: True})) == 0 and site.asked == []
    site.cut = 10
    assert setup.cmd_setup(ARGS) == 1 and "is not installed" in capsys.readouterr().err
    site.cut = None
    assert setup.cmd_setup(SimpleNamespace()) == 0 and dictionaries.installed(NAME)
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: 3)
    assert setup.cmd_setup(ARGS) == 3


def test_the_one_a_refusal_names_is_installed_alone(site, monkeypatch):
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: pytest.fail("the runtime was set up"))
    assert setup.cmd_setup(SimpleNamespace(dictionary=NAME)) == 0 and dictionaries.installed(NAME)


def test_what_setup_would_install_is_said_and_not_installed(tmp_path, site, monkeypatch, capsys):
    _installed_model(tmp_path / "speaks", _topology())
    monkeypatch.setattr(registry, "installed_model_dirs", lambda: [tmp_path / "speaks"])
    setup.cmd_setup(SimpleNamespace(json=True, branch=None))                      # the program's own plan, with its key added
    assert json.loads(capsys.readouterr().out)["dictionaries"] == [NAME] and site.asked == []
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: 0)
    for asked in (SimpleNamespace(dictionary=NAME, plan_only=True), SimpleNamespace(plan_only=True)):
        assert setup.cmd_setup(asked) == 0 and site.asked == []
        said = capsys.readouterr().out
        assert f"Dictionary to install: {NAME}" in said and "to download" in said
    dictionaries.install(NAME)
    assert setup.cmd_setup(SimpleNamespace(dictionary=NAME, plan_only=True)) == 0 and capsys.readouterr().out == ""      # it is there


def test_a_model_that_cannot_be_read_stops_neither_setup_nor_the_others(tmp_path, site, monkeypatch, caplog):
    folders = [_installed_model(tmp_path / "no_flow", {}), _installed_model(tmp_path / "no_versions", {"flow": {"text_front_end": {}}}),
               _installed_model(tmp_path / "speaks", _topology())]
    (_installed_model(tmp_path / "cut", {}) / "topology.json").write_text("{")
    monkeypatch.setattr(registry, "installed_model_dirs", lambda: [*folders, tmp_path / "cut", tmp_path / "gone"])
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: 0)
    assert setup.cmd_setup(ARGS) == 0 and dictionaries.installed(NAME)
    assert all(name in caplog.text for name in ("no_flow", "no_versions", "cut", "gone")) and "speaks" not in caplog.text


def test_a_connection_cut_while_it_downloads_is_a_refusal(site, monkeypatch):
    from http.client import IncompleteRead
    monkeypatch.setattr(dictionaries, "download", lambda *a: (_ for _ in ()).throw(IncompleteRead(b"")))
    refused, = registry.install_dictionaries(ARGS, [NAME])
    assert NAME in refused and "is not installed" in refused


def test_where_its_reader_is_not_published_none_is_downloaded_and_the_language_is_refused(tmp_path, site, monkeypatch):
    monkeypatch.setattr(dictionaries, "find_spec", lambda name: None if name == "fugashi" else object())
    registry._install_what_it_reads_with(ARGS, _installed_model(tmp_path / "speaks", _topology()))
    assert site.asked == []
    with pytest.raises(RuntimeError, match="read with fugashi, which is not installed here"):
        dictionaries.installed(NAME)


def test_what_is_published_is_pinned():
    entry = dictionaries.published()[NAME]
    assert entry["url"].startswith("https://") and len(entry["sha256"]) == 64
    assert {"dicrc", "sys.dic", "unk.dic", "char.bin", "matrix.bin", "licenses/BSD"} <= set(entry["files"])


def test_the_command_that_installs_one_is_read():
    from neurobrix.cli import create_parser
    assert create_parser().parse_args(["setup", "--dictionary", NAME]).dictionary == NAME
