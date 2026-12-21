"""A model's one name is the hub name `import` records beside its cache entry (neurobrix/nbx/names.py), read by
`--model`, `list`, `remove` and the API's model id. An entry installed before 0.6.3 (no record) keeps its directory
name with a migration note - never two names at once.

Injections (each RED, then GREEN; see the commit message):
  * the record not written when import finds the entry already installed - the already-installed test fails;
  * the directory name accepted beside a recorded hub name (no NameRefused) - the one-name test fails;
  * served_name returning the entry name - the API-id test fails.

An entry found installed with no record is named only against the hub's container (the file given here, verified by
the hub's sha256; test_an_installed_entry_is_found_by_its_container_sha.py holds the download and refusal cases).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.nbx import names


@pytest.fixture
def cache():
    d = Path(tempfile.mkdtemp(prefix="nbxn"))
    for entry in ("TinyLlama-1.1B-Chat-v1.0", "Kokoro-82M"):
        (d / entry).mkdir()
        (d / entry / "manifest.json").write_text(json.dumps({"model_name": entry, "family": "llm"}))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_a_recorded_entry_has_exactly_one_name(cache):
    names.record_name(cache / "TinyLlama-1.1B-Chat-v1.0", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    assert names.resolve(cache, "TinyLlama/TinyLlama-1.1B-Chat-v1.0") == ("TinyLlama-1.1B-Chat-v1.0", None)
    with pytest.raises(names.NameRefused, match="named TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        names.resolve(cache, "TinyLlama-1.1B-Chat-v1.0")
    assert names.name_of(cache, "TinyLlama-1.1B-Chat-v1.0") == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def test_an_entry_installed_before_the_record_keeps_its_name_with_the_migration_note(cache):
    entry, note = names.resolve(cache, "Kokoro-82M")
    assert entry == "Kokoro-82M"
    assert note == ("Kokoro-82M was installed before 0.6.3: run `neurobrix import <org>/Kokoro-82M --container "
                    "<file.nbx>` once to record its name (the hub's file, checked against the entry)")
    assert names.name_of(cache, "Kokoro-82M") == "Kokoro-82M"
    assert names.resolve(cache, "nobody/none") == ("nobody/none", None)


def test_a_malformed_record_is_refused_by_name_never_read_as_absent(cache):
    (cache / "Kokoro-82M" / names.RECORD).write_text("{}")
    with pytest.raises(RuntimeError, match="unreadable"):
        names.recorded_name(cache / "Kokoro-82M")


def _import_args(ref, container=None):
    return SimpleNamespace(model_ref=ref, registry="http://registry.invalid", force=False, no_keep=False,
                           json=False, yes=True, container=container)


def _hub_copy(entry: Path, nbx: Path) -> str:
    """The hub's container of the installed `entry` (its members, zipped), and its sha256."""
    with zipfile.ZipFile(nbx, "w") as zf:
        for f in sorted(p for p in entry.rglob("*") if p.is_file()):
            zf.write(f, f.relative_to(entry).as_posix())
    return hashlib.sha256(nbx.read_bytes()).hexdigest()


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def test_import_records_the_name_when_the_entry_is_already_installed(cache, monkeypatch, capsys):
    import requests
    from neurobrix.cli.commands import registry
    monkeypatch.setattr(registry, "CACHE_DIR", cache)
    sha = _hub_copy(cache / "Kokoro-82M", nbx := cache.parent / f"{cache.name}_Kokoro-82M.nbx")
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp(
        {"model": {"slug": "hexgrad/Kokoro-82M", "name": "Kokoro-82M", "fileUrl": "x/Kokoro-82M.nbx", "sha256": sha}}))
    with pytest.raises(SystemExit) as e:
        registry._import_body(_import_args("hexgrad/Kokoro-82M", container=str(nbx)))
    assert e.value.code == 0
    assert names.recorded_name(cache / "Kokoro-82M") == "hexgrad/Kokoro-82M"
    assert names.recorded_container_sha256(cache / "Kokoro-82M") == sha
    nbx.unlink()
    assert "hexgrad/Kokoro-82M" in capsys.readouterr().out
    # a second import answers from the record, with no network
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    with pytest.raises(SystemExit):
        registry._import_body(_import_args("hexgrad/Kokoro-82M"))


def test_list_prints_the_one_name_and_the_note_with_the_hub_name(cache, monkeypatch):
    import requests
    from neurobrix.cli.commands import registry
    monkeypatch.setattr(registry, "CACHE_DIR", cache)
    monkeypatch.setattr(registry, "STORE_DIR", cache / "store")
    names.record_name(cache / "TinyLlama-1.1B-Chat-v1.0", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp(
        {"models": [{"slug": "hexgrad/Kokoro-82M", "name": "Kokoro-82M", "fileUrl": "Kokoro-82M.20260907T064009.nbx"}]}))
    rec = registry.list_record(SimpleNamespace(store=False, json=True))
    by_entry = {m["entry"]: m for m in rec["models"]}
    assert by_entry["TinyLlama-1.1B-Chat-v1.0"]["name"] == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert by_entry["TinyLlama-1.1B-Chat-v1.0"]["note"] is None
    assert by_entry["Kokoro-82M"]["name"] == "Kokoro-82M"
    assert "neurobrix import hexgrad/Kokoro-82M" in by_entry["Kokoro-82M"]["note"]


def _engine(model_name):
    """A serving engine for `model_name`, not loaded (no card, no container read): its name is what is tested."""
    from neurobrix.serving.engine import InferenceEngine
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.model_name, engine._one_name = model_name, None
    return engine


def test_the_api_model_id_is_the_recorded_name(cache, monkeypatch):
    from neurobrix.core import paths
    from neurobrix.serving.server import ServingDaemon
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    names.record_name(cache / "TinyLlama-1.1B-Chat-v1.0", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    engine = _engine("TinyLlama-1.1B-Chat-v1.0")
    assert ServingDaemon("x", "none", engine=engine).served_name() == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert ServingDaemon("x", "none", engine=_engine("Kokoro-82M")).served_name() == "Kokoro-82M"


def test_a_loaded_model_keeps_the_name_it_was_loaded_under(cache, tmp_path, monkeypatch):
    """The served name is bound to the artefact the engine loaded (CodeRabbit on PR 506): an edit of the manifest's
    name after load renames nothing, so what /v1/models lists and what a request is admitted under stay one; the next
    engine that loads the directory reads the new name. Injection: one_name re-read on every call - red."""
    from neurobrix.core import paths
    from neurobrix.serving.server import ServingDaemon
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    here = tmp_path / "x" / "Sana_1600M_1024px_MultiLing"; here.mkdir(parents=True)
    manifest = here / "manifest.json"
    manifest.write_text(json.dumps({"model_name": "Sana_1600M_1024px_MultiLing", "family": "image"}))
    daemon = ServingDaemon("x", "none", engine=_engine(str(here)))
    assert daemon.served_name() == "Sana_1600M_1024px_MultiLing"
    manifest.write_text(json.dumps({"model_name": "Renamed-Sana", "family": "image"}))
    assert daemon.served_name() == "Sana_1600M_1024px_MultiLing"
    assert ServingDaemon("x", "none", engine=_engine(str(here))).served_name() == "Renamed-Sana"


@pytest.mark.parametrize("declared", ["Sana?v2", "Sana v2", "Sana/v2", "Sana%3Fv2", "-Sana", ".Sana"])
def test_a_container_name_the_api_cannot_serve_is_refused_by_name(cache, tmp_path, declared):
    """A manifest name /v1/models would list but /v1/models/<id> could not read back (a '?', a space, a slash, an
    escape) is refused where the name is read, never served (CodeRabbit on PR 506). Injection: no check - red."""
    here = tmp_path / "x" / "Sana"; here.mkdir(parents=True)
    (here / "manifest.json").write_text(json.dumps({"model_name": declared, "family": "image"}))
    with pytest.raises(RuntimeError, match="not a name the API can serve"):
        names.name_of(cache, str(here))


def test_an_entry_named_by_the_stamped_file_of_its_hub_record_is_found_installed(cache, monkeypatch, capsys):
    """The hub record's file carries a build stamp (`<name>.<YYYYMMDDTHHMMSS>.nbx`), the cache entry does not: the
    stem is compared without it, so the installed entry is found and nothing is downloaded (Wan2.2-I2V-A14B on the
    rack, 2026-11-08). Its name is recorded against the hub's container given as a file, verified, never downloaded."""
    import requests
    from neurobrix.cli.commands import registry
    monkeypatch.setattr(registry, "CACHE_DIR", cache)
    (cache / "Wan2.2-I2V-A14B").mkdir()
    (cache / "Wan2.2-I2V-A14B" / "manifest.json").write_text("{}")
    sha = _hub_copy(cache / "Wan2.2-I2V-A14B", nbx := cache.parent / f"{cache.name}_Wan.nbx")
    asked = []

    def get(url, **kw):
        asked.append(url)
        return _Resp({"model": {"slug": "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "name": "Wan2.2-I2V-A14B-Diffusers",
                                "fileUrl": "models/Wan-AI/Wan2.2-I2V-A14B.20260912T223015.nbx", "sha256": sha}})
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(SystemExit) as e:
        registry._import_body(_import_args("Wan-AI/Wan2.2-I2V-A14B-Diffusers", container=str(nbx)))
    nbx.unlink()
    assert e.value.code == 0 and len(asked) == 1, asked
    assert names.recorded_name(cache / "Wan2.2-I2V-A14B") == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


def test_the_command_line_refuses_the_entry_name_of_a_recorded_model_in_one_line(cache, tmp_path):
    pytest.importorskip("torch")
    """`run --model <entry>` for an entry whose hub name is recorded: exit 1, one line naming the hub name."""
    import os
    import subprocess
    import sys
    home = tmp_path / "home"
    shutil.copytree(cache, home / "cache")
    names.record_name(home / "cache" / "Kokoro-82M", "hexgrad/Kokoro-82M")
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "NEUROBRIX_HOME": str(home), "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1",
           "PYTHONPATH": str(repo / "src")}
    p = subprocess.run([sys.executable, "-m", "neurobrix", "run", "--model", "Kokoro-82M", "--prompt", "hi"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 1, p.stderr
    assert p.stderr.strip().splitlines() == [
        "Error: the model installed as Kokoro-82M is named hexgrad/Kokoro-82M: use --model hexgrad/Kokoro-82M"], p.stderr


def test_a_name_that_leads_to_a_recorded_entry_gets_the_one_message_and_not_found_lists_what_run_accepts(cache):
    """The new user's three tries (2026-11-11, on the published 0.6.5): the name typed at `import` answered "not
    found" with a list of FOLDER names, each of which `run` then refused. What this test does if the code is wrong:
    with the list read from the folders the second assertion fails; with only a bare directory name refused, the
    organisation-prefixed one returns "not found" and the first fails."""
    (cache / "Sana_1600M_1024px_MultiLing").mkdir()
    (cache / "Sana_1600M_1024px_MultiLing" / "manifest.json").write_text(json.dumps({"model_name": "x", "family": "image"}))
    names.record_name(cache / "Sana_1600M_1024px_MultiLing", "Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers")
    names.record_name(cache / "TinyLlama-1.1B-Chat-v1.0", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    for typed in ("Efficient-Large-Model/Sana_1600M_1024px_MultiLing", "Sana_1600M_1024px_MultiLing"):
        with pytest.raises(names.NameRefused, match="use --model Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers"):
            names.resolve(cache, typed)
    assert names.accepted_names(cache) == ["Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers", "Kokoro-82M",
                                           "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]
    for accepted in names.accepted_names(cache):                    # every listed name is one `--model` takes
        names.resolve(cache, accepted)
    assert names.resolve(cache, "Someone/Unknown") == ("Someone/Unknown", None)
    # another organisation's model of the same last name is ANOTHER model, not installed: "not found", never "is named"
    other = "somebody-else/TinyLlama-1.1B-Chat-v1.0"
    assert names.resolve(cache, other) == (other, None)


def test_a_model_given_by_its_directory_path_is_named_by_its_container_never_by_the_path(cache, tmp_path):
    """`serve --model /some/dir` (an extracted container outside the cache): the API's model id was the path. Its one
    name is its record, else the container's own name. Injection: name_of returning entry_name for a path - red."""
    outside = tmp_path / "ctr" / "Qwen2.5-Coder-7B-Instruct"
    outside.mkdir(parents=True)
    (outside / "manifest.json").write_text(json.dumps({"model_name": "Qwen2.5-Coder-7B-Instruct", "family": "llm"}))
    assert names.name_of(cache, str(outside)) == "Qwen2.5-Coder-7B-Instruct"
    names.record_name(outside, "Qwen/Qwen2.5-Coder-7B-Instruct")
    assert names.name_of(cache, str(outside)) == "Qwen/Qwen2.5-Coder-7B-Instruct"
    (outside / names.RECORD).unlink()
    (outside / "manifest.json").write_text(json.dumps({"family": "llm"}))
    with pytest.raises(RuntimeError, match="declares no model_name"):
        names.name_of(cache, str(outside))
    assert names.name_of(cache, "Kokoro-82M") == "Kokoro-82M"          # a cache entry keeps its rule


def test_a_relative_model_path_is_read_under_the_cache_and_never_served_as_its_id(cache, tmp_path, monkeypatch):
    """`--model sub/dir` or `--model ./dir`: `find_model` reads every `--model` under the cache. A relative path that
    leads to an entry inside the cache is named by its container (never the path); one that leads only to a folder of
    the working directory is not found, so nothing is served under it. Injection: name_of returning entry_name for a
    path, or find_model resolving against the working directory - red."""
    from neurobrix.cli import utils
    monkeypatch.setattr(utils, "get_cache_dir", lambda *a, **k: cache)
    inside = cache / "lab" / "Qwen2.5-Coder-7B-Instruct"
    inside.mkdir(parents=True)
    (inside / "manifest.json").write_text(json.dumps({"model_name": "Qwen2.5-Coder-7B-Instruct", "family": "llm"}))
    assert utils.find_model("lab/Qwen2.5-Coder-7B-Instruct") == inside
    assert names.name_of(cache, "lab/Qwen2.5-Coder-7B-Instruct") == "Qwen2.5-Coder-7B-Instruct"
    here = tmp_path / "work" / "Sana_1600M_1024px_MultiLing"
    here.mkdir(parents=True)
    (here / "manifest.json").write_text(json.dumps({"model_name": "Sana_1600M_1024px_MultiLing", "family": "image"}))
    monkeypatch.chdir(tmp_path)
    for given in ("work/Sana_1600M_1024px_MultiLing", "./work/Sana_1600M_1024px_MultiLing"):
        with pytest.raises(FileNotFoundError, match="not found"):
            utils.find_model(given)
