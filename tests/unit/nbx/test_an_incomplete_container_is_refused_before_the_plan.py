"""A container whose own records name a file that is not on disk (a component, a weight shard, a module's
configuration) is refused as INCOMPLETE when a model is opened to run, naming every missing file
and the command that installs it again - before any plan, which would otherwise fail on an internal symbol of the
graph (a copy that lost its VAE has no default size to plan with). No weights are needed: the shards are empty."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurobrix.nbx.completeness import IncompleteContainer, missing_files, refuse_incomplete


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc, encoding="utf-8")


def _container(root: Path) -> Path:
    c = root / "Some-Image-Model"
    _write(c / "manifest.json", {
        "nbx_container_version": "0.2", "model_name": "Some-Image-Model", "family": "image",
        "origin": {"repository": "SomeOrg/Some-Image-Model"},
        "components": {"transformer": {"type": "neural"}, "vae": {"type": "neural"}},
        "modules": {"scheduler": {"type": "scheduler", "path": "modules/scheduler/",
                                  "config": "modules/scheduler/scheduler_config.json"}}})
    _write(c / "topology.json", {"components": {}})
    _write(c / "runtime" / "variables.json", {})
    _write(c / "runtime" / "defaults.json", {})
    _write(c / "modules" / "scheduler" / "scheduler_config.json", {})
    for comp in ("transformer", "vae"):
        _write(c / "components" / comp / "graph.json", {})
        _write(c / "components" / comp / "weights_index.json",
               {"format": "nbx-weights-index", "shards": {"shard_000.safetensors": {"size_mb": 1}}})
        _write(c / "components" / comp / "weights" / "shard_000.safetensors", "")
    return c


def _manifest(c: Path) -> dict:
    return json.loads((c / "manifest.json").read_text(encoding="utf-8"))


def test_a_whole_container_passes(tmp_path):
    c = _container(tmp_path)
    assert missing_files(c, _manifest(c)) == []
    refuse_incomplete(c, _manifest(c))


@pytest.mark.parametrize("remove, named", [
    ("components/vae", "components/vae/graph.json"),
    ("components/transformer/weights/shard_000.safetensors", "components/transformer/weights/shard_000.safetensors"),
    ("modules/scheduler/scheduler_config.json", "modules/scheduler/scheduler_config.json"),
], ids=["a_component", "a_shard", "a_module_config"])
def test_a_missing_file_is_named_with_the_command_that_installs_it_again(tmp_path, remove, named):
    import shutil
    c = _container(tmp_path)
    target = c / remove
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    with pytest.raises(IncompleteContainer) as e:
        refuse_incomplete(c, _manifest(c))
    text = str(e.value)
    assert "incomplete" in text and named in text and named in e.value.missing
    assert "neurobrix remove Some-Image-Model && neurobrix import SomeOrg/Some-Image-Model" in text


@pytest.mark.parametrize("fact", ["model_name", "origin"])
def test_a_manifest_that_does_not_say_where_it_comes_from_gives_no_made_up_command(tmp_path, fact):
    """The directory's name stood in for the model's, and `<org>/` for its repository's owner."""
    c = _container(tmp_path)
    (c / "modules" / "scheduler" / "scheduler_config.json").unlink()
    manifest = _manifest(c)
    del manifest[fact]
    with pytest.raises(IncompleteContainer) as e:
        refuse_incomplete(c, manifest)
    text = str(e.value)
    assert "neurobrix import" not in text and "`model_name`, `origin.repository`" in text and "scheduler_config.json" in text


def test_every_missing_file_is_named_at_once(tmp_path):
    import shutil
    c = _container(tmp_path)
    shutil.rmtree(c / "components" / "vae")
    (c / "modules" / "scheduler" / "scheduler_config.json").unlink()
    got = missing_files(c, _manifest(c))
    assert set(got) == {"components/vae/graph.json", "modules/scheduler/scheduler_config.json"}


def test_the_daemon_refuses_it_before_it_plans(tmp_path, monkeypatch):
    import shutil
    from neurobrix.nbx import NBXContainer
    from neurobrix.serving import engine as E
    c = _container(tmp_path)
    shutil.rmtree(c / "components" / "vae")
    fake = NBXContainer()
    fake._cache_path, fake._manifest = c, _manifest(c)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", lambda name: c / "model.nbx")
    monkeypatch.setattr(NBXContainer, "load", classmethod(lambda cls, p: fake))
    planned = []
    monkeypatch.setattr(E.InferenceEngine, "_plan_and_gate_slow", lambda self, *a, **k: planned.append(1))
    with pytest.raises(IncompleteContainer, match="components/vae/graph.json"):
        E.InferenceEngine("Some-Image-Model", "any-profile", mode="compiled").load()
    assert planned == []
