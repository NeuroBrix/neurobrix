"""The census's tiling probe is the one the CONTAINER carries, and no other.

The owner's method (2026-09-29 13:45): no size in a tool's code, no per-model branch. The family
constant (video 720x1280) asked Wan2.1-VACE-1.3B for a size its vendor documents as unsupported;
the build now writes the model's largest documented request, with its source, into manifest.json
validation.tiling_probe (contract 2.8, amendment 16). The family's constant is gone (QA, card 3700):
a container that declares no probe runs none, said plainly; one without the validation block predates
the contract and is refused by name.

What would this file do if the code were wrong? The container's probe ignored -> the first test
fails; a family's probe given to a container that declares none -> the second; an old container
read as declaring none -> the third; the ordinary request's own size kept beside the probe's -> the
fourth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402
with the_workshop_configuration():
    import certified_census as CC  # noqa: E402

PROBE = {"height": 480, "width": 832, "source": ["https://huggingface.co/x/README.md (L1): 480P"]}
REQUEST = ["--prompt", "a boat", "--height", "240", "--width", "416", "--num-frames", "33"]


def _container(tmp_path, monkeypatch, name, manifest):
    root = tmp_path / name
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("NEUROBRIX_CACHE", str(tmp_path))


def test_the_container_s_probe_is_the_probe(tmp_path, monkeypatch):
    _container(tmp_path, monkeypatch, "M", {"validation": {"tiling_probe": PROBE}})
    assert CC.tiling_probe_spec("M") == ({"height": 480, "width": 832}, "container")
    req = CC._tiling_probe("M", REQUEST, tmp_path)
    assert req[-4:] == ["--height", "480", "--width", "832"]


def test_a_container_that_declares_none_runs_none_and_says_so(tmp_path, monkeypatch, capsys):
    _container(tmp_path, monkeypatch, "M", {"validation": {}})
    assert CC.tiling_probe_spec("M") == ({}, None)
    assert CC._tiling_probe("M", REQUEST, tmp_path) is None
    assert "[M] manifest.json validation.tiling_probe: not declared" in capsys.readouterr().err


def test_a_container_without_the_validation_block_declares_no_probe(tmp_path, monkeypatch, capsys):
    """The block is carried only by the models whose registry declares one of its keys (contract 2.8, amendment 16:
    each key optional): no block is no probe, said plainly, never a refusal."""
    _container(tmp_path, monkeypatch, "M", {"model_name": "M"})
    assert CC.tiling_probe_spec("M") == ({}, None)
    assert "[M] manifest.json validation.tiling_probe: not declared" in capsys.readouterr().err


def test_a_validation_block_that_is_not_a_mapping_is_refused_by_name(tmp_path, monkeypatch):
    _container(tmp_path, monkeypatch, "M", {"model_name": "M", "validation": ["tiling_probe"]})
    with pytest.raises(ValueError, match="M: manifest.json validation is list"):
        CC.tiling_probe_spec("M")


def test_the_probe_replaces_the_request_s_own_size(tmp_path, monkeypatch):
    _container(tmp_path, monkeypatch, "M", {"validation": {"tiling_probe": PROBE}})
    req = CC._tiling_probe("M", REQUEST, tmp_path)
    assert req.count("--height") == 1 and req.count("--width") == 1
    assert req[:2] == ["--prompt", "a boat"] and "--num-frames" in req and "33" in req
