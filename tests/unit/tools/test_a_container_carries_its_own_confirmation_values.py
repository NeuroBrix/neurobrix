"""A container's own confirmation values override its family's - the model carries its value.

The supervisor, 2026-10-04 00:33: a model is judged at the smallest request inside its documented
envelope where the vendor's own pipeline gives a correct output. Allegro's vendor pipeline is blank
at the video family's confirmation (4 steps, 256x640) and recognisable at 720x1280 / 10 steps. The
step count is declared for the model in the container builder's registry with its source, written by the build (and
the in-place pass) into manifest.json validation.confirmation (contract 2.8, amendment 16), and read here
over the family's `confirmation:` section. No model is named in the tool.

The fake container below is a video container built at 720x1280 (a latent 90x160 under a VAE scale
of 8) - the arithmetic is by hand: the family's size_fraction 0.5 -> 360x640, the height at three
quarters -> 270, on the 32 lattice -> 256x640; under a stated minimum of 720x1280 it moves up to it.

What would this file do if the code were wrong?
  * the container's value ignored -> `--steps` stays the family's: the second and the end-to-end
    tests fail (seen RED, injection: `model_confirmation` returning the family's section);
  * the family's value dropped when the container declares none, or the family's other keys lost
    when it declares one -> the first and second fail;
  * an unknown key passed through as a flag -> the third fails;
  * the citation (`source`) emitted as a request flag -> the end-to-end test fails on `--source`;
  * a model's own judging size (height, width, num_frames: mochi-1-preview renders only at 480x848,
    2026-10-13) ignored -> the own-size test fails on the off-build 256x640 (seen RED before the
    family named the keys); half a size accepted -> its last cell fails; a null family key emitted
    as a flag -> the first end-to-end cell fails on `--num-frames None`.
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
    import container_request as T  # noqa: E402

MODEL = "FakeVideo-720x1280"
SRC = ["measured: the vendor's own pipeline is blank at 4 steps and recognisable at 10"]


def _manifest(conf=None, env=None):
    """manifest.json's validation block (amendment 16): the keys the container declares, none when it declares none."""
    v = {}
    if conf is not None:
        v["confirmation"] = conf
    if env is not None:
        v["envelope"] = env
    return {"validation": v}


def test_the_family_value_is_kept_when_the_container_declares_none():
    fam = T.confirmation("video")
    assert fam["steps"] != 10, "the family's own value must differ from the test's override to judge anything"
    assert T.model_confirmation("video", _manifest()) == fam


def test_a_container_without_a_validation_block_keeps_the_familys_values():
    """The block is carried only by the models whose registry declares one of its keys (contract 2.8, amendment 16):
    no block is no confirmation value declared, the family's section stands."""
    assert T.model_confirmation("video", {}, MODEL) == T.confirmation("video")


def test_the_containers_value_wins_and_the_familys_other_values_stay():
    fam = T.confirmation("video")
    got = T.model_confirmation("video", _manifest({"steps": 10, "source": SRC}))
    assert got == {**fam, "steps": 10}
    assert got["size_fraction"] == fam["size_fraction"] and "source" not in got


def test_an_unknown_key_is_refused_by_name():
    with pytest.raises(ValueError, match=r"\['stpes'\].*video.*steps"):
        T.model_confirmation("video", _manifest({"stpes": 10, "source": SRC}))
    with pytest.raises(ValueError, match="not a mapping"):
        T.model_confirmation("video", _manifest(10))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A cache holding one video container built at 720x1280; returns a writer of its manifest's validation."""
    from neurobrix.nbx.spec import REQUIRED_NBX_CONTAINER_VERSION
    from neurobrix.pytorch.neurotax import NEUROTAX_VERSION
    d = tmp_path / "cache" / MODEL
    (d / "runtime").mkdir(parents=True)
    (d / "components" / "transformer").mkdir(parents=True)
    (d / "runtime" / "variables.json").write_text("{}")
    # the container's declared size (runtime/defaults.json, contract 2.7.4)
    (d / "runtime" / "defaults.json").write_text(json.dumps({"height": 720, "width": 1280}))
    (d / "components" / "transformer" / "graph.json").write_text("{}")
    # every graph declares its symbolic fixed point where the loader reads it (`nbx.fixed_point`)
    (d / "topology.json").write_text(json.dumps({"components": {"transformer": {
        "symbolic_fixed_point": "fixture", "shapes": {"hidden_states": [2, 4, 22, 90, 160]}}}}))
    monkeypatch.setenv("NEUROBRIX_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(T.Z, "CACHE", tmp_path / "cache")

    def write(manifest):
        (d / "manifest.json").write_text(json.dumps({
            "model_name": MODEL, "family": "video",
            "nbx_container_version": REQUIRED_NBX_CONTAINER_VERSION,
            "neurotax_version": NEUROTAX_VERSION, **manifest}))
    return write


def _flag(req, flag):
    assert req.count(flag) == 1, (flag, req)
    return req[req.index(flag) + 1]


def test_the_derived_request_carries_the_containers_steps_at_its_envelope(cache):
    fam_steps = str(T.confirmation("video")["steps"])
    # declares nothing: the family's steps at the half size
    cache(_manifest())
    req = T.derived_request(MODEL, "video")
    assert (_flag(req, "--steps"), _flag(req, "--height"), _flag(req, "--width")) == (fam_steps, "256", "640"), req
    # declares its steps and its envelope: both carried, the citation never a flag
    cache(_manifest({"steps": 10, "source": SRC}, {"min": {"height": 720, "width": 1280}, "source": ["card"]}))
    req = T.derived_request(MODEL, "video")
    assert (_flag(req, "--steps"), _flag(req, "--height"), _flag(req, "--width")) == ("10", "720", "1280"), req
    assert "--source" not in req and not any("measured" in str(a) for a in req), req
    # a typo in the carried value stops the derivation, it never reaches a run
    cache(_manifest({"stpes": 10, "source": SRC}))
    with pytest.raises(ValueError, match="stpes"):
        T.derived_request(MODEL, "video")


def test_a_model_absent_from_the_cache_is_refused_by_name(cache):
    with pytest.raises(FileNotFoundError, match="Absent-Model"):
        T.container_manifest("Absent-Model")


def test_a_model_carries_its_own_judging_size_and_frame_count(cache):
    # the model states where its vendor renders: that size, as stated, the frame count a flag
    cache(_manifest({"steps": 4, "height": 480, "width": 848, "num_frames": 25, "source": SRC}))
    req = T.derived_request(MODEL, "video")
    assert (_flag(req, "--steps"), _flag(req, "--height"), _flag(req, "--width"), _flag(req, "--num-frames")) == ("4", "480", "848", "25"), req
    # a family key no one states is never a flag
    cache(_manifest({"steps": 4, "source": SRC}))
    req = T.derived_request(MODEL, "video")
    assert "--num-frames" not in req and "None" not in req, req
    # half a size is refused by name
    cache(_manifest({"height": 480, "source": SRC}))
    with pytest.raises(ValueError, match="height 480 and width None"):
        T.derived_request(MODEL, "video")


def test_a_container_built_before_the_contract_is_refused_before_its_validation_is_read(cache, tmp_path):
    """No validation block is no key declared (amendment 16) only on a container written at the contract's symbolic
    fixed point: one built before it is refused by name when a tool opens it, as at load, so its missing block is
    never read as a container that declares nothing."""
    cache(_manifest())
    topo = tmp_path / "cache" / MODEL / "topology.json"
    topo.write_text(json.dumps({"components": {"transformer": {"shapes": {}}}}))
    with pytest.raises(RuntimeError, match=r"SYMBOLIC FIXED POINT.*\['transformer'\]"):
        T.container_manifest(MODEL)
    with pytest.raises(RuntimeError, match="SYMBOLIC FIXED POINT"):
        T.derived_request(MODEL, "video")
