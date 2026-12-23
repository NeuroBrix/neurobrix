"""A model whose container declares two guidances (`guidances`: the scale as an input, or two passes) has a scale for
each: the engine reads the one of the guidance the request runs, never the other's default."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurobrix.core.guidance_cascade import engine_guidance, guidance_cascade

TOPOLOGY = {"flow": {"type": "iterative_process", "loop": {"components": ["denoiser"]}}, "components": {"denoiser": {}}}
FLEX = {"guidance_scale": 3.5, "guidances": {"default": "embedded", "embedded": {}, "classifier_free": {
    "guidance_scale": 4.0, "num_inference_steps": 25, "off_at_most": 1.0}}}


def _resolver(given, defaults, explicit):
    held = {"global.guidance_scale": defaults["guidance_scale"], **given}
    said = {"explicit_keys": frozenset(given)} if explicit else {}
    return SimpleNamespace(get=lambda name, default=None: held.get(name, default), **said)


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("given, expected", [
    ({}, (3.5, False)),
    ({"global.guidance_scale": 5.0}, (5.0, False)),
    ({"global.guidance_mode": "classifier_free"}, (4.0, True)),
    ({"global.negative_prompt": "blurry"}, (4.0, True)),
    ({"global.guidance_mode": "classifier_free", "global.guidance_scale": 6.0}, (6.0, True)),
    ({"global.guidance_mode": "classifier_free", "global.guidance_scale": 1.0}, (1.0, False))])
def test_the_engine_reads_the_scale_of_the_guidance_it_runs(tmp_path, given, expected, explicit):
    (tmp_path / "components" / "denoiser").mkdir(parents=True)
    (tmp_path / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "embedded"}}))
    asked = engine_guidance(_resolver(given, FLEX, explicit), FLEX)
    assert guidance_cascade(TOPOLOGY, FLEX, asked, tmp_path) == expected


def test_a_scale_given_equal_to_the_other_guidance_s_default_is_still_the_request_s(tmp_path):
    (tmp_path / "components" / "denoiser").mkdir(parents=True)
    (tmp_path / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "embedded"}}))
    given = {"global.guidance_mode": "classifier_free", "global.guidance_scale": 3.5}
    assert guidance_cascade(TOPOLOGY, FLEX, engine_guidance(_resolver(given, FLEX, True), FLEX), tmp_path) == (3.5, True)


def test_a_model_guided_one_way_keeps_the_scale_its_variables_carry():
    defaults = {"guidance_scale": 4.5}
    resolver = _resolver({}, defaults, True)
    assert engine_guidance(resolver, defaults)["global.guidance_scale"] == 4.5
