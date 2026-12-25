"""A model that creates images is derived for both its answers: the image, its decoder prefilled at every prompt length on
the two contexts of its guidance, and the text, through its `flow.vlm`.

Before, its prefill was derived at the gate prompt alone, and its text answer not at all: a prompt of 26 tokens, two contexts,
asked the certified directory for a product of 52 rows and met "no certified setting". No card, no model."""
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import derived_census as D  # noqa: E402

LM = "decoder"
GENERATION = {"lm_component": LM, "head_component": "h", "embed_component": "e", "aligner_component": "a",
              "decoder_component": "d"}
VLM = {"vision_component": "eye", "vision_projection_component": "p", "head_component": None}
PLAN = {"components": [{"name": LM, "dtype": "float16"}], "kv_cache": {"dtype": "float16", "num_kv_heads": 4,
                                                                      "session_reach": 300}}


def _topology(kind):
    return {"components": {name: {} for name in (LM, *"headp", "eye")},
            "flow": {"type": "autoregressive_generation", "generation": {"type": kind, **GENERATION}, "vlm": VLM}}


def _sites(monkeypatch, kind, contexts):
    from neurobrix.triton.flow import autoregressive as AR
    monkeypatch.setattr(D, "raw_graph", lambda _m, _c: {"tensors": {
        "input::x": {"input_name": "x", "shape": [1, 9, 32]}, "input::pos": {"input_name": "pos", "shape": [1, 9]}}})
    monkeypatch.setattr(D, "prompt_tokens", lambda *_a: 7)
    monkeypatch.setattr(D, "_word_tagger_sites", lambda *_a: [])
    monkeypatch.setattr(AR, "guidance_cascade", lambda *_a: (None, contexts == 2))
    monkeypatch.setattr(AR, "image_token_count", lambda _d: 16)
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.audio_token_codec", lambda *_a: None)
    return {name: rest for name, *rest in D.extent_sites("M", _topology(kind), {}, PLAN, "a red house", max_tokens_req=16)}


@pytest.mark.parametrize("kind, contexts", [("autoregressive_image", 2), ("autoregressive_image", 1),
                                            ("autoregressive_text", 1)])
def test_the_prefill_is_derived_at_every_length_on_the_contexts_the_flow_runs(monkeypatch, kind, contexts):
    lo, hi, prefill = _sites(monkeypatch, kind, contexts)[f"{LM} prefill (prompt lengths)"]
    assert (lo, hi) == (1, 299)
    ((component, inputs),) = prefill(26)
    assert component == LM and inputs == {"x": [contexts, 26, 32], "pos": [contexts, 26],
                                          "__kv_prefill__": {"dtype": "float16"}}
    assert prefill.row_axis                                    # its rows are banded as the launcher bands them
    assert hasattr(prefill, "session") == (kind == "autoregressive_text")      # an image is no turn of a session


@pytest.mark.parametrize("kind, mode, answers", [
    ("autoregressive_image", "text", "vlm"), ("autoregressive_image", "chat", "vlm"),
    ("autoregressive_image", "image", "autoregressive_generation"),
    ("autoregressive_text", "text", "autoregressive_generation")])
def test_a_text_request_is_derived_on_the_flow_that_answers_it(kind, mode, answers):
    topo = _topology(kind)
    assert D.topology_of_the_request(topo, mode)["flow"] == {**topo["flow"], "type": answers}
    assert topo == _topology(kind)                             # the container's own is left as it is


class _Derived(Exception):
    """The derivation reached its sites: what it hands them is all this test reads."""


@pytest.mark.parametrize("mode, flow, temperature", [("text", "vlm", 0.0), ("image", "autoregressive_generation", 1.0)])
def test_the_sites_are_given_the_flow_and_the_defaults_of_the_request(monkeypatch, tmp_path, mode, flow, temperature):
    build = tmp_path / "M"
    (build / "runtime").mkdir(parents=True)
    (build / "manifest.json").write_text(json.dumps({"family": "f"}))
    (build / "topology.json").write_text(json.dumps(_topology("autoregressive_image")))
    (build / "runtime" / "defaults.json").write_text(json.dumps({"temperature": 1.0, "understanding": {"temperature": 0.0}}))
    given = {}

    def sites(_model, topo, defaults, *_rest):
        given.update(flow=topo["flow"]["type"], temperature=defaults["temperature"])
        raise _Derived

    args = types.SimpleNamespace(mode=mode, prompt="a", input_image="seen.png" if mode == "text" else None)
    monkeypatch.setattr(D, "CACHE", tmp_path)
    monkeypatch.setattr(D, "plan_record", lambda *_a: {**PLAN, "op_level_tiling_ops": {}})
    monkeypatch.setattr(D, "settled_args", lambda *_a: args)
    monkeypatch.setattr(D, "prompt_tokens", lambda *_a: 7)
    monkeypatch.setattr(D, "vlm_contract", lambda *_a: None)
    monkeypatch.setattr(D, "voice_asked", lambda _a: None)
    monkeypatch.setattr(D, "extent_sites", sites)
    monkeypatch.setattr("neurobrix.cli.commands.run.request_input_config", lambda *_a: None)
    monkeypatch.setattr("neurobrix.core.components.text_to_phonemes.longest_segment", lambda *_a: None)
    monkeypatch.setattr("neurobrix.triton.flow.autoregressive.guidance_cascade", lambda *_a: (None, True))
    with pytest.raises(_Derived):
        D.derive_keys("M", "v100-16g", "triton", None, ["--mode", mode, "--prompt", "a"])
    assert given == {"flow": flow, "temperature": temperature}


def test_the_requests_of_a_container_that_answers_both_ways_ask_both():
    """Every committed request list that creates an image on a build with a vlm leg reads one too."""
    asked = json.loads((REPO / "tools" / "census_requests.json").read_text())["Janus-Pro-7B"]
    assert [one[one.index("--mode") + 1] for one in asked] == ["image", "text"]
    assert "--input-image" in asked[1]
