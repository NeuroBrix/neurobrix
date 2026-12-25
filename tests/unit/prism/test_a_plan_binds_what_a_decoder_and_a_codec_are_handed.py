"""A language model that puts the vectors of an image or a sound at their places itself, and the codec that decodes a
language model's audio tokens, are planned at what the run hands them, on both branches; every other component is
handed neither. Red if a plan leaves those lengths to their built value, or gives them to another component."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime import heard_sounds, prompt_rows, spoken_lengths

STAGE = {"component": "codec", "audio_codes": {"window_frames": 4}}
TOPOLOGY = {"flow": {"type": "vlm", "vlm": {"kind": "a vision tower"}, "generation": {"lm_component": "lm", "head_component": None}, "audio": {"stages": [STAGE]}},
            "components": {"lm": {}, "vision": {}, "codec": {}}}
GRAPH = {"tensors": {"input::vision_hidden_states": {"input_name": "vision_hidden_states", "shape": [8, 32]}}}


def test_the_decoder_alone_is_handed_the_vectors_of_the_image():
    def handed(comp, topology=TOPOLOGY, visuals=(SimpleNamespace(count=81),)):
        return prompt_rows.spliced_vectors(topology, "root", comp, lambda name: GRAPH, visuals, (), {})
    assert handed("lm") == {"vision_hidden_states": [81, 32]} and handed("lm", visuals=(SimpleNamespace(count=81), SimpleNamespace(count=9))) == {"vision_hidden_states": [90, 32]}
    assert handed("lm", visuals=()) == {"vision_hidden_states": [1, 32]}
    assert handed("vision") == {}
    assert handed("lm", {**TOPOLOGY, "flow": {"type": "vlm", "generation": {"lm_component": "lm", "head_component": None}}}) == {}


def test_the_codec_alone_is_handed_a_window_of_codes(monkeypatch):
    from neurobrix.core.flow import audio_utils
    codec = SimpleNamespace(window_frames=4, layout={"coarse": [0], "fine": [1, 2]})
    monkeypatch.setattr(audio_utils, "audio_token_codec", lambda *a: codec)
    monkeypatch.setattr(heard_sounds, "container_defaults", lambda root: {})
    assert spoken_lengths.token_codec_shapes(TOPOLOGY, "root", "codec") == {"coarse": [1, 4], "fine": [1, 8]}
    assert spoken_lengths.token_codec_shapes(TOPOLOGY, "root", "lm") == {}


def test_the_voices_of_a_script_are_not_sized_as_one_voice_to_imitate(monkeypatch):
    monkeypatch.setattr(heard_sounds, "_encoder_passes", lambda *a: pytest.fail("a script's voices are sized with its text"))
    voice = {"global.reference_audio": "a.wav"}
    assert heard_sounds.sound_shapes({"flow": {"type": "next_token_diffusion"}}, "root", "encoder", lambda name: GRAPH, (), voice) == {}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_binds_both(branch, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    monkeypatch.setattr(prompt_rows, "spliced_vectors", lambda topology, root, comp, *a: {"rows": [81, 32]})
    monkeypatch.setattr(spoken_lengths, "token_codec_shapes", lambda topology, root, comp: {"codes": [1, 28]})
    for name in ("spoken_shapes", "next_token_shapes"):
        monkeypatch.setattr(spoken_lengths, name, lambda *a: {})
    nothing = lambda *a: {}      # noqa: E731
    flow = SimpleNamespace(topology=TOPOLOGY, cache_path="root", graph=None, heard=[], voice={}, asked={},
                           lengths_made_before=nothing, sound_inputs=nothing, vision_inputs=nothing, single_images=nothing,
                           request_visuals=lambda: (), prompt_prefill_length=lambda *a: None,
                           _spliced={}, _spoken={}, _next_token={})
    dag = {"symbolic_context": {"symbols": {"s0": {"source": "input::rows::dim_0"}, "s1": {"source": "input::codes::dim_1"}}}}
    assert bindings.FlowBindings._received(flow, "lm", dag, SimpleNamespace()) == {"s0": 81, "s1": 28}
