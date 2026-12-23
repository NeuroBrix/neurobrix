"""A daemon asked to speak a prompt longer than its plan priced, or in a voice whose recording is longer than the one it
was planned with, plans again before the first step; a request the plan holds keeps it (serving/request_plan).

Before: a decode session was planned again for a larger batch alone. A flow that reads its whole prompt in one pass ran a
prompt of any length, and a recording of any length, under the load's plan.

Both branches, the container's graphs read by the branch's own bindings and profiler; no card."""
import json

import pytest

from neurobrix import branch_door
from neurobrix.core.runtime import prompt_length
from neurobrix.serving import request_plan
from tests.unit.decoder_facts import decoding

PLANNED, WINDOW, CLIP = 64, 200, 8                    # the rows and the frames of the load's plan; the model's window
DEFAULTS = {"lm_config": {"max_position_embeddings": WINDOW}, "max_tokens": 9}


def _graph(comp, name, axis_name, built):
    return {"component_name": comp, "ops": {}, "output_tensor_ids": [], "input_tensor_ids": [f"input::{name}"],
            "tensors": {f"input::{name}": {"input_name": name, "is_input": True, "shape": [1, built, 4]}},
            "symbolic_context": {"symbols": {"s0": {"name": axis_name, "source": f"input::{name}::dim_1", "trace_value": built}}}}


@pytest.fixture(params=["compiled", "triton"])
def asked(request, tmp_path, monkeypatch):
    """(request, flow type) -> the config it is planned with, None for the one in force; the prompt counts its letters, a
    recording its name's."""
    if request.param == "compiled":
        pytest.importorskip("torch")
    branch_door.choose(request.param)
    for comp, name, axis, built in (("lm", "inputs_embeds", "seq_len", CLIP), ("ear", "wave", "frames", CLIP),
                                    ("words", "ids", "seq_len", 2 * PLANNED)):
        (tmp_path / "components" / comp).mkdir(parents=True)
        (tmp_path / "components" / comp / "graph.json").write_text(json.dumps(_graph(comp, name, axis, built)))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(DEFAULTS))
    bindings = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    monkeypatch.setattr(bindings, "sound_inputs", lambda self, comp: {
        "wave": [1, len(self.voice["global.reference_audio"]), 4]} if comp == "ear" and "global.reference_audio" in self.voice else {})
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda _root, prompt, *_a, **_k: len(prompt))
    monkeypatch.setattr(branch_door.module("prism", "request_config"), "request_batch", lambda *_a: (1, None))

    def config(params, flow="dual_ar", rows=PLANNED):
        topology = {**decoding(flow, "lm", components=("ear", "words")), "connections": []}
        planned = branch_door.names("prism", "", "InputConfig")[0](
            batch_size=1, seq_len=rows, decode_tokens=7, flow=bindings(topology, tmp_path, "org/m"))
        return request_plan.input_config_of(params, planned, DEFAULTS, topology, tmp_path, True)
    return config


def test_a_prompt_the_plan_holds_plans_nothing(asked):
    assert asked({"prompt": "a" * PLANNED}) is None


def test_a_longer_prompt_is_planned_at_the_power_of_two_that_holds_it_within_the_window(asked):
    assert asked({"prompt": "a" * (PLANNED + 1)}).seq_len == 2 * PLANNED
    assert asked({"prompt": "a" * (WINDOW - 1)}).seq_len == WINDOW
    assert asked({"prompt": "a" * 5}) is None, "never at fewer rows than the plan in force"


def test_a_load_that_counted_no_prompt_holds_the_margin_of_its_container(asked):
    assert asked({"prompt": "a" * 128}, rows=None) is None
    assert asked({"prompt": "a" * 129}, rows=None).seq_len == WINDOW


def test_a_model_whose_prompt_is_cut_in_chunks_is_not_planned_again_for_its_length(asked):
    assert asked({"prompt": "a" * (PLANNED + 1)}, flow="autoregressive_generation") is None


def test_a_longer_recording_to_copy_is_planned_and_a_shorter_one_is_not(asked):
    assert asked({"prompt": "a", "reference_audio": "a" * CLIP, "reference_text": "w"}) is None
    longer = asked({"prompt": "a", "reference_audio": "a" * (CLIP + 1), "reference_text": "w", "speaker": "ana"})
    assert longer.seq_len == PLANNED and longer.flow.container_name == "org/m" and longer.decode_tokens == 7
    assert longer.flow.voice == {"global.prompt": "a", "global.reference_audio": "a" * (CLIP + 1), "global.reference_text": "w", "global.speaker": "ana"}
    long = {"reference_audio": "a" * (CLIP + 1)}
    assert asked({"prompt": "a" * (PLANNED + 1), "max_tokens": 5, **long}, flow="vlm").seq_len == PLANNED, "its prompt is cut in chunks"
    assert asked({"prompt": "a", "max_tokens": 5, **long}).decode_tokens == 5
    assert asked(long).seq_len == PLANNED, "a voice alone, with no text to count"


@pytest.mark.parametrize("flow,mode,planned_again", [("tts_llm", None, True), ("vlm", "audio", True), ("vlm", "text", False), ("vlm", None, False)])
def test_an_answer_said_aloud_is_planned_again_for_a_longer_one(asked, monkeypatch, flow, mode, planned_again):
    """Its codes are counted from its tokens (`core/runtime/spoken_lengths`): here one row of `ear` a token."""
    from neurobrix.core.runtime import spoken_lengths
    monkeypatch.setattr(spoken_lengths, "spoken_shapes", lambda _topology, _root, comp, _graph, _voice, tokens, _rows: {
        "wave": [1, tokens, 4]} if comp == "ear" else {})
    assert asked({"prompt": "a", "mode": mode, "max_tokens": 7}, flow=flow) is None
    longer = asked({"prompt": "a", "mode": mode, "max_tokens": 8}, flow=flow)
    assert (longer.decode_tokens, longer.seq_len) == (8, PLANNED) if planned_again else longer is None


@pytest.fixture
def conversed(asked, tmp_path, monkeypatch):
    """(messages, rows of their prompt) -> the config the conversation is planned with; `ear` takes the longest sound, a
    recording its name's letters."""
    bindings = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    monkeypatch.setattr(bindings, "sound_inputs", lambda self, comp: {
        "wave": [1, max(map(len, self.heard)), 4]} if comp == "ear" and self.heard else {})

    def config(messages, rows, **more):
        topology = {**decoding("audio_llm", "lm", components=("ear", "words")), "connections": []}
        params = {"messages": messages, **more}
        return asked({**params, request_plan.READ: (request_plan.flow_of(params, topology, tmp_path, "org/m"), rows)}, flow="audio_llm")
    return config


def _said(*parts):
    return [{"role": "user", "content": [{"type": "audio", "path": "a" * n} if isinstance(n, int) else {"type": "text", "text": n} for n in parts]}]


def test_a_conversation_the_plan_holds_plans_nothing(conversed):
    assert conversed(_said(CLIP, "why?"), PLANNED) is None
    assert conversed(_said(2, 3, CLIP, "why?"), 5) is None, "several sounds, none longer than the plan's"


def test_a_longer_sound_anywhere_in_the_conversation_is_planned(conversed):
    longer = conversed(_said(2, CLIP + 1, 3), 5)
    assert longer.seq_len == PLANNED and longer.flow.heard == ["a" * 2, "a" * (CLIP + 1), "a" * 3]
    assert conversed([*_said(CLIP + 1), {"role": "assistant", "content": "x"}, *_said(2)], 5) is not None, "of an earlier turn too"


def test_a_longer_conversation_is_planned_at_the_power_of_two_that_holds_it_within_the_window(conversed):
    assert conversed(_said(2, "why?"), PLANNED + 1).seq_len == 2 * PLANNED
    assert conversed(_said(2, "why?"), WINDOW - 1, max_tokens=5).decode_tokens == 5
    assert conversed(_said(2, "why?"), WINDOW - 1).seq_len == WINDOW


def test_one_sound_beside_a_prompt_is_planned_the_same(conversed):
    assert conversed(None, 5, audio_path="a" * (CLIP + 1)).flow.heard == ["a" * (CLIP + 1)]
    assert conversed(None, PLANNED, audio_path="a" * CLIP) is None
    assert conversed(None, PLANNED + 1, prompt="a text alone") is None, "prefilled as the plan has it"
