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
    for comp, name, axis in (("lm", "inputs_embeds", "seq_len"), ("ear", "wave", "frames")):
        (tmp_path / "components" / comp).mkdir(parents=True)
        (tmp_path / "components" / comp / "graph.json").write_text(json.dumps(_graph(comp, name, axis, CLIP)))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(DEFAULTS))
    bindings = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    monkeypatch.setattr(bindings, "sound_inputs", lambda self, comp: {
        "wave": [1, len(self.voice["global.reference_audio"]), 4]} if comp == "ear" and self.voice else {})
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda _root, prompt, *_a, **_k: len(prompt))
    monkeypatch.setattr(branch_door.module("prism", "request_config"), "request_batch", lambda *_a: (1, None))

    def config(params, flow="dual_ar"):
        topology = {**decoding(flow, "lm", components=("ear",)), "connections": []}
        planned = branch_door.names("prism", "", "InputConfig")[0](
            batch_size=1, seq_len=PLANNED, flow=bindings(topology, tmp_path, "org/m"))
        return request_plan.input_config_of(params, planned, DEFAULTS, topology, tmp_path, True)
    return config


def test_a_prompt_the_plan_holds_plans_nothing(asked):
    assert asked({"prompt": "a" * PLANNED}) is None


def test_a_longer_prompt_is_planned_at_the_power_of_two_that_holds_it_within_the_window(asked):
    assert asked({"prompt": "a" * (PLANNED + 1)}).seq_len == 2 * PLANNED
    assert asked({"prompt": "a" * (WINDOW - 1)}).seq_len == WINDOW
    assert asked({"prompt": "a" * 5}) is None, "never at fewer rows than the plan in force"


def test_a_model_whose_prompt_is_cut_in_chunks_is_not_planned_again_for_its_length(asked):
    assert asked({"prompt": "a" * (PLANNED + 1)}, flow="autoregressive_generation") is None


def test_a_longer_recording_to_copy_is_planned_and_a_shorter_one_is_not(asked):
    assert asked({"prompt": "a", "reference_audio": "a" * CLIP, "reference_text": "w"}) is None
    longer = asked({"prompt": "a", "reference_audio": "a" * (CLIP + 1), "reference_text": "w", "speaker": "ana"})
    assert longer.seq_len == PLANNED and longer.flow.container_name == "org/m"
    assert longer.flow.voice == {"global.reference_audio": "a" * (CLIP + 1), "global.reference_text": "w", "global.speaker": "ana"}
    assert asked({"prompt": "a", "reference_audio": "a" * (CLIP + 1)}, flow="vlm") is not None
