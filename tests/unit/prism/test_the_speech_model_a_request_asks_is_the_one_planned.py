"""A voice that holds several speech models is planned on the one the request runs, and a sound said again in another voice
on the codes of that sound, on both branches; a daemon plans again for another speech model or a longer sound, and keeps
its plan otherwise.

What would these do if the code were wrong? The cache of a language planned on the model of another, two speech models
priced side by side, a sound said again planned at the codes of an answer nobody draws -> RED."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.cli import create_parser
from neurobrix.cli.commands import run
from neurobrix.core.flow import speech_ref_dsp
from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.runtime import prompt_length
from neurobrix.core.runtime.heard_sounds import _said_again, codes_said_again
from neurobrix.serving import request_plan
from neurobrix.serving.engine import InferenceEngine
from tests.unit.flow.test_the_speech_model_of_a_request_is_the_one_it_asks import _topology
from tests.unit.vlm_container import graph_of

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
LMS = ("lm", "lm_v2", "lm_v3")
TOPOLOGY = _topology(speech={"components": {"speech_tokenizer": "codes"}, "vocoder": {}})


@pytest.fixture
def container(tmp_path, monkeypatch):
    """The files the plan reads, and a sound whose mel is as long as its name."""
    graphs = {**{lm: graph_of({"inputs_embeds": ("float32", [1, "S", 4])}) for lm in LMS},
              "codes": graph_of({"mel": ("float32", [1, 128, "T"]), "mel_len": ("int64", [1])})}
    for lm in LMS:
        graphs[lm]["symbolic_context"] = {"symbols": {"s0": {"name": "seq_len", "source": "input::inputs_embeds::dim_1", "trace_value": 8}}}
        graphs[lm].update(component_name=lm, ops={}, output_tensor_ids=[])
    codes = {"type": "floordiv", "left": {"type": "symbol", "id": "s0", "trace": 8}, "right": 4, "trace": 2}
    graphs["codes"]["tensors"]["made"] = {"shape": [1, 2], "symbolic_shape": {"dims": [1, codes]}}
    graphs["codes"].update(output_tensor_ids=["made"], symbolic_context={
        "symbols": {"s0": {"name": "frames", "source": "input::mel::dim_2", "trace_value": 8}}})
    for name, graph in graphs.items():
        (tmp_path / "components" / name).mkdir(parents=True)
        (tmp_path / "components" / name / "graph.json").write_text(json.dumps(graph))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": 9}))
    monkeypatch.setattr(speech_ref_dsp, "source_token_mel", lambda path, topology: np.zeros((1, 128, 4 * len(path)), np.float32))
    return tmp_path


def _bindings(branch, root, **asked):
    if branch == "pytorch":
        pytest.importorskip("torch")
    sound = asked.pop("sound", None)
    return importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(
        TOPOLOGY, root, "m", voice={f"global.{name}": value for name, value in asked.items()}, sound_path=sound)


@BRANCHES
def test_the_bindings_hold_the_topology_as_the_request_runs_it(branch, container):
    for asked, lm in (({}, "lm"), ({"language": "fr"}, "lm_v2"), ({"language": "fr", "tts_model": "v3"}, "lm_v3")):
        flow = _bindings(branch, container, **asked).topology["flow"]
        assert flow["generation"]["lm_component"] == lm
        assert {name for name in unloaded_by_request({"flow": flow}, None, served=False) if name in LMS} == set(LMS) - {lm}


@BRANCHES
def test_a_sound_said_again_is_planned_at_its_own_codes(branch, container):
    again = _bindings(branch, container, sound="a" * 30, language="fr")
    sized = again.sound_inputs("codes")
    assert sized["mel"] == (1, 128, 120) and np.asarray(sized["mel_len"]).tolist() == [120]
    assert codes_said_again(again.topology, again.graph, "a" * 30) == 30
    assert _bindings(branch, container, language="fr").sound_inputs("codes") == {}
    hears = {"flow": {"type": "vlm", "speech": {"components": {"speech_tokenizer": "codes"}}}}
    assert _said_again(hears, "codes", again.graph, "a" * 30) == [], "a sound a model answers about is not said again"


@pytest.fixture(params=["compiled", "triton"])
def daemon(request, container, monkeypatch):
    """request -> the config it is planned with, None where the plan in force holds it."""
    if request.param == "compiled":
        pytest.importorskip("torch")
    branch_door.choose(request.param)
    bindings = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda _root, prompt, *_a, **_k: len(prompt or ""))
    monkeypatch.setattr(branch_door.module("prism", "request_config"), "request_batch", lambda *_a: (1, None))
    topology = {**TOPOLOGY, "components": dict.fromkeys(LMS, {}), "connections": []}
    planned = branch_door.names("prism", "", "InputConfig")[0](batch_size=1, seq_len=64, decode_tokens=7, flow=bindings(topology, container, "org/m"))
    return lambda **params: request_plan.input_config_of(params, planned, {}, topology, container, True)


def test_a_daemon_plans_again_for_another_speech_model_alone(daemon):
    assert daemon(prompt="ab") is None
    for asked, lm in (({"language": "fr"}, "lm_v2"), ({"tts_model": "v3"}, "lm_v3")):
        assert daemon(prompt="ab", **asked).flow.topology["flow"]["generation"]["lm_component"] == lm
    assert daemon(prompt="a" * 70).seq_len == 128, "a voice whose container declares no window is planned at its prompt's rows"


READ = {"language": "fr", "tts_model": "v3", "text_reading": "capitals_kept"}


def test_a_text_is_counted_and_planned_as_it_is_read(daemon, container, monkeypatch):
    """The command and the server count the prompt with all the request says of its reading, and a daemon plans with it."""
    counted = []
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda *_a, voice, **_k: counted.append(voice) or 2)
    said = {f"global.{name}": value for name, value in READ.items()}
    assert daemon(prompt="ab", **READ).flow.voice.items() >= said.items()
    counted.clear()
    (container / "topology.json").write_text(json.dumps(TOPOLOGY))
    args = create_parser().parse_args(["run", "--model", "m", "--prompt", "ab", "--language", "fr", "--tts-model", "v3", "--text-reading", "capitals_kept"])
    run.request_input_config(args, {"family": "tts", "model_name": "m", "modules": {"tokenizer": {}}}, "tts", container)
    served = SimpleNamespace(_pkg=SimpleNamespace(defaults={"lm_config": {"max_position_embeddings": 9}, "max_tokens": 5}, topology=TOPOLOGY),
                             _container=SimpleNamespace(_cache_path=container), max_context=None, _converses=lambda: False, _window=lambda *_a: 9, holds_decode_session=lambda: False,
                             _ensure_yarn_for=lambda *_a: (None, 9))
    InferenceEngine._check_generate_context(served, "ab", READ, {})
    assert len(counted) == 2 and all(voice.items() >= said.items() for voice in counted)
