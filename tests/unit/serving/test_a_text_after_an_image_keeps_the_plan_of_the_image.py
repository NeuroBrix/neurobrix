"""A served request is compared with the plan in force on the components it loads, and on those alone
(serving/request_plan `_outgrown`, by `core/flow/base.unloaded_by_request`).

Before: a conversation in text alone, after one about an image, was compared on the vision tower too. Without an image the
tower's axes read as they were at the build, above those of the image in force: every component was placed again for nothing.

Both branches, the container's graphs read by the branch's own bindings and profiler; no card."""
import json

import pytest

from neurobrix import branch_door
from neurobrix.core.runtime import prompt_length
from neurobrix.serving import request_plan
from tests.unit.decoder_facts import decoding

ROWS, RECORDED, SMALL, LARGE = 64, 5320, 256, 1024      # the prompt's rows; the patches recorded at build, of two images
DEFAULTS = {"lm_config": {"max_position_embeddings": 4096}, "max_tokens": 9}
TOWERS = {"vision_component": "eye", "audio_component": "ear"}


def _graph(comp, name, built):
    return {"component_name": comp, "ops": {}, "output_tensor_ids": [], "input_tensor_ids": [f"input::{name}"],
            "tensors": {f"input::{name}": {"input_name": name, "is_input": True, "shape": [1, built, 4]}},
            "symbolic_context": {"symbols": {"s0": {"name": "seq_len", "source": f"input::{name}::dim_1", "trace_value": built}}}}


@pytest.fixture(params=["compiled", "triton"])
def server(request, tmp_path, monkeypatch):
    """A daemon of a model that sees, hears and speaks: each request in turn -> whether it is planned again. An image is
    named by its patches, a sound by its frames, a voice to copy by its rows."""
    if request.param == "compiled":
        pytest.importorskip("torch")
    branch_door.choose(request.param)
    for comp, name, built in (("lm", "inputs_embeds", 8), ("eye", "pixels", RECORDED), ("ear", "wave", RECORDED),
                              ("talker", "codes", RECORDED), ("copier", "voice", RECORDED)):
        (tmp_path / "components" / comp).mkdir(parents=True)
        (tmp_path / "components" / comp / "graph.json").write_text(json.dumps(_graph(comp, name, built)))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(DEFAULTS))
    bindings = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    monkeypatch.setattr(bindings, "vision_inputs", lambda self, comp: {
        "pixels": [1, max(int(path) for _sense, path in self.seen), 4]} if comp == "eye" and self.seen else {})

    monkeypatch.setattr(bindings, "request_visuals", lambda self: ())           # what the container's preparation would read
    monkeypatch.setattr(bindings, "_vlm_declared_pixel_view", lambda *_a: None)

    def sounds(self, comp):
        if comp == "ear" and self.heard:
            return {"wave": [1, max(map(int, self.heard)), 4]}
        if comp == "talker" and self.voice.get("global.mode") == "audio":
            return {"codes": [1, SMALL, 4]}
        copied = self.voice.get("global.reference_audio")
        return {"voice": [1, int(copied), 4]} if comp == "copier" and copied else {}
    monkeypatch.setattr(bindings, "sound_inputs", sounds)
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda _root, prompt, *_a, **_k: len(prompt))
    monkeypatch.setattr(branch_door.module("prism", "request_config"), "request_batch", lambda *_a: (1, None))
    topology = {**decoding("vlm", "lm", components=("eye", "ear", "talker", "copier"), vlm=TOWERS,
                           speech={"components": {"talker": "talker", "speaker_encoder": "copier"}}), "connections": []}

    class Server:
        config = branch_door.names("prism", "", "InputConfig")[0](
            batch_size=1, seq_len=ROWS, decode_tokens=7, flow=bindings(topology, tmp_path, "org/m"))

        def asks(self, rows=ROWS, **params):
            params[request_plan.READ] = (request_plan.flow_of(params, topology, tmp_path, "org/m"), rows)
            again = request_plan.input_config_of(params, self.config, DEFAULTS, topology, tmp_path, True)
            self.said = request_plan.said_beyond(again, self.config, topology) if again is not None else ""
            self.config = again or self.config
            return again is not None
    return Server()


def _turn(*parts):
    return {"role": "user", "content": [{"type": kind, "path": str(of)} if kind != "text" else {"type": kind, "text": of}
                                        for kind, of in parts]}


THREE_TURNS = [_turn(("text", "a")), {"role": "assistant", "content": "b"}, _turn(("text", "c"))]
IMAGE, LARGER = [_turn(("image", SMALL), ("text", "a"))], [_turn(("image", LARGE), ("text", "a"))]
SOUND, VIDEO = [_turn(("audio", SMALL))], [_turn(("video", SMALL))]
LONG = 3 * ROWS                                       # a conversation no plan in force holds: planned for its own request


def _planned_for(server, messages, **more):
    assert server.asks(rows=LONG, messages=messages, **more), "the plan in force is the one of this request"
    assert server.config.flow.messages == messages


def test_a_text_after_an_image_keeps_the_plan_of_the_image(server):
    _planned_for(server, IMAGE)
    assert not server.asks(messages=THREE_TURNS)
    assert not server.asks(messages=IMAGE), "and the image after it"


def test_an_image_after_a_text_is_planned_though_its_tower_was_built_larger(server):
    _planned_for(server, THREE_TURNS)
    assert server.asks(messages=IMAGE)
    assert server.said == f"; eye seq_len {SMALL} (planned 0)"


def test_a_larger_image_is_planned_and_a_smaller_one_is_not(server):
    _planned_for(server, IMAGE)
    assert server.asks(messages=LARGER)
    assert server.said == f"; eye seq_len {LARGE} (planned {SMALL})"
    assert not server.asks(messages=IMAGE)


def test_the_plan_of_the_load_holds_every_component_of_a_first_request(server):
    assert not server.asks(messages=THREE_TURNS)
    assert not server.asks(messages=IMAGE)
    assert not server.asks(messages=SOUND)
    assert server.asks(messages=[_turn(("image", RECORDED + 1))]), "more than it was built at"


@pytest.mark.parametrize("messages,beside", [(VIDEO, {}), (None, {"image_path": str(SMALL)}), (None, {"video_path": str(SMALL)})])
def test_an_image_or_a_video_loads_the_tower_wherever_the_request_gives_it(server, messages, beside):
    _planned_for(server, THREE_TURNS)
    assert server.asks(messages=messages, prompt="a", **beside)
    assert not server.asks(messages=THREE_TURNS)


@pytest.mark.parametrize("messages,beside", [(SOUND, {}), (None, {"audio_path": str(SMALL)})])
def test_a_sound_is_compared_on_the_tower_that_hears(server, messages, beside):
    _planned_for(server, IMAGE)
    assert server.asks(messages=messages, prompt="a", **beside)
    assert server.said == f"; ear seq_len {SMALL} (planned 0)"
    assert not server.asks(messages=THREE_TURNS)


def test_a_voice_to_copy_loads_what_copies_it(server):
    _planned_for(server, THREE_TURNS, mode="audio")
    assert server.asks(messages=THREE_TURNS, mode="audio", reference_audio=str(SMALL))
    assert server.said == f"; copier seq_len {SMALL} (planned 0)"
    assert not server.asks(messages=THREE_TURNS, mode="audio")


def test_an_answer_said_aloud_after_a_written_one_is_planned(server):
    _planned_for(server, THREE_TURNS, mode="text")
    assert not server.asks(messages=THREE_TURNS), "a request that does not say its mode asks for no voice"
    assert server.asks(messages=THREE_TURNS, mode="audio")
    assert server.said == f"; talker seq_len {SMALL} (planned 0)"
    assert not server.asks(messages=THREE_TURNS, mode="text"), "a written answer loads nothing that speaks"
