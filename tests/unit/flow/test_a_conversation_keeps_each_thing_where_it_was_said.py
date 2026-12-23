"""A question about several images, videos and sounds, and a conversation that holds some, from the options of a request to
the turns its model reads (`core/runtime/request_options`, `core/flow/conversation`): each part stays where it was said, one
of each keeps the prompt it always had, and what a model neither sees nor hears is refused by its name."""
import json
import logging

import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.commands.run import settle_request
from neurobrix.core.flow import conversation
from neurobrix.core.flow.conversation import ConversationRefused
from neurobrix.core.flow.placed_prompt import _in_one_turn, a_users_turn
from neurobrix.core.runtime.request_options import MissingInput, refuse_a_missing_input, settle
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import LLM, _container, _diffusion
from tests.unit.vlm_container import block_of

TEMPLATE = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"


def _sees(root, creator="qwen3_vl", ears=None, order=("image", "audio", "text"), family="vlm", eyes="vision"):
    flow = {"type": "vlm", "vlm": {"vision_component": eyes, "audio_component": ears, "prompt_order": list(order)}}
    return _container(root, family, flow, defaults={"prompt_template": None}, template=TEMPLATE, processor=block_of(creator))


def _hears(root, order=("audio", "text")):
    return _container(root, "audio_llm", {"type": "audio_llm", "prompt_order": list(order)}, template=TEMPLATE,
                      defaults={"conversation": {"temperature": 0.2}})


def _part(sense, path):
    return {"type": sense, "path": path}


SAY = {"type": "text", "text": "say"}


@pytest.mark.parametrize("asked,content", [
    ({"input_image": ["a.png", "b.png"]}, [_part("image", "a.png"), _part("image", "b.png"), SAY]),
    ({"input_video": ["a.mp4", "b.mp4"]}, [_part("video", "a.mp4"), _part("video", "b.mp4"), SAY]),
    ({"audio": ["a.wav", "b.wav"], "input_image": "c.png"},
     [_part("image", "c.png"), _part("audio", "a.wav"), _part("audio", "b.wav"), SAY]),
])
def test_several_of_a_sense_are_one_turn_in_the_order_the_creator_asks_for(tmp_path, asked, content):
    settled = settle(_sees(tmp_path, ears="ear"), {"prompt": "say", "system": "be brief", **asked})
    assert settled.runs_as["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": content}]
    assert {name: value for name, value in settled.runs_as.items() if name != "messages"} == dict.fromkeys(["prompt", "system", *asked])
    assert settled.unread == () and settled.said is None


def test_one_of_each_keeps_the_prompt_it_always_had(tmp_path):
    model = _sees(tmp_path)
    assert settle(model, {"prompt": "say", "input_image": "a.png"}).runs_as == {}
    assert settle(model, {"prompt": "say", "input_image": ["a.png"]}).runs_as == {"input_image": "a.png"}
    assert settle(model, {"prompt": "say", "image_path": ["a.png"]}).runs_as == {"image_path": "a.png"}


def test_sounds_with_nothing_said_about_them_hold_no_empty_text(tmp_path):
    model = _hears(tmp_path)
    assert settle(model, {"audio": ["a.wav", "b.wav"]}).runs_as["messages"] == [
        {"role": "user", "content": [_part("audio", "a.wav"), _part("audio", "b.wav")]}]
    refuse_a_missing_input(model, {"messages": [{"role": "user", "content": [_part("audio", "a.wav")]}]}, "text")


def test_a_model_that_reads_one_image_takes_the_first_and_says_so(tmp_path):
    model = _diffusion(tmp_path, components=("vae_encoder",))
    settled = settle(model, {"prompt": "a cat", "input_image": ["a.png", "b.png"]})
    assert settled.runs_as == {"input_image": "a.png"}
    assert settled.said == "some-image reads one at a time: the first --input-image is read, the others are ignored"


def test_the_turns_a_request_states_replace_what_stands_beside_them(tmp_path):
    turns = [{"role": "user", "content": [_part("image", "a.png"), SAY]}, {"role": "assistant", "content": "a cat"},
             {"role": "user", "content": "sure?"}]
    settled = settle(_sees(tmp_path), {"messages": turns, "prompt": "x", "input_image": "b.png"})
    assert settled.runs_as == {"prompt": None, "input_image": None, "messages": turns}
    assert settled.said == "--messages states the whole conversation: --prompt, --input-image beside it are ignored"
    assert settle(_sees(tmp_path), {"messages": turns, "prompt": "x"}).said.endswith("--prompt beside it is ignored")
    assert settle(_sees(tmp_path), {"messages": turns, "prompt": None}).said is None


def test_a_conversation_is_no_option_of_a_model_that_sees_and_hears_nothing(tmp_path):
    settled = settle(_container(tmp_path, "llm", LLM, template=TEMPLATE), {"messages": [{"role": "user", "content": "x"}], "prompt": "x"})
    assert settled.unread == ("messages",) and settled.runs_as == {}


@pytest.mark.parametrize("sense,path", [("audio", "a.wav"), ("video", "a.mp4"), ("image", "a.png")])
def test_a_sense_the_model_has_not_is_refused_by_its_name(tmp_path, sense, path):
    turns = [{"role": "user", "content": [_part(sense, path), SAY]}]
    without = _hears(tmp_path) if sense != "audio" else _sees(tmp_path)
    with pytest.raises(ConversationRefused, match=f"reads no {sense}, and a message holds one"):
        settle(without, {"messages": turns})
    has = _sees(tmp_path / "all", "qwen3_omni", ears="ear")
    assert settle(has, {"messages": turns}).runs_as["messages"] == turns


def test_an_image_model_has_no_use_for_it_and_a_mode_that_draws_does_not_read_it(tmp_path):
    turns = [{"role": "user", "content": "x"}]
    both = _sees(tmp_path, family="multimodal")
    assert settle(both, {"messages": turns, "mode": "text"}).unread == ()
    assert "messages" in settle(both, {"messages": turns, "prompt": "a cat", "mode": "image"}).unread


@pytest.mark.parametrize("flag,held", [("--input-image", "a.png"), ("--input-video", "a.mp4"), ("--audio", "a.wav")])
@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("mode", [None, "text", "audio"])
def test_what_is_shown_or_played_says_the_mode_however_often_the_request_is_settled(tmp_path, flag, held, times, mode):
    """`run` settles a request before any work, then plans it: the second reading finds the same mode in the turns."""
    asked = [flag, held] * times + (["--mode", mode] if mode else [])
    args = create_parser().parse_args(["run", "--model", "m", "--hardware", "h", "--prompt", "say", *asked])
    model = _sees(tmp_path, ears="ear", family="multimodal")
    assert [settle_request(args, model) for _ in range(3)] == [mode or "text"] * 3
    assert len(conversation.media_of(args.messages or [])) == (0 if times == 1 else 2)


@pytest.mark.parametrize("sense,path", [("image", "a.png"), ("video", "a.mp4"), ("audio", "a.wav"), (None, None)])
def test_a_conversation_of_words_alone_does_not_say_its_mode(tmp_path, sense, path):
    turns = [{"role": "user", "content": [_part(sense, path), SAY] if sense else "say"}]
    (tmp_path / "talk.json").write_text(json.dumps(turns))
    model = _sees(tmp_path, ears="ear", family="multimodal")
    for messages in (turns, str(tmp_path / "talk.json")):
        if sense:
            assert settle(model, {"messages": messages}).mode == "text"
        else:
            with pytest.raises(RuntimeError, match="--mode is required"):
                settle(model, {"messages": messages})


def test_a_file_holds_the_conversation_and_its_paths_start_at_its_folder(tmp_path):
    turns = [{"role": "user", "content": [_part("image", "in/a.png"), _part("image", "/abs/b.png"), SAY]}]
    for held in (turns, {"messages": turns}):
        (tmp_path / "talk.json").write_text(json.dumps(held))
        got = conversation.stated(str(tmp_path / "talk.json"))
        assert [part.get("path") for part in got[0]["content"]] == [str(tmp_path / "in/a.png"), "/abs/b.png", None]
    assert conversation.stated(turns) == turns
    for text, why in (("{", "talk.json"), ("[]", "one at least"), ('{"turns": []}', "one at least")):
        (tmp_path / "talk.json").write_text(text)
        with pytest.raises(ConversationRefused, match=why):
            conversation.stated(str(tmp_path / "talk.json"))
    with pytest.raises(ConversationRefused, match="none.json"):
        conversation.stated(str(tmp_path / "none.json"))


@pytest.mark.parametrize("turns,why", [
    ("x", "one at least"), ([], "one at least"), (["x"], r"messages\[0\] needs a role"), ([{"role": "bot", "content": "x"}], "needs a role"),
    ([{"role": "user", "content": 3}], r"messages\[0\].content is a text or a list"),
    ([{"role": "user", "content": [{"type": "image"}]}], r"messages\[0\].content holds"),
    ([{"role": "user", "content": [{"type": "smell", "path": "x"}]}], "content holds"),
    ([{"role": "user", "content": [{"type": "text", "text": 3}]}], "content holds"),
    ([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "nothing to answer"),
])
def test_what_is_no_conversation_is_refused_by_the_place_it_stands_at(turns, why):
    with pytest.raises(ConversationRefused, match=why):
        conversation.checked(turns)


def test_a_turn_keeps_its_calls_their_results_and_no_key_of_its_own():
    call = [{"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}}]
    turns = [{"role": "user", "content": "x", "color": "red"}, {"role": "assistant", "content": None, "tool_calls": call, "name": None},
             {"role": "tool", "content": "3", "tool_call_id": "a"}]
    assert conversation.checked(turns) == [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": call},
                                           {"role": "tool", "content": "3", "tool_call_id": "a"}]


def test_a_request_without_a_text_a_sound_or_a_conversation_is_refused(tmp_path):
    with pytest.raises(MissingInput, match="pass --audio, a sound, or --prompt, a text"):
        refuse_a_missing_input(_hears(tmp_path), {}, "text")
    refuse_a_missing_input(_hears(tmp_path), {"messages": [{"role": "user", "content": "x"}]}, "text")


def test_a_container_that_writes_one_turn_moves_no_part_and_keeps_no_history(tmp_path):
    write = lambda *turns: _in_one_turn("U: {modality}\n{text}\nA:", conversation.checked(list(turns)), ["<1>", "<2>"], {})   # noqa: E731
    image = _part("image", "a.png")
    assert write({"role": "user", "content": [image, image, SAY]}) == "U: <1><2>\nsay\nA:"
    for refused, why in (([{"role": "user", "content": [SAY, image]}], "a part is never moved"),
                         ([{"role": "user", "content": "x"}, {"role": "user", "content": "y"}], "keeps no history")):
        with pytest.raises(ConversationRefused, match=why):
            write(*refused)


def test_the_order_of_a_turn_is_the_container_s(tmp_path):
    model = _sees(tmp_path, order=("text", "image"))
    turns = a_users_turn(model.topology, model.defaults, {"global.prompt": "say"}, [_part("image", "a"), _part("image", "b")])
    assert [part["type"] for part in turns[0]["content"]] == ["text", "image", "image"]


def test_the_command_line_repeats_an_image_and_reads_a_conversation(tmp_path, caplog):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_run_conditioning_inputs, settle_request
    parse = create_parser().parse_args
    args = parse(["run", "--model", "m", "--hardware", "h", "--prompt", "say", "--input-image", "a.png", "--input-image", "b.png"])
    assert args.input_image == ["a.png", "b.png"]
    model = _sees(tmp_path)
    settle_request(args, model)
    assert (args.prompt, args.input_image) == (None, None) and len(args.messages[0]["content"]) == 3
    settle_request(args, model)                                                        # a request settled comes out the same
    inputs = {}
    _attach_run_conditioning_inputs(args, inputs)
    assert inputs["global.messages"] == args.messages and "global.prompt" not in inputs
    (tmp_path / "talk.json").write_text(json.dumps([{"role": "user", "content": "hi"}]))
    with caplog.at_level(logging.INFO):
        args = parse(["run", "--model", "m", "--hardware", "h", "--messages", str(tmp_path / "talk.json")])
        settle_request(args, model)
    assert args.messages == [{"role": "user", "content": "hi"}]
    assert parse(["run", "--model", "m", "--hardware", "h", "--prompt", "x", "--input-image", "a.png"]).input_image == "a.png"


def test_a_plan_is_a_session_s_only_for_a_request_that_states_nothing_to_read(tmp_path):
    """A conversation, or a sound with nothing said about it, is counted: it is not planned at the model's whole window."""
    from types import SimpleNamespace
    from neurobrix.cli.commands.run import model_context
    decodes = {"type": "audio_llm", "generation": {"lm_component": "lm", "head_component": None}, "prompt_order": ["audio", "text"]}
    (tmp_path / "runtime").mkdir(exist_ok=True)
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"lm_config": {"max_position_embeddings": 4096}}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"lm": {}}, "flow": decodes}))
    context = lambda **asked: model_context(tmp_path, ["lm"], SimpleNamespace(**asked))   # noqa: E731
    assert context()["tokens"] == context(prompt="", messages=None)["tokens"] == 4096
    for asked in ({"prompt": "x"}, {"turns": "t.json"}, {"messages": [{"role": "user", "content": "x"}]}, {"audio": "a.wav"}):
        assert context(**asked) is None, asked
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"lm": {}}, "flow": {**decodes, "type": "autoregressive_generation"}}))
    assert context(audio="a.wav")["tokens"] == 4096, "a sound this model does not count"


HEARD, SOUND_TURN = _part("audio", "a.wav"), {"role": "user", "content": [_part("audio", "a.wav")]}


@pytest.mark.parametrize("asked,alone", [
    ({"global.messages": [SOUND_TURN]}, True), ({"global.messages": [{"role": "user", "content": [HEARD, {"type": "text", "text": " "}]}]}, True),
    ({"global.messages": [{"role": "user", "content": [HEARD, SAY]}]}, False), ({"global.messages": [SOUND_TURN], "global.tools": ["f"]}, False), ({"global.audio_path": "a.wav", "global.tools": ["f"]}, False),
    ({"global.messages": [SOUND_TURN, {"role": "user", "content": "x"}]}, False), ({"global.messages": [{"role": "system", "content": "x"}, SOUND_TURN]}, False),
    ({"global.messages": [{"role": "user", "content": [HEARD, HEARD]}]}, False), ({"global.messages": [{"role": "user", "content": "x"}]}, False)])
def test_a_sound_alone_is_one_sound_with_nothing_beside_it(asked, alone):
    assert conversation.is_a_sound_alone(asked) is alone


def test_a_system_message_is_its_texts_and_holds_no_medium():
    said = lambda *parts: conversation.system_text({"global.messages": [{"role": "system", "content": list(parts)}, SOUND_TURN]})   # noqa: E731
    assert said({"type": "text", "text": "be "}, {"type": "text", "text": "brief"}) == "be brief"
    with pytest.raises(ConversationRefused, match="its media go in a user's"):
        said(SAY, HEARD)


def test_a_model_that_only_transcribes_hears_a_conversation_of_one_sound(tmp_path):
    """Its container has no chat template: a sound given in a turn is a sound given."""
    model = _container(tmp_path, "audio_llm", {"type": "audio_llm"})
    refuse_a_missing_input(model, {"messages": [SOUND_TURN]}, "text")
    with pytest.raises(MissingInput, match="answers about a sound only"):
        refuse_a_missing_input(model, {"messages": [{"role": "user", "content": "x"}]}, "text")


def test_what_a_request_asks_is_said_of_everything_its_turns_show(monkeypatch, tmp_path):
    from neurobrix.core.module.vision import input_processor, visual
    monkeypatch.setattr(visual, "read_visual", lambda root, sense, path, detail=None, beside_a_video=False: (path, detail, beside_a_video))
    shown = input_processor.conversation_visuals({"flow": {"type": "vlm", "vlm": {"image_variable": "global.seen"}}}, tmp_path, [
        {"role": "user", "content": [_part("video", "a.mp4"), _part("image", "b.png")]}], {"fps": 4.0})
    assert shown == {"global.seen": (("a.mp4", {"fps": 4.0}, True), ("b.png", {"fps": 4.0}, True))}
