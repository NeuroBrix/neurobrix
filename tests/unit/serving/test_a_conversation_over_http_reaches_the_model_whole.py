"""A conversation with images and sounds over HTTP: a real daemon and its real door, and the engine's own reading of the
request (`InferenceEngine.generate_steps`), over a container the test writes. What the model runs is recorded in place of
its weights: every message and every part in the order the caller wrote them, the functions it may call, and the grammar a
forced call follows."""
import base64
import re
import threading
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.conversation import MESSAGES
from neurobrix.serving.engine import InferenceEngine
from tests.unit.flow.test_a_video_is_heard_with_its_own_sound import BY_SECOND, _model, films  # noqa: F401
from tests.unit.flow.test_a_conversation_keeps_each_thing_where_it_was_said import _hears, _sees
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import _container, _engine
from tests.unit.serving.test_the_openai_door_answers_in_openai_shapes import (  # noqa: F401
    FakeEngine, _get, _post, _sse, make, pytestmark)
from tests.unit.tokenizer_facts import facts
from tests.unit.vlm_container import block_of

WRITES_CALLS = "{% for m in messages %}{{ m.content }}{% endfor %}[TOOL_CALLS]["
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


class Reads(FakeEngine):
    """The daemon's engine, `generate` read by the real one up to what its executor is handed."""

    def __init__(self, root, model, template="", **kw):
        super().__init__(family=model.family, template=template, **kw)
        self.package = SimpleNamespace(cache_path=root, defaults=model.defaults, topology=model.topology,
                                       manifest={"model_name": model.name, "family": model.family})
        self.reader, self.runs, self.held = _engine(root, model), [], threading.Event()
        self.reader._is_loaded, self.reader._executor = True, SimpleNamespace(
            modules={"tokenizer": self.tokenizer}, pkg=SimpleNamespace(defaults={"chat_mode": True}))
        self.reader.max_context = None
        self.reader._plan_for = lambda asked: None
        self.reader._release_cold_request = lambda: None
        self.reader._execute_steps = self._execute

    def _execute(self, inputs, constraint=None):
        media = [open(part["path"], "rb").read() for turn in inputs.get(MESSAGES, ()) if isinstance(turn["content"], list)
                 for part in turn["content"] if part["type"] != "text"]
        self.runs.append(({k: v for k, v in inputs.items() if k != "global.image"}, media, constraint))
        ids = self._decode(inputs.get("global.max_tokens"))
        return {"global.output_tokens": ids}
        yield

    def generate(self, prompt="", **kw):
        self.reader._execute_steps = self._execute
        return InferenceEngine.generate(self.reader, prompt, **kw)


@pytest.fixture(autouse=True)
def _on_the_host(monkeypatch):
    from neurobrix.core.module.vision import visual
    from neurobrix.serving import engine
    monkeypatch.setattr(engine, "device_sync", lambda device: None)
    monkeypatch.setattr(visual, "read_visual", lambda root, sense, path, *_: (sense, open(path, "rb").read()))


def _shown(root, **kw):
    """A model that sees, whose container names the variable its images are read from."""
    model = _sees(root, **kw)
    model.topology["flow"]["vlm"]["image_variable"] = "global.image"
    return model


def _image(data):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def _sound(data):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": "wav"}}


def _video(data, part="video_url"):
    return {"type": part, part: {"url": "data:video/mp4;base64," + base64.b64encode(data).decode()}}


def _text(text):
    return {"type": "text", "text": text}


def _asked(url, messages, **more):
    return _post(f"{url}/v1/chat/completions", {"model": "fake-model", "messages": messages, **more})


def test_every_message_and_every_part_keeps_its_place(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    srv, url = make(engine)
    status, body, _ = _asked(url, [
        {"role": "developer", "content": "be brief"}, {"role": "user", "content": [_text("this"), _image(b"one"), _text("or"), _image(b"two")]},
        {"role": "assistant", "content": "one"}, {"role": "user", "content": [_sound(b"three"), _text("and this?")]}])
    assert status == 200 and body["choices"][0]["message"]["content"] == "Hello world."
    (inputs, media, _grammar), = engine.runs
    turns = inputs[MESSAGES]
    assert [turn["role"] for turn in turns] == ["system", "user", "assistant", "user"]
    assert [[part["type"] for part in turn["content"]] if isinstance(turn["content"], list) else turn["content"] for turn in turns] == [
        "be brief", ["text", "image", "text", "image"], "one", ["audio", "text"]]
    assert media == [b"one", b"two", b"three"] and "global.prompt" not in inputs and "global.system" not in inputs
    assert not list(srv._door.spool_root.iterdir()), "the media leave with their request"


def test_the_images_of_the_turns_are_read_in_order(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path))
    seen = []
    keep = engine._execute
    engine._execute = lambda inputs, **kw: seen.append(inputs["global.image"]) or keep(inputs, **kw)
    _srv, url = make(engine)
    assert _asked(url, [{"role": "user", "content": [_image(b"one"), _image(b"two"), _text("which?")]}])[0] == 200
    assert _asked(url, [{"role": "user", "content": [_image(b"one"), _text("a")]}, {"role": "assistant", "content": "b"},
                        {"role": "user", "content": [_image(b"two"), _text("which?")]}])[0] == 200
    assert seen == [(("image", b"one"), ("image", b"two"))] * 2, "two images that stand at one place of two messages are two files"


def test_one_question_with_one_of_each_is_the_request_it_always_was(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _hears(tmp_path))
    _srv, url = make(engine)
    for content, prompt in (([_sound(b"x"), _text("why?")], "why?"), ([_sound(b"x")], None), ("why?", "why?")):
        assert _asked(url, [{"role": "system", "content": [_text("be "), _text("brief")]}, {"role": "user", "content": content}])[0] == 200
        inputs = engine.runs.pop()[0]
        assert MESSAGES not in inputs and inputs.get("global.prompt") == prompt and inputs["global.system"] == "be brief"
        assert ("global.audio_path" in inputs) is (content != "why?")


def test_the_videos_of_a_turn_reach_the_model_beside_its_image_at_the_rate_asked(make, tmp_path, monkeypatch):   # noqa: F811
    from neurobrix.core.module.vision import visual
    seen = []
    monkeypatch.setattr(visual, "read_visual", lambda root, sense, path, detail=None, beside_a_video=False: seen.append((sense, open(path, "rb").read(), detail)))
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [
        _video(b"one"), _text("then"), _image(b"two"), _video(b"three", "input_video"), _sound(b"four")]}], fps=1.5)
    assert status == 200, body
    (inputs, media, _grammar), = engine.runs
    assert [part["type"] for part in inputs[MESSAGES][0]["content"]] == ["video", "text", "image", "video", "audio"]
    assert media == [b"one", b"two", b"three", b"four"]
    assert seen == [("video", b"one", {"fps": 1.5}), ("image", b"two", {"fps": 1.5}), ("video", b"three", {"fps": 1.5})]
    assert not list(srv._door.spool_root.iterdir())


@pytest.mark.parametrize("part,param", [
    ({"type": "video_url", "video_url": {"url": "https://example.org/a.mp4"}}, "video_url"), ({"type": "input_video", "input_video": 3}, "input_video"),
    ({"type": "video_url", "video_url": {"url": "data:video/mp4,plain"}}, "video_url"), ({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,&"}}, "video_url"),
    ({"type": "image_url", "image_url": "https://example.org/a.png"}, "image_url"), ({"type": "input_audio", "input_audio": "x"}, "input_audio")])
def test_a_medium_the_server_cannot_read_is_a_400_naming_its_part(make, tmp_path, part, param):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [part]}])
    assert status == 400 and not engine.runs and body["error"]["param"] == param, body


@pytest.mark.parametrize("rate", [0, -1, "2"])
def test_a_rate_that_is_none_is_a_400(make, tmp_path, rate):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [_video(b"one")]}], fps=rate)
    assert (status, body["error"]["param"]) == (400, "fps") and not engine.runs


def _reads_as(monkeypatch, read):
    from neurobrix.core.module.vision import input_processor, visual
    for place in (visual, input_processor):
        monkeypatch.setattr(place, "read_visual", read)


def test_a_request_is_read_and_planned_as_finely_as_it_asks(make, tmp_path, monkeypatch):   # noqa: F811
    seen, planned = [], []
    _reads_as(monkeypatch, lambda root, sense, path, detail=None, beside_a_video=False: seen.append((sense, detail)))
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    engine.reader._plan_for = lambda asked: planned.append(dict(asked))
    _srv, url = make(engine)
    asked = {"image_max_pixels": 90000, "sampled_frames": 6, "image_tokens": 70, "frame_sampling": "sequence"}
    kept = {"image_max_pixels": 90000, "sampled_frames": 6}
    status, body, headers = _asked(url, [{"role": "user", "content": [_video(b"one"), _image(b"two"), _text("what?")]}], **asked)
    assert status == 200, body
    assert seen == [("video", kept), ("image", kept)]
    (one,) = planned
    assert {name: one[name] for name in asked if name in one} == kept and one["messages"][0]["content"][2]["text"] == "what?"
    assert _asked(url, [{"role": "user", "content": [_image(b"two"), _text("what?")]}], image_max_pixels=90000)[0] == 200
    assert seen[2:] == [("image", {"image_max_pixels": 90000})] and planned[1]["prompt"] == "what?"


@pytest.mark.parametrize("name,value", [("sampled_frames", 0), ("sampled_frames", 1.5), ("image_tokens", "70"), ("frame_sampling", 3), ("max_slices", -1), ("video_max_pixels", True), ("video_sound", 1), ("video_sound", "yes"), ("stack_frames", 0)])
def test_a_detail_that_is_no_value_of_its_kind_is_a_400_naming_it(make, tmp_path, name, value):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path, ears="ear", creator="qwen3_omni"))
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [_video(b"one")]}], **{name: value})
    assert (status, body["error"]["param"]) == (400, name) and not engine.runs


def test_a_detail_the_model_cannot_follow_is_the_request_s_fault(make, tmp_path, monkeypatch):   # noqa: F811
    from neurobrix.core.module.vision.visual_detail import with_detail
    from neurobrix.core.module.vision.visual_facts import visual_facts
    _reads_as(monkeypatch, lambda root, sense, path, detail=None, beside_a_video=False: with_detail(visual_facts(root, sense), sense, detail))
    engine = Reads(tmp_path, _shown(tmp_path, creator="gemma"))
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [_image(b"two"), _text("what?")]}], image_tokens=71)
    assert status == 400 and "70, 140, 280, 560, 1120" in body["error"]["message"] and body["error"]["code"] == "refused_input", body


def test_a_text_written_before_the_sound_stays_before_it(make, tmp_path):   # noqa: F811
    """The model's creator writes the sound first; the caller wrote its question first, and is read as written."""
    engine = Reads(tmp_path, _hears(tmp_path))
    _srv, url = make(engine)
    assert _asked(url, [{"role": "user", "content": [_text("why?"), _sound(b"x")]}])[0] == 200
    assert [part["type"] for part in engine.runs[0][0][MESSAGES][0]["content"]] == ["text", "audio"]


def test_two_texts_around_a_sound_are_not_joined(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _hears(tmp_path))
    _srv, url = make(engine)
    assert _asked(url, [{"role": "user", "content": [_text("a"), _sound(b"x"), _text("b")]}])[0] == 200
    assert [part["type"] for part in engine.runs[0][0][MESSAGES][0]["content"]] == ["text", "audio", "text"]


@pytest.mark.parametrize("messages,param", [
    ([{"role": "user", "content": [_image(b"x"), _image(b"y")]}], "messages"),
    ([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "messages"),
    ([], "messages"), ([{"role": "bot", "content": "x"}], "messages"),
    ([{"role": "user", "content": [{"type": "video_url"}]}], "video_url"), ([{"role": "user", "content": [{"type": "smell"}]}], None),
])
def test_what_the_model_cannot_be_asked_is_a_400_and_runs_nothing(make, tmp_path, messages, param):   # noqa: F811
    engine = Reads(tmp_path, _hears(tmp_path))
    srv, url = make(engine)
    status, body, _ = _asked(url, messages)
    assert status == 400 and not engine.runs and (param is None or body["error"]["param"] == param), body
    assert not srv._door.spool_root.exists() or not list(srv._door.spool_root.iterdir())


def test_a_refusal_of_the_model_s_own_template_is_a_400_in_its_words(make, tmp_path):   # noqa: F811
    from neurobrix.core.flow.conversation import ConversationRefused
    engine = Reads(tmp_path, _hears(tmp_path))

    def refuses(prompt, asked, inputs):
        raise ConversationRefused("System messages are not yet allowed when audio is present")
    engine.reader._check_generate_context = refuses
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "system", "content": "x"}, {"role": "user", "content": [_sound(b"x")]}])
    assert (status, body["error"]["code"]) == (400, "invalid_conversation") and "not yet allowed" in body["error"]["message"]


def test_what_a_request_tells_the_template_reaches_it_and_the_rest_is_said(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _hears(tmp_path), template="{% if tone %}{{ tone }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}")
    _srv, url = make(engine)
    status, _body, headers = _asked(url, [{"role": "user", "content": [_sound(b"x")]}], chat_template_kwargs={"tone": "dry", "colour": 1})
    assert status == 200 and engine.runs[0][0]["global.chat_template_kwargs"] == {"tone": "dry"}
    assert "'colour' is not read by this model's chat template" in headers["X-NeuroBrix-Note"]


@pytest.mark.parametrize("stream", [False, True])
def test_two_conversations_at_once_each_see_their_own_image(make, tmp_path, stream):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path))
    _srv, url = make(engine)
    said = lambda name: [{"role": "user", "content": [_image(name), _image(name), _text(name.decode())]}]   # noqa: E731
    ask = (lambda turns: _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "stream": True, "messages": turns})) if stream else (
        lambda turns: _asked(url, turns))
    threads = [threading.Thread(target=ask, args=(said(name),)) for name in (b"one", b"two", b"six")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    got = {inputs[MESSAGES][0]["content"][2]["text"]: media for inputs, media, _ in engine.runs}
    assert got == {name.decode(): [name, name] for name in (b"one", b"two", b"six")}


# ---- functions called from the voice ---------------------------------------------------------------------------------

CALL = '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]'


def _calls(root, **kw):
    pieces = ["[TOOL_CALLS]", CALL[len("[TOOL_CALLS]"):], "</s>"]
    return Reads(root, _hears(root), template=WRITES_CALLS, pieces=pieces, special=(0, 2), answer=(0, 1, 2), **kw)


def test_a_function_is_called_from_the_voice_and_its_result_goes_back(make, tmp_path):   # noqa: F811
    engine = _calls(tmp_path)
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [_sound(b"x")]}], tools=WEATHER)
    choice = body["choices"][0]
    call, = choice["message"]["tool_calls"]
    assert status == 200 and choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'} and re.fullmatch("[a-zA-Z0-9]{9}", call["id"])
    assert engine.runs[0][0]["global.tools"] == WEATHER and engine.runs[0][2] is None
    status, body, _ = _asked(url, [{"role": "user", "content": [_sound(b"x")]}, choice["message"],
                                   {"role": "tool", "tool_call_id": call["id"], "content": "22"}], tools=WEATHER, tool_choice="none")
    turns = engine.runs[1][0][MESSAGES]
    assert turns[1]["tool_calls"] == [{"id": call["id"], "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]
    assert turns[2] == {"role": "tool", "content": "22", "tool_call_id": call["id"]}
    assert "tool_calls" not in body["choices"][0]["message"], "tool_choice none reads no call"


def test_a_call_that_does_not_parse_is_decoded_once_more_forced(make, tmp_path):   # noqa: F811
    """What the agent door does for a language model: the raw block is never the answer, streamed or not."""
    pytest.importorskip("nbxgrammar")
    broken = '[{"name": "get_weather", "arguments": {"city": "Par'
    for streamed in (False, True):
        engine = _calls(tmp_path / str(streamed))
        engine.tokenizer.pieces.append(broken)
        answers = [(0, 3), (0, 1, 2)]
        engine.reader._constraint_of = lambda grammar: grammar
        ran = engine._execute

        def one_of(inputs, constraint=None, ran=ran, answers=answers, engine=engine):
            engine.answer = answers.pop(0)
            return (yield from ran(inputs, constraint))
        engine._execute = one_of
        _srv, url = make(engine)
        asked = {"tools": WEATHER, "messages": [{"role": "user", "content": [_sound(b"x")]}]}
        if streamed:
            sent = [ch for e in _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "stream": True, **asked}) if isinstance(e, dict)
                    for ch in e["choices"]]
            calls, said = [c for ch in sent for c in ch["delta"].get("tool_calls", ())], "".join(ch["delta"].get("content") or "" for ch in sent)
            assert sent[-1]["finish_reason"] == "tool_calls"
        else:
            choice, = _asked(url, asked.pop("messages"), **asked)[1]["choices"]
            calls, said = choice["message"]["tool_calls"], choice["message"]["content"] or ""
        assert [c["function"]["name"] for c in calls] == ["get_weather"] and said == ""
        assert [constraint is not None for _, _, constraint in engine.runs] == [False, True] and engine.runs[0][0] == engine.runs[1][0]


def test_a_first_call_its_bound_cut_is_not_asked_again(make, tmp_path):   # noqa: F811
    """What was received is given, and why it stops: another decode would be cut at the same place."""
    engine = _calls(tmp_path)
    engine.tokenizer.pieces.append('[{"name": "get_wea')
    engine.answer = (0, 3, 1, 2)
    _srv, url = make(engine)
    asked = {"tools": WEATHER, "max_tokens": 2, "messages": [{"role": "user", "content": [_sound(b"x")]}]}
    sent = [ch for e in _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "stream": True, **asked}) if isinstance(e, dict) for ch in e["choices"]]
    choice, = _asked(url, asked.pop("messages"), **asked)[1]["choices"]
    assert choice["finish_reason"] == sent[-1]["finish_reason"] == "length" and len(engine.runs) == 2
    assert choice["message"]["content"] == "".join(ch["delta"].get("content") or "" for ch in sent) == '[TOOL_CALLS][{"name": "get_wea'
    assert "tool_calls" not in choice["message"]


def test_a_turn_its_bound_cut_inside_a_call_says_so(make, tmp_path):   # noqa: F811
    tagged = '{% for m in messages %}{{ m.content }}{% endfor %}<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    engine = Reads(tmp_path, _hears(tmp_path), template=tagged, special=(3,), answer=(0, 1, 2, 0, 1, 2, 3), pieces=[
        "<tool_call>", '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n', "</tool_call>", "</s>"])
    _srv, url = make(engine)
    for bound, reason, calls in ((3, "tool_calls", 1), (5, "length", 1), (9, "tool_calls", 2)):
        status, body, _ = _asked(url, [{"role": "user", "content": [_sound(b"x")]}], tools=WEATHER, max_tokens=bound)
        assert status == 200, body
        choice, = body["choices"]
        assert (choice["finish_reason"], len(choice["message"]["tool_calls"])) == (reason, calls), bound


@pytest.mark.parametrize("opened", (False, True))
def test_a_conversation_is_answered_with_its_reasoning_apart(tmp_path, opened):
    """The same reply whether the template opened the reasoning or the model did, and one cut before it ends."""
    template = "{% for m in messages %}{{ m.content }}{% endfor %}<think></think>" + ("<think>" if opened else "")
    model = _container(tmp_path, "vlm", {"type": "vlm", "vlm": {"vision_component": "vision", "audio_component": None, "prompt_order": ["image", "text"]}},
                       defaults={"prompt_template": None}, template=template, processor=block_of("qwen3_vl"))
    engine = Reads(tmp_path, model, template=template, pieces=["<think>", "I think", "</think>", "yes"], answer=((1, 2, 3) if opened else (0, 1, 2, 3)), opening="<think>" if opened else "")
    engine.tokenizer.facts = facts(chat_template=template)
    asked = {"messages": [{"role": "user", "content": "why?"}]}
    said = engine.generate(**asked)
    assert (said["content"], said["reasoning_content"], said["tokens"]) == ("yes", "I think", len(engine.answer))
    cut = engine.generate(**asked, max_tokens=len(engine.answer) - 2)
    assert (cut["content"], cut["reasoning_content"], cut["max_tokens"]) == ("", "I think", len(engine.answer) - 2)
    assert "content" not in engine.generate("why?"), "a prompt alone is no conversation to keep"


def test_a_streamed_call_has_the_same_form(make, tmp_path):   # noqa: F811
    engine = _calls(tmp_path)
    _srv, url = make(engine)
    events = _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "stream": True, "tools": WEATHER,
                                                    "messages": [{"role": "user", "content": [_sound(b"x")]}]})
    calls = [c for e in events if isinstance(e, dict) for ch in e["choices"] for c in ch["delta"].get("tool_calls", ())]
    assert [c["function"]["name"] for c in calls] == ["get_weather"] and re.fullmatch("[a-zA-Z0-9]{9}", calls[0]["id"])


def test_a_forced_call_follows_a_grammar(make, tmp_path):   # noqa: F811
    pytest.importorskip("nbxgrammar")
    engine = _calls(tmp_path)
    given = []
    engine.reader._constraint_of = lambda grammar: given.append(grammar) or grammar
    _srv, url = make(engine)
    for choice in ("required", {"type": "function", "function": {"name": "get_weather"}}):
        assert _asked(url, [{"role": "user", "content": [_sound(b"x")]}], tools=WEATHER, tool_choice=choice)[0] == 200
        assert given[-1] is not None and engine.runs[-1][2] is given[-1]
    assert _get(f"{url}/v1/models")[1]["data"][0]["tool_choice"] == ["auto", "none", "required"]


def test_tools_need_a_template_that_writes_calls_whatever_the_model_reads(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path / "a", _hears(tmp_path / "a"))
    _srv, url = make(engine)
    asked = [{"role": "user", "content": "x"}]
    status, body, _ = _asked(url, asked, tools=WEATHER)
    assert status == 409 and "declares no tool-call format" in body["error"]["message"] and not engine.runs
    assert _get(f"{url}/v1/models")[1]["data"][0]["tool_choice"] == []
    sees = Reads(tmp_path / "b", _sees(tmp_path / "b"), template=WRITES_CALLS)
    _srv, url = make(sees)
    assert _asked(url, asked, tools=WEATHER)[0] == 200 and sees.runs[0][0]["global.tools"] == WEATHER
    assert _get(f"{url}/v1/models")[1]["data"][0]["tool_choice"] == ["auto", "none", "required"]


def test_an_image_in_a_system_message_is_not_dropped(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _shown(tmp_path))
    _srv, url = make(engine)
    assert _asked(url, [{"role": "system", "content": [_text("as"), _image(b"one")]}, {"role": "user", "content": "why?"}])[0] == 200
    (inputs, media, _), = engine.runs
    assert media == [b"one"] and [turn["role"] for turn in inputs[MESSAGES]] == ["system", "user"]


def test_a_request_that_asks_for_no_reasoning_is_heard(make, tmp_path):   # noqa: F811
    reads = "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"
    model = _container(tmp_path, "vlm", {"type": "vlm", "vlm": {"vision_component": "vision", "audio_component": None, "prompt_order": ["image", "text"]}},
                       defaults={"prompt_template": None}, template=reads, processor=block_of("qwen3_vl"))
    engine = Reads(tmp_path, model, template=reads)
    _srv, url = make(engine)
    assert _asked(url, [{"role": "user", "content": "why?"}], enable_thinking=False)[0] == 200
    assert engine.runs[0][0]["global.enable_thinking"] is False


def test_a_sense_the_model_has_not_is_a_400_that_names_the_conversation(make, tmp_path):   # noqa: F811
    engine = Reads(tmp_path, _hears(tmp_path))
    _srv, url = make(engine)
    status, body, _ = _asked(url, [{"role": "user", "content": [_image(b"x"), _image(b"y")]}])
    assert (status, body["error"]["code"]) == (400, "invalid_conversation") and "reads no image" in body["error"]["message"]


def test_the_order_of_a_creator_is_kept_where_a_template_can_say_another(tmp_path):
    """A container without a chat template writes one form whatever the order; one with it can write the caller's."""
    from neurobrix.serving.openai_api.routes import _creators_order
    flow = {"type": "audio_llm", "prompt_order": ["audio", "text"]}
    for name, template, order in (("with", WRITES_CALLS, ["audio", "text"]), ("without", None, None)):
        model = _container(tmp_path / name, "audio_llm", flow, template=template)
        assert _creators_order(SimpleNamespace(topology=model.topology, cache_path=model.cache_path)) == order


def test_the_plan_is_told_the_conversation_the_request_became(tmp_path):
    engine, told = Reads(tmp_path, _shown(tmp_path)), []
    for name in ("a", "b"):
        (tmp_path / name).write_bytes(name.encode())
    engine.reader._plan_for = told.append
    engine.generate("which?", image_path=[str(tmp_path / "a"), str(tmp_path / "b")])
    assert [part["type"] for part in told[0]["messages"][0]["content"]] == ["image", "image", "text"] and told[0]["prompt"] is None
    assert "global.prompt" not in engine.runs[0][0], "the turns say it"


def test_the_media_of_a_request_are_read_once_for_its_length_and_its_plan(tmp_path, monkeypatch):
    from neurobrix.serving import request_plan
    engine = Reads(tmp_path, _hears(tmp_path)).reader
    engine._pkg.defaults = {"lm_config": {"max_position_embeddings": 64}, "max_tokens": 8}
    engine._plan = None
    flow = SimpleNamespace(prompt_rows=lambda inputs: 7)
    monkeypatch.setattr(request_plan, "flow_of", lambda *a: flow)
    asked = {"audio_path": "a.wav"}
    engine._check_generate_context(None, asked, {"global.audio_path": "a.wav"})
    assert asked[request_plan.READ] == (flow, 7)


def test_two_images_are_no_single_question_whatever_the_order():
    from neurobrix.serving.openai_api.routes import _one_question
    image = {"type": "image", "path": "a"}
    assert _one_question([{"role": "user", "content": [image, image]}]) is None
    assert _one_question([{"role": "user", "content": [image]}]) == {"prompt": "", "image_path": "a"}


def _of_a_load(graph):
    """The flow of a plan no request asked for: it says nothing of what it leaves unloaded."""
    return SimpleNamespace(graph=graph, messages=None, seen=[], heard=[], voice={})


def test_a_component_met_for_the_first_time_outgrows_the_plan(monkeypatch):
    """An axis only the request binds: the plan solved for a text alone priced none of it."""
    from neurobrix.serving import request_plan
    monkeypatch.setattr(request_plan._branch_door, "names", lambda *a: (lambda graph: SimpleNamespace(
        build_symbol_map=lambda asked, placement_floor: asked.axes),))
    asked = lambda **axes: SimpleNamespace(axes=axes, flow=_of_a_load(graph=lambda comp: comp))   # noqa: E731
    grows = lambda now, held: request_plan._outgrows(asked(**now), asked(**held), {"components": {"ear": {}}})   # noqa: E731
    assert grows({"time": 3}, {}) and grows({"time": 3}, {"time": 2}) and not grows({"time": 3}, {"time": 3, "other": 1})


def test_a_refused_request_names_the_component_axis_that_outgrew_the_plan(monkeypatch):
    """An image met by a plan solved for a text: its tower's axis is said, not the batch, which did not move."""
    from neurobrix.serving import request_plan
    monkeypatch.setattr(request_plan._branch_door, "names", lambda *a: (lambda graph: SimpleNamespace(
        build_symbol_map=lambda asked, placement_floor: asked.axes),))
    graph = {"symbolic_context": {"symbols": {"s1": {"name": "seq_len"}}}}
    asked = lambda **axes: SimpleNamespace(axes=axes, flow=_of_a_load(graph=lambda comp: graph))   # noqa: E731
    said = lambda now, held: request_plan.said_beyond(asked(**now), asked(**held), {"components": {"eye": {}}})   # noqa: E731
    assert said({"s1": 2304, "s2": 9}, {"s1": 135}) == "; eye seq_len 2304 (planned 135); eye s2 9 (planned 0)"
    assert said({"s1": 135}, {"s1": 135}) == ""

    # Graph without symbolic_context never raises KeyError
    bare = SimpleNamespace(axes={"s1": 512}, flow=_of_a_load(graph=lambda comp: {}))
    prev = SimpleNamespace(axes={"s1": 128}, flow=_of_a_load(graph=lambda comp: {}))
    assert request_plan.said_beyond(bare, prev, {"components": {"eye": {}}}) == "; eye s1 512 (planned 128)"

    # KV growth (grew_kv) names seq_len / decode_tokens even when asked.flow is planned.flow
    shared_flow = _of_a_load(graph=lambda comp: {})
    kv_planned = SimpleNamespace(seq_len=1024, decode_tokens=256, flow=shared_flow)
    kv_asked = SimpleNamespace(seq_len=4096, decode_tokens=1024, flow=shared_flow)
    assert request_plan.said_beyond(kv_asked, kv_planned, {"components": {"lm": {}}}) == (
        "; seq_len 4096 (planned 1024); decode_tokens 1024 (planned 256)"
    )


def test_a_video_is_heard_with_its_own_sound_over_http(make, films, tmp_path, monkeypatch):   # noqa: F811
    seen = []
    _reads_as(monkeypatch, lambda root, sense, path, detail=None, beside_a_video=False: seen.append((sense, detail)))
    model = _model(tmp_path, "minicpm", BY_SECOND)
    model.topology["flow"]["vlm"]["image_variable"] = "global.image"
    engine = Reads(tmp_path, model)
    _srv, url = make(engine)
    film = open(films.heard, "rb").read()
    for asked, heard in (({"video_sound": True, "stack_frames": 2}, [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5)]), ({"video_sound": False}, None)):
        status, body, _ = _asked(url, [{"role": "user", "content": [_video(film), _text("what?")]}], **asked)
        assert status == 200, body
        turns = engine.runs[-1][0].get(MESSAGES)
        assert (turns[0]["content"][0].get("heard") if turns else None) == heard
    assert seen[0] == ("video", {"stack_frames": 2, "video_sound": True}) and not (seen[1][1] or {})
    status, body, _ = _asked(url, [{"role": "user", "content": [_video(open(films.mute, "rb").read())]}], video_sound=True)
    assert status == 200 and engine.runs[-1][0][MESSAGES][0]["content"][0]["heard"] == []
