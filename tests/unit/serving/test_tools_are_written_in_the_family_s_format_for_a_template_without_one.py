"""A chat template that declares no tool-call format (DeepSeek-Coder-V2-Lite-Instruct's writes plain "User: ...
Assistant:", with no tools variable and no tool role) is handed no `tools`, no tool calls and no tool role: the engine
writes the request's tools into the system message, a past call as the call text the model was asked to emit and a
tool's result as a user turn, in the format the model's family declares (config/families/llm.yml
tools.declared_format), the texts read from that config, the call markers the declared dialect's parser's own. A
template that declares a format still writes its tools and its history itself, as before."""
from __future__ import annotations

import json
from types import SimpleNamespace

from neurobrix.core.config import get_family_config
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.tool_calls.parsers import JsonToolCallParser, select_parser

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
_NO_FORMAT = "{% for m in messages %}{{ m.content }}{% endfor %}"
_WITH_FORMAT = "{% for t in tools %}{{ t }}{% endfor %} <tool_call> </tool_call>"


class _Tokenizer:
    def __init__(self, template):
        self.template, self.seen = template, []

    def chat_template_text(self):
        return self.template

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
        self.seen.append((messages, kw))
        return [1, 2, 3]


def _engine(template):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._family = "llm"
    engine._executor = SimpleNamespace(modules={"tokenizer": _Tokenizer(template)})
    return engine


def _declared():
    return get_family_config("llm")["tools"]["declared_format"]


def _expected_system():
    reply = _declared()["reply"]
    return _filled("system", tools=json.dumps(TOOLS[0]), reply=reply["name"], reply_argument=reply["argument"])


def test_the_family_declares_a_dialect_and_its_text_for_a_template_without_a_format():
    parser = select_parser(_NO_FORMAT, "llm")
    assert parser.format_name == _declared()["dialect"] and all(parser.declared[k] == _declared()[k] for k in ("system", "call", "result", "reply"))
    assert select_parser(_NO_FORMAT) is None          # without a family: the template's own declaration only


def test_the_tools_are_written_into_a_new_system_message_from_the_config():
    engine = _engine(_NO_FORMAT)
    engine._rendered([{"role": "user", "content": "weather?"}], TOOLS)
    (messages, kw), = engine._executor.modules["tokenizer"].seen
    assert "tools" not in kw                            # the template has no tools variable to write them with
    assert messages == [{"role": "system", "content": _expected_system()}, {"role": "user", "content": "weather?"}]


def test_the_tools_follow_a_system_message_the_request_already_carries():
    engine = _engine(_NO_FORMAT)
    engine._rendered([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather?"}], TOOLS)
    (messages, _), = engine._executor.modules["tokenizer"].seen
    assert messages[0] == {"role": "system", "content": "Be brief.\n\n" + _expected_system()}
    assert messages[1:] == [{"role": "user", "content": "weather?"}]


def test_a_template_with_its_own_format_still_writes_the_tools_itself():
    assert select_parser(_WITH_FORMAT, "llm").declared is None
    engine = _engine(_WITH_FORMAT)
    asked = [{"role": "user", "content": "weather?"}]
    engine._rendered(asked, TOOLS)
    (messages, kw), = engine._executor.modules["tokenizer"].seen
    assert messages == asked and kw["tools"] == TOOLS


#: an agent's second turn: the user's question, the assistant's call (no prose), the tool's result
_HISTORY = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]


def _filled(key, **values):
    parser, text = JsonToolCallParser(), _declared()[key]
    for k, v in {"open": parser.start_marker, "close": parser.end_marker, **values}.items():
        text = text.replace("{" + k + "}", v)
    return text


def test_a_past_call_and_its_result_are_written_in_the_declared_format():
    """The template has no tool-call slot and no tool role: the assistant's call is written as the call text the model
    was asked to emit (its parser reads it back as that call), the result as a user turn worded from the config."""
    from neurobrix.serving.tool_calls.parsers import ToolCall
    for tools in (TOOLS, None):                  # tool_choice none sends no tools: the history is still written
        engine = _engine(_NO_FORMAT)
        engine._rendered(_HISTORY, tools)
        (messages, kw), = engine._executor.modules["tokenizer"].seen
        assert "tools" not in kw
        turns = messages[1:] if tools else messages
        call_text = _filled("call", name=json.dumps("get_weather"), arguments=json.dumps({"city": "Paris"}))
        assert turns == [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": call_text},
                         {"role": "user", "content": _filled("result", name="get_weather", content="sunny")}]
        assert JsonToolCallParser().parse(call_text).calls == [ToolCall("get_weather", {"city": "Paris"})]


def test_the_reply_form_is_a_tool_from_the_config_and_reads_back_as_an_answer_not_a_call():
    from neurobrix.serving.tool_calls.parsers import ToolCall
    reply, parser = _declared()["reply"], select_parser(_NO_FORMAT, "llm")
    assert parser.reply_tool()["function"]["name"] == reply["name"]
    assert parser.reply_tool()["function"]["parameters"]["required"] == [reply["argument"]]
    assert parser.reply_text(ToolCall(reply["name"], {reply["argument"]: "It is sunny."})) == "It is sunny."
    assert parser.reply_text(ToolCall("get_weather", {"city": "Paris"})) is None
    assert select_parser(_WITH_FORMAT, "llm").reply_text(ToolCall(reply["name"], {reply["argument"]: "x"})) is None


def test_a_history_on_a_template_with_its_own_format_is_handed_to_it_unchanged():
    engine = _engine(_WITH_FORMAT)
    engine._rendered(_HISTORY, TOOLS)
    (messages, kw), = engine._executor.modules["tokenizer"].seen
    assert messages == _HISTORY and kw["tools"] == TOOLS


def test_two_past_calls_are_written_apart_as_the_envelope_separates_them_and_read_back_as_two():
    """The text between two calls is the dialect's own (`call_separator`, the one its grammar envelope writes), read
    back by its parser as the two calls."""
    from neurobrix.serving.tool_calls.parsers import ToolCall
    two = [{"role": "user", "content": "weather?"},
           {"role": "assistant", "content": "", "tool_calls": [
               {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
               {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]}]
    parser = select_parser(_NO_FORMAT, "llm")
    text = parser.with_declared_tools(two, None)[1]["content"]
    calls = [_filled("call", name=json.dumps("get_weather"), arguments=json.dumps({"city": c})) for c in ("Paris", "Rome")]
    assert text == parser.call_separator.join(calls)
    assert parser.parse(text).calls == [ToolCall("get_weather", {"city": "Paris"}), ToolCall("get_weather", {"city": "Rome"})]


def test_the_envelope_separates_calls_with_the_dialect_s_own_separator():
    """The dialect's separator follows each call as its optional tail (#3666), never a separator of the repetition."""
    from neurobrix.serving.tool_calls.envelope import envelope
    parser = select_parser(_NO_FORMAT, "llm")
    d = envelope(parser, TOOLS, lambda text: list(text.encode()))
    assert "sep" not in d and d["repeat"]["seq"][-1] == {"repeat": {"lit": parser.call_separator}, "min": 0, "max": 1}
