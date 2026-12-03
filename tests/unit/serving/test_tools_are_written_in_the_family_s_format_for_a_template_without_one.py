"""A chat template that declares no tool-call format (DeepSeek-Coder-V2-Lite-Instruct's writes plain "User: ...
Assistant:", with no tools variable and no tool role) is handed no `tools`: the engine writes the request's tools into
the system message in the format the model's family declares (config/families/llm.yml tools.declared_format), its text
read from that config, its call markers the declared dialect's parser's own. A template that declares a format still
writes its tools itself, as before."""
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
    parser = JsonToolCallParser()
    return (_declared()["system"].replace("{tools}", json.dumps(TOOLS[0]))
            .replace("{open}", parser.start_marker).replace("{close}", parser.end_marker))


def test_the_family_declares_a_dialect_and_its_text_for_a_template_without_a_format():
    parser = select_parser(_NO_FORMAT, "llm")
    assert parser.format_name == _declared()["dialect"] and parser.declared_system == _declared()["system"]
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
    assert select_parser(_WITH_FORMAT, "llm").declared_system is None
    engine = _engine(_WITH_FORMAT)
    asked = [{"role": "user", "content": "weather?"}]
    engine._rendered(asked, TOOLS)
    (messages, kw), = engine._executor.modules["tokenizer"].seen
    assert messages == asked and kw["tools"] == TOOLS
