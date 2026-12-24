"""tool_choice auto (the default with tools): a turn that opened a block of the template's tool-call dialect which does
not parse (a small model wrote `{"function": "read", ...}` where its format names the call with `name`), and made no
call, is decoded ONCE more with the call forced by the grammar (tool_choice required, the same request otherwise). The
raw block is never the answer, streamed or not; a second turn is never asked again.

What this test does if the code is wrong: the raw block comes back as the answer (no retry), the retry is not forced by
the grammar, the stream leaks the block before the retry, or a turn that parsed (or a forced one) is decoded twice -
red, naming it.
"""
import json

import pytest

from neurobrix.serving.openai_api import constraint_policy as policy
from neurobrix.serving.openai_api import errors, routes
from neurobrix.serving.openai_api.turn import Turn, TurnReader
from neurobrix.serving.tool_calls.parsers import JsonListToolCallParser
from tests.unit.serving.test_the_openai_door_answers_in_openai_shapes import (  # noqa: F401
    FakeEngine, PieceTokenizer, _post, _sse, make)

TEMPLATE = "... respond with <|tool_call|> followed by a JSON list of tools used ..."
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
UNPARSED = '[{"function": "read", "arguments": {"path": "calc.py"}}]'
PARSED = '[{"name": "read", "arguments": {"path": "calc.py"}}]'
PIECES = ["<|end|>", "<tool_call>", UNPARSED, PARSED, "Let me read it. "]


class RetriedEngine(FakeEngine):
    """Writes the unparsed block without a grammar, the well-formed call under one."""

    def __init__(self, first):
        super().__init__(pieces=PIECES, special=[0], answer=first, template=TEMPLATE)
        self.first = list(first)

    def complete_turn(self, messages, tools=None, **kw):
        self.answer = [1, 3] if kw.get("grammar") is not None else self.first
        return super().complete_turn(messages, tools, **kw)


def _recorded(monkeypatch):
    from neurobrix.core.state import constraint
    seen = []
    monkeypatch.setattr(constraint, "compile_description", lambda text: seen.append(json.loads(text)) or object())
    return seen


def _completes(engine):
    return [c for c in engine.calls if c[0] == "complete"]


def test_the_policy_retries_only_an_unconstrained_turn_with_an_unparsed_block_and_no_call():
    parser = JsonListToolCallParser()
    assert policy.an_unparsed_call_is_retried(False, TOOLS, parser)
    assert not policy.an_unparsed_call_is_retried(True, TOOLS, parser)       # a forced / declared-format turn
    assert not policy.an_unparsed_call_is_retried(False, None, parser)       # no tools
    assert not policy.an_unparsed_call_is_retried(False, TOOLS, None)        # tool_choice none
    unparsed = Turn(content="<tool_call>" + UNPARSED, malformed=["<tool_call>" + UNPARSED])
    want = policy.retry_an_unparsed_call(unparsed, TOOLS, parser, None)
    assert want is not None and want.schema is None
    assert want.call.parser is parser and want.call.tools == TOOLS and want.call.named is None
    assert want.call.parallel and not want.call.answers                      # required: a call, never an answer
    assert policy.retry_an_unparsed_call(unparsed, TOOLS, parser, False).call.parallel is False
    called = Turn(calls=[object()], malformed=["<tool_call>x"])
    assert policy.retry_an_unparsed_call(called, TOOLS, parser, None) is None
    assert policy.retry_an_unparsed_call(Turn(content="It is 5."), TOOLS, parser, None) is None


def test_the_reader_holds_an_unparsed_block_back_until_released():
    tok = PieceTokenizer(PIECES, special=[0])
    for hold in (True, False):
        reader = TurnReader(tok, parser=JsonListToolCallParser(), hold_unparsed=hold)
        deltas = [d for t in (4, 1, 2) for d in reader.push(t)] + reader.finish()
        said = "".join(d.text for d in deltas if d.channel == "content")
        assert reader.turn.content == "Let me read it. <tool_call>" + UNPARSED
        assert reader.turn.malformed and not reader.turn.calls
        if hold:
            assert said == "Let me read it. ", said
            assert "".join(d.text for d in reader.release_held()) == "<tool_call>" + UNPARSED
            assert reader.release_held() == []
        else:
            assert said == reader.turn.content


def test_a_non_streamed_unparsed_block_is_decoded_once_more_as_a_forced_call(make, monkeypatch):
    seen = _recorded(monkeypatch)
    eng = RetriedEngine([1, 2])
    _, base = make(eng)
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "read calc.py"}], "tools": TOOLS})
    assert status == 200, body
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls", choice
    assert choice["message"]["content"] is None, choice
    (call,) = choice["message"]["tool_calls"]
    assert call["function"]["name"] == "read" and json.loads(call["function"]["arguments"]) == {"path": "calc.py"}
    first, second = _completes(eng)
    assert first[3].get("grammar") is None and second[3].get("grammar") is not None
    assert first[1] == second[1] and first[2] == second[2]                   # the same turn, asked once more
    assert len(seen) == 1                                                    # the forced call's envelope, compiled once


def test_a_streamed_unparsed_block_never_reaches_the_client_and_the_retry_streams_the_call(make, monkeypatch):
    _recorded(monkeypatch)
    eng = RetriedEngine([4, 1, 2])
    _, base = make(eng)
    chunks = _sse(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "read calc.py"}], "tools": TOOLS,
        "stream": True})
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    said = "".join(d.get("content") or "" for d in deltas)
    assert "<tool_call>" not in said and "function" not in said, said
    calls = [tc for d in deltas for tc in d.get("tool_calls") or []]
    assert [c["function"]["name"] for c in calls] == ["read"], deltas
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert len(_completes(eng)) == 2


def test_a_parsed_call_or_a_plain_answer_is_decoded_once(make, monkeypatch):
    seen = _recorded(monkeypatch)
    for first in ([1, 3], [4]):
        eng = RetriedEngine(first)
        _, base = make(eng)
        status, body, _ = _post(base + "/v1/chat/completions", {
            "model": "fake-model", "messages": [{"role": "user", "content": "read calc.py"}], "tools": TOOLS})
        assert status == 200, body
        assert len(_completes(eng)) == 1 and _completes(eng)[0][3].get("grammar") is None
    assert seen == []


def test_the_second_decode_reads_the_template_as_the_first_did(make, monkeypatch):
    _recorded(monkeypatch)
    eng = RetriedEngine([1, 2])
    eng.template = "{% if enable_thinking %}{% endif %}" + TEMPLATE
    _, base = make(eng)
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": [{"role": "user", "content": "read calc.py"}],
                                                            "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})
    assert status == 200, body
    assert [c[3].get("chat_template_kwargs") for c in _completes(eng)] == [{"enable_thinking": False}] * 2


def test_a_choice_that_names_no_function_is_refused(make):
    for choice in ({"type": "function"}, {"type": "function", "function": {}}, {"type": "function", "function": {"name": 3}},
                   {"type": "tool", "function": {"name": "read"}}, {"function": {"name": "read"}}):
        with pytest.raises(errors.ApiError, match="tool_choice names a function"):
            routes._tools_and_choice({"tools": TOOLS, "tool_choice": choice})
    assert routes._tools_and_choice({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "read"}}})[2] == "read"
