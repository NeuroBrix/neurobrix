"""Tests for OpenAI API `chat_template_kwargs`, `stop` (streaming & non-streaming), and `reasoning_effort` refusal."""
from __future__ import annotations

import pytest

from neurobrix.serving.openai_api import errors, routes
from neurobrix.serving.openai_api.stop_buffer import StopBuffer


def test_stop_buffer_streaming_holds_partial_and_stops_cleanly():
    buf = StopBuffer(["\nEND", "."])
    emitted = []
    for tok in ["Hello", " world", ".", " Should not appear"]:
        out, hit = buf.push(tok)
        if out:
            emitted.append(out)
        if hit:
            break
    assert "".join(emitted) == "Hello world"
    assert buf.stopped is True
    assert buf.matched == "."


def test_stop_buffer_multi_token_sequence_never_leaks():
    buf = StopBuffer(["\nEND"])
    emitted = []
    for tok in ["Alpha", "\n", "EN", "D", " tail"]:
        out, hit = buf.push(tok)
        if out:
            emitted.append(out)
        if hit:
            break
    assert "".join(emitted) == "Alpha"
    assert buf.stopped is True
    assert buf.matched == "\nEND"


def test_stop_buffer_flushes_tail_when_no_stop_matched():
    buf = StopBuffer(["\nEND"])
    emitted = []
    for tok in ["Hello", " world", "\nE"]:
        out, hit = buf.push(tok)
        assert not hit
        if out:
            emitted.append(out)
    emitted.append(buf.flush())
    assert "".join(emitted) == "Hello world\nE"
    assert buf.stopped is False


def test_parse_chat_template_kwargs_accepts_declared_and_refuses_undeclared():
    tpl_with = "{% if enable_thinking %}<think>{% endif %}"
    assert routes._parse_chat_template_kwargs({"chat_template_kwargs": {"enable_thinking": False}}, tpl_with) == {
        "enable_thinking": False
    }

    tpl_without = "{% for m in messages %}{{ m.content }}{% endfor %}"
    with pytest.raises(errors.ApiError) as exc:
        routes._parse_chat_template_kwargs({"chat_template_kwargs": {"enable_thinking": False}}, tpl_without)
    assert exc.value.status == 400
    assert exc.value.param == "chat_template_kwargs"
    assert "enable_thinking" in exc.value.message


def test_parse_stop_validation():
    assert routes._parse_stop({}) == []
    assert routes._parse_stop({"stop": "."}) == ["."]
    assert routes._parse_stop({"stop": [".", "\n"]}) == [".", "\n"]
    with pytest.raises(errors.ApiError):
        routes._parse_stop({"stop": ""})
    with pytest.raises(errors.ApiError):
        routes._parse_stop({"stop": ["a", "b", "c", "d", "e"]})


def test_reasoning_effort_remains_refused_by_name():
    with pytest.raises(errors.ApiError) as exc:
        routes._check_keys({"model": "x", "messages": [], "reasoning_effort": "high"}, routes._CHAT_KEYS, "/v1/chat/completions")
    assert exc.value.status == 400
    assert exc.value.param == "reasoning_effort"
