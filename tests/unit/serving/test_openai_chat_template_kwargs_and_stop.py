"""Tests for OpenAI API `chat_template_kwargs`, `stop` (streaming & non-streaming), and `reasoning_effort`."""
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
    notes = []
    assert routes._parse_chat_template_kwargs({"chat_template_kwargs": {"enable_thinking": False}}, tpl_without, notes_out=notes) == {}
    assert any("enable_thinking" in n and "ignored" in n for n in notes)


def test_parse_stop_validation():
    assert routes._parse_stop({}) == []
    assert routes._parse_stop({"stop": "."}) == ["."]
    assert routes._parse_stop({"stop": [".", "\n"]}) == [".", "\n"]
    with pytest.raises(errors.ApiError):
        routes._parse_stop({"stop": ""})
    with pytest.raises(errors.ApiError):
        routes._parse_stop({"stop": ["a", "b", "c", "d", "e"]})


def test_reasoning_effort_reaches_a_template_that_reads_it_and_is_said_of_another():
    routes._check_keys({"model": "x", "messages": [], "reasoning_effort": "high"}, routes._CHAT_KEYS, "/v1/chat/completions")
    reads, notes = "{{ reasoning_effort|default('xhigh') }}", []
    assert routes._parse_chat_template_kwargs({"reasoning_effort": "low"}, reads, notes_out=notes) == {"reasoning_effort": "low"} and not notes
    assert routes._parse_chat_template_kwargs({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}, reads) == {"reasoning_effort": "low"}
    assert routes._parse_chat_template_kwargs({"reasoning_effort": "low"}, "{{ messages }}", notes_out=notes) == {}
    assert notes == ["reasoning_effort is not read by this model's chat template: ignored"]
    for body in ({"reasoning_effort": 3}, {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "xhigh"}}):
        with pytest.raises(errors.ApiError) as exc:
            routes._parse_chat_template_kwargs(body, reads)
        assert (exc.value.status, exc.value.param) == (400, "reasoning_effort")
    with pytest.raises(errors.ApiError, match="a completion has none"):
        routes._check_keys({"model": "x", "prompt": "x", "reasoning_effort": "high"}, routes._COMPLETION_KEYS, "/v1/completions")


# ── Review Finding Regression Gates (B2, M1) ────────────────────────────────────────

def test_m1_chat_template_kwargs_denies_reserved_names_and_oversized_values():
    """M1: reserved template names (messages, tools, bos_token, add_generation_prompt) -> 400."""
    tpl = "{% for m in messages %}{{ bos_token }}{{ tools }}{{ add_generation_prompt }}{{ enable_thinking }}{% endfor %}"
    for bad_key in ("messages", "tools", "bos_token", "eos_token", "add_generation_prompt"):
        with pytest.raises(errors.ApiError) as exc:
            routes._parse_chat_template_kwargs({"chat_template_kwargs": {bad_key: True}}, tpl)
        assert exc.value.status == 400, f"Reserved key {bad_key!r} must raise 400, got {exc.value.status}"

    # Oversized / unserializable values -> 400
    with pytest.raises(errors.ApiError) as exc:
        routes._parse_chat_template_kwargs({"chat_template_kwargs": {"enable_thinking": "x" * 8192}}, tpl)
    assert exc.value.status == 400


def test_b2_completions_nonstream_and_stream_honor_stop():
    """B2: /v1/completions must enforce `stop` in both non-streaming and streaming modes."""
    class _FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            vocab = {1: "alpha ", 2: "beta", 3: " STOP", 4: " tail"}
            return "".join(vocab.get(i, "") for i in ids)

    class _FakeEngine:
        model_name = "demo-llm"
        family = "llm"
        tokenizer = _FakeTok()
        pkg = type("P", (), {"family": "llm", "manifest": {"family": "llm", "modes": ["agent", "chat", "text"]}, "topology": {}})()
        def capabilities(self):
            return {"family": "llm", "modes": ["agent", "chat", "text"], "strict": False, "required": [], "refusals": {}}

    class _FakeOp:
        def __init__(self):
            import threading
            self.op_id = "op1"
            self.stop_event = threading.Event()

    class _FakeOps:
        def open(self, *_a, **_kw):
            return _FakeOp()
        def snapshot(self, _op):
            return {"state": "done"}

    class _FakeDaemon:
        def __init__(self):
            self._engine = _FakeEngine()
            self._ops = _FakeOps()
        def served_name(self):
            return "demo-llm"
        def slow_plan_consent_pending(self):
            return None
        def slow_plan_label(self):
            return None
        def grant_slow_consent(self, asked):
            return True
        def _call_engine(self, _m, _p):
            return {"text": "alpha beta STOP tail", "token_ids": [1, 2, 3, 4]}
        def run_operation(self, op, work, deliver=None, *, prefix_key=None):
            if deliver is not None:
                for step, tid in enumerate((1, 2, 3, 4)):
                    if op.stop_event.is_set():
                        break
                    deliver(step, step + 1, tid, step == 3)
            return ("done", work())

    class _FakeDoor:
        settings = {"http_max_queued": 4}
        def __init__(self):
            self.daemon = _FakeDaemon()
        def watch(self, *_a, **_kw):
            pass

    class _FakeSSE:
        def __init__(self):
            self.started = False
            self.events = []
        def guard(self, fn, *a):
            fn(*a)
        def send(self, payload):
            self.started = True
            self.events.append(payload)
        def done(self):
            pass

    class _FakeHandler:
        op_id = "op1"
        accept_slow = False
        def __init__(self):
            self.sse = _FakeSSE()
        def requested_op_id(self):
            return None
        def start_sse(self):
            return self.sse

    door = _FakeDoor()
    # Non-streaming
    resp = routes.completions(door, _FakeHandler(), {"model": "demo-llm", "prompt": "hi", "stop": " STOP"})
    assert resp["choices"][0]["text"] == "alpha beta", f"B2 non-stream leaked stop: {resp}"
    assert resp["choices"][0]["finish_reason"] == "stop"

    # Streaming
    h = _FakeHandler()
    routes.completions(door, h, {"model": "demo-llm", "prompt": "hi", "stop": " STOP", "stream": True})
    streamed = "".join(ev["choices"][0]["text"] for ev in h.sse.events if ev.get("choices"))
    assert streamed == "alpha beta", f"B2 stream leaked stop: {streamed!r}"
def test_parse_chat_template_kwargs_rejects_string_literals_comments_and_jinja_builtins():
    tpl = '{# hidden_comment #}{{ "literal_word" }}{% if enable_thinking %}<think>{% endif %}'
    assert routes._parse_chat_template_kwargs(
        {"chat_template_kwargs": {"enable_thinking": True}}, tpl
    ) == {"enable_thinking": True}

    for non_var in ("literal_word", "hidden_comment"):
        notes = []
        assert routes._parse_chat_template_kwargs({"chat_template_kwargs": {non_var: True}}, tpl, notes_out=notes) == {}
        assert any(non_var in n and "ignored" in n for n in notes)

    for builtin in ("loop", "pad_token", "raise_exception"):
        with pytest.raises(errors.ApiError) as exc:
            routes._parse_chat_template_kwargs({"chat_template_kwargs": {builtin: "x"}}, tpl)
        assert exc.value.status == 400
        assert exc.value.param == "chat_template_kwargs"


def test_a_broken_template_is_named_not_reported_as_an_undeclared_key():
    # CodeRabbit on PR #39: a template that cannot be parsed declares nothing, and the request naming a key it uses
    # was answered "this model's chat template does not declare 'enable_thinking'" - the server's broken template
    # hidden behind a client error. Validation now names the template; discovery still lists the model with [].
    from neurobrix.core.module.tokenizer.chat_template import TemplateNotAnalysable, declared_kwargs
    broken = "{% if enable_thinking %}<think>"
    assert declared_kwargs(broken) == []
    with pytest.raises(TemplateNotAnalysable):
        declared_kwargs(broken, strict=True)
    with pytest.raises(errors.ApiError) as raised:
        routes._parse_chat_template_kwargs({"chat_template_kwargs": {"enable_thinking": False}}, broken)
    assert raised.value.status == 500
    assert "cannot be analysed" in raised.value.message and "does not declare" not in raised.value.message
