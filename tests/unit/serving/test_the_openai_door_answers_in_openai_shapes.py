"""The OpenAI-compatible HTTP door (serving/openai_api/): a real ServingDaemon, its real HTTP door on a loopback
port and its Unix socket, with fake engines per family (no model, no card). The family's REAL declaration
(config/families/*.yml) decides what each endpoint serves.

Injections (each RED, then GREEN; see the commit message):
  * the queue bound not checked (`max_queued` ignored in OperationTable.open) - the 429 test fails;
  * the API key not compared (`_authorized` always True) - the auth test fails;
  * an unread parameter accepted (`_check_keys` a no-op) - the refusal test fails;
  * the HTTP work run on the connection thread instead of the worker - the shared-worker test sees overlap.
"""
from __future__ import annotations

import base64
import json
import shutil
import socket
import tempfile
import threading
from types import SimpleNamespace
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from neurobrix import decode_progress, decode_stop
from neurobrix.serving import client as client_mod
from neurobrix.serving.client import DaemonClient
from neurobrix.serving.openai_api.door import HttpDoor, port_owner
from neurobrix.serving.server import ServingDaemon

pytestmark = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix-socket transport")

STEP_S = 0.02


class PieceTokenizer:
    def __init__(self, pieces, special=()):
        self.pieces = list(pieces)
        self.special = set(special)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids if not (skip_special_tokens and i in self.special))

    def encode(self, text, add_special_tokens=False):
        # a piece is one id, any other text one id per character past the pieces (a marker spelled in several)
        return [self.pieces.index(text)] if text in self.pieces else [len(self.pieces) + i for i in range(len(text))]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
        # a past reasoning written as Qwen3's templates write it: "<think>\n" + reasoning + "\n</think>\n\n" + answer
        text = "".join(f"<{m['role']}>" + (f"<think>\n{m['reasoning_content']}\n</think>\n\n" if m.get("reasoning_content")
                                          else "") + f"{m['content']}" for m in messages) + "<assistant>" + self.opening
        return list(range(len(text))) if tokenize else text

    opening = ""


def _package(family, cache_path, defaults):
    """The loaded container's members a request's options are read on."""
    flow = {"type": "vlm", "vlm": {"vision_component": "tower"}} if family == "vlm" else {
        "type": "iterative_process" if family in ("image", "video") else "autoregressive_generation"}
    return SimpleNamespace(cache_path=cache_path, defaults=defaults, topology={"flow": flow},
                           manifest={"model_name": "fake-model", "family": family})


class FakeEngine:
    model_name = "fake-model"

    def slow_plan_consent_pending(self):
        return None

    def one_name(self):
        """The served name as the engine binds it (InferenceEngine.one_name): the entry's one name (nbx/names.py)."""
        from neurobrix.core.paths import cache_dir
        from neurobrix.nbx.names import name_of
        return name_of(cache_dir(), self.model_name)

    def slow_plan_label(self):
        return None

    def grant_slow_consent(self, asked):
        return True

    def holds_decode_session(self):
        return True
    _warm_serving = True
    _session = None
    hardware_id = "none"
    mode = "compiled"

    def __init__(self, family="llm", pieces=("Hello", " world", "."), special=(), template="", answer=None,
                 opening="", step_s=STEP_S):
        self.family = family
        self.package = _package(family, "/nonexistent-container", {"voice": "af_heart", "voices": ["af_heart"]})
        self.tokenizer = PieceTokenizer(pieces, special)
        self.tokenizer.opening = opening
        self.template = template
        self.tokenizer.chat_template_text = lambda: self.template
        self.answer = list(answer if answer is not None else range(len(pieces)))
        self.step_s = step_s
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def _decode(self, max_tokens=None):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        ids = []
        try:
            for i, t in enumerate(self.answer[: max_tokens or len(self.answer)]):
                time.sleep(self.step_s)
                ids.append(t)
                done = len(ids) == len(self.answer)
                stop = not done and decode_stop.requested(len(ids))
                decode_progress.emit(i, len(ids), t, done or stop)
                if stop:
                    break
        finally:
            with self._lock:
                self.active -= 1
        return ids

    reach = 1 << 30                       # the positions a served session holds (InferenceEngine.session_reach)

    def session_reach(self):
        return self.reach, "the fake card"

    def _rendered_len(self, messages):
        return sum(len(str(m.get("content", ""))) for m in messages)

    def check_context(self, messages, tools=None, **kw):
        """InferenceEngine.check_context's contract: the note of a max_tokens trimmed to the context end, None when
        it fits; a prompt that alone fills the reach refused by name (prompt_length.decode_bound)."""
        from neurobrix.core.runtime.prompt_length import bound_note, decode_bound
        rendered, asked = self._rendered_len(messages), kw.get("max_tokens") or 64
        return bound_note(rendered, self.reach, "the fake card", asked, decode_bound(rendered, self.reach, "the fake card", asked))

    def complete_turn(self, messages, tools=None, **kw):
        from neurobrix.core.runtime.prompt_length import decode_bound
        self.calls.append(("complete", messages, tools, kw))
        bound = decode_bound(self._rendered_len(messages), self.reach, "the fake card", kw.get("max_tokens") or 64)
        ids = self._decode(bound)
        return {"text": self.tokenizer.decode(ids), "token_ids": ids, "prompt_tokens": 7, "cached_tokens": 4,
                "max_tokens": bound}

    def complete(self, messages, tools=None, **kw):
        return self.complete_turn(messages, tools, **kw)["text"]

    def generate(self, prompt="", **kw):
        self.calls.append(("generate", prompt, kw))
        for key in ("image_path", "audio_path"):
            if key in kw:
                assert Path(kw[key]).is_file(), f"{key} was not spooled"
                self.calls.append((key, Path(kw[key]).read_bytes()))
        if self.family in ("image", "tts"):
            return {"outputs": {"x": 1}}
        if self.family == "stt":
            return {"transcription": "the transcript"}
        ids = self._decode(kw.get("max_tokens"))
        return {"text": self.tokenizer.decode(ids), "tokens": len(ids)}

    def save_output(self, outputs, output_path, mode=None, orig_hw=None):
        data = b"\x89PNG fake" if output_path.endswith(".png") else b"RIFF fake wav"
        Path(output_path).write_bytes(data)
        return output_path

    def sync_devices(self):
        pass

    def get_status(self):
        return {"model": self.model_name, "loaded": True}

    def chat_template_text(self):
        return self.template

    def new_conversation(self):
        pass

    def unload(self):
        pass


SETTINGS = {"http_host": "127.0.0.1", "http_port": 1, "http_max_queued": 8, "http_max_body_mb": 4}


@pytest.fixture
def make(monkeypatch):
    made = []

    def _make(engine, api_key=None, settings=None):
        d = Path(tempfile.mkdtemp(prefix="nbxh"))
        path = d / "d.sock"
        srv = ServingDaemon("fake", "none", engine=engine, idle_timeout=60)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(path))
        sock.listen(srv._settings["listen_backlog"])
        door = HttpDoor(srv, host="127.0.0.1", port=0, api_key=api_key, settings=settings or SETTINGS)
        door.spool_root = d / "spool"
        srv._door = door
        door.open()
        t = threading.Thread(target=srv.serve, args=(sock,), daemon=True)
        t.start()
        monkeypatch.setattr(client_mod, "SOCKET_PATH", path)
        made.append((srv, t, d))
        return srv, f"http://127.0.0.1:{door.port}"

    yield _make
    for srv, t, d in made:
        srv._ops.stop_all("shutdown")
        srv._close_listener()
        t.join(10)
        srv._door.close()
        shutil.rmtree(d, ignore_errors=True)


def _post(url, body, headers=None, raw=False):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload)), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _sse(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        lines = [ln.decode() for ln in r.read().split(b"\n\n") if ln.strip()]
    assert lines[-1] == "data: [DONE]", lines[-1]
    return [json.loads(ln[len("data: "):]) for ln in lines[:-1]]


def _assert_error(status, body, want_status, param=None, code=None):
    assert status == want_status, (status, body)
    err = body["error"]
    assert set(err) == {"message", "type", "param", "code"} and err["message"]
    if param is not None:
        assert err["param"] == param, err
    if code is not None:
        assert err["code"] == code, err


def test_models_lists_the_one_model_and_an_unknown_one_is_named(make):
    _, base = make(FakeEngine())
    status, body = _get(base + "/v1/models")
    assert status == 200 and [m["id"] for m in body["data"]] == ["fake-model"]
    assert body["data"][0]["object"] == "model"
    _assert_error(*_get(base + "/v1/models/other"), 404, code="model_not_found")
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "other", "messages": [{"role": "user",
                                                                                          "content": "x"}]})
    _assert_error(status, body, 404, param="model", code="model_not_found")


def test_a_chat_completion_carries_the_answer_its_usage_and_the_op_id(make):
    srv, base = make(FakeEngine())
    status, body, headers = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
        "temperature": 0.5, "n": 1})
    assert status == 200, body
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello world."}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10,
                             "prompt_tokens_details": {"cached_tokens": 4}}     # held on the card or the host tier
    op_id = headers["X-NeuroBrix-Op-Id"]
    assert body["id"] == f"chatcmpl-{op_id}"
    _, messages, _, decode = srv._engine.calls[-1]
    assert messages == [{"role": "user", "content": "hi"}] and decode == {"temperature": 0.5, "max_tokens": 16,
                                                                         "chat_template_kwargs": None}


def test_tool_calls_are_parsed_server_side_from_the_template_s_dialect(make):
    pieces = ["<|end|>", "<|tool_call|>", '[{"name": "get_weather", "arguments": {"city": "Paris"}}]']
    engine = FakeEngine(pieces=pieces, special=[0, 1], answer=[1, 2, 0],
                        template="... respond with <|tool_call|> followed by a JSON list of tools used ...")
    _, base = make(engine)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "weather?"}], "tools": tools})
    assert status == 200, body
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    (call,) = choice["message"]["tool_calls"]
    assert call["type"] == "function" and call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    # the history a client sends back (arguments as a JSON string) reaches the template as an object
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "tools": tools, "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}]})
    assert status == 200, body
    sent = engine.calls[-1][1]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert sent[2] == {"role": "tool", "content": "sunny", "tool_call_id": call["id"]}


def test_a_template_without_a_tool_format_answers_a_forced_call_in_the_format_its_family_declares(make):
    """A chat template that declares no tool-call format (DeepSeek-Coder-V2-Lite-Instruct's writes plain "User: ...
    Assistant:") is served tools under a forced call: the decode follows the grammar envelope of the dialect its family
    declares (config/families/llm.yml tools.declared_format), and the reply is read back into an OpenAI tool_call.
    tool_choice none answers in prose, the tools not written. (tool_choice auto: the next test.)"""
    from tests.unit.grammar_engine import load
    load()
    pieces = ["<tool_call>", '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n', "</tool_call>"]
    eng = FakeEngine(pieces=pieces, template="{% for m in messages %}{{ m.content }}{% endfor %}")
    _, base = make(eng)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    msg = [{"role": "user", "content": "weather in Paris?"}]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                            "tool_choice": "required"})
    assert status == 200, body
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None, choice
    (call,) = choice["message"]["tool_calls"]
    assert call["type"] == "function" and call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    _, _, sent_tools, kw = [c for c in eng.calls if c[0] == "complete"][-1]
    assert sent_tools == tools and kw.get("grammar") is not None
    eng.answer = [1]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                            "tool_choice": "none"})
    assert status == 200 and "tool_calls" not in body["choices"][0]["message"], body
    _, _, sent_tools, kw = [c for c in eng.calls if c[0] == "complete"][-1]
    assert sent_tools is None and kw.get("grammar") is None


def test_a_tool_that_is_not_a_function_object_is_the_client_s_error_named_by_its_index(make):
    """A `tools` entry that is not an object with type "function" and a function name (a bare string, an object of
    another type, a function without a name) answers 400 naming its index, never a 500 from the server; a valid list
    is served as before."""
    pieces = ["<|end|>", "<|tool_call|>", '[{"name": "get_weather", "arguments": {"city": "Paris"}}]']
    engine = FakeEngine(pieces=pieces, special=[0, 1], answer=[1, 2, 0],
                        template="... respond with <|tool_call|> followed by a JSON list of tools used ...")
    _, base = make(engine)
    good = {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}
    msg = [{"role": "user", "content": "weather?"}]
    for tools, index in ((["shell"], 0), ([good, {"type": "code"}], 1), ([good, {"type": "function", "function": {}}], 1),
                         ([{"type": "function", "function": "shell"}], 0)):
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools})
        _assert_error(status, body, 400, param=f"tools[{index}]")
        assert body["error"]["type"] == "invalid_request_error" and f"tools[{index}]" in body["error"]["message"], body
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": "shell"})
    _assert_error(status, body, 400, param="tools")
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": [good]})
    assert status == 200 and body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather", body


def test_a_default_tool_request_on_a_template_without_a_format_is_answered_as_a_call_or_as_content(make):
    """tools with no tool_choice (auto) on a template that declares no tool-call format is never refused: the decode
    follows the declared format's envelope with one more form, the reserved reply (config/families/llm.yml
    tools.declared_format.reply). A call comes back as tool_calls; the reply as ordinary content, never as a call
    named after it. A user tool named like the reserved reply is refused by name."""
    from tests.unit.grammar_engine import load
    from neurobrix.core.config import get_family_config
    load()
    reply = get_family_config("llm")["tools"]["declared_format"]["reply"]
    said = "<tool_call>\n" + json.dumps({"name": reply["name"], "arguments": {reply["argument"]: "It is sunny."}}) \
        + "\n</tool_call>"
    pieces = ["<tool_call>", '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n', "</tool_call>", said]
    eng = FakeEngine(pieces=pieces, template="{% for m in messages %}{{ m.content }}{% endfor %}")
    _, base = make(eng)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    msg = [{"role": "user", "content": "weather in Paris?"}]
    for extra in ({}, {"tool_choice": "auto"}):
        eng.answer = [0, 1, 2]
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                                **extra})
        assert status == 200, (extra, body)
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls" and choice["message"]["tool_calls"][0]["function"]["name"] == \
            "get_weather", choice
        assert [c for c in eng.calls if c[0] == "complete"][-1][3].get("grammar") is not None
        eng.answer = [3]
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                                **extra})
        assert status == 200, (extra, body)
        choice = body["choices"][0]
        assert choice["finish_reason"] == "stop" and choice["message"] == {"role": "assistant",
                                                                          "content": "It is sunny."}, choice
    eng.answer = [3]
    chunks = _sse(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools, "stream": True})
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    assert "".join(d.get("content") or "" for d in deltas) == "It is sunny."
    assert not any("tool_calls" in d for d in deltas), deltas
    clash = [*tools, {"type": "function", "function": {"name": reply["name"]}}]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": clash})
    _assert_error(status, body, 400, param="tools[1]")
    assert reply["name"] in body["error"]["message"], body


def test_a_tool_result_answering_no_earlier_call_is_the_client_s_error_on_a_template_without_a_format(make):
    """A template without a tool-call format writes a tool's result naming the function it answers, found by its call
    id: a result whose tool_call_id matches no earlier call (and which names none) answers 400 naming that field,
    never a 500. A result that matches its call is served."""
    _, base = make(FakeEngine(template="{% for m in messages %}{{ m.content }}{% endfor %}"))
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    for answered, want in (("call_9", 400), ("call_1", 200)):
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "tool_choice": "none",
            "tools": [{"type": "function", "function": {"name": "get_weather"}}], "messages": [
                {"role": "user", "content": "weather?"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": answered, "content": "sunny"}]})
        if want == 400:
            _assert_error(status, body, 400, param="messages[2].tool_call_id")
            assert body["error"]["type"] == "invalid_request_error" and "call_9" in body["error"]["message"], body
        else:
            assert status == 200, body


def test_tools_on_a_model_without_a_chat_template_are_refused_by_name(make):
    _, base = make(FakeEngine(template=""))
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "x"}],
        "tools": [{"type": "function", "function": {"name": "f"}}]})
    _assert_error(status, body, 409, code="model_does_not_serve_endpoint")
    assert "tool-call format" in body["error"]["message"]


def test_a_streamed_chat_sends_role_then_stable_deltas_reasoning_apart_then_done(make):
    pieces = ["The user", " wants 4.", "</think>", "\n\n", "4"]
    engine = FakeEngine(pieces=pieces, template="<think> ... </think>", opening="<think>\n")
    _, base = make(engine)
    chunks = _sse(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "2+2"}], "stream": True,
        "stream_options": {"include_usage": True}})
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    assert reasoning == "The user wants 4." and content == "\n\n4"
    finals = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    assert [c["choices"][0]["finish_reason"] for c in finals] == ["stop"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 5
    assert len({c["id"] for c in chunks}) == 1


def test_an_unread_parameter_is_refused_by_name_and_a_neutral_one_is_accepted(make):
    _, base = make(FakeEngine())
    msg = [{"role": "user", "content": "x"}]
    for key, value in (("logprobs", True), ("n", 2), ("frequency_penalty", 0.5),
                       ("tool_choice", "required"), ("parallel_tool_calls", False), ("made_up", 1)):
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, key: value})
        _assert_error(status, body, 400, param=key)
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "n": 1,
                                                            "stop": None, "presence_penalty": 0,
                                                            "response_format": {"type": "text"}})
    assert status == 200, body


def test_the_api_key_is_required_when_the_door_has_one(make):
    _, base = make(FakeEngine(), api_key="s3cret")
    _assert_error(*_get(base + "/v1/models"), 401, code="invalid_api_key")
    _assert_error(*_get(base + "/v1/models", {"Authorization": "Bearer wrong"}), 401)
    assert _get(base + "/v1/models", {"Authorization": "Bearer s3cret"})[0] == 200


def test_a_non_loopback_door_without_a_key_is_refused_at_start():
    with pytest.raises(RuntimeError, match="needs an API key"):
        HttpDoor(object(), host="0.0.0.0", port=0, settings=SETTINGS)


def test_a_taken_port_is_refused_naming_the_port_and_its_holder():
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    port = holder.getsockname()[1]
    try:
        door = HttpDoor(object(), host="127.0.0.1", port=port, settings=SETTINGS)
        with pytest.raises(RuntimeError) as e:
            door.open()
        assert str(port) in str(e.value) and "held by" in str(e.value), str(e.value)
        assert "PID" in port_owner(port)
    finally:
        holder.close()


def test_beyond_the_queue_bound_a_request_gets_429_server_busy(make):
    engine = FakeEngine(pieces=[str(i) for i in range(40)], step_s=0.05)
    _, base = make(engine, settings={**SETTINGS, "http_max_queued": 1})
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]}
    results = []
    threads = [threading.Thread(target=lambda: results.append(_post(base + "/v1/chat/completions", body)))
               for _ in range(2)]
    for t in threads:          # one runs, one waits
        t.start()
        time.sleep(0.3)
    status, err, _ = _post(base + "/v1/chat/completions", body)
    _assert_error(status, err, 429, code="server_busy")
    for t in threads:
        t.join(30)
    assert sorted(r[0] for r in results) == [200, 200]


def test_both_doors_share_the_one_worker(make):
    engine = FakeEngine(pieces=[str(i) for i in range(20)], step_s=0.03)
    srv, base = make(engine)
    c = DaemonClient()
    c.connect()
    t = threading.Thread(target=lambda: c.generate("socket", max_tokens=20))
    t.start()
    time.sleep(0.1)
    status, _, _ = _post(base + "/v1/chat/completions",
                         {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
    t.join(30)
    c.close()
    assert status == 200 and engine.max_active == 1, f"two generations overlapped ({engine.max_active})"


def test_a_stream_client_that_vanishes_orphans_its_operation(make):
    engine = FakeEngine(pieces=[str(i) for i in range(200)], step_s=0.02)
    srv, base = make(engine)
    s = socket.create_connection(("127.0.0.1", int(base.rsplit(":", 1)[1])))
    payload = json.dumps({"model": "fake-model", "messages": [{"role": "user", "content": "x"}],
                          "stream": True}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    s.recv(4096)
    s.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        ops = list(srv._ops._ops.values())
        if ops and ops[-1].state == "orphaned":
            break
        time.sleep(0.05)
    assert ops[-1].state == "orphaned", ops[-1].state


def test_a_vlm_reads_one_user_message_and_its_image_part_spooled_then_removed(make):
    engine = FakeEngine(family="vlm")
    srv, base = make(engine)
    image = base64.b64encode(b"\x89PNG pixels").decode()
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "what is it?"},
                                     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]}]})
    assert status == 200, body
    assert body["choices"][0]["message"]["content"] == "Hello world."
    assert ("image_path", b"\x89PNG pixels") in engine.calls
    assert not any(srv._door.spool_root.iterdir()), "the request's spool was left behind"
    # The vlm family requires the prompt alone (config/families/vlm.yml inputs.required): a text message is answered,
    # no image handed to the engine.
    calls_before = len(engine.calls)
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": [
        {"role": "user", "content": "no image"}]})
    assert status == 200, body
    assert body["choices"][0]["message"]["content"] == "Hello world."
    assert not any(c[0] == "image_path" for c in engine.calls[calls_before:]), "a text message was handed an image"


def test_an_image_generation_answers_base64_png_and_refuses_urls(make):
    engine = FakeEngine(family="image")
    _, base = make(engine)
    status, body, _ = _post(base + "/v1/images/generations", {"model": "fake-model", "prompt": "a lighthouse",
                                                             "size": "512x256", "n": 2, "seed": 5})
    assert status == 200, body
    assert [base64.b64decode(d["b64_json"]) for d in body["data"]] == [b"\x89PNG fake"] * 2
    gens = [c for c in engine.calls if c[0] == "generate"]
    assert [(g[2]["width"], g[2]["height"], g[2]["seed"], g[2]["num_images"], g[2]["batch_image_index"]) for g in gens] == [(512, 256, 5, 2, 0), (512, 256, 5, 2, 1)]
    _assert_error(*_post(base + "/v1/images/generations",
                         {"model": "fake-model", "prompt": "x", "response_format": "url"})[:2], 400,
                  param="response_format")
    _assert_error(*_post(base + "/v1/audio/speech", {"model": "fake-model", "input": "x"})[:2], 409,
                  code="model_does_not_serve_endpoint")


def test_an_image_generation_takes_the_openai_client_output_format_and_quality(make):
    """The OpenAI client sends `output_format` and `quality` by default tiers of its own; png and the neutral tiers are
    what the engine writes anyway, so they are taken. Any other value is refused by name, never silently ignored."""
    engine = FakeEngine(family="image")
    _, base = make(engine)
    url = base + "/v1/images/generations"
    for extra in ({}, {"output_format": None}, {"output_format": "png"}, {"quality": None}, {"quality": "auto"},
                  {"quality": "standard"}, {"output_format": "png", "quality": "standard"}):
        status, body, _ = _post(url, {"model": "fake-model", "prompt": "a lighthouse", **extra})
        assert status == 200, (extra, body)
    for extra, param in (({"output_format": "webp"}, "output_format"), ({"output_format": "jpeg"}, "output_format"),
                         ({"quality": "hd"}, "quality"), ({"quality": "high"}, "quality")):
        _assert_error(*_post(url, {"model": "fake-model", "prompt": "x", **extra})[:2], 400, param=param,
                      code="unsupported_parameter")


def test_speech_answers_wav_bytes(make):
    engine = FakeEngine(family="tts")
    _, base = make(engine)
    status, data, headers = _post(base + "/v1/audio/speech",
                                  {"model": "fake-model", "input": "hello", "voice": "af_heart"}, raw=True)
    assert status == 200 and headers["Content-Type"] == "audio/wav" and data == b"RIFF fake wav"
    assert engine.calls[-1][2]["speaker"] == "af_heart"


def test_speech_without_a_voice_the_model_needs_is_a_400_naming_voice(make, tmp_path):
    """A container shipping several voices and declaring none as its default: a request without `voice` is the
    request's omission, refused before the run by a 400 naming `voice` and the voices (it was a 500 from inside the
    flow, with a traceback in the daemon's log: the Mac's real-use campaign, Kokoro, 2026-11-12)."""
    engine = FakeEngine(family="tts")
    engine.package = _package("tts", str(tmp_path), {"voices": ["af_heart", "bm_lewis"]})
    _, base = make(engine)
    _assert_error(*_post(base + "/v1/audio/speech", {"model": "fake-model", "input": "hello"})[:2], 400,
                  param="voice")
    assert not engine.calls, "the run started although the request named no voice"
    status, _, _ = _post(base + "/v1/audio/speech", {"model": "fake-model", "input": "hello", "voice": "bm_lewis"},
                         raw=True)
    assert status == 200 and engine.calls[-1][2]["speaker"] == "bm_lewis"


def test_a_transcription_reads_a_multipart_upload(make):
    engine = FakeEngine(family="stt")
    _, base = make(engine)
    boundary = "nbxboundary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfake-model\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + b"RIFFaudio" + f"\r\n--{boundary}--\r\n".encode()
    status, out, _ = _post(base + "/v1/audio/transcriptions", body,
                           {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert status == 200 and out == {"text": "the transcript"}, out
    assert ("audio_path", b"RIFFaudio") in engine.calls


def test_embeddings_are_refused_by_name_where_no_family_declares_them(make):
    _, base = make(FakeEngine())
    status, body, _ = _post(base + "/v1/embeddings", {"model": "fake-model", "input": "x"})
    _assert_error(status, body, 409, code="model_does_not_serve_endpoint")


def test_an_engine_failure_is_a_500_with_its_named_refusal_and_the_daemon_serves_on(make):
    engine = FakeEngine()

    def boom(*a, **k):
        raise RuntimeError("Prism: CUDA out of memory on cuda:0 (needs 2.1 GB, 0.4 GB free)")
    engine.complete_turn = boom
    _, base = make(engine)
    status, body, _ = _post(base + "/v1/chat/completions",
                            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
    _assert_error(status, body, 500, code="engine_error")
    assert "out of memory" in body["error"]["message"]
    assert _get(base + "/v1/models")[0] == 200



def test_a_context_refusal_raised_during_the_work_is_the_requests_400_never_a_500(make):
    """A refusal the work itself raises for the request's own fault (a compaction whose summary request cannot fit:
    ContextLengthExceeded, OpenAI's context_length_exceeded) reaches the client as the same 400 the check before the
    work gives, streamed or not; an engine defect stays a 500 (the test above)."""
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
    engine = FakeEngine()

    def refuse(*a, **k):
        raise ContextLengthExceeded("the summary request needs 396 positions (260 rendered + 136 to generate) and the "
                                    "session holds at most 384")
    engine.complete_turn = refuse
    _, base = make(engine)
    for stream in (False, True):
        status, body, _ = _post(base + "/v1/chat/completions",
                                {"model": "fake-model", "messages": [{"role": "user", "content": "x"}], "stream": stream})
        _assert_error(status, body, 400, code="context_length_exceeded")
        assert "396 positions" in body["error"]["message"], body
    assert _get(base + "/v1/models")[0] == 200

def test_a_streamed_request_failing_before_its_first_token_answers_with_its_status_not_200(make):
    """A stream opens with its first event: an engine failure before any token is a 500 with its named refusal, never
    an error event inside a 200 (the served Qwen3-Coder's out-of-memory reached an agent as "refused (200)",
    2026-11-12). Red when the stream's 200 goes out before the operation runs."""
    engine = FakeEngine()

    def boom(*a, **k):
        raise RuntimeError("Prism: CUDA out of memory on cuda:0 (needs 1.6 GB, 0.0 GB free)")
    engine.complete_turn = boom
    engine.generate = boom
    _, base = make(engine)
    for path, body in (("/v1/chat/completions", {"model": "fake-model", "messages": [{"role": "user", "content": "x"}],
                                                 "stream": True}),
                       ("/v1/completions", {"model": "fake-model", "prompt": "x", "stream": True})):
        status, got, headers = _post(base + path, body)
        _assert_error(status, got, 500, code="engine_error")
        assert "out of memory" in got["error"]["message"] and headers.get("Content-Type") == "application/json", headers
    assert _get(base + "/v1/models")[0] == 200


def test_a_json_schema_answer_is_compiled_and_handed_to_the_decode(make):
    """response_format json_schema: the schema compiled by our grammar engine and handed to complete_turn; a construct it
    cannot enforce answers 400 naming it; json_object refused by name (point 9a)."""
    from tests.unit.grammar_engine import load
    load()
    eng = FakeEngine()
    srv, base = make(eng)
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": schema}}})
    assert status == 200, body
    kw = [c for c in eng.calls if c[0] == "complete"][-1][3]
    assert kw.get("grammar") is not None
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "a+"}}}})
    _assert_error(status, body, 400, param="response_format")
    assert "pattern" in body["error"]["message"]
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}})
    assert status == 400 and body["error"]["param"] == "response_format"


def test_a_forced_tool_call_hands_the_templates_envelope_to_the_decode(make):
    """tool_choice required / a named function: the template's dialect envelope (agent/envelope.py) compiled by our
    grammar engine and handed to complete_turn; parallel_tool_calls false accepted with it; a named function not among
    the tools, or a malformed tool_choice, answers 400 (point 9a)."""
    from tests.unit.grammar_engine import load
    load()
    eng = FakeEngine(template="{% for t in tools %}{{ t }}{% endfor %} <tool_call> </tool_call>")
    eng.tokenizer.encode = lambda text, add_special_tokens=True: (
        [900] if text in ("<tool_call>", "</tool_call>") else list(text.encode()))
    _, base = make(eng)
    tools = [{"type": "function", "function": {"name": "get_time", "parameters": {
        "type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}}]
    msg = [{"role": "user", "content": "time?"}]
    for extra in ({"tool_choice": "required"}, {"tool_choice": "required", "parallel_tool_calls": False},
                  {"tool_choice": {"type": "function", "function": {"name": "get_time"}}}):
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools, **extra})
        assert status == 200, (extra, body)
        assert [c for c in eng.calls if c[0] == "complete"][-1][3].get("grammar") is not None, extra
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                            "tool_choice": {"type": "function", "function": {"name": "nope"}}})
    assert status == 400 and "nope" in body["error"]["message"]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, "tools": tools,
                                                            "tool_choice": "always"})
    _assert_error(status, body, 400, param="tool_choice")


def test_without_the_grammar_engine_a_constrained_request_is_refused_by_name(make, monkeypatch):
    """On a machine where nbxgrammar is not installed, response_format json_schema and a forced tool call answer 501
    naming it (never a generic 500) - the Dell's review 2026-11-09 23:06."""
    import sys
    monkeypatch.setitem(sys.modules, "nbxgrammar", None)          # `import nbxgrammar` raises ImportError
    eng = FakeEngine(template=" <tool_call> </tool_call>")
    eng.tokenizer.encode = lambda text, add_special_tokens=True: [900] if text.endswith("tool_call>") else list(text.encode())
    _, base = make(eng)
    msg = [{"role": "user", "content": "x"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    for extra in ({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}},
                  {"tools": tools, "tool_choice": "required"}):
        status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msg, **extra})
        assert status == 501 and body["error"]["code"] == "constrained_decoding_not_installed", (extra, status, body)



def test_a_json_schema_answer_on_a_reasoning_prompt_follows_the_reasoning_s_end(make, monkeypatch):
    """A prompt that opens in the reasoning: the json_schema grammar closes the reasoning first (its end marker), then
    the answer follows the schema - never the JSON written as reasoning with the turn ended there (the rack's
    Qwen3-30B-A3B-Thinking, 2026-11-10). A prompt that does not open in it: the schema alone, as before."""
    from tests.unit.grammar_engine import load
    load()
    from neurobrix.core.state import constraint
    seen = []
    monkeypatch.setattr(constraint, "compile_description", lambda text: seen.append(("description", json.loads(text))) or object())
    monkeypatch.setattr(constraint, "compile_json_schema", lambda text: seen.append(("schema", json.loads(text))) or object())
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    req = {"model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
           "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": schema}}}
    srv, base = make(FakeEngine(pieces=["The user", "</think>", "\n\n", "{}"], template="<think> ... </think>",
                                opening="<think>\n"))
    status, body, _ = _post(base + "/v1/chat/completions", req)
    assert status == 200, body
    kind, desc = seen[-1]
    assert kind == "description" and desc["seq"][0]["until"] == "</think>" and desc["seq"][1:] == [
        {"lit": "\n\n"}, {"schema": schema}], desc
    srv2, base2 = make(FakeEngine())
    status, body, _ = _post(base2 + "/v1/chat/completions", req)
    assert status == 200 and seen[-1] == ("schema", schema), seen[-1]



def test_a_max_tokens_past_the_served_reach_generates_to_the_context_end_and_says_so(make):
    """A max_tokens past what the prompt leaves of the session's reach is never a 400 (the flag
    wins, the engine informs): the answer runs up to the context end, finish_reason 'length', and the header X-NeuroBrix-Note names
    the asked and the granted bound - on a JSON answer and on a stream alike."""
    eng = FakeEngine(pieces=tuple(f"t{i}" for i in range(40)))
    eng.reach = 50
    srv, base = make(eng)
    asked = {"model": "fake-model", "messages": [{"role": "user", "content": "x" * 45}], "max_tokens": 4096}
    status, body, headers = _post(base + "/v1/chat/completions", asked)
    assert status == 200, body
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 5, "generated up to the context end: 50 - 45"
    note = headers.get("X-NeuroBrix-Note", "")
    assert "4096" in note and "5" in note, headers
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({**asked, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        assert "4096" in (r.headers.get("X-NeuroBrix-Note") or ""), dict(r.headers)
        events = [json.loads(line[6:]) for line in r.read().decode().splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
    assert [e["choices"][0]["finish_reason"] for e in events if e.get("choices")][-1] == "length"


def test_a_request_that_fits_carries_no_note(make):
    _, base = make(FakeEngine())
    status, body, headers = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    assert status == 200 and "X-NeuroBrix-Note" not in headers, headers


def test_a_prompt_that_alone_fills_the_served_reach_is_a_named_400_before_it_runs(make):
    """Only a prompt that leaves no position to generate is refused: 400 context_length_exceeded, OpenAI's code,
    before any work runs - never a 500."""
    eng = FakeEngine()
    eng.reach = 50
    srv, base = make(eng)
    status, body, _ = _post(base + "/v1/chat/completions", {
        "model": "fake-model", "messages": [{"role": "user", "content": "x" * 80}], "max_tokens": 8})
    _assert_error(status, body, 400, param="messages")
    assert body["error"]["code"] == "context_length_exceeded" and "50" in body["error"]["message"]
    assert not [c for c in eng.calls if c[0] == "complete"]                 # nothing ran


def test_models_carries_the_served_context_length_for_display(make):
    """/v1/models gives each model's context length, the positions a served session holds (one field, for a client
    to display; the server trims, no client clamps)."""
    eng = FakeEngine()
    eng.reach = 2048
    _, base = make(eng)
    status, body = _get(base + "/v1/models")
    assert status == 200 and body["data"][0]["context_length"] == 2048, body


def test_a_history_its_container_keeps_none_of_is_a_named_400_before_it_runs(make, monkeypatch):
    """A request carrying its history to a container that does not declare it keeps a conversation (runtime/defaults.json
    `context`): 400 conversation_not_kept with the refusal's text and remedy, before any work runs - never a 500 (the
    TinyLlama serve of 23/11; qa 1260-1: the door's mapping in routes.py tested). Red if routes.py lets
    ConversationNotKept through (a 500) or maps it to another code."""
    from neurobrix.core.runtime.prompt_length import declared_context_keeps
    eng = FakeEngine()

    def check(messages, tools=None, **kw):
        if sum(m.get("role") != "system" for m in messages) > 1:
            declared_context_keeps({}, "a request with its history")
        return 1
    monkeypatch.setattr(eng, "check_context", check)
    srv, base = make(eng)
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msgs, "max_tokens": 8})
    _assert_error(status, body, 400, param="messages")
    assert body["error"]["code"] == "conversation_not_kept"
    assert "install the corrected container" in body["error"]["message"]
    assert not any(c[0] == "complete" for c in eng.calls)


def test_a_history_compacted_before_the_ceiling_is_announced_in_the_reply(make):
    # Context ceiling policy: a request carrying its history (NeuroBrix Studio) past the session's ceiling is
    # compacted by the turn (serving/session.fit_conversation) and the reply says it, with the summary the client can
    # adopt: the non-streamed body and the last streamed chunk carry `compaction`; a reply without one carries none
    said = {"compacted_messages": 4, "summary": "the earlier conversation, summarised"}

    class Compacting(FakeEngine):
        def complete_turn(self, messages, tools=None, **kw):
            return dict(super().complete_turn(messages, tools, **kw), compaction=said)
    _, base = make(Compacting())
    msgs = [{"role": "user", "content": "hi"}]
    status, body, _ = _post(base + "/v1/chat/completions", {"model": "fake-model", "messages": msgs})
    assert status == 200 and body["compaction"] == said, body
    chunks = _sse(base + "/v1/chat/completions", {"model": "fake-model", "messages": msgs, "stream": True})
    assert chunks[-1]["compaction"] == said and all("compaction" not in c for c in chunks[:-1]), chunks
    _, base2 = make(FakeEngine())
    _, none, _ = _post(base2 + "/v1/chat/completions", {"model": "fake-model", "messages": msgs})
    assert "compaction" not in none


def _asks_consent_mid_request(engine):
    """The request's work asks the slow-plan consent mid-way (a re-plan's slower plan, `Replan.consent`)."""
    from neurobrix.core.slow_consent import SlowPlanConsentRequired, SlowPlanSummary

    def asks(*a, **k):
        raise SlowPlanConsentRequired("fake-model", SlowPlanSummary(
            strategy="cpu_offload", strategy_label="CPU offload", estimate_s=None, estimate_rate=None,
            estimate_display=None))
    engine.complete_turn = asks


def test_a_consent_asked_mid_request_is_the_409(make):
    engine = FakeEngine()
    _asks_consent_mid_request(engine)
    _, base = make(engine)
    status, body, _ = _post(base + "/v1/chat/completions",
                            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
    assert status == 409, (status, body)


def test_a_device_sync_failure_after_a_consent_asked_is_the_500_with_both(make):
    """A consent asked mid-request, then the device sync failing: an engine failure - the 500 saying both, never the
    consent-only 409 (the consent's record does not survive a second, engine-side failure)."""
    engine = FakeEngine()
    _asks_consent_mid_request(engine)

    def sync_fails():
        raise RuntimeError("device sync failed on cuda:0")
    engine.sync_devices = sync_fails
    _, base = make(engine)
    status, body, _ = _post(base + "/v1/chat/completions",
                            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
    _assert_error(status, body, 500, code="engine_error")
    said = body["error"]["message"]
    assert "device sync failed" in said and "CPU offload" in said, body


def test_an_engine_failure_after_a_request_refusal_is_a_500_not_the_requests_400(make, monkeypatch):
    """A refusal for the request's own fault followed by an engine failure (the device sync) is an engine failure:
    the 500, never the request's 400 (the refusal's code does not survive a second, engine-side failure)."""
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
    engine = FakeEngine()

    def refuse(*a, **k):
        raise ContextLengthExceeded("the summary request needs 396 positions")
    engine.complete_turn = refuse

    def sync_fails():
        raise RuntimeError("device sync failed on cuda:0")
    engine.sync_devices = sync_fails
    _, base = make(engine)
    status, body, _ = _post(base + "/v1/chat/completions",
                            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
    _assert_error(status, body, 500, code="engine_error")
    assert "device sync failed" in body["error"]["message"], body
