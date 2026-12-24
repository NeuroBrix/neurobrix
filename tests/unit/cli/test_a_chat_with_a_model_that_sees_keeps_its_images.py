"""`neurobrix chat` with a model that sees or hears: /image, /video and /audio add a file to the next message, the
conversation is kept in the terminal and read whole at each turn, and a turn the daemon refuses is not kept."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import chat as C


class Daemon:
    def __init__(self, family="vlm"):
        self.family, self.asked, self.refuses, self.closed, self.answers = family, [], None, False, []

    def connect(self):
        pass

    def status(self):
        return {"family": self.family, "model": "m", "name": "org/m", "mode": "triton", "context": {}}

    def generate(self, prompt, **asked):
        if self.refuses:
            raise RuntimeError(self.refuses)
        self.asked.append((prompt, asked))
        return self.answers.pop(0) if self.answers else {"text": f"answer {len(self.asked)}"}

    def chat(self, text, **asked):
        self.asked.append((text, asked))
        return {"text": "said"}

    def new_chat(self):
        self.asked.append("new")

    def close(self):
        self.closed = True


@pytest.fixture
def talk(monkeypatch, capsys, caplog):
    """talk(daemon, lines): what the terminal showed."""
    def run(daemon, *lines, **options):
        said = iter(lines)

        def line(_mark):
            got = next(said, None)
            if got is None:
                raise EOFError
            if callable(got):
                got()
                return ""
            return got
        monkeypatch.setattr("neurobrix.serving.client.DaemonClient", lambda: daemon)
        monkeypatch.setattr(C, "_ensure_chat_daemon", lambda args: None)
        monkeypatch.setattr(C, "banner", lambda entry, commands=C.COMMANDS: f"{entry} - {commands}")
        monkeypatch.setattr("builtins.input", line)
        C.cmd_chat(SimpleNamespace(**options))
        assert daemon.closed
        return capsys.readouterr().out + caplog.text
    return run


@pytest.mark.parametrize("family,mode", [("vlm", {}), ("audio_llm", {}), ("multimodal", {"mode": "text"})])
def test_a_file_goes_with_the_next_message_and_stays_where_it_was_said(talk, tmp_path, family, mode):
    one, two = tmp_path / "one.png", tmp_path / "two.wav"
    for file in (one, two):
        file.write_bytes(b"x")
    daemon = Daemon(family)
    shown = talk(daemon, f"/image {one}", f"/audio {two}", "what?", "and then?", "/context", "/new", "/context", "hello",
                 max_tokens=5, temperature=None)
    assert shown.startswith("m - /image /video /audio /new /context /status /quit")
    first = {"role": "user", "content": [{"type": "image", "path": str(one)}, {"type": "audio", "path": str(two)}, {"type": "text", "text": "what?"}]}
    told = [asked for _prompt, asked in daemon.asked]
    assert {prompt for prompt, _asked in daemon.asked} == {""}
    if mode:
        assert all(asked.pop("mode") == mode["mode"] for asked in told)
    assert told == [
        {"max_tokens": 5, "messages": [first]},
        {"max_tokens": 5, "messages": [first, {"role": "assistant", "content": "answer 1"}, {"role": "user", "content": "and then?"}]},
        {"max_tokens": 5, "messages": [{"role": "user", "content": "hello"}]}]
    assert "4 messages, 2 images, videos or sounds among them" in shown and "No active conversation" in shown


def test_a_reasoning_is_kept_apart_from_the_answer_it_led_to(talk):
    daemon = Daemon()
    daemon.answers = [{"text": "<think>so</think>yes", "content": "yes", "reasoning_content": "so"}, {"text": "no", "content": "no", "reasoning_content": ""}]
    shown = talk(daemon, "a?", "b?", "c?")
    assert "Assistant: <think>so</think>yes" in shown
    assert [turn for turn in daemon.asked[-1][1]["messages"] if turn["role"] == "assistant"] == [
        {"role": "assistant", "content": "yes", "reasoning_content": "so"}, {"role": "assistant", "content": "no"}]


def test_a_turn_the_daemon_refuses_is_not_kept_and_its_files_wait(talk, tmp_path):
    one = tmp_path / "one.png"
    one.write_bytes(b"x")
    daemon = Daemon()
    shown = talk(daemon, lambda: setattr(daemon, "refuses", "too long\nmore"), f"/image {one}", "what?",
                 lambda: setattr(daemon, "refuses", None), "again")
    assert "Error: too long" in shown and "more" not in shown
    (_prompt, asked), = daemon.asked
    assert [part["type"] for part in asked["messages"][0]["content"]] == ["image", "text"] and len(asked["messages"]) == 1


def test_a_file_that_is_not_there_is_said_and_adds_nothing(talk, tmp_path):
    daemon = Daemon()
    shown = talk(daemon, "/image", f"/video {tmp_path / 'gone.mp4'}", "hi")
    assert "/image needs a file: none given" in shown and "gone.mp4 is not one" in shown
    assert daemon.asked[0][1]["messages"] == [{"role": "user", "content": "hi"}]


def test_what_a_model_that_sees_reads_of_the_thinking_options(talk):
    daemon = Daemon()
    talk(daemon, "hi", thinking=False, clear_thinking=True)
    assert daemon.asked[0][1]["enable_thinking"] is False and daemon.asked[0][1]["chat_template_kwargs"] == {"clear_thinking": True}


def test_a_language_model_s_chat_is_the_daemon_s_own(talk, tmp_path):
    daemon = Daemon("llm")
    shown = talk(daemon, "/image x.png", "hi", "/new", "/nope", "/status", "/quit", "never")
    assert daemon.asked == [("hi", {}), "new"]
    assert "this model reads no image: the file is ignored" in shown and "Unknown command: /nope" in shown and "Model: org/m" in shown
    assert shown.startswith("m - /new /context")


def test_a_model_that_answers_no_text_is_refused(talk):
    daemon = Daemon("image")
    with pytest.raises(SystemExit):
        talk(daemon)
    assert daemon.closed


def test_a_new_conversation_forgets_the_files_that_waited(talk, tmp_path):
    one = tmp_path / "one.png"
    one.write_bytes(b"x")
    daemon = Daemon()
    talk(daemon, f"/image {one}", "/new", "hi")
    assert daemon.asked[0][1]["messages"] == [{"role": "user", "content": "hi"}]
