"""A compaction's summary is the engine's own text, never the reply: its tokens reach no request listener (a streamed
reply never carries them, nor opens its HTTP 200 on them, so a refusal decided while compacting keeps its 400) and do
not count in the run's tally. What would this file do if the code were wrong? The summary decoded under the request's
listener -> the listener sees its tokens (red); the listener or the tally not restored after the summary -> the reply
case fails; the helper leaking on an exception -> the raise case fails.
"""
from types import SimpleNamespace

import pytest

from neurobrix import decode_progress
from neurobrix.serving import engine as engine_mod
from neurobrix.serving.engine import InferenceEngine


def test_a_withheld_decode_reaches_no_listener_and_both_are_back_after_it():
    seen = []
    decode_progress.set_listener(lambda *a: seen.append(a))
    decode_progress.instants.clear()
    try:
        decode_progress.emit(0, 1, 7, False)
        with decode_progress.withheld():
            decode_progress.emit(0, 1, 99, False)
            decode_progress.emit(1, 2, 98, True)
        decode_progress.emit(1, 2, 8, True)
        assert [a[2] for a in seen] == [7, 8], seen
        assert decode_progress.tally()["n"] == 2
        with pytest.raises(RuntimeError):
            with decode_progress.withheld():
                raise RuntimeError("the summary decode failed")
        decode_progress.emit(2, 3, 9, True)
        assert [a[2] for a in seen] == [7, 8, 9]
    finally:
        decode_progress.clear_listener()


class _Stop(Exception):
    pass


def test_the_summary_complete_turn_asks_for_is_never_seen_by_the_requests_listener(monkeypatch):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._family = "llm"
    engine._pkg = SimpleNamespace(defaults={})
    engine._executor = SimpleNamespace(modules={"tokenizer": object()})
    engine._agent_kv = SimpleNamespace(ceiling=64, source="the plan's session reach")
    monkeypatch.setattr(engine, "_decode_inputs", lambda kw: {}, raising=False)
    monkeypatch.setattr(engine, "_rendered", lambda m, tools, chat_template_kwargs=None: [1, 2, 3], raising=False)
    monkeypatch.setattr(engine, "_max_tokens", lambda decode: 8, raising=False)

    def decode(token_ids, decode_inputs, kv_session=None, constraint=None):
        for i, t in enumerate((101, 102, 103)):         # the summary's tokens, emitted where every decode emits them
            decode_progress.emit(i, i + 1, t, i == 2)
        return {"text": "the summary"}
    monkeypatch.setattr(engine, "_generate_from_token_ids", decode, raising=False)

    def fit(messages, render, reach, source, asked, summarize, policy, compact):
        assert compact is True
        assert summarize([{"role": "user", "content": "SUMMARISE"}], 6) == "the summary"
        raise _Stop()
    monkeypatch.setattr(engine_mod, "fit_conversation", fit)
    seen = []
    decode_progress.set_listener(lambda *a: seen.append(a[2]))
    try:
        with pytest.raises(_Stop):
            engine.complete_turn([{"role": "user", "content": "hi"}])
    finally:
        decode_progress.clear_listener()
    assert seen == [], f"the summary's tokens reached the request's listener: {seen}"


def test_the_summary_play_turn_asks_for_is_never_seen_by_the_requests_listener_either():
    """The session path (play_turn: `neurobrix chat` and the daemon's own chat) writes its compaction summary with the
    same generate as the reply: only the reply's tokens may reach the listener."""
    from neurobrix.serving.session import play_turn
    from tests.unit.serving.test_a_conversation_past_its_ceiling_is_compacted_and_said import POLICY, _session

    def generate(ids, kv, bound):
        text = "".join(chr(i) for i in ids if i > 1)
        summary = text.endswith(POLICY["ask"])
        for i, t in enumerate((201, 202) if summary else (301,)):
            decode_progress.emit(i, i + 1, t, False)
        return {"text": "S" * 3 if summary else "ok"}

    s = _session(50, system="SYS")                # the sizes of the session test's own compacting turn
    for msg in ("a" * 10, "b" * 10, "c" * 10):
        play_turn(s, msg, 4, generate)
    seen = []
    decode_progress.set_listener(lambda *a: seen.append(a[2]))
    try:
        result = play_turn(s, "d" * 10, 4, generate)
    finally:
        decode_progress.clear_listener()
    assert result.get("compaction"), "the turn compacted (the test drives it past the ceiling)"
    assert seen == [301], f"only the reply's token reaches the listener, got {seen}"
