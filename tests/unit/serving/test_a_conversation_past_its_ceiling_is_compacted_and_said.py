"""A kept conversation that reaches the end of its context is COMPACTED, announced, never refused (owner 03/12/2026
17:2x, nbxq 1664): before the turn that would pass the session's ceiling, the oldest turns are replaced by the model's
own summary, the system messages and the latest turns kept verbatim, and the reply says it. One brick
(serving/session.fit_conversation) for the served chat and `run --turns` (play_turn) and the OpenAI door
(InferenceEngine.complete_turn / check_context). Refused by name only where nothing can be done: the system messages
and the current message alone do not fit.

History: until 2026-11-08 the session summarised old turns silently behind an `except Exception: pass`; the 08/11
decision then refused every turn past the ceiling ("never summarised behind the user's back"), and the wire protocol
kept a `summarized` that was always false. The compaction keeps the 08/11 intent (nothing behind the user's back: it is
announced, `summarized` is true when it happened) and ends the refusal.

The policy (kept turns, reply room, summary bound and wording) is data: config/families/llm.yml `context.compaction`,
a container's runtime/defaults.json overriding any key."""
from __future__ import annotations

import pytest

from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
from neurobrix.serving.session import (
    COMPACTS_PENDING, ConversationSession, compaction_policy, fit_conversation, play_turn,
)

POLICY = {"keep_recent_turns": 1, "reply_room_tokens": 4, "summary_tokens": 12, "ask": "SUMMARISE",
          "header": "[H]"}


class _Tokenizer:
    """One id per character of every message, plus one for the generation prompt."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
        ids = [ord(c) for m in messages for c in (m.get("content") or "")]
        return ids + [1] if add_generation_prompt else ids


def _render(messages):
    return _Tokenizer().apply_chat_template(messages)


class _Model:
    """The engine as play_turn meets it: a summary request (its last message ends with the policy's ask) answers a
    short summary; any other turn answers "ok". Records every request and its decode bound."""

    def __init__(self, summary="S" * 6):
        self.summary, self.calls = summary, []

    def __call__(self, ids, kv, bound):
        text = "".join(chr(i) for i in ids if i > 1)
        asked = text.endswith(POLICY["ask"])
        self.calls.append(("summary" if asked else "turn", bound))
        return {"text": self.summary if asked else "ok"}


def _session(ceiling, system=None):
    s = ConversationSession(_Tokenizer(), ceiling, "the plan's session reach (KVCachePlan.session_reach)", POLICY)
    if system:
        s.messages.append({"role": "system", "content": system})
    return s


def test_a_turn_past_the_ceiling_is_compacted_once_announced_and_answered():
    s, model = _session(50, system="SYS"), _Model()
    for msg in ("a" * 10, "b" * 10, "c" * 10):
        assert play_turn(s, msg, 4, model)["compaction"] is None
    result = play_turn(s, "d" * 10, 4, model)                 # 3+10+2+10+2+10+2+10+1 + 4 = 54 > 50: compacted first
    assert result["text"] == "ok", "the turn answered after its compaction"
    said = result["compaction"]
    assert said == s.last_compaction and said["compacted_messages"] == 4
    assert (said["summary"], said["header"], said["replaces"]) == ("S" * 6, "[H]", 5)    # 4 folded + the kept user
    assert said["messages"] == [{"role": "user", "content": "[H]\nSSSSSS\n\n" + "c" * 10}], "the head, ready to send"
    assert [c[0] for c in model.calls[-2:]] == ["summary", "turn"], "one summary, then the turn"
    assert s.messages[0] == {"role": "system", "content": "SYS"}, "the system message is kept verbatim"
    assert s.messages[1]["role"] == "user" and s.messages[1]["content"].startswith("[H]\nSSSSSS\n\n"), s.messages[1]
    assert s.messages[1]["content"].endswith("c" * 10), "the kept turn's own words follow the summary verbatim"
    assert s.messages[2:] == [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "d" * 10},
                              {"role": "assistant", "content": "ok"}], "the latest turns are kept verbatim"
    assert play_turn(s, "e" * 4, 4, model)["compaction"] is None, "the compacted conversation is not compacted again"


def test_the_summary_is_written_within_what_the_session_leaves_and_the_reply_keeps_its_room():
    s, model = _session(50, system="SYS"), _Model()
    for msg in ("a" * 10, "b" * 10, "c" * 10, "d" * 10):
        result = play_turn(s, msg, None, model)               # no bound asked: the policy's reply room, then the trim
    summary_bound = [b for kind, b in model.calls if kind == "summary"]
    assert summary_bound and 1 <= summary_bound[0] <= POLICY["summary_tokens"]
    last_turn_bound = model.calls[-1][1]
    assert last_turn_bound == 50 - len(s.render(s.messages[:-1])) >= POLICY["reply_room_tokens"], \
        "after the compaction the reply's room is the reach left after the real prompt (the last step)"
    assert result["compaction"] is not None


def test_a_history_too_long_for_one_summary_request_is_folded_in_order():
    s, model = _session(60), _Model(summary="S" * 3)
    for msg in ("a" * 12, "b" * 12, "c" * 12):
        play_turn(s, msg, 4, model)
    s.messages[:0] = [{"role": "user", "content": "z" * 20}, {"role": "assistant", "content": "y" * 20}]
    result = play_turn(s, "d" * 8, 4, model)
    assert sum(kind == "summary" for kind, _ in model.calls) >= 2, "the old part was folded chunk after chunk"
    assert result["compaction"]["compacted_messages"] >= 4 and result["text"] == "ok"


def test_only_what_no_compaction_can_fit_is_refused_and_the_conversation_is_left_as_it_was():
    s, model = _session(40, system="X" * 30), _Model()
    play_turn(s, "a", 2, model)
    before, calls = [dict(m) for m in s.messages], len(model.calls)
    with pytest.raises(ContextLengthExceeded) as refused:
        play_turn(s, "b" * 12, 2, model)                       # the system message and this message alone: 43 > 40
    assert "even compacted" in str(refused.value) and "at most 40" in str(refused.value)
    assert s.messages == before and len(model.calls) == calls, "nothing ran, nothing changed"


def test_a_first_message_past_the_ceiling_has_nothing_to_compact_and_is_refused_by_the_sessions_check():
    s, model = _session(20), _Model()
    with pytest.raises(ContextLengthExceeded, match=r"/new"):
        play_turn(s, "x" * 30, 4, model)
    assert model.calls == []


def test_the_door_check_before_the_work_runs_nothing_and_says_when_the_turn_will_compact():
    msgs = [{"role": "user", "content": "a" * 20}, {"role": "assistant", "content": "b" * 20},
            {"role": "user", "content": "c" * 10}]
    assert fit_conversation(msgs, _render, 100, "src", 4, None, POLICY) == (msgs, None)
    assert fit_conversation(msgs, _render, 40, "src", 4, None, POLICY) == (msgs, COMPACTS_PENDING)
    with pytest.raises(ContextLengthExceeded, match="even compacted"):
        fit_conversation(msgs, _render, 12, "src", 4, None, POLICY)


def test_the_policy_is_the_familys_data_and_a_container_overrides_it(monkeypatch):
    fam = compaction_policy({}, "llm")
    assert set(fam) >= {"keep_recent_turns", "reply_room_tokens", "summary_tokens", "ask", "header"}
    own = compaction_policy({"context": {"keeps": True, "compaction": {"keep_recent_turns": 5}}}, "llm")
    assert own["keep_recent_turns"] == 5 and own["ask"] == fam["ask"]
    import neurobrix.core.config as cfg
    monkeypatch.setattr(cfg, "get_family_config", lambda family: {})
    with pytest.raises(RuntimeError, match="context.compaction"):
        compaction_policy({}, "llm")


def test_the_served_reply_says_summarized_when_the_turn_compacted():
    from types import SimpleNamespace
    from neurobrix.serving.server import ServingDaemon
    daemon = ServingDaemon.__new__(ServingDaemon)
    session = SimpleNamespace(last_compaction={"compacted_messages": 4, "summary": "S"},
                              get_context_info=lambda: {"turns": 4})
    daemon._engine = SimpleNamespace(chat=lambda message, **kw: "ok", _session=session)
    reply = daemon._call_engine("chat", {"message": "hi"})
    assert reply["summarized"] is True and reply["compaction"] == session.last_compaction
    session.last_compaction = None
    assert daemon._call_engine("chat", {"message": "hi"})["summarized"] is False


def test_an_empty_summary_is_refused_by_name_never_a_conversation_compacted_into_nothing():
    s, model = _session(50, system="SYS"), _Model(summary="   ")
    for msg in ("a" * 10, "b" * 10, "c" * 10):
        play_turn(s, msg, 4, model)
    before = [dict(m) for m in s.messages]
    with pytest.raises(RuntimeError, match="wrote nothing"):
        play_turn(s, "d" * 10, 4, model)
    assert s.messages == before


def test_a_client_rebuilds_the_compacted_request_from_the_reply_alone():
    # ORCH 17:33 (NeuroBrix Studio composes nothing): system messages + the reply's head + what followed the first
    # `replaces` non-system messages it sent IS the conversation the engine ran, message for message
    sent = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "a" * 10}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "b" * 10}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "c" * 10}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "d" * 10}]
    ran, compaction = fit_conversation(sent, _render, 50, "src", 4, lambda req, bound: "S" * 6, POLICY)
    said = compaction.as_reply()
    system = [m for m in sent if m["role"] == "system"]
    rest = [m for m in sent if m["role"] != "system"]
    assert system + said["messages"] + rest[said["replaces"]:] == ran


def test_a_bound_asked_past_the_reach_compacts_for_the_policys_room_then_is_trimmed_never_refused():
    # with neurobrix PR #52: a max_tokens past what the conversation leaves is generated to the context end, with a
    # note; the compaction keeps the policy's reply room (or less when less is asked), and the trim takes the rest
    s, model = _session(50, system="SYS"), _Model()
    for msg in ("a" * 10, "b" * 10, "c" * 10):
        play_turn(s, msg, 4, model)
    result = play_turn(s, "d" * 10, 500, model)
    assert result["compaction"] is not None and result["text"] == "ok"
    assert result["max_tokens"] == 50 - len(s.render(s.messages[:-1])) < 500 and "500" in result["note"]


def test_the_policy_is_read_only_when_a_turn_needs_it():
    # qa 1664 m2: a family that ever lacks the block fails no request that needs no compaction; the one that does is
    # refused by name
    def missing():
        raise RuntimeError("ZERO FALLBACK: no context.compaction")
    msgs = [{"role": "user", "content": "a" * 10}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "b"}]
    assert fit_conversation(msgs, _render, 100, "src", 8, None, missing) == (msgs, None)      # fits: never read
    with pytest.raises(RuntimeError, match="context.compaction"):
        fit_conversation(msgs, _render, 18, "src", 8, lambda r, b: "S", missing)             # must compact: read


def test_a_history_the_door_already_folded_is_folded_again_with_the_same_summary_at_no_generation():
    # qa 1664 m1: a client that ignores `compaction.messages` re-sends the history it was told to replace; the door
    # recognises it (the folds it made) and puts the same head in its place, no new summary written
    from neurobrix.serving.session import reuse_folds
    sent = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "a" * 10}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "b" * 10}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "c" * 10}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "d" * 10}]
    asked = []
    ran, fold = fit_conversation(sent, _render, 50, "src", 4, lambda req, bound: asked.append(1) or "S" * 6, POLICY)
    resent = sent + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "e" * 4}]   # the full history again
    again, applied = reuse_folds(resent, [fold])
    assert applied is fold and again == ran + resent[len(sent):], "the folded part is the same head, the rest as sent"
    assert fit_conversation(again, _render, 50, "src", 4, lambda req, bound: asked.append(1) or "X", POLICY)[1] is None
    assert asked == [1], "one summary for the whole conversation, not one per request"
    assert reuse_folds(sent[:3] + [{"role": "user", "content": "other"}], [fold]) == (
        sent[:3] + [{"role": "user", "content": "other"}], None), "another history is not folded"


def _long_oldest(zl):
    return [{"role": "user", "content": "z" * zl}, {"role": "assistant", "content": "y" * 4},
            {"role": "user", "content": "a" * 5}, {"role": "assistant", "content": "b" * 5},
            {"role": "user", "content": "c" * 5}]


def test_a_summary_request_is_written_within_what_it_leaves_never_refused_while_room_remains():
    # the oldest message alone renders 42 of the 48 positions: the summary is asked within the 6 left, where it was
    # refused for asking the summary's whole bound (12): the engine's own compaction request ended in a 500
    asked = []
    ran, compaction = fit_conversation(_long_oldest(30), _render, 48, "src", 4,
                                       lambda req, bound: asked.append((len(_render(req)), bound)) or "S" * min(bound, 3),
                                       POLICY)
    assert compaction is not None and asked, (ran, asked)
    assert all(rendered + bound <= 48 and bound >= 1 for rendered, bound in asked), asked
    assert asked[0] == (42, 6), asked


def test_only_an_oldest_message_that_alone_fills_the_session_refuses_its_summary():
    with pytest.raises(ContextLengthExceeded, match="the summary request needs"):
        fit_conversation(_long_oldest(34), _render, 44, "src", 4, lambda req, bound: "S", POLICY)


def test_a_request_resent_as_it_was_is_folded_with_the_same_summary_when_only_its_own_message_was_kept():
    # the fold kept nothing older than the current message, so its originals END with that message: the same request
    # re-sent holds exactly the originals and nothing after them; it must get the same head, never a new summary
    from neurobrix.serving.session import reuse_folds
    policy = dict(POLICY, keep_recent_turns=0)
    sent = [{"role": "user", "content": "a" * 10}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "b" * 10}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "c" * 10}]
    asked = []
    ran, fold = fit_conversation(sent, _render, 36, "src", 4, lambda req, bound: asked.append(1) or "S" * 4, policy)
    assert fold is not None and len(fold.originals) == len(sent), "the fold replaced the whole request, its own message merged"
    again, applied = reuse_folds(list(sent), [fold])
    assert applied is fold and again == ran, "the identical request gets the same head"
    written = len(asked)                                    # the first fold may take several summary requests
    assert fit_conversation(again, _render, 36, "src", 4, lambda req, bound: asked.append(1) or "X", policy)[1] is None
    assert len(asked) == written, "no summary written again for the same request"
