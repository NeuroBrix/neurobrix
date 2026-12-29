"""
ConversationSession - multi-turn chat state for LLM models, and the KV cache it owns.

The KV cache belongs to the session (docs/design/prism_kv.md §5bis, scope A): its positions stay between turns, and
turn n prefills only the tokens the cache does not already hold, on both engines. The conversation is rendered by the
model's own chat template at every turn and matched against the held ids by the flow (core/state/kv_session.py), so
nothing assumes the rendering of earlier turns is stable.

The ceiling is the plan's: the positions a session may hold on this device (`session_ceiling`). A turn whose rendered
conversation and reply room pass it is COMPACTED first: its oldest turns are replaced by the model's
own summary, the system messages and the latest turns kept verbatim, and the reply announces it (`Compaction`) - never
cut in silence. `fit_conversation` is that one brick: the served chat and `neurobrix run --turns` reach it through
`play_turn`, the OpenAI door (a request carrying its history: NeuroBrix Studio) through `InferenceEngine.complete_turn`.
A turn is refused by name only where nothing can be done: the system messages and the current message alone do not fit.
Its policy (how many recent turns are kept, the reply's room, the summary's bound and wording) is data: the family's
`context.compaction` (config/families/llm.yml), any key overridden by the container's runtime/defaults.json.

`play_turn` is the one turn both the daemon (`InferenceEngine.chat`) and `neurobrix run --turns` play.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


Messages = List[Dict[str, Any]]
#: a compaction policy, or what resolves it when a turn first needs it (`compaction_policy` bound to its container)
PolicySource = Union[Dict[str, Any], Callable[[], Dict[str, Any]]]
#: the keys of a compaction policy (the family's `context.compaction`, a container's own overriding any of them)
_POLICY_KEYS = ("keep_recent_turns", "reply_room_tokens", "summary_tokens", "ask", "header")


@dataclass(frozen=True)
class Compaction:
    """What a compaction did, as the reply announces it (a client composes nothing): how many
    earlier messages the model's summary replaced, the summary and its header (to show), and the compacted
    conversation's head ready to send: `head`, which stands for the first `replaces` non-system messages the request
    carried (the folded ones, and the first kept user message when the summary opens it). A client keeping its own
    history sends its system messages, the head, then what followed those `replaces` messages."""
    messages: int
    summary: str
    header: str = ""
    replaces: int = 0
    head: Tuple[Dict[str, Any], ...] = ()
    originals: Tuple[Dict[str, Any], ...] = ()      # the `replaces` messages the head stands for (not in the reply)

    def as_reply(self) -> Dict[str, Any]:
        return {"compacted_messages": self.messages, "summary": self.summary, "header": self.header,
                "replaces": self.replaces, "messages": [dict(m) for m in self.head]}


#: what `fit_conversation(..., summarize=None)` answers when the turn will compact (the door's check before the work)
COMPACTS_PENDING = Compaction(messages=0, summary="")


def compaction_policy(defaults: Optional[Dict[str, Any]], family: str) -> Dict[str, Any]:
    """The compaction policy of a container: its family's `context.compaction`, any key overridden by the container's
    runtime/defaults.json `context.compaction`. A key neither declares is refused by name (the engine has no number)."""
    from neurobrix.core.config import get_family_config
    policy = {**(((get_family_config(family) or {}).get("context") or {}).get("compaction") or {}),
              **((((defaults or {}).get("context") or {}).get("compaction")) or {})}
    missing = [k for k in _POLICY_KEYS if k not in policy]
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: a kept conversation compacts before its ceiling, and neither the {family} "
                           f"family (config/families/{family}.yml context.compaction) nor the container declares "
                           f"{missing}")
    return policy


def reuse_folds(messages: Messages, folds: Sequence[Compaction]) -> Tuple[Messages, Optional[Compaction]]:
    """`messages` with the history a door already folded replaced by its head, fold after fold in the order they were
    made: a client that keeps its own history and re-sends what a reply told it to replace (any OpenAI client that
    ignores `compaction`) is folded again at no generation, the same summary. Returns the messages and the last fold
    applied (None when the history holds none of them)."""
    applied = None
    for fold in folds:
        lead_n = _leading_system(messages)
        body, n = messages[lead_n:], len(fold.originals)
        # `>=`: a fold's originals end with the user message its summary was merged into, the current one when nothing
        # older is kept, so a request re-sent as it was holds exactly the fold's originals and nothing after them
        if n and len(body) >= n and [dict(m) for m in body[:n]] == [dict(m) for m in fold.originals]:
            messages, applied = list(messages[:lead_n]) + [dict(m) for m in fold.head] + list(body[n:]), fold
    return messages, applied


def _leading_system(messages: Sequence[Dict[str, Any]]) -> int:
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    return n


def _with_summary(kept: Messages, summary: str, policy: Dict[str, Any]) -> Messages:
    """`kept` after a compaction: the summary opens its first user message (the header, the summary, then that message's
    own words verbatim), so the roles still alternate as every chat template expects; a user message of its own when
    nothing is kept."""
    block = f"{policy['header']}\n{summary.strip()}"
    if kept and kept[0].get("role") == "user":
        return [dict(kept[0], content=f"{block}\n\n{kept[0].get('content') or ''}")] + list(kept[1:])
    return [{"role": "user", "content": block}] + list(kept)


def _asking(messages: Messages, ask: str) -> Messages:
    """`messages` followed by the summary request (joined to a last user message, so the roles alternate)."""
    if messages and messages[-1].get("role") == "user":
        return list(messages[:-1]) + [dict(messages[-1], content=f"{messages[-1].get('content') or ''}\n\n{ask}")]
    return list(messages) + [{"role": "user", "content": ask}]


def fit_conversation(messages: Messages, render: Callable[[Messages], List[int]], reach: int, source: str,
                     asked: Optional[int], summarize: Optional[Callable[[Messages, int], str]],
                     policy: PolicySource, compact: bool = True) -> Tuple[Messages, Optional[Compaction]]:
    """`messages` (its last one the current user message) as the next turn may run them within `reach` positions: as
    they are when the rendered conversation and the reply's room fit (the room: the policy's `reply_room_tokens`, or
    `asked`, the request's or the container's decode bound, when it is smaller); else COMPACTED: the oldest messages are folded into
    the model's own summary (`summarize(request_messages, bound)`, the request ending with the policy's `ask`; the
    bound is what that request leaves when one message alone fills most of the session), the
    leading system messages and the latest `keep_recent_turns` exchanges kept verbatim (fewer when they alone leave the
    summary no room), the summary opening the first kept user message. A history too long for one summary request is
    folded in order, chunk after chunk, each summary carried into the next.
    With nothing older than the current message there is nothing to compact: the messages come back as they are and
    the caller's own check refuses them by name. Refused here, by name, only what no compaction makes room for: the
    system messages and the current message alone. `summarize=None` (the serving door's check before the work) runs
    nothing: it answers (messages, COMPACTS_PENDING) when the turn will compact. `compact=False` (`--no-compact`): the
    user keeps every message as written, so a conversation that would compact is refused by name instead.
    `policy` may be what resolves it: it is read only when the decision needs it (a turn whose rendered conversation
    and whole asked bound fit never reads it), so a family without the block fails no request that needs no
    compaction."""
    from neurobrix.core.runtime.prompt_length import refuse_past_reach
    rendered = len(render(messages))
    if asked is not None and rendered + int(asked) <= reach:
        return messages, None
    policy = policy() if callable(policy) else policy
    # the room a turn keeps for its reply: the policy's, or less when the bound asked is smaller; a bound asked past what
    # the conversation leaves is the trim's (prompt_length.decode_bound, after this), never a reason to compact or refuse
    room = min(int(asked), int(policy["reply_room_tokens"])) if asked is not None else int(policy["reply_room_tokens"])
    if rendered + room <= reach:
        return messages, None
    lead_n = _leading_system(messages)
    lead, body = list(messages[:lead_n]), list(messages[lead_n:])
    users = [i for i, m in enumerate(body) if m.get("role") == "user"]
    if len(users) < 2 and (not users or users[-1] == 0):
        return messages, None                          # nothing before the current message: the caller refuses it
    if not compact:
        refuse_past_reach("the conversation needs", rendered, room, "the session", reach, source + ". --no-compact keeps "
                          "every message as written: start a new conversation, or serve without --no-compact")
    refuse_past_reach("even compacted, the system messages and this message need", len(render(lead + body[users[-1]:])),
                      room, "the session", reach, source + ". Shorten the message or the system prompt, or ask for "
                      "fewer tokens")
    if summarize is None:
        return messages, COMPACTS_PENDING
    cut, bound = users[-1], 0
    for k in range(min(int(policy["keep_recent_turns"]), len(users) - 1), -1, -1):
        cut = users[-1 - k]
        bound = min(int(policy["summary_tokens"]), reach - room - len(render(lead + _with_summary(body[cut:], "", policy))))
        if bound >= 1:
            break
    if bound < 1:
        refuse_past_reach("with the summary's header, the system messages and this message need",
                          len(render(lead + _with_summary(body[cut:], "", policy))), room + 1, "the session", reach,
                          source + ". Shorten the message or the system prompt, or ask for fewer tokens")
    old, kept = body[:cut], body[cut:]
    summary, folded = "", 0
    while folded < len(old):                   # the oldest messages first, as many per request as the session holds
        def request(end: int) -> Messages:
            chunk = old[folded:end]
            return lead + _asking(_with_summary(chunk, summary, policy) if summary else chunk, policy["ask"])
        end = len(old)
        while end > folded + 1 and len(render(request(end))) + bound > reach:
            end -= 1
        # down to one message, the summary is written within what that request leaves (never past the reach); only a
        # request that leaves no room at all is refused
        asked_room = min(bound, reach - len(render(request(end))))
        refuse_past_reach("the summary request needs", len(render(request(end))), max(asked_room, 1), "the session",
                          reach, source)
        summary = summarize(request(end), asked_room).strip()
        if not summary:
            raise RuntimeError("ZERO FALLBACK: asked to summarise the conversation before its ceiling, the model wrote "
                               "nothing: the conversation is not compacted into an empty summary")
        folded = end
    head = _with_summary(kept, summary, policy)[:1]          # the summary, opening the first kept user message
    merged = bool(kept) and kept[0].get("role") == "user"
    return lead + head + kept[1 if merged else 0:], Compaction(
        messages=len(old), summary=summary, header=policy["header"], replaces=len(old) + int(merged), head=tuple(head),
        originals=tuple(dict(m) for m in body[:len(old) + int(merged)]))


def session_ceiling(kv_plan) -> Tuple[int, str]:
    """(positions, the plan fact they come from) a serving session may hold. The plan's session reach - what a serving
    session holds in the room the cache was sized from, within the declared window - when it states one; otherwise its
    cache (`max_cache_len`), which a serve plan sizes up to the window itself. A plan without a KV cache is refused."""
    if kv_plan is None:
        raise RuntimeError(
            "ZERO FALLBACK: the plan carries no KV cache for this decode session. Prism plans the cache of every "
            "flow that decodes (core/runtime/lm_facts); a plan without one did not see this flow.")
    reach = getattr(kv_plan, "session_reach", None)
    if reach:
        return int(reach), "the plan's session reach (KVCachePlan.session_reach)"
    return int(kv_plan.max_cache_len), ("the plan's KV cache (KVCachePlan.max_cache_len; the plan states no session "
                                        "reach: the decoder's state declares no window, or a serving floor does not "
                                        "fit the room)")


def context_line(reach: int, window: int, compact: bool) -> str:
    """The context a session holds on this machine against the model's own window, and what happens past it."""
    held = (f"This machine holds {reach:,} of the model's {window:,} tokens of context" if 0 < reach < window
            else f"This machine holds the model's whole context, {reach:,} tokens")
    return held + ("; a longer conversation is compacted: its oldest messages become a summary (--no-compact refuses it "
                   "instead)." if compact else "; a longer conversation is refused (--no-compact).")


class ConversationSession:
    """
    Multi-turn conversation state for LLM models: the messages, and the KV cache record the flows keep between turns.

    ZERO HARDCODE: the ceiling is the plan's (`session_ceiling`), passed in; nothing here knows a model.
    """

    def __init__(self, tokenizer: Any, ceiling: int, ceiling_source: str, policy: PolicySource,
                 chat_template_kwargs: Optional[Dict[str, Any]] = None, compact: bool = True):
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise RuntimeError("ZERO FALLBACK: a chat session renders the conversation with the model's chat "
                               "template, and this tokenizer has no apply_chat_template()")
        self.messages: List[Dict[str, Any]] = []
        self._tokenizer = tokenizer
        self.chat_template_kwargs: Dict[str, Any] = dict(chat_template_kwargs or {})
        from neurobrix import branch_door
        KVSession = branch_door.names("kv_session", "", "KVSession")[0]
        self.kv = KVSession(ceiling, ceiling_source)
        self.policy = policy                          # compaction_policy(...), or what resolves it when first needed
        self.compact = bool(compact)                  # False (--no-compact): refused at the ceiling, never summarised
        self.last_compaction: Optional[Dict[str, Any]] = None

    @property
    def ceiling(self) -> int:
        return self.kv.ceiling

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def add_user_message(self, content: str) -> None:
        """Add a user message to the conversation."""
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str, reasoning_content: Optional[str] = None) -> None:
        """Add an assistant response to the conversation, preserving reasoning_content when present (never empty)."""
        msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            msg["reasoning_content"] = reasoning_content
        self.messages.append(msg)

    def render(self, messages: Messages) -> List[int]:
        """`messages` rendered by the model's chat template, with the generation prompt."""
        from neurobrix.core.runtime.prompt_length import _flatten_tokenizer_output   # the flows' one rule
        ids = _flatten_tokenizer_output(
            self._tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **self.chat_template_kwargs))
        if not ids:
            raise RuntimeError("ZERO FALLBACK: the chat template rendered the conversation as no token at all")
        return [int(t) for t in ids]

    def build_token_ids(self) -> List[int]:
        """The conversation rendered by the model's chat template, with the generation prompt: the ids of the turn."""
        return self.render(self.messages)

    def clear(self) -> None:
        """Reset the conversation; the cache's positions are no longer the session's."""
        self.messages.clear()
        self.last_compaction = None
        self.kv.forget()

    def get_context_info(self) -> Dict[str, Any]:
        """Context usage: the conversation's exact token count against the ceiling, and what the cache holds."""
        tokens = len(self.build_token_ids()) if self.messages else 0
        info = {
            "turns": len(self.messages),
            "tokens": tokens,
            "max_context": self.kv.ceiling,
            "usage_pct": round(tokens / self.kv.ceiling * 100, 1),
            "cached_tokens": len(self.kv.token_ids),
        }
        last = self.kv.last_turn
        if last is not None:
            info["last_turn"] = dict(last)
        return info


def _summary(generate: Callable[[List[int], Any, int], Dict[str, Any]], session: "ConversationSession",
             request: Messages, bound: int) -> str:
    """A compaction's summary on the session's own cache: the engine's text, never the reply, so withheld from the
    request's token listener and the run's tally (decode_progress.withheld), as the agent path's summary is."""
    from neurobrix.decode_progress import withheld
    with withheld():
        return generate(session.render(request), session.kv, bound).get("text", "")


def play_turn(session: ConversationSession, message: str, max_tokens: Optional[int],
              generate: Callable[[List[int], Any, int], Dict[str, Any]]) -> Dict[str, Any]:
    """One chat turn: the user message joins the conversation, which is compacted first when the turn would pass the
    session's ceiling (`fit_conversation`: the model writes its summary on the session's own cache, so what the cache
    holds stays true), the template renders it, its decode bound is held to the session's ceiling, and
    `generate(token_ids, kv_session, bound)` runs it on the session's cache (it returns the engine's result with its
    "text"). A `max_tokens` past what the (compacted) conversation leaves is trimmed to the context end (the result's
    "note" says so), never refused; a conversation that alone fills the ceiling is refused by name. A refused or failed
    turn leaves the conversation as it was. Returns the result, with its bound, the turn's ledger and its compaction
    (None when there was none)."""
    before = list(session.messages)
    session.add_user_message(message)
    try:
        fitted, compaction = fit_conversation(
            session.messages, session.render, session.kv.ceiling, session.kv.source, max_tokens,
            lambda request, bound: _summary(generate, session, request, bound), session.policy,
            compact=session.compact)
        session.messages[:] = fitted
        token_ids = session.build_token_ids()
        from neurobrix.core.runtime.prompt_length import ContextLengthExceeded, bound_note, decode_bound
        try:                                                                # None: the reach left after the prompt
            bound = decode_bound(len(token_ids), session.kv.ceiling, session.kv.source, max_tokens)
        except ContextLengthExceeded as e:
            raise ContextLengthExceeded(f"{e}. Start a new conversation (/new)") from e
        result = generate(token_ids, session.kv, bound)
    except BaseException:
        session.messages[:] = before
        raise
    content, rc = result.get("text", ""), result.get("reasoning_content")
    if rc is None and result.get("token_ids") is not None:
        from neurobrix.core.runtime.reply_marks import reply_marks
        from neurobrix.serving.openai_api.turn import opens_in_reasoning, read_reply
        if (marks := reply_marks(session.tokenizer)) is not None:
            prompt_text = session.tokenizer.apply_chat_template(
                session.messages, tokenize=False, add_generation_prompt=True, **session.chat_template_kwargs)
            turn = read_reply(session.tokenizer, result["token_ids"], marks, opens_in_reasoning(prompt_text, marks))
            if turn.reasoning:
                content, rc = turn.content, turn.reasoning
    session.add_assistant_message(content, reasoning_content=rc)
    result = dict(result)
    result["max_tokens"] = bound
    note = bound_note(len(token_ids), session.kv.ceiling, session.kv.source, max_tokens, bound)
    if note:
        result["note"] = note
    result["kv"] = dict(session.kv.last_turn or {})
    result["compaction"] = session.last_compaction = compaction.as_reply() if compaction else None
    return result
