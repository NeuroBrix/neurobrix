"""The marks a model writes around its reasoning and its answer, and its reply as a text that keeps them.

Which marks is a fact of the container: the ones its chat template writes, or the ones its creator's own program reads
where the template names none (contract 2.3 `reply_markers`). A model name is never read."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from neurobrix.core.runtime.reply_boundary import without_reply_gap

#: The pairs a chat template writes around a reasoning. One that writes both marks of a pair is a thinking template.
REASONING_MARKERS: Tuple[Tuple[str, str], ...] = (("<think>", "</think>"), ("<|channel>thought\n", "<channel|>"))


class ReplyMarks(NamedTuple):
    """The marks around the reasoning, and those around the answer (None: the answer has none)."""
    reasoning: Tuple[str, str]
    answer: Optional[Tuple[str, str]] = None


def reasoning_of_a_template(template_text: Optional[str]) -> Optional[Tuple[str, str]]:
    """The reasoning's marks the template writes, or None."""
    for start, end in REASONING_MARKERS:
        if start.rstrip() in (template_text or "") and end in (template_text or ""):
            return start, end
    return None


def reply_marks(tokenizer: Any) -> Optional[ReplyMarks]:
    """The marks the replies of this container's model hold, or None."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    from neurobrix.core.module.tokenizer.chat_template import tokenizer_chat_template_text
    facts = getattr(tokenizer, "facts", None)
    if "reply_markers" not in (getattr(facts, "config", None) or {}):
        written = reasoning_of_a_template(tokenizer_chat_template_text(tokenizer))
        return None if written is None else ReplyMarks(written)
    where = f"{facts.where} reply_markers"
    stated = read_fact(facts.config, "reply_markers", where=facts.where, kind=dict)
    pairs = {name: read_fact(stated, name, where=where, kind=list, nullable=name == "answer") for name in ("reasoning", "answer")}
    for name, pair in pairs.items():
        if pair is not None and (len(pair) != 2 or not all(isinstance(mark, str) and mark for mark in pair)):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{name}' = {pair!r}; it is the mark that opens and "
                                  f"the one that closes.")
    return ReplyMarks(tuple(pairs["reasoning"]), None if pairs["answer"] is None else tuple(pairs["answer"]))


class ReplyText:
    """A reply as the text a person is shown: the special tokens left out except the marks of its reasoning, the gap its
    chat template already wrote taken off its start, and a reasoning that holds nothing left out."""

    def __init__(self, tokenizer: Any, gap: str = "") -> None:
        marks = reply_marks(tokenizer)
        self._reasoning = None if marks is None else marks.reasoning
        self._decoder = MarkerDecoder(tokenizer, self._reasoning or (), gap=gap)

    def of(self, ids: Sequence[int]) -> str:
        text = self._decoder.decode(list(ids))
        if self._reasoning is not None and text.startswith(self._reasoning[0]):
            said, close, answer = text[len(self._reasoning[0]):].partition(self._reasoning[1])
            if close and not said.strip():
                return answer.lstrip()
        return text


class MarkerDecoder:
    """Decodes token ids with the special tokens skipped, EXCEPT the ones whose text is a dialect marker.

    A tool-call dialect may open its block with a special token (`<|tool_call|>` is one in its tokenizer):
    the display decode (`skip_special_tokens=True`) drops it, and the call then reads as prose. This decode keeps
    exactly the special tokens whose own text is one of `keep`, and skips every other special token as the
    display decode does. Which ids are special is read from the tokenizer itself, id by id (a special token
    decodes to nothing when skipped and to its text when not), never from a list. A marker may be a special token and the
    word after it (`<|channel>thought`): its token is kept.
    """

    def __init__(self, tokenizer: Any, keep, gap: str = "") -> None:
        if not hasattr(tokenizer, "decode"):
            raise TypeError("MarkerDecoder needs a tokenizer with `decode`")
        self._tokenizer = tokenizer
        self._gap = gap          # the template's reply gap (core/runtime/reply_boundary), dropped once from the reply's start
        self._keep = frozenset(k for k in keep if k)
        self._kept: Dict[int, Any] = {}

    def _kept_text(self, token_id: int):
        if token_id not in self._kept:
            text = None
            if self._keep and self._tokenizer.decode([token_id], skip_special_tokens=True) == "":
                surface = self._tokenizer.decode([token_id], skip_special_tokens=False)
                if surface and any(surface in marker for marker in self._keep):
                    text = surface
            self._kept[token_id] = text
        return self._kept[token_id]

    def decode(self, ids: List[int]) -> str:
        return without_reply_gap(self._decode(ids), self._gap)

    def _decode(self, ids: List[int]) -> str:
        if not self._keep:
            return self._tokenizer.decode(list(ids), skip_special_tokens=True)
        out: List[str] = []
        run: List[int] = []
        for token_id in ids:
            kept = self._kept_text(int(token_id))
            if kept is None:
                run.append(int(token_id))
                continue
            if run:
                out.append(self._tokenizer.decode(run, skip_special_tokens=True))
                run = []
            out.append(kept)
        if run:
            out.append(self._tokenizer.decode(run, skip_special_tokens=True))
        return "".join(out)
