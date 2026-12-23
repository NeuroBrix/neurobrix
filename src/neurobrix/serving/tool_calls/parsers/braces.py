"""The braces tool-call dialect.

Matches templates that write a call as (Gemma 4's own `format_argument`):

    <|tool_call>call:NAME{key:value,key:value}<tool_call|>

A key is bare, a string stands between two `<|"|>`, an object and a list hold values of the same writing, anything else is
its JSON. The three marks are special tokens. The model's creator reads a call by turning it into JSON (transformers
`utils/chat_parsing_utils.py` `_gemma4_json_to_json`), so a value already written in JSON reads as well; a block ends at the
first `<tool_call|>` and a string at the next `<|"|>`, wherever they stand (`response_schema` of its tokenizer).
"""
import json
import re

from neurobrix.serving.tool_calls.parsers.base import ParseResult, ToolCall, ToolCallParser

_OPEN, _CLOSE, _QUOTE = "<|tool_call>", "<tool_call|>", '<|"|>'
_BLOCK_RE = re.compile(re.escape(_OPEN) + "(.*?)" + re.escape(_CLOSE), re.DOTALL)
_HEAD_RE = re.compile(r"\s*call:([^\s{}<>]+)\s*(?=\{)")
_KEY_RE = re.compile(r"([^\s:{}\[\],\"<>]+)\s*:")
_JSON = json.JSONDecoder()


def _past(text: str, at: int) -> int:
    while at < len(text) and text[at].isspace():
        at += 1
    return at


def _value(text: str, at: int):
    """(the value written at `at`, where it ends); ValueError where none is."""
    at = _past(text, at)
    if text.startswith(_QUOTE, at):
        end = text.index(_QUOTE, at + len(_QUOTE))
        return text[at + len(_QUOTE):end], end + len(_QUOTE)
    if text[at:at + 1] == "{":
        return _items(text, at + 1, "}")
    if text[at:at + 1] == "[":
        return _items(text, at + 1, "]")
    return _JSON.raw_decode(text, at)


def _items(text: str, at: int, close: str):
    """The object or the list opened before `at`, up to its `close`."""
    held = {} if close == "}" else []
    at = _past(text, at)
    while text[at:at + 1] != close:
        if close == "}":
            bare = _KEY_RE.match(text, at)
            if bare is not None:
                key, at = bare[1], bare.end()
            else:
                key, at = _value(text, at)
                at = _past(text, at)
                if not isinstance(key, str) or text[at:at + 1] != ":":
                    raise ValueError("a key is a text followed by ':'")
                at += 1
            held[key], at = _value(text, at)
        else:
            item, at = _value(text, at)
            held.append(item)
        at = _past(text, at)
        if text[at:at + 1] == ",":
            at = _past(text, at + 1)
            if text[at:at + 1] == close:
                raise ValueError("a value is missing after ','")
        elif text[at:at + 1] != close:
            raise ValueError("two values stand with no ',' between them")
    return held, at + 1


def _call(body: str):
    """The call a block's body holds, or None when it does not read as one."""
    head = _HEAD_RE.match(body)
    if head is None:
        return None
    try:
        arguments, end = _items(body, head.end() + 1, "}")
    except (ValueError, RecursionError):
        return None
    return ToolCall(name=head[1], arguments=arguments) if not body[end:].strip() else None


class BracesToolCallParser(ToolCallParser):
    format_name = "braces"
    start_marker = _OPEN
    end_marker = _CLOSE
    inner_markers = (_QUOTE,)

    def parse(self, text: str) -> ParseResult:
        result = ParseResult()

        def _consume(match: "re.Match[str]") -> str:
            call = _call(match.group(1))
            (result.calls.append(call) if call is not None else result.malformed.append(match.group(0)))
            return ""

        prose = _BLOCK_RE.sub(_consume, text)
        hits = [i for i in (prose.find(m) for m in (_OPEN, _CLOSE)) if i >= 0]
        if hits:                       # a block cut before its end, or a mark that sat in no block
            result.malformed.append(prose[min(hits):].strip())
            prose = prose[:min(hits)]
        result.prose = prose.strip()
        if result.malformed:
            result.calls = []          # never half-taken: the loop re-asks for the whole turn
        return result
