"""Mistral's `[TOOL_CALLS]NAME[ARGS]` tool-call dialect (docs/design/tool-call-dialects.md).

Matches templates that write each call of a turn as (Devstral Small 2's template: `'[TOOL_CALLS]'`, then
`name + '[ARGS]' + arguments`, with the arguments `tojson` when they are not already a string, `'{}'` when empty):

    [TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]NAME[ARGS]{...}

The calls have no closing marker: they run to the end of the turn. Text before the first `[TOOL_CALLS]` is prose.
Both markers are special tokens in the vendor's tokenizer, so `[ARGS]` is declared inside the block, and the decode
keeps it. If any call of the block fails to read, the whole block is malformed and nothing of it is taken.

The older form, one marker then a JSON list of calls (`[TOOL_CALLS][{"name": ..., "arguments": {...}}]`, no `[ARGS]`:
Voxtral's), is the JSON-list dialect with this marker. An id of either is nine letters and digits, the only form the
vendor's own checks take back with a result (mistral-common 1.12.0 `protocol/instruct/validator.py`, `^[a-zA-Z0-9]{9}$`).
"""
import hashlib
import json
import re

from neurobrix.serving.tool_calls.parsers.base import ParseResult, ToolCall, ToolCallParser
from neurobrix.serving.tool_calls.parsers.jsonlist import JsonListToolCallParser
from neurobrix.core.module.tokenizer.chat_template import DECLARED_TOOL_MARKERS

_OPEN, _END_MARKER = DECLARED_TOOL_MARKERS["mistral_args"]
_ARGS = "[ARGS]"
_NAME_RE = re.compile(r"[^\s\[\]{}]+")


class MistralToolCall(ToolCall):
    """A call whose id has the vendor's form."""

    def call_id(self, request: str, index: int) -> str:
        return hashlib.sha256(super().call_id(request, index).encode()).hexdigest()[:9]


def _call(piece: str):
    """One `NAME[ARGS]{...}` piece read as a call, or None (a piece with no `[ARGS]` has no JSON to read)."""
    name, _, raw = piece.partition(_ARGS)
    name = name.strip()
    if not _NAME_RE.fullmatch(name):
        return None
    try:
        arguments, end = json.JSONDecoder().raw_decode(raw.lstrip())
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict) or raw.lstrip()[end:].strip():
        return None
    return MistralToolCall(name=name, arguments=arguments)


class MistralArgsToolCallParser(ToolCallParser):
    format_name = "mistral_args"
    start_marker = _OPEN
    end_marker = None
    inner_markers = (_ARGS,)

    def parse(self, text: str) -> ParseResult:
        result = ParseResult()
        at = text.find(_OPEN)
        if at < 0:
            at = text.find(_ARGS)          # a call whose opener was lost: malformed, never prose
            if at < 0:
                result.prose = text.strip()
                return result
            result.prose, result.malformed = text[:at].strip(), [text[at:]]
            return result
        result.prose, block = text[:at].strip(), text[at + len(_OPEN):]
        calls = [_call(piece) for piece in block.split(_OPEN)]
        if any(c is None for c in calls):
            result.malformed.append(_OPEN + block)
            return result
        result.calls.extend(calls)
        return result


class MistralListToolCallParser(JsonListToolCallParser):
    format_name = "mistral_list"
    start_marker = _OPEN
    start_markers = (_OPEN,)
    call = MistralToolCall
