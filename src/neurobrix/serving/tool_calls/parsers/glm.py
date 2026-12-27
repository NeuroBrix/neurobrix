"""GLM's key/value tool-call dialect (docs/design/tool-call-dialects.md).

Matches templates that instruct the model to emit (GLM-4.7-Flash's own words: "output the function name and
arguments within the following XML format"):

    <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>

A string value is written bare and any other value as its JSON (the template's `tojson(ensure_ascii=False) if v is
not string else v`). So values come out as text, exactly as written, and `typed_arguments` reads a value as JSON where
the tool's schema declares another type, as for the xml dialect. Whitespace between the pairs is allowed (other GLM
templates put newlines there), but nothing else. A broken block, or a dialect marker outside a block, is malformed,
never prose.
"""
import re

from neurobrix.serving.tool_calls.parsers.base import ParseResult, ToolCall, ToolCallParser, read_blocks
from neurobrix.core.module.tokenizer.chat_template import DECLARED_TOOL_MARKERS

_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_PAIR_RE = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_NAME_RE = re.compile(r"[^\s<>]+")
_INNER = ("<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")


def _call(body: str):
    """The call a block's body holds, or None when it does not read as one."""
    name, _, rest = body.partition("<arg_key>")
    name = name.strip()
    if not _NAME_RE.fullmatch(name):
        return None
    rest = ("<arg_key>" + rest) if _ else ""
    arguments, at = {}, 0
    while (pair := _PAIR_RE.match(rest, at)) is not None:
        key = pair.group(1).strip()
        if not key or key in arguments:
            return None
        arguments[key], at = pair.group(2), pair.end()
    return ToolCall(name=name, arguments=arguments) if not rest[at:].strip() else None


class GlmToolCallParser(ToolCallParser):
    format_name = "glm"
    start_marker, end_marker = DECLARED_TOOL_MARKERS["glm"]
    inner_markers = _INNER

    def parse(self, text: str) -> ParseResult:
        return read_blocks(text, _BLOCK_RE, _call, ("<tool_call>", "</tool_call>", *_INNER))
