"""Data-driven parser selection.

The tool-call dialect is a property of the chat template embedded in the
build. The caller reads the template text engine-side and passes it in;
this package never opens model files itself. No model-name branches -
the DIALECT MARKERS in the template decide (R15).
"""

from typing import Optional

from neurobrix.serving.tool_calls.parsers.base import ParseResult, ToolCall, ToolCallParser, UnansweredToolResult
from neurobrix.serving.tool_calls.parsers.braces import BracesToolCallParser
from neurobrix.serving.tool_calls.parsers.glm import GlmToolCallParser
from neurobrix.serving.tool_calls.parsers.jsonfmt import JsonToolCallParser
from neurobrix.serving.tool_calls.parsers.jsonlist import JsonListToolCallParser
from neurobrix.serving.tool_calls.parsers.mistral import MistralArgsToolCallParser, MistralListToolCallParser
from neurobrix.serving.tool_calls.parsers.xml import XmlToolCallParser

__all__ = [
    "ParseResult",
    "ToolCall",
    "ToolCallParser",
    "UnansweredToolResult",
    "BracesToolCallParser",
    "GlmToolCallParser",
    "XmlToolCallParser",
    "JsonToolCallParser",
    "MistralArgsToolCallParser",
    "MistralListToolCallParser",
    "JsonListToolCallParser",
    "select_parser",
]


#: the dialects by their format name (a family's declared format names one: config/families/<family>.yml)
_DIALECTS = {cls.format_name: cls for cls in (BracesToolCallParser, GlmToolCallParser, XmlToolCallParser, JsonToolCallParser,
                                              MistralArgsToolCallParser, MistralListToolCallParser, JsonListToolCallParser)}


def select_parser(template_text: str, family: Optional[str] = None) -> Optional[ToolCallParser]:
    """Pick the dialect the embedded template declares; for a template that declares none, the format the model's
    `family` declares for it (config/families/<family>.yml `tools.declared_format`: its dialect, the texts the engine
    writes the tools, the past calls and their results with, and its reply form, `declared` on the parser); else None.

    None means no tool contract: no chat template at all, or neither the template nor the family declares one -
    tools are refused upstream by name (ZERO FALLBACK, no guessing).
    """
    if not template_text:
        return None
    if BracesToolCallParser.start_marker in template_text and BracesToolCallParser.end_marker in template_text:
        return BracesToolCallParser()
    if GlmToolCallParser.inner_markers[0] in template_text:     # before <tool_call>: GLM's template holds both
        return GlmToolCallParser()
    if XmlToolCallParser.inner_markers[0] in template_text:
        return XmlToolCallParser()
    if "<tool_call>" in template_text:
        return JsonToolCallParser()
    if MistralArgsToolCallParser.start_marker in template_text and MistralArgsToolCallParser.inner_markers[0] in template_text:
        return MistralArgsToolCallParser()
    if MistralListToolCallParser.start_marker in template_text:
        return MistralListToolCallParser()
    if JsonListToolCallParser.start_marker in template_text:
        return JsonListToolCallParser()
    if family is None:
        return None
    from neurobrix.core.config import get_family_config
    declared = (get_family_config(family).get("tools") or {}).get("declared_format")
    if not declared:
        return None
    texts, reply = ("system", "call", "result"), declared.get("reply") or {}
    if declared.get("dialect") not in _DIALECTS or not all(isinstance(declared.get(k), str) for k in texts) or \
            not all(isinstance(reply.get(k), str) and reply[k] for k in ("name", "argument")):
        raise ValueError(f"config/families/{family}.yml tools.declared_format: `dialect` is one of {sorted(_DIALECTS)}, "
                         f"{texts} its texts and `reply` its reply form's name and argument, got {declared!r}")
    parser = _DIALECTS[declared["dialect"]]()
    parser.declared = {**{k: declared[k] for k in texts}, "reply": dict(reply)}
    return parser
