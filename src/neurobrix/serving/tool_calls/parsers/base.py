"""Tool-call parsing contract shared by all template dialects.

A parser turns one raw assistant completion into structured tool calls.
Parsers are FORMAT-named (xml, jsonfmt), never model-named: the dialect
is a property of the chat template embedded in the build, and selection
is data-driven from that template text (see parsers.__init__).
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ToolCall:
    """One parsed tool invocation."""

    name: str
    arguments: Dict[str, Any]

    def call_id(self, request: str, index: int) -> str:
        """The id a client answers this call by, the `index`-th of `request`."""
        return f"call_{request}_{index}"


@dataclass
class ParseResult:
    """Outcome of parsing one assistant completion.

    prose      - assistant text with tool-call blocks removed.
    calls      - successfully parsed tool calls, in emission order.
    malformed  - raw block texts that opened like a tool call but did not
                 parse; the loop surfaces them and re-asks once (bounded),
                 never silently drops them.
    """

    prose: str = ""
    calls: List[ToolCall] = field(default_factory=list)
    malformed: List[str] = field(default_factory=list)


def read_blocks(text: str, block: "re.Pattern[str]", call: Callable[[str], Optional[ToolCall]], marks: Sequence[str]) -> ParseResult:
    """`text` less its `block`s, each read by `call` (None: malformed). A block cut before its end, or one of the `marks` that
    sat in no block, is malformed too, and then no call is taken: the loop asks again for the whole turn."""
    result = ParseResult()

    def taken(match: "re.Match[str]") -> str:
        one = call(match.group(1))
        (result.calls.append(one) if one is not None else result.malformed.append(match.group(0)))
        return ""
    prose = block.sub(taken, text)
    hits = [i for i in (prose.find(mark) for mark in marks) if i >= 0]
    if hits:
        result.malformed.append(prose[min(hits):].strip())
        prose = prose[:min(hits)]
    result.prose = prose.strip()
    if result.malformed:
        result.calls = []
    return result


class UnansweredToolResult(ValueError):
    """A tool message, at `index` in the conversation, whose `call_id` matches no earlier call and which names no
    function: the request's fault (the OpenAI door answers 400 naming messages[index].tool_call_id)."""

    def __init__(self, index: int, call_id: Any) -> None:
        super().__init__(f"messages[{index}].tool_call_id {call_id!r} matches no earlier tool call")
        self.index, self.call_id = index, call_id


class ToolCallParser:
    """Dialect contract. Subclasses implement parse()."""

    format_name: str = "base"
    #: The text that opens a tool-call block, and the one that closes it (None: the block runs to the end of
    #: the turn). A streaming reader holds back from the prose any suffix that could begin `start_marker`.
    start_marker: str = ""
    #: Every text that opens a block (a dialect whose model writes its marker two ways); `start_marker` first.
    start_markers: tuple = ()
    end_marker = None
    #: The markers inside a block (a dialect that separates a name from its arguments with a marker: Mistral's
    #: `[ARGS]`, a special token in its tokenizer). A decode that skipped them would join the name to its arguments.
    inner_markers: tuple = ()
    #: The text between two calls of one turn, as the dialect's grammar envelope writes it (envelope.py) and as the
    #: engine writes a past turn's calls back in the family's declared format ('': back to back).
    call_separator: str = ""
    #: The format the model's family declares for a chat template that declares no tool-call format, when this dialect
    #: is the one it names (parsers.select_parser: config/families/<family>.yml `tools.declared_format`, its `system`,
    #: `call` and `result` texts, and its `reply` form: the reserved function whose one string argument is an answer); None: the template's own dialect, whose template writes the tools
    #: and the calls itself.
    declared: Optional[Dict[str, Any]] = None

    def _declared_text(self, key: str, **values: str) -> str:
        """The declared `key` text, its {open}/{close} this dialect's call markers and its other {placeholders}
        `values`, filled in one pass (a value is never read again as a placeholder)."""
        values = {"open": self.start_marker, "close": self.end_marker or "", **values}
        return re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), self.declared[key])

    def with_declared_tools(self, messages: list, tools: Optional[list]) -> list:
        """`messages` written in the family's declared format: the tools (when given) into the system message, a past
        assistant turn's calls as the call text the model was asked to emit, after its prose (`call_separator` between
        them), and a tool's result as a user turn naming the function it answers (by its call id; the template has no
        tool role, and a result answering no earlier call is UnansweredToolResult)."""
        names: Dict[Any, Any] = {}
        out = []
        for i, m in enumerate(messages):
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    fn = c.get("function") or {}
                    names[c.get("id")] = fn.get("name")
                    args = fn.get("arguments")
                    calls.append(self._declared_text("call", name=json.dumps(fn.get("name"), ensure_ascii=False),
                                                     arguments=args if isinstance(args, str)
                                                     else json.dumps(args or {}, ensure_ascii=False)))
                text = self.call_separator.join([*([m["content"]] if m.get("content") else []), *calls])
                m = {k: v for k, v in m.items() if k != "tool_calls"} | {"content": text}
            elif m.get("role") == "tool":
                name = names.get(m.get("tool_call_id"), m.get("name"))
                if name is None:
                    raise UnansweredToolResult(i, m.get("tool_call_id"))
                m = {"role": "user",
                     "content": self._declared_text("result", name=name, content=m.get("content") or "")}
            out.append(m)
        if not tools:
            return out
        reply = self.declared["reply"]
        text = self._declared_text("system", tools="\n".join(json.dumps(t, ensure_ascii=False) for t in tools),
                                   reply=reply["name"], reply_argument=reply["argument"])
        if out and out[0].get("role") == "system":
            head, content = out[0], out[0].get("content")
            content = (f"{content}\n\n{text}" if isinstance(content, str)
                       else [*(content or []), {"type": "text", "text": text}])
            return [{**head, "content": content}, *out[1:]]
        return [{"role": "system", "content": text}, *out]

    def reply_tool(self) -> Dict[str, Any]:
        """The declared format's reply form as a tool: the reserved function whose one string argument is the answer
        (a turn under tool_choice auto calls a tool or answers through it: envelope.envelope `answers`)."""
        reply = self.declared["reply"]
        return {"type": "function", "function": {"name": reply["name"], "parameters": {
            "type": "object", "properties": {reply["argument"]: {"type": "string"}}, "required": [reply["argument"]]}}}

    def reply_text(self, call: ToolCall) -> Optional[str]:
        """The answer `call` carries when it is the declared format's reply form, else None (a call of a tool)."""
        reply = (self.declared or {}).get("reply")
        if reply is None or call.name != reply["name"] or not isinstance(call.arguments.get(reply["argument"]), str):
            return None
        return call.arguments[reply["argument"]]

    def openings(self) -> tuple:
        return tuple(self.start_markers) or (self.start_marker,)

    def kept_markers(self) -> tuple:
        """Every marker the parser reads, which a decode must keep even where the tokenizer calls it special."""
        return (*self.openings(), *((self.end_marker,) if self.end_marker else ()), *self.inner_markers)

    def parse(self, text: str) -> ParseResult:
        raise NotImplementedError
