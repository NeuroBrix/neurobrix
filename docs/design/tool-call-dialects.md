# Tool-Call Dialects

## 1. Purpose

NeuroBrix parses structured tool invocations emitted by language models without hardcoding model names. All dialect parsers live under `src/neurobrix/serving/tool_calls/parsers/`.

## 2. Dialect Selection

`select_parser(template_text, family)` (`serving/tool_calls/parsers/__init__.py`) picks the parser from data:
1. It checks dialect markers present in the embedded chat template text (`BracesToolCallParser`, `GlmToolCallParser`, `XmlToolCallParser`, `JsonToolCallParser`, `MistralArgsToolCallParser`, `MistralListToolCallParser`, `JsonListToolCallParser`).
2. If no marker matches the template text, it reads `tools.declared_format` from `config/families/<family>.yml` and binds the named dialect with its declared system/call/result texts and reply shape.
3. If neither the template nor the family declares a tool contract, `select_parser` returns `None` and tool requests are refused upstream by name (zero guessing).

## 3. Parser Contract

All dialect parsers inherit from `ToolCallParser` (`serving/tool_calls/parsers/base.py`) and return a `ParseResult(prose, calls, malformed)` where `calls` is a list of `ToolCall(name, arguments)` objects in emission order.

## 4. Malformed Tool-Call Blocks

When output opens like a tool call but fails to parse, the parser places the raw block text in `ParseResult.malformed` (never silently dropping it). The serving layer (`serving/openai_api/turn.py`, `_close_block`) decides whether to surface it as assistant text, and an unconstrained turn with tools can be retried once with grammar-forced call decoding (`serving/openai_api/constraint_policy.py`, `retry_an_unparsed_call`).
