# Tool-Call Dialects and Parser Architecture

Status: design note aligned with `src/neurobrix/serving/tool_calls/`.

## 1. Purpose

Chat models emit structured function calls in different text formats depending on their chat
template. The serving layer normalizes these formats into a single OpenAI-compatible tool-call
envelope (`serving/tool_calls/envelope.py`) without hardcoding model names in the engine.

## 2. Selection from Container Config

Each container declares its tool-call parser dialect in its configuration. The serving layer
dispatches to the matching parser class under `serving/tool_calls/parsers/` based on that declared
dialect name.

## 3. Supported Dialect Parsers

All parsers implement the `BaseToolCallParser` interface (`parsers/base.py`), returning extracted
tool calls (name + parsed JSON arguments) and any remaining assistant text:

- `parsers/jsonfmt.py`: JSON object or tagged JSON block tool calls.
- `parsers/jsonlist.py`: JSON array of tool-call objects.
- `parsers/xml.py`: XML-delimited tool-call tags containing function name and arguments.
- `parsers/mistral.py`: `[TOOL_CALLS]NAME[ARGS]` bracketed call dialect.
- `parsers/glm.py`: key/value structured call dialect.

## 4. Malformed Output Handling

When a model output contains no valid tool-call markers or fails argument parsing, the parser
returns the raw text as ordinary assistant content rather than crashing the serving request.
