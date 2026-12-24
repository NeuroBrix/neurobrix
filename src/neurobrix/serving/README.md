# Warm Serving Daemon and OpenAI-Compatible HTTP API

Sub-engine #17 (Serving door): keeps loaded models warm between requests, manages concurrent
request scheduling and session KV caches (`session.py`), exposes an OpenAI-compatible HTTP API
(`openai_api/`), and parses structured tool calls (`tool_calls/`).

See `docs/design/prism_kv.md` and `docs/design/tool-call-dialects.md`.
