# Serving and chat

`neurobrix run` loads a model, runs one request and exits. `neurobrix serve` starts a **daemon**: a background process
that loads one model once and answers requests over a local socket until it is stopped or stays idle too long.
`neurobrix chat` is an interactive client of that daemon for models that answer in text, and `neurobrix stop` ends it.

```bash
neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0     # load once; returns when the model is loaded
neurobrix chat                                      # multi-turn chat with the loaded model
neurobrix run --prompt "What is a KV cache?"        # answered by the daemon (same model)
neurobrix stop                                      # unload and exit
```

The wire format (framing, every method's fields, error strings, versions, the ready record) is specified in
[the daemon wire protocol](reference/wire-protocol.md). This page describes what the commands do, what "warm" means,
and how the conversation and its KV cache behave today.

---

## Commands

### `neurobrix serve`

```bash
neurobrix serve --model <name> [--hardware <profile>] [--timeout <seconds>] [--foreground]
                [--compiled | --sequential | --triton | --triton-sequential]
                [--http [--http-host <address>] [--http-port <port>] [--api-key-file <file>]]
                [--ready-fd <fd>] [--ready-file <path>]
```

| flag | meaning | default |
|---|---|---|
| `--model` | the model name (as `neurobrix list` shows it); required | - |
| `--hardware` | hardware profile ID | the machine's hardware profile: created once on the first launch on a machine that has none, read on every later launch |
| `--timeout` | idle timeout in seconds for this launch (overrides `idle_timeout_s`; see [Lifecycle](#lifecycle)) | `idle_timeout_s` (`1800` in `config/system.yml`) |
| `--foreground` | serve in this process and block the terminal | off: the daemon goes to the background |
| `--compiled` | PyTorch engine, fused graph | the default where PyTorch is installed |
| `--sequential` | PyTorch engine, one operation at a time (debugging) | - |
| `--triton` | NeuroBrix Triton engine | the default where PyTorch is not installed |
| `--triton-sequential` | Triton engine, one operation at a time (debugging) | - |
| `--http` | also serve the [OpenAI-compatible HTTP API](#openai-compatible-http-api) on this daemon | off |
| `--http-host` | address of the HTTP API (with `--http`); an address other than loopback needs `--api-key-file` | `serving.http_host` (`127.0.0.1`) |
| `--http-port` | port of the HTTP API (with `--http`) | `serving.http_port` (8765) |
| `--api-key-file` | a file holding the API key the HTTP API requires (`Authorization: Bearer`) | - |
| `--ready-fd` | POSIX: an inherited pipe fd; the ready record (one JSON line) is written there once the daemon accepts, then the fd is closed | - |
| `--ready-file` | a file the ready record is written to, whole, once the daemon accepts | - |

At most one engine flag may be given; two or more are refused. When none is given, `serve` prints which engine it chose.
Choosing an engine whose branch is not installed (the PyTorch engine without PyTorch, a Triton mode without Triton) is
refused by name before the daemon starts. `--http-host`, `--http-port` or `--api-key-file` without `--http` is refused.

`serve` refuses to start (exit code 1) when a daemon of the same instance is already running.

Without `--foreground`, `serve` starts the daemon in the background, waits until the model is loaded and the socket
accepts, then prints one of:

```
Serving <model> (<family>, warm serving) - neurobrix chat to talk, neurobrix stop to end.
Serving <model> (<family>, cold serving) - neurobrix chat to talk, neurobrix stop to end.
Error: the daemon did not start: <error>
```

(with `--http`, a second line `OpenAI-compatible API: <base_url>`), and exits 0 (loaded) or 1 (failed). With `-v` it
also prints the daemon's PID and the path of its log file. `warm` and `cold` are explained in [Warm and cold serving](#warm-and-cold-serving).
On Linux the background daemon is a fork of the `serve` process; on macOS and Windows it is a new process running
`neurobrix serve ... --foreground` (with the same model, the resolved hardware profile, engine and timeout).

`--ready-fd` and `--ready-file` are for programs that launch the daemon themselves; the daemon also prints the ready
record on its own stdout as one line `NBX-READY <json>` (the terminal under `--foreground`, the log file otherwise). See [Readiness](reference/wire-protocol.md#7-readiness).

### `neurobrix chat`

```bash
neurobrix chat [--max-tokens N] [--temperature T] [--repetition-penalty P]
```

| flag | meaning | default |
|---|---|---|
| `--max-tokens` | maximum tokens per answer | the model's default |
| `--temperature` | sampling temperature | the model's default |
| `--repetition-penalty` | repetition penalty (1.0 = none) | the model's default |

`chat` needs a running daemon (otherwise it prints how to start one and exits 1) whose model answers in text: a
language model, or one that sees or hears (otherwise it tells you to use `neurobrix run` and exits 1). It then reads lines from the terminal; each line is one
user message, and the full answer is printed when it is complete (chat answers are not streamed).

| command inside chat | effect |
|---|---|
| `/new` | start a new conversation: the daemon's message history is cleared |
| `/context` | number of messages, tokens, percentage of the ceiling and tokens held by the cache (see [The `/context` figure](#the-context-figure)) |
| `/image <file>`, `/video <file>`, `/audio <file>` | add the file to your next message, for a model that sees or hears; several may be added, each stays where it was said for the rest of the conversation |
| `/status` | model, family, engine mode and the device memory in use |
| `/quit`, `/exit`, `/q` | leave chat (the daemon keeps running) |

End-of-file or Ctrl-C also leaves chat. Before a turn passes the session's ceiling the conversation is compacted, and
chat says so in one line (see [When the conversation outgrows the cache](#when-the-conversation-outgrows-the-cache)).

A coding agent that works in a project with tools is not part of the engine. NBX Code, a local coding agent, is
coming soon: it will run against `neurobrix serve`, on your machine.

The chat banner shows the served model's one name (its hub name) and the slash commands.

### `neurobrix stop`

```bash
neurobrix stop
```

No flags. When no daemon is running it says so, removes the instance's leftover files (socket, pid, port file) and
exits 0. Otherwise it escalates:

1. a `shutdown` request on the socket (3 s socket timeout), then up to 5 s for the process to exit;
2. a termination signal (`SIGTERM`), then up to 3 s;
3. a forced kill (`SIGKILL`; `taskkill /F` on Windows).

It then removes the instance's files. If the process is still alive it prints the command to kill it by hand and
exits 1.

### `neurobrix run` while a daemon is running

- When `--model` is omitted, `run` takes the model of the running daemon.
- When the daemon serves the same model, `run` sends its request to the daemon (`Using the running daemon (PID ...)`)
  with its sampling (`--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--max-tokens`), size, step,
  guidance, seed, chat, mode, speaker and audio flags. Image, video and audio results are saved by the
  daemon at the `--output` path; text is printed on stdout and not written to `--output`.
- When the daemon serves another model, `run` refuses to load a second copy beside it and tells you to stop it or
  serve the model you asked for. When the daemon serving the same model answers with an error, `run` prints
  `Error: the daemon answered: ...` and exits 1; it does not load the model a second time.
- `run --certified-only` and `run --turns` are never answered by a daemon: both are refused while one is running.

### Several daemons

One daemon serves one model. The environment variable `NBX_SOCKET_PATH` names an **instance**: set it to the same path
for the `serve` and for every client command of that daemon, and two daemons with different paths run side by side.
Unset, the default instance is used. See [Where the daemon listens](reference/wire-protocol.md#1-where-the-daemon-listens).

---

## Lifecycle

1. **Load.** The daemon writes its pid file, then: finds the model, reads its container, loads the hardware profile,
   opens the sub-components the model declares (a daemon that cannot get one never becomes ready), solves the Prism
   plan once **for serving** (see below), applies the profile's CPU settings, loads the runtime package and runs the
   executor's one-time setup. For a warm plan of the `llm` family it runs one one-token generation (`"warmup"`) so that
   the weights are on the device before the first request. A video container is planned with the frame count and
   temporal compression its container declares. The daemon's log holds the line
   `<model> | <profile> | <strategy> | Ready in <s>s`.
2. **Listen.** It binds its socket, says it is ready, and accepts connections. Each connection gets its own thread.
3. **Serve.** A connection may send any number of requests, one after another.
4. **Exit.** On a `shutdown` request, on `SIGTERM`/`SIGINT`, or on the idle timeout. Before exiting it stops every
   running operation, waits up to `serving.drain_timeout_s` for their replies to be delivered, closes the connections and
   removes its socket, pid and port files. On a `shutdown` request it also unloads the weights.

**Serve by default, `--ephemeral` to unload.** `neurobrix run` keeps the model weights loaded through the serving daemon
for all models and all inputs until you run `neurobrix stop` or the idle timeout elapses. `--ephemeral` (or
`NBX_EPHEMERAL=1`) is the only flag that runs one request and unloads immediately.

**Idle timeout.** As a safety net so an idle model does not hold VRAM indefinitely, the daemon exits after
`idle_timeout_s` seconds without a request or open connection (default `1800` seconds / 30 minutes, shipped in
`config/system.yml` under `serving.idle_timeout_s`). Change the machine setting persistently with
`neurobrix config set idle_timeout_s <seconds>` (read it with `neurobrix config get idle_timeout_s`), or override it for
a single launch with `neurobrix serve --timeout <seconds>`. While any connection is open (a `chat` session, a running
request), the daemon does not exit.

**Load failure.** The daemon reports `failed` with the error, and exits; the launching `serve` prints the error and
exits 1. The log file keeps the daemon's output.

### Files

All in the engine home (`$NEUROBRIX_HOME`, else the `home` of `~/.neurobrix/config/paths.json`, else `~/.neurobrix`), for the
default instance:

| file | content |
|---|---|
| `daemon.sock` | the Unix socket (macOS, Linux) |
| `daemon.pid` | the daemon's PID |
| `daemon.log` | the daemon's stdout and stderr |
| `daemon.ready` | Windows only: the ready record while the launcher waits for it |

A named instance (`NBX_SOCKET_PATH=<path>`) uses `<path>` as its socket and `<stem>.pid`, `<stem>.log`,
`<stem>.ready` (and on Windows `<stem>.port`) beside it.

---

## Warm and cold serving

When the daemon loads, Prism solves the plan with `serve_mode=True`. Each plan carries a **loading mode**:

- **eager**: the daemon marks every graph executor *persistent*: weights are not released at the end of a request and
  stay on the device between requests, with the executor's compiled state. This is **warm** serving.
- **lazy**: weights are loaded when the flow needs them and released as it goes, as in a single `run`; the executor's
  setup still survives between requests, the weights do not. This is **cold** serving: every request pays the loading
  again. The daemon's log says `Cold serving - weights reload per request, setup/context persists`.

A lazy plan whose flow holds every one of its components loaded together during a request (a text decode: the
language model and its head) releases nothing between requests that the next one would not load again, so it is
served **warm** too.

In serve mode Prism prices `single_gpu` with **every weight resident** at once (the sum of all weights plus the
largest activation), not one component at a time as for a single `run`. Prism ranks the
strategies by what they do with the weights and takes the fastest plan that fits within the best rank (lower rank
first):

In the table, "cold" means cold unless the flow holds every component together (above).

| strategy | rank | loading mode when serving | daemon |
|---|---|---|---|
| `single_gpu` | 1 | eager | warm |
| `single_gpu_lifecycle` | 1 | eager | warm |
| `component_placement` | 2 | eager | warm |
| `block_scatter` | 2 | eager | warm |
| `pipeline_parallel` | 2 | eager | warm |
| `weight_sharding` | 2 | eager | warm |
| `operation_split` | 3 | eager when the plan's memory is at most 90% of the summed capacity of the plan's CUDA devices, otherwise lazy (so lazy on a device that is not CUDA) | warm or cold |
| `zero3` | 4 | lazy | cold |
| `component_placement_lazy` | 4 | lazy | cold |
| `lazy_sequential` | 4 | lazy | cold |
| `layer_streaming` | 4 | lazy (always) | cold |
| `cpu_execution` | 6 | lazy | cold |
| `cpu_streaming` | 6 | lazy (always) | cold |

**The cold fallback.** When no strategy fits under the serve-mode budgets, Prism says so in a warning and solves
again with the budgets of a single run. The plan it finds then is **lazy whatever its strategy**, so the daemon serves cold.

The result is visible in three places: the `serve` line (`warm serving` / `cold serving`), the ready record's
`"serving"` field, and the `status` method's `warm_serving` and `strategy` fields.

The plan is solved once, at load. The free memory is read from the driver at that moment: on a machine busy then,
Prism solves the plan again on the memory that is free (as it does for `run`).
A served request is armed like a `run`: when one of its components meets a device out-of-memory, the request re-plans
once and goes on from that component, and the daemon then serves under the new plan (its log says the new strategy
and whether it is warm or cold).

---

## The socket and its operations

| platform | transport |
|---|---|
| macOS, Linux | Unix domain socket, `daemon.sock` in the engine home (or `NBX_SOCKET_PATH`) |
| Windows | TCP on `127.0.0.1` only: a fixed port for the default instance, a port chosen by the OS (written to `<stem>.port`) for a named instance |

Nothing listens on a network interface unless `serve --http` opens [the HTTP API](#openai-compatible-http-api). Each message is a 4-byte big-endian length followed by
one UTF-8 JSON object of at most 64 MiB. Every request carries `protocol` (today `1`), `method` and `params`.

| method | kind | what it does |
|---|---|---|
| `generate` | work | one request of any family, as `neurobrix run` would make it; `"stream": true` sends one event per produced token before the reply |
| `chat` | work | `llm` family only: adds `message` to the daemon's conversation and answers it (see [Chat and the KV cache](#chat-and-the-kv-cache-today)) |
| `complete` | work | families that declare the `agent` mode: one answer over a message list the caller owns (roles, tool results, optional `tools`) |
| `template` | control | the model's chat template text (`""` when it has none) |
| `new_chat` | control | clears the daemon's conversation |
| `status` | control | model, profile, family, engine mode, `warm_serving`, `strategy`, device memory in use, the conversation's `context`, the live operations, the engine and protocol versions |
| `cancel` | control | stops one operation by `op_id` (below) |
| `shutdown` | control | stops running work, unloads, exits |

`chat` and `complete` read `temperature`, `repetition_penalty`, `top_k`, `top_p`, `max_tokens` and `seed`; a parameter
the engine does not read is refused by name before anything runs. The full field lists are in
[Methods](reference/wire-protocol.md#6-methods).

**One inference at a time, on one thread.** Every engine call - the load, `generate`, `chat`, `complete`,
`new_chat`, the unload - runs on one long-lived inference thread of the daemon, whichever door
(the socket or [the HTTP API](#openai-compatible-http-api)) and connection sent it: a work request that arrives while
another runs waits (its state is `queued`), with queued text-generation requests ordered by shared prompt/message
prefix (bounded by `max_skips=4`) and `load`, `unload` and `new_chat` acting as strict FIFO barriers. `status`, `cancel`, `template` and `shutdown` are answered while a
generation runs, from any other connection.

**Operations.** Every work request is an operation with an id: the client's (`op_id` in the request) or one the daemon
assigns (`<pid>-<n>`). The reply, its errors and its stream events carry it. Its state is `queued`, `running`, then one
of `completed`, `cancelled`, `orphaned` (its client went away), `stopped` (daemon shutdown) or `failed`. The daemon
remembers the last `serving.operations_retained` finished operations.

A Python program can use the client the CLI uses, `neurobrix.serving.client.DaemonClient` (`connect`, `generate`,
`generate_stream`, `chat`, `complete`, `template`, `new_chat`, `status`, `cancel`, `shutdown`, `close`).

---

## Cancellation

`cancel` with `params.op_id`, sent on a connection other than the one running the work, sets that operation's stop
flag. The autoregressive decode loops of both engines (the text generators, and the vision-language, audio-language,
encoder-decoder and text-to-speech decode loops) read the flag once per token, after the token is recorded, and end as if
their length bound were reached: the reply carries what was produced so far, with `status: "cancelled"` and `steps`.

The `cancel` answer waits until the decode loop has returned **and** every device of the plan has been synchronised, so
`cancelled` means no kernel of that generation is still running. Its `outcome` is one of:

| outcome | meaning |
|---|---|
| `cancelled` | this request stopped it |
| `already_cancelled` | an earlier cancel stopped it |
| `already_finished` | it had ended (`state` says how: `completed`, `orphaned`, `stopped`, `failed`) |
| `unknown_op` | no remembered operation has this id |
| `cancel_pending` | the stop was not honoured within `serving.cancel_ack_timeout_s`; not a confirmation |

A flow without a per-token decode loop (image or video denoising, for example) does not read the flag: the work runs
to its end and the cancel then answers `already_finished`, or `cancel_pending` if the timeout comes first.

**A client that disconnects** during a work request (its socket closes, or a stream event cannot be sent) orphans the
operation: the daemon stops it at the next token through the same flag and records it `orphaned`, never `cancelled`.
Pressing Ctrl-C in `neurobrix chat` while an answer is generated closes the client, so the daemon stops that answer
this way.

**Shutdown** stops every live operation (`stopped`), waits up to `serving.cancel_ack_timeout_s` for it, then unloads.

### Settings

The dispatcher's limits are read from the `serving:` section of `config/system.yml` (each is required; a missing or
non-positive value is refused by name):

| key | shipped value | meaning |
|---|---|---|
| `cancel_ack_timeout_s` | 120 | how long a `cancel` (and a `shutdown`) waits for the stop |
| `operations_retained` | 256 | finished operations remembered for a late `cancel` |
| `listen_backlog` | 16 | pending connections the socket queues |
| `orphan_poll_s` | 0.5 | how often a non-streamed request's connection is checked for a vanished client |
| `drain_timeout_s` | 30 | how long an exiting daemon waits for replies to be delivered |
| `ready_poll_s` | 0.5 | Windows: how often the launcher looks for the ready file |

The same section holds `kv_host_tier_mb` (shipped `null`): the cap in MB of the host memory that keeps parked
conversation pages. `null` applies the default break-even gate (uses the hardware profile budget only where
`host_tier_pays_off` holds, else off by default); a positive number (or `--hicache-l2-mb > 0` / `--hicache-l3-dir`)
forces the tier on, and `0` turns the tier off.

---

## Chat and the KV cache today

The KV cache belongs to the chat session. When the session's positions are about to be dropped, its whole pages are
parked in host memory (the KV host tier, within `serving.kv_host_tier_mb`) and copied back when a later request
continues them. There is no disk tier, and the cache is not shared between sessions.

### One conversation per daemon

The daemon holds **one** conversation (a list of user and assistant messages), created at the first `chat` request.
Every client's `chat` reads and extends that same history; `new_chat` (or `/new`) clears it. The `chat` method takes no
system message. `generate` does not touch it.

### A turn prefills only its new tokens

The session keeps its KV cache between turns. For each `chat` request the daemon:

1. appends the user message to the history;
2. renders the **whole** history with the model's chat template (with the generation prompt) and tokenizes it; a
   tokenizer without a chat template is refused;
3. checks that the conversation and the turn's `max_tokens` fit the session's ceiling (below);
4. runs one generation from those token IDs. The cache already holds the token IDs of the previous turns (the
   prompts and the answers the decode fed back); the new IDs are matched against them, and only the positions after
   the longest common prefix are prefilled. Whatever the template renders differently in an earlier turn only
   shortens the match;
5. appends the answer to the history.

Turn *n* therefore costs a prefill of its own new tokens, not of the conversation. A prefill that continues a cache
attends over the cached keys read back as whole cache pages, the keys past the true end masked, so the bytes do not
depend on where a turn ended. With a planned prefill chunk (`KVCachePlan.prefill_chunk`, chosen by Prism for a
serving daemon) a turn served from the session gives the same bytes as the same turns prefilled together **with the
same chunk boundaries**, on both engines - an equality between two reads cut at the same positions, which a
continued turn and a whole re-read of its prompt do not share (the paragraph below). `complete` keeps one cache record for the agent path the same way: a fixed system prompt and tools contract
are prefilled once.

What that reuse does not promise is the same bytes as a fresh read: a prompt whose beginning is served from the kept
cache and the same prompt read whole reach the same logits by two different sequences of operations, which do not
round alike. Where two tokens are nearly tied the answer can part at that token. Within one daemon it is deterministic: the answer is a function of
the request and of what the cache held when it arrived.

Any other request on the same engine (a `generate`, a warmup) that reuses the cache takes it from the session. The
session's pages are parked in the KV host tier first, when it has room, and the next turn that continues them copies
them back; without room, the next turn prefills the whole conversation again. A failed turn leaves the session
holding nothing.


### The cache Prism plans for serving

Prism sizes the decoder's KV cache in the plan (`KVCachePlan`), from the KV state the container declares (layers,
key-value heads, key and value head dimensions, window):

- **cost per position**: layers × key-value heads × (key dim + value dim) × the width of the compute dtype;
- **ceiling** (`max_cache_len`): when serving, as many positions as the memory left by the plan affords, capped by the
  decoder's declared window. A container whose KV state declares no window cannot be served (refused by name);
- **floor**: when serving, `2 × max_tokens + prompt_margin` positions (`prompt_margin` from the container's defaults,
  else 128; 64 positions when the container declares no `max_tokens`). A strategy whose remaining memory cannot hold
  the floor is rejected ("KV cache does not fit") and the next one is tried;
- **initial size** (`initial_cache_len`): when serving, `max_tokens + prompt_margin` positions (at most the ceiling).

For comparison, a single `run` caps the cache at that request's `max_tokens + prompt_margin` instead of the window.

### When the conversation outgrows the cache

The session's ceiling is stated when `serve` starts ("served context: up to N positions a session"): the plan's
`session_reach` (the positions a serving session holds in the room the cache was sized from, within the declared
window; its `max_cache_len` when the decoder declares no window) plus, past them, the positions the KV host tier's
share of host memory holds - the oldest pages move there and decoding goes on, exactly. The budget of a request or a
turn is counted on its real rendered prompt (the chat template's tokens). A turn whose rendered conversation plus its
reply's room (the model family's `reply_room_tokens`, or the request's or the container's `max_tokens` when smaller)
would pass it is **compacted first, and said**: the model writes its own summary of the oldest turns, which replaces
them; the system prompt and the latest turns (`keep_recent_turns`) are kept word for word, the summary opening the first
kept message. `chat` prints one line, the `chat` reply's `summarized` is `true` with its `compaction` (how many
messages, the summary, its header, and the head ready to send), and over HTTP the reply (and a stream's last chunk)
carries `compaction`, so a client that sends its own history (NeuroBrix Studio) keeps the compacted one without
composing anything: its system messages, then `compaction.messages` (the head), then what followed the first
`compaction.replaces` non-system messages it sent. A client that keeps re-sending the full history instead is not made to
pay a summary per request: the door recognises a history it already folded (the messages it told the client to replace)
and puts the same head in their place, without writing a new summary, and the reply carries the same `compaction`
again; a new summary is written only when the conversation reaches the ceiling again. The policy is the model family's data (`config/families/llm.yml`
`context.compaction`), a container may override any of it. Then a `max_tokens` past what the (compacted) prompt leaves
is **never refused**: the answer is generated up to the end of the context, ends with `finish_reason: "length"` when it
gets there, and says so (over HTTP the header `X-NeuroBrix-Note`, on a JSON answer and a stream alike; in `chat` and
`run --turns`, one line). Only a system prompt and a message that alone do not fit are **refused by name** (over HTTP
`400 context_length_exceeded`, before it runs), with the ceiling and the plan fact it comes from; the conversation is
left as it was.

Both `serve` and `run --turns` say at the start how much of the model's context this machine holds, and that a longer
conversation is compacted. With `--no-compact` (`serve`, `chat`, `run --turns`) nothing is ever summarised: every message
stays as written, and a conversation that reaches the ceiling is refused by name, with the ceiling and what to do.

`--kv-quant` chooses the format the context is held in, and the choice counts in the plan: `int8` and `fp8` take one byte
a value and a scale a row, `int4_asymmetric` half a byte and two scales a row, so the same memory holds about two or four
times the tokens of a 16-bit cache. The pages that move to host memory keep that format, 16-bit included. A running daemon
is restarted when the format asked for is not the one it serves.

### The `/context` figure

`/context` (the reply's and `status`'s `context` record) shows:

| field | content |
|---|---|
| `turns` | the number of **messages** in the history |
| `tokens` | the conversation's token count, rendered by the chat template |
| `max_context` | the session's ceiling (above) |
| `usage_pct` | `tokens / max_context`, in percent |
| `cached_tokens` | the positions the session's KV cache holds |
| `last_turn` | the last turn's `prompt`, `matched`, `prefilled`, `padded` and `held` token counts |

---

## OpenAI-compatible HTTP API

`neurobrix serve --http` opens, on the same daemon, an HTTP server that speaks the OpenAI API: the same loaded model,
the same queue and the same inference thread as the socket, so an OpenAI client, `neurobrix chat` and `neurobrix run`
share the warm weights and wait for each other.

```bash
neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --http          # http://127.0.0.1:8765/v1
```

It listens on `serving.http_host:serving.http_port` of `config/system.yml` (`127.0.0.1:8765`) unless `--http-host` /
`--http-port` say otherwise. An address other than loopback is refused without `--api-key-file <file>`; with a key,
every request sends `Authorization: Bearer <key>` (401 otherwise). A port already taken is refused at start, naming
the process that holds it. `serve` prints `OpenAI-compatible API: <base_url>`; the ready record and `status` carry
`http`. A request within the last `--timeout` seconds keeps the daemon from exiting idle.

### Endpoints

Which endpoints a model serves is read from its family's declaration (`config/families/<family>.yml`), not from its
name. An endpoint the loaded family does not serve answers 409 `model_does_not_serve_endpoint`, naming why.

| endpoint | served for | what runs |
|---|---|---|
| `GET /v1/models`, `GET /v1/models/{id}` | every model | the one loaded model, including `chat_template_kwargs` (sorted list of extra kwargs declared by its embedded chat template, e.g. `["enable_thinking"]`, or `[]`) and `context_length` (the positions a served session holds, for display; `null` before the model is loaded); `tool_choice`: the values the server holds for that model (`["auto", "none", "required"]` when its chat template declares a tool-call format and the grammar engine is installed, so a forced call is shaped by the grammar; without the grammar engine `["auto", "none"]`; `[]` when it takes no tools; `null` before it is loaded); `tool_choice_withheld`: each value its tool format allows that the server does not hold, with why (today only the grammar engine `nbxgrammar` missing; `{}` when nothing is withheld, `null` before it is loaded) |
| `GET /v1/capabilities` | every model | the loaded model's container-driven description: `model`, `family`, `specialties` (the list of strings its manifest declares, `[]` when it declares none; a value that is not a list of strings is `[]` with one line in the daemon's log naming the model) and `capabilities` (its modes, inputs, controls and defaults) |
| `POST /v1/chat/completions` | a family declaring the `agent` mode (`llm`) | your messages through the model's chat template (the daemon keeps no history for them); `tools` too |
| | a family declaring `chat` (`vlm`, `audio_llm`) or a multimodal family's `text` mode | the whole conversation: every message, its texts, its `image_url` and `video_url` (or `input_video`; `data:` URLs) and `input_audio` parts in the order you wrote them, a tool's result that holds an image included; `fps` is the rate a video's frames are read at; `tools` when its chat template declares a call format. What the model's own template refuses (a system text beside a sound, for one) is a 400 in its words |
| | the same, for a model that speaks (its `audio` mode) | `modalities: ["text", "audio"]` gives the reply aloud too: `message.content` holds its text and `message.audio` its sound in base64 (`data`), with the same words (`transcript`); in a stream the sound comes whole, after the text (`delta.audio`). `audio` says its `voice` (a name of the model) and its `format`, `wav` (the default) or `pcm16`; `reference_audio` (a data URL) is a voice to imitate, `task` and `language` word the turn, for a model that takes them |
| `POST /v1/completions` | `llm` | the raw prompt, no chat template |
| `POST /v1/images/generations` | a family with a prompt-only mode that writes an image (`image`, a multimodal family's `image` mode) | `data[].b64_json` (PNG); `size` = `WIDTHxHEIGHT`; `n` images, `seed`, `seed+1`, ...; extensions `steps`, `guidance_scale` |
| `POST /v1/audio/speech` | a family with a prompt-only mode that writes audio (`tts`, or a `multimodal` container declaring `topology.flow.speech`; `409 model_does_not_serve_endpoint` otherwise) | `input` spoken with `voice` as the speaker; `language`, for a model that speaks several, is the one the text is read in; `reference_audio` (a data URL) is a voice to imitate, with `reference_text`, the words it says, for a model that reads the two together; the body is WAV. When a container declares `read_aloud` (`MiniCPM-o-4_5`), `/v1/audio/speech` defaults `task` to `"read_aloud"` so `input` is read as written, while leaving `task` (and `language`) open for another creator voice task. `Ming-Lite-Omni-1.5` reads `input` verbatim when `reference_audio` and `reference_text` are given and replies otherwise; `Qwen3-Omni-30B-A3B-Instruct` has no read-aloud mode upstream and replies aloud to `input`. A voice that reads phonemes (Kokoro) also takes the keys below |
| `POST /v1/audio/transcriptions` | a family that answers an audio input with text (`stt`, `audio_llm`) | the uploaded `file` (multipart), a sound file: the sound track of a video is not read; `audio_llm` needs `prompt`, its instruction, and a Whisper model takes it as a text the recording continues; `response_format` `json` or `text` |
| `POST /v1/embeddings` | a family declaring an `embedding` output - none today | refused by name |

A voice that reads phonemes takes, in `POST /v1/audio/speech`:

| Key | What it says |
|---|---|
| `voice` | a voice's name, several between commas (their mean), the file of a voice as a data URL (`language` is then required), or `{"mix": [names and data URLs]}`; a path of the server is never read |
| `speed` | how fast it speaks, 1 as recorded, above faster; or a table by the number of phonemes said at once, `"0:1.0,80:1.2"` |
| `split_pattern` | the expression the text is cut by, in the place of the model's own; `""` cuts it nowhere |
| `tagger` | `default` or `transformer`: the network that names the nature of each English word |
| `input_type` | `phonemes`: the `input` is said as it is, already in phonemes |
| `phonemes_only` | `true`: the answer is JSON, the text and the phonemes of each part said at once, and no sound |
| `word_timestamps` | `true`: the answer is JSON, the sound in base64 (`audio`) with the text, the phonemes and, in English, when each word is said |

A voice drawn code by code takes these:

| Key | What it says |
|---|---|
| `language`, `tts_model` | the language of the text, and which of its speech models speaks, for a voice that holds several (Chatterbox) |
| `text_reading` | how the text is read, where the creator wrote several programs: `capitals_kept` with `tts_model` `v3` (Chatterbox) |
| `exaggeration` | how strongly it acts the text, 0.5 as recorded (Chatterbox) |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `max_tokens` | its draws, those its creator's program reads |
| `input_audio` | a sound (a data URL) said again in the voice of `reference_audio`, in the place of `input` (Chatterbox) |
| `reference_audio`, `reference_text` | one recording and its words, or a list of each, in the same order (OpenAudio-S1) |
| `voice`: `"none"` | the text in no voice of the model's list (Orpheus) |
| `task` | the creator voice task (`read_aloud`, `default`, `omni`, `audio_assistant`, ...), for a model that declares `voice_prompts`; defaults to `read_aloud` on `/v1/audio/speech` when the container declares it and `input` is read aloud (`MiniCPM-o-4_5`) |

`GET /v1/capabilities` says in `speech` which of them the loaded model reads. The other models ignore them.

`stream: true` sends the WAV while it is made, for a voice whose creator gives its sound piece by piece (`speech.stream` in
the capabilities): Kokoro a segment of the text at a time, Orpheus a window of its audio tokens, VibeVoice the sound of each
token. The samples are the whole file's own; the header leaves the length open, and a sound that goes past full scale is cut
there where the whole file is brought down to it. The other voices make their sound at once and answer the whole file. With
`word_timestamps` or `phonemes_only`, whose answer is JSON, it is refused (400).

Every request names the loaded model in `model`; another name answers 404 `model_not_found`. The response header
`X-NeuroBrix-Op-Id` carries the request's operation id (a client may choose it by sending the same header): the
socket's `cancel` stops it, and a client that disconnects stops it at the next token (`orphaned`).

### What is read, what is refused

An option of the engine that the loaded model, or the mode the request runs in, does not read (`negative_prompt`,
`strength`, `input_image`, `reference_audio`, `language`, `enable_thinking`, ...) is ignored, and the daemon's log says
so in one line that names the option and the model. An input the model cannot run without is refused (400, `param` names
it): `input_image` for a model that makes its video from an image, `reference_text` for a model that imitates a recording
from its sound and its words, when only the sound is given.

`/v1/videos/generations` takes the image a video starts on as `input_image` and the image it ends on as `last_image`,
together or alone, for a model its creator trained to take them (Open-Sora 2.0); `image_guidance_scale` says how strongly
they pull the video and is the model's own value when left out.
It also accepts `n` (integer >= 1) to generate several videos from one shared seed (request `seed`, else the container's
declared `seed`, else a clock seed), returning `n` entries in `data` (`b64_json`, `mime_type: "video/mp4"`). Combining
`n > 1` with `response_format: "mp4"` is refused with 400 (`param: "response_format"`) because a binary response carries
one video. For a model whose creator increments the seed per video (`seed`, `seed + 1`, ...), the same videos are
obtained with separate requests carrying those explicit seeds.

Chat and completions read `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stream`,
`stream_options.include_usage`, `tools`, `tool_choice` (`auto`, `none`, `required`, a named function),
`parallel_tool_calls: false` (with a forced call only; refused by name otherwise), `response_format` `json_schema`,
`reasoning_effort`, `user`, and the engine's `top_k` and `repetition_penalty`. A forced call and a `json_schema` answer are enforced by the
grammar engine, the `nbxgrammar` package `pip install neurobrix` installs (501 `constrained_decoding_not_installed` on a
platform it has no wheel for). A parameter the engine does
not honour is refused by name (400, `param` names it) - `stop`, `logprobs`, `n` > 1, `frequency_penalty` /
`presence_penalty` other than 0, `logit_bias`, `response_format` `json_object` (no schema to enforce). Their neutral
values (`n: 1`, `stop: null`, ...) are
accepted. A request that finds `serving.http_max_queued` others already waiting gets 429 `server_busy`. Among queued text-generation requests ahead of any lifecycle barrier (`load`, `unload`, `new_chat`), the inference worker prefers requests sharing the longest prompt/message prefix with the previous request, bounded by `max_skips=4` to prevent starvation. An engine
failure - a device out of memory, a named refusal - answers 500 with its message, and the daemon serves on.

Errors are always the OpenAI error object: `{"error": {"message", "type", "param", "code"}}`.

### Tool calls and reasoning

The server parses the answer. The tool-call format is the one the model's chat template declares, read from the
template's markers: `<tool_call>{"name", "arguments"}</tool_call>` (JSON), `<tool_call><function=…><parameter=…>`
(XML; each value is read with its JSON-schema type from your `tools`), `<tool_call>NAME<arg_key>…</arg_key><arg_value>…
</arg_value></tool_call>` (key and value pairs, GLM's form; each value read with its type, as in XML),
`[TOOL_CALLS]NAME[ARGS]{…}` (Mistral's form, one per call), `[TOOL_CALLS][{"name", "arguments"}, ...]` (Mistral's older
form, a list), a marker token followed by a JSON list
(`<|tool_call|>[...]`), and `<|tool_call>call:NAME{key:value}<tool_call|>` (Gemma's form, a string between two `<|"|>`).
A template that declares none refuses `tools` by name. In the two forms that write a tool's
name bare before a marker token, a forced call (`tool_choice: "required"` or a named function) refuses, by name, two
tools whose names begin the same way (`read` and `read_file`): they cannot be told apart before the marker. Calls come back as
`message.tool_calls` with `finish_reason: "tool_calls"`. Under `tool_choice: "auto"`, a turn that made no call and wrote a
block that opened like a call but does not parse is asked once more with the call shaped by the grammar engine (as
`required`), so the unreadable block is never the answer, streamed or not; elsewhere (a second such block, or the
grammar engine absent and the request refused by name as for `required`) nothing is retried and a block that does not
parse is kept in `content`, never dropped. A turn `max_tokens` cut inside a call is not asked again: what was received is
the answer, with `finish_reason: "length"`. When the model writes marks around its reasoning (`<think>` … `</think>`,
`<|channel>thought` … `<channel|>`, or those its container names), the reasoning is in
`reasoning_content` and `content` holds the answer only. `reasoning_effort` and any key of `chat_template_kwargs` go to a
chat template that reads them. Send the history back as OpenAI messages (an assistant's
`tool_calls`, then `role: "tool"` messages): the template receives the arguments as objects, as it expects.

### Streaming

With `"stream": true` the answer is Server-Sent Events: `data: <chat.completion.chunk>` lines - the first with
`delta.role`, then `delta.content` / `delta.reasoning_content` as the text becomes final, each tool call whole once
its block closes (`delta.tool_calls[{index, id, type, function}]`), a last chunk with `finish_reason`, a usage chunk
when `stream_options.include_usage` is set - then `data: [DONE]`. Text is held back only while the last token may
still change it or while it could be the start of a marker: a token or a few, never the turn.

### Examples

```bash
curl -s http://127.0.0.1:8765/v1/models

curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "messages": [{"role": "user", "content": "What is a KV cache?"}], "max_tokens": 128}'

curl -sN http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "stream": true,
  "messages": [{"role": "user", "content": "Count to five."}]}'

curl -s http://127.0.0.1:8765/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "prompt": "a lighthouse at dusk"}' \
  | python3 -c 'import sys, json, base64; open("out.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

curl -s http://127.0.0.1:8765/v1/audio/transcriptions -F model=openai/whisper-large-v3-turbo -F file=@speech.wav

curl -s http://127.0.0.1:8765/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "hexgrad/Kokoro-82M", "input": "Hello from NeuroBrix.", "voice": "af_heart"}' -o hello.wav
```

With the OpenAI Python client (`pip install openai`, on the client side; the engine does not need it):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")   # the key file's content when the door has one
model = client.models.list().data[0].id

tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather of a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
reply = client.chat.completions.create(model=model, tools=tools,
                                       messages=[{"role": "user", "content": "Weather in Paris?"}])
print(reply.choices[0].finish_reason, reply.choices[0].message.tool_calls)

for chunk in client.chat.completions.create(model=model, stream=True,
                                            messages=[{"role": "user", "content": "Tell me a story."}]):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Settings

In the `serving:` section of `config/system.yml`, read when the door opens (each is then required):

| key | shipped value | meaning |
|---|---|---|
| `http_host` | `127.0.0.1` | default address |
| `http_port` | 8765 | default port (not 5000 or 7000, which macOS's AirPlay receiver holds) |
| `http_max_queued` | 8 | HTTP requests allowed to wait at once (both doors' waiting requests counted); one more gets 429 |
| `http_max_body_mb` | 64 | the largest request body (an upload, a base64 image) |

A served request gets the same in-run re-plan as `neurobrix run`: a component that meets a device out-of-memory is
re-planned once and the request goes on (see [Warm and cold serving](#warm-and-cold-serving)). A request that still
does not fit answers 500 with the named refusal, and the daemon stays loaded.

---

## Examples

A warm language model, a few turns, then stop:

```bash
neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --timeout 3600
neurobrix chat --max-tokens 256 --temperature 0.7
#   You: What is a KV cache?
#   You: /context
#   You: /new
#   You: /quit
neurobrix stop
```

The Triton engine and an explicit hardware profile:

```bash
neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hardware v100-32g --triton
```

Two daemons side by side (one model each):

```bash
NBX_SOCKET_PATH=/path/to/llm.sock   neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
NBX_SOCKET_PATH=/path/to/image.sock neurobrix serve --model PixArt-alpha/PixArt-Sigma-XL-2-1024-MS
NBX_SOCKET_PATH=/path/to/llm.sock   neurobrix chat
NBX_SOCKET_PATH=/path/to/image.sock neurobrix run --prompt "a lighthouse at dusk" --output lighthouse.png
NBX_SOCKET_PATH=/path/to/llm.sock   neurobrix stop
NBX_SOCKET_PATH=/path/to/image.sock neurobrix stop
```

From Python, a streamed generation cancelled from a second connection:

```python
import threading
from neurobrix.serving.client import DaemonClient

work = DaemonClient(); work.connect()
control = DaemonClient(); control.connect()

def stop_soon():
    print(control.cancel("my-op"))           # {'outcome': 'cancelled', 'op_id': 'my-op', ...}

for kind, event in work.generate_stream("Tell me a long story.", op_id="my-op", max_tokens=512):
    if kind == "token":
        print(event.get("text", ""), end="", flush=True)
        if event["step"] == 20:
            threading.Thread(target=stop_soon).start()
    else:
        print("\n", event["status"], event.get("steps"))   # "cancelled" and the tokens produced
work.close(); control.close()
```

## Slow-plan consent gate (HTTP `409 Conflict`)

When `neurobrix serve --http` is started without `--accept-slow` and Prism selects a last-resort slow plan (Prism strategies `zero3`, `layer_streaming`, or on an accelerator machine `cpu_execution` / `cpu_streaming`; a plan that computes on the cards never asks, whatever its estimate):

- Read-only endpoints **`GET /v1/models`** and **`GET /health`** **never** return `409`.
- Generation / inference endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/embeddings`, `/v1/videos/*`) return **`409 Conflict`** (`Content-Type: application/json`) with a flat JSON object:

```json
{
  "error": "slow_plan_consent_required",
  "model": "Qwen/Qwen2.5-32B-Instruct",
  "strategy": "cpu_offload",
  "strategy_label": "CPU offload (weights streamed from system RAM)",
  "estimate_s": null,
  "estimate_display": null,
  "estimate_rate": null,
  "message": "Loading Qwen/Qwen2.5-32B-Instruct requires CPU offload (weights streamed from system RAM) (no estimate). This may take a very long time. Resend with X-NeuroBrix-Accept-Slow: 1 to proceed."
}
```

A daemon's plan is priced for its whole session rather than for one request, so the served answer carries no estimate: `estimate_s`, `estimate_rate` and `estimate_display` are `null`, and the message says "no estimate". The same holds whenever hardware measurements cannot support an estimate.

To consent and proceed, resend the same request with either:
1. **Header (preferred):** `X-NeuroBrix-Accept-Slow: 1` (accepts `"1"`, `"true"`, or `"yes"`, case-insensitive), or
2. **JSON body fallback:** `"accept_slow": true` (validated as boolean and stripped before generation parameters are forwarded).

Once consented for a served model instance (or when the daemon is launched with `neurobrix serve --accept-slow`), subsequent requests to that served model proceed without prompting again.
