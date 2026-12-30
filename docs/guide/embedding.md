# Embed NeuroBrix in Your Application

NeuroBrix Engine is a universal local inference engine that any application (desktop app, web backend, IDE plugin, CLI tool, or agent workflow) can drive without hardcoding model names or per-family pipelines.

You can integrate NeuroBrix in two ways:

1. **Local OpenAI-compatible HTTP daemon** (`neurobrix serve --http`) for persistent warm weights, streaming SSE responses, multimodal requests, and dynamic capability discovery.
2. **Machine-readable CLI JSON** (`neurobrix info --json`, `neurobrix list --json`, `neurobrix inspect <model> --json`, `neurobrix run`) for scripting, installation management, and offline inspection.

---

## 1. Start the HTTP daemon

Launch a model with `--http` to expose the OpenAI-compatible API on `http://127.0.0.1:8765/v1`:

```bash
neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --http
```

Key server flags:

- `--http-host <host>` and `--http-port <port>`: bind address (default `127.0.0.1:8765`). Binding to a non-loopback address requires `--api-key-file <path>`, and clients must send `Authorization: Bearer <key>`.
- `--ready-file <path>`: writes a JSON readiness payload once the daemon is listening, useful for supervised subprocesses.
- `--triton` or `--compiled`: choose the Triton (`nbxtensor`, zero PyTorch) or PyTorch compute branch.
- `--quantize-weights`, `--kv-quant`, `--hicache-l2-mb`, `--hicache-l3-dir`, `--rope-factor`, `--no-compact`, `--accept-slow`: see the full [Flags Reference](../reference/flags.md).

---

## 2. Discover capabilities and flags dynamically

Never hardcode per-model or per-family option tables in your application. Query `GET /v1/capabilities` (or `GET /v1/models`) to learn what the loaded container supports, which request options and serve flags are active, and why unsupported ones are disabled.

```bash
curl -s http://127.0.0.1:8765/v1/capabilities | jq '{
  model,
  family,
  specialties,
  modes: .capabilities.modes,
  serve_options,
  thinking: .request_options.thinking,
  negative_prompt: .request_options.negative_prompt
}'
```

Each entry in `request_options` carries:

- `cli_flag`: corresponding CLI flag (for example `"--thinking/--no-thinking"`).
- `api_field`: served HTTP parameter alias when one exists (for example `"enable_thinking"`), or `null`.
- `kind`: value type (`integer`, `number`, `boolean`, `string`, `string_list`, `file_image`, `file_audio`, `file_video`, `object`).
- `supported`: `true` if the loaded container reads this option, `false` otherwise.
- `conditional` and `condition`: whether an option requires a companion input in the same request (for example `--documents` for `--citations`).
- `reason`: `null` when `supported` is `true`; otherwise a concise explanation derived from the container and family contract.
- `modes`: supported modes where the option applies.
- `default`: container default from `runtime/defaults.json` when declared, else `null`.
- `choices`: closed list of permitted values when bounded by the container or engine, else `null`.

`serve_options` reports the applicability of model-dependent `neurobrix serve` flag groups (`decode_session`, `rope_scaling`, `weight_quant`, `ssd_streaming`) with the same `supported`, `reason`, and `flags` structure.

`GET /v1/models` returns the standard OpenAI model list with `context_length`, `chat_template_kwargs`, `tool_choice`, and `neurobrix.capabilities`.

---

## 3. Text chat, streaming, reasoning, and tool calls

### curl

```bash
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is a KV cache?"}
    ],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")
model = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Check the weather in Paris."}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
)
print(response.choices[0].message)
```

### TypeScript (fetch with streaming SSE)

```ts
const baseUrl = "http://127.0.0.1:8765/v1";
const caps = await fetch(`${baseUrl}/capabilities`).then((r) => r.json());

const res = await fetch(`${baseUrl}/chat/completions`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: caps.model,
    stream: true,
    messages: [{ role: "user", content: "Explain KV cache paging in 3 bullets." }],
    max_tokens: 160,
  }),
});

const reader = res.body!.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  process.stdout.write(decoder.decode(value, { stream: true }));
}
```

---

## 4. Multimodal inputs (vision, audio, video)

For vision-language, audio-LLM, and omni containers (`capabilities.inputs.image`, `audio`, or `video` is `true`), pass base64 data URLs inside `messages`:

```python
import base64
from pathlib import Path
from openai import OpenAI

img_b64 = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")
model = client.models.list().data[0].id

reply = client.chat.completions.create(
    model=model,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": "Describe what is in this image."},
        ],
    }],
)
print(reply.choices[0].message.content)
```

---

## 5. Media generation and speech endpoints

The daemon serves the endpoints matching the loaded model's family:

- **Image generation** (`POST /v1/images/generations`):

```bash
curl -s http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ostris/Flex.1-alpha",
    "prompt": "a lighthouse at dusk",
    "steps": 20,
    "response_format": "b64_json"
  }'
```

- **Video generation** (`POST /v1/videos/generations`):

```bash
curl -s http://127.0.0.1:8765/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "zai-org/CogVideoX-2b",
    "prompt": "a hot air balloon over mountains",
    "num_frames": 17,
    "response_format": "b64_json"
  }'
```

- **Text-to-speech** (`POST /v1/audio/speech`):

```bash
curl -s http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hexgrad/Kokoro-82M",
    "input": "Hello from NeuroBrix.",
    "voice": "af_heart"
  }' --output speech.wav
```

- **Speech-to-text** (`POST /v1/audio/transcriptions`):

```bash
curl -s http://127.0.0.1:8765/v1/audio/transcriptions \
  -F "model=openai/whisper-large-v3-turbo" \
  -F "file=@recording.wav"
```

---

## 6. Handling slow-plan consent (`409 slow_plan_consent_required`)

When a model exceeds GPU VRAM and Prism plans an offload or host-streaming placement, the HTTP server refuses the first request with HTTP `409 Conflict` and error code `slow_plan_consent_required` so applications can ask the user before starting a slow run.

```ts
async function requestWithSlowConsent(url: string, body: unknown, userApprovedSlow: () => Promise<boolean>) {
  let res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.status === 409) {
    const err = await res.json();
    if (err?.error?.code === "slow_plan_consent_required" && (await userApprovedSlow())) {
      res = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-NeuroBrix-Accept-Slow": "1",
        },
        body: JSON.stringify(body),
      });
    }
  }
  return res;
}
```

When a request runs on a slow plan, the HTTP `200` response includes the `X-NeuroBrix-Slow-Plan` header naming the active placement strategy. You can also pre-approve slow plans at daemon startup with `neurobrix serve --accept-slow`.

---

## 7. Machine-readable CLI JSON

For desktop launchers, install managers, and scripts that inspect models before loading them:

```bash
neurobrix info --json                                   # engine version, GPUs, branches, installed models, daemon status
neurobrix list --json                                   # installed models with specialties and sizes
neurobrix inspect TinyLlama/TinyLlama-1.1B-Chat-v1.0 --json   # full capabilities, request_options, serve_options, licenses
neurobrix run --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --explain-plan --json
```

See [Serving and chat](../serving.md), the [Flags Reference](../reference/flags.md), and the [CLI Reference](../reference/cli.md) for complete schemas and options.
