# `--json` — one record per read command, the contract a client reads

Every read command of the CLI accepts `--json`. It then prints **exactly one
JSON object on stdout and nothing else there**; every human line the same
command would have printed goes to **stderr**. A client (a TUI, NeuroBrix
Studio, a script) reads the record and never parses prose, never guesses a
version, never re-implements an engine decision.

Each record carries two keys before its own:

| key | meaning |
|---|---|
| `schema` | `neurobrix.<command>/<version>` — the version table is `src/neurobrix/cli/json_out.py::SCHEMAS`. A version changes when a key is removed or its meaning changes; adding a key does not change it. A client refuses a schema it does not know. |
| `engine` | the engine's version (`neurobrix.__version__`) |

The gate: `tests/unit/cli/test_read_commands_speak_json.py` runs every read
command with `--json`, parses stdout, and refuses an output that does not
parse or lacks its schema (seen red on an injected stray print).

## The commands and their records (schema version 1 unless the row says otherwise)

| command | record |
|---|---|
| `info --json` (schema **2**) | `version`, `package`, `cache`, `store`, `python`, `branches{torch,triton}` (installed version or null, read from package metadata, nothing imported), `gpus[{index,name,memory_bytes,brand,architecture,unified_memory}]` (the engine's own detection, `core/prism/autodetect.detect_devices`, every vendor; `unified_memory` null when the detector does not state it), `models[{name,size_bytes}]`, `hardware_profiles[]`, and the daemon identity (`daemon_identity()` minus `engine`) — machine-readable discovery without loading a model or a compute branch |
| `list --json` (schema 2) | `models[{name,entry,name_recorded,note,family,size_bytes,license,in_store}]` — `name` is the model's one name (the hub name `import` recorded; for an entry installed before 0.6.3, its `entry` with the `note` saying how to record it; schema 1's `name` was the entry), `store_only[{name,size_bytes}]`, `store{path,files[{name,size_bytes}],bytes}` |
| `hub --json [--category C] [--search S]` | `registry`, `query{category,search}`, `total`, `models[{slug,name,category,size_bytes,license,downloads,visibility,installed}]` — the registry's own answer, `installed` read from this machine's cache |
| `inspect <path-or-model> --json` | `path`, `model`, `nbx_container_version`, `family`, `components[{name,category,neural,ops?,shards?}]` |
| `coverage [SYMBOL] [--rarest N] [--unreached] [--field KEY] --json` | `mode` ∈ `index`/`symbol`/`rarest`/`unreached`/`field`/`empty` and the mode's fields: `symbol`+`carried_by[]`, `ops[{op,containers,carried_by[]}]`, `unreached[]`+`claimed`, `declared_by[{container,values[]}]`, `distinct_ops`; always `containers` |
| `doctor --json` | `ok`, `problems[]` — the diagnosis itself stays on stderr |
| `autotune status --json` | `profile`, `directory`, `enabled`, `files`, `shapes`, `served_by_memory_class_gb{"16":n,"32":n}`, `proven_on_unknown_card`, `this_card_class_gb`, `would_be_served_here` |
| `autotune check --json` | `directory`, `files[{path,ok,shapes?,problems?}]`, `refused` |
| `run --model M … --explain-plan --json` | `model`, `strategy`, `loading_mode`, `dtype`, `why`, `candidates[{strategy,score}]`, `refused[{strategy,score,why}]`, `planned_memory_mb`, `cpu_ram_mb`, `components[{name,devices[],dtype,sharded,weight_bytes,activation_bytes,overhead_bytes,peak_op_uid,activation_profiled}]`, `op_level_tiling[]`, `component_tiling{}`, `kv_cache{max_cache_len,memory_bytes,dtype}?` (among further keys) — read from the plan, never recomputed: what is printed is what will run |
| `validate … --json` | the validation results (pre-existing) |

### `neurobrix.info/2` (contract break)

Version 1 read the accelerators from PyTorch: importing it cost a start-up
call several seconds, and it saw only what the installed torch build saw
(`gpus: []` on Apple silicon). Version 2 reads them from the detection Prism
plans from, with no framework import. Removed: `torch` (now
`branches.torch`) and `cuda_available` (a branch property, not a device one:
the devices are `gpus`). `gpus` gains `brand`, `architecture`,
`unified_memory`. A client of version 1 must read the schema field and refuse
or migrate; nothing else changed meaning.

Exit codes are unchanged by `--json`: a `doctor` with problems still exits 1,
an `autotune check` with a refused file still exits 1, a `coverage` on an
empty cache still exits 1 (its record says `mode: empty`).

## Long-running commands: one NDJSON event per phase

`import --json` does not print one record; it prints one compact JSON object
per line as the import advances (NDJSON), each with `schema`
`neurobrix.import/1`, `engine` and `event`:

| event | fields | when |
|---|---|---|
| `info` | `model`, `category`, `bytes`, `license`, `license_name`, `gated` | the registry answered |
| `license` | `license`, `accepted_via` (`--accept-license`, `NBX_ACCEPT_LICENSE=1`, `prompt`) | a gated licence was accepted; under `--json` a licence is an explicit parameter — the command never prompts, it refuses with `error` naming `--accept-license` |
| `download` | `file`, `bytes`, `total` | the real byte count, at most once a second and always at the end of the stream (a resume starts at the bytes it already had) |
| `retrying` | `file`, `attempt`, `attempts`, `bytes`, `delay_s`, `reason` | the connection or the stream broke (a read timeout, a reset, a 5xx); after `delay_s` seconds the download resumes from the `bytes` already kept, as attempt `attempt` of `attempts` — after the last one, `error` |
| `verify` | `file`, `bytes`, `total` | the archive's sha256 is being checked against the hub's: the bytes read so far, at most once a second and always at the end |
| `downloaded` | `file`, `store`, `bytes`, `reused` (only when `true`) | the archive is complete under its final name and its sha256 is the hub's; `reused: true` when it was already in the store from an earlier run and was not downloaded again |
| `extracting` | `store`, `cache` | extraction begins — into `<cache>.installing`, never under the final name |
| `extract` | `file`, `bytes`, `total` | the bytes unpacked so far out of the archive's unpacked size, at most once a second and always at the end |
| `installed` | `model`, `cache`, `already` | the model is visible under its name (`already: true` when it was there and `--force` was not given) |
| `done` | `model`, `cache`, `store` (null under `--no-keep`) | terminal, success |
| `error` | `message` | terminal, exit 1 — every refusal of the command ends in exactly one |

A stream that ends without `done` or `error` was cut. A model is visible to
`list`, `run` and a client only after its extraction succeeded: the staging
directory is renamed in one motion, and a `*.installing` directory is never
listed.

`remove --json` prints one record: `model`, `found`, `removed[{kind ∈ cache/store, path, bytes}]`.

`clean --store|--cache|--all --json` prints one record (schema `neurobrix.clean/1`), with `-y` (deletes) or `--dry-run`
(deletes nothing; under `--json` the command never prompts, so one of the two is required):

| key | meaning |
|---|---|
| `dry_run` | `true` for a preview |
| `store` | null when the store was not asked; else `dir`, `archives` (`*.nbx`), `partials` (`*.nbx.part`, an unfinished download), `unverified` (`*.nbx.unverified`, an archive whose sha256 was not the hub's), `bytes` (their total) |
| `cache` | null when the cache was not asked; else `dir`, `models` (installed models, the entries `list` shows), `bytes` (their total) |
| `freed_bytes` | the bytes removed; 0 in a dry run |

In a run the counts and bytes are what was actually removed. The cache's install leftovers (a staging tree
`<name>.installing.<host>.<pid>`, a lock, a tree renamed aside) are never removed and are named on stderr; nor is
anything else in the cache that is not a model (the processors' folder). A refusal deletes nothing, exits 1 and prints `{"schema", "engine", "error"}`: while an
import holds a model's install lock, while a partial download was written to in the last two minutes (an import may
still be downloading it), or, for the cache, while `neurobrix serve` runs. The dry run refuses the same way.
