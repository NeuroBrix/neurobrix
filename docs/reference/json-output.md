# `--json` - one record per read command, the contract a client reads

Every read command of the CLI accepts `--json`. It then prints **exactly one
JSON object on stdout and nothing else there**; every human line the same
command would have printed goes to **stderr**. A client (a TUI, NeuroBrix
Studio, a script) reads the record and never parses prose, never guesses a
version, never re-implements an engine decision.

Each record carries two keys before its own:

| key | meaning |
|---|---|
| `schema` | `neurobrix.<command>/<version>` - the version table is `src/neurobrix/cli/json_out.py::SCHEMAS`. A version changes when a key is removed or its meaning changes; adding a key does not change it. A client refuses a schema it does not know. |
| `engine` | the engine's version (`neurobrix.__version__`) |

The gate: `tests/unit/cli/test_read_commands_speak_json.py` runs every read
command with `--json`, parses stdout, and refuses an output that does not
parse or lacks its schema (seen red on an injected stray print).

## The commands and their records (schema version 1 unless the row says otherwise)

| command | record |
|---|---|
| `info --json` (schema **2**) | `version`, `package`, `cache`, `store`, `python`, `branches{torch,triton}` (installed version or null, read from package metadata, nothing imported), `supported_container_versions{min,max}` (the `nbx_container_version` range this engine loads, read from the constants its loader checks; a container outside it is refused at load), `gpus[{index,name,memory_bytes,brand,architecture,unified_memory}]` (the engine's own detection, `core/prism/autodetect.detect_devices`, every vendor; `unified_memory` null when the detector does not state it), `models[{name,size_bytes,specialties}]`, `hardware_profiles[]`, and the daemon identity (`daemon_identity()` minus `engine`) - machine-readable discovery without loading a model or a compute branch |
| `list --json` (schema 2) | `models[{name,entry,name_recorded,note,family,size_bytes,license,specialties,in_store}]` - `name` is the model's one name (the hub name `import` recorded; for an entry installed before 0.6.3, its `entry` with the `note` saying how to record it; schema 1's `name` was the entry), `store_only[{name,size_bytes}]`, `store{path,files[{name,size_bytes}],bytes}`. `specialties` (here and in `info`) is the list of strings the container's manifest declares (`[]` when it declares none; a value that is not a list of strings is `[]` with one stderr line naming the model), as the manifest says it: the engine does not judge it against a vocabulary |
| `hub --json [--category C] [--search S]` | `registry`, `query{category,search}`, `total`, `models[{slug,name,category,size_bytes,license,downloads,visibility,installed}]` - the registry's own answer, `installed` read from this machine's cache |
| `inspect <path-or-model> --json` | `path`, `model`, `nbx_container_version`, `family`, `components[{name,category,neural,ops?,shards?}]` |
| `coverage [SYMBOL] [--rarest N] [--unreached] [--field KEY] --json` | `mode` ∈ `index`/`symbol`/`rarest`/`unreached`/`field`/`empty` and the mode's fields: `symbol`+`carried_by[]`, `ops[{op,containers,carried_by[]}]`, `unreached[]`+`claimed`, `declared_by[{container,values[]}]`, `distinct_ops`; always `containers` |
| `doctor --json` | `ok`, `problems[]` - the diagnosis itself stays on stderr |
| `autotune status --json` | `profile`, `directory`, `enabled`, `files`, `shapes`, `served_by_memory_class_gb{"16":n,"32":n}`, `proven_on_unknown_card`, `this_card_class_gb`, `would_be_served_here` |
| `autotune check --json` | `directory`, `files[{path,ok,shapes?,problems?}]`, `refused` |
| `run --model M … --explain-plan --json` | `model`, `strategy`, `loading_mode`, `dtype`, `why`, `candidates[{strategy,score}]`, `refused[{strategy,score,why}]`, `planned_memory_mb`, `cpu_ram_mb`, `components[{name,devices[],dtype,sharded,weight_bytes,activation_bytes,overhead_bytes,peak_op_uid,activation_profiled}]`, `op_level_tiling[]`, `component_tiling{}`, `kv_cache{max_cache_len,memory_bytes,dtype}?` (among further keys) - read from the plan, never recomputed: what is printed is what will run |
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
| `license` | `license`, `accepted_via` (`--accept-license`, `NBX_ACCEPT_LICENSE=1`, `prompt`) | a gated licence was accepted; under `--json` a licence is an explicit parameter - the command never prompts, it refuses with `error` naming `--accept-license` |
| `download` | `file`, `bytes`, `total` | the real byte count, at most once a second and always at the end of the stream (a resume starts at the bytes it already had) |
| `retrying` | `file`, `attempt`, `attempts`, `bytes`, `delay_s`, `reason` | the connection or the stream broke (a read timeout, a reset, a 5xx); after `delay_s` seconds the download resumes from the `bytes` already kept, as attempt `attempt` of `attempts` - after the last one, `error` |
| `verify` | `file`, `bytes`, `total` | the archive's sha256 is being checked against the hub's: the bytes read so far, at most once a second and always at the end |
| `downloaded` | `file`, `store`, `bytes`, `reused` (only when `true`) | the archive is complete under its final name and its sha256 is the hub's; `reused: true` when it was already in the store from an earlier run and was not downloaded again |
| `extracting` | `store`, `cache` | extraction begins - into `<cache>.installing`, never under the final name |
| `extract` | `file`, `bytes`, `total` | the bytes unpacked so far out of the archive's unpacked size, at most once a second and always at the end |
| `installed` | `model`, `cache`, `already` | the model is visible under its name (`already: true` when it was there and `--force` was not given) |
| `done` | `model`, `cache`, `store`, `archive_kept`, `archive_removed` | terminal, success. After an install: `archive_kept: true` and `store` the archive's path when it stays (`--keep`, the `keep_archive` setting, or a `--container` the person gave, never deleted); otherwise the downloaded archive was removed once the model was installed (one copy per model), `archive_removed` names it and `store` is null. `archive_kept` and `archive_removed` are absent when nothing was installed (`already`) |
| `error` | `message` | terminal, exit 1 - every refusal of the command ends in exactly one |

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
| `store` | null when the store was not asked; else `dir` (absolute), `archives` (`*.nbx`), `partials` (`*.nbx.part`, an unfinished download), `unverified` (`*.nbx.unverified`, an archive whose sha256 was not the hub's), `bytes` (their total) |
| `cache` | null when the cache was not asked; else `dir` (absolute), `models` (installed models, the entries `list` shows), `leftovers` (models an earlier clean renamed aside and could not finish removing), `bytes` (their total) |
| `freed_bytes` | the bytes removed; 0 in a dry run |
| `kept` | `[{path, why}]`: what is left on purpose, each with its reason - an install's own staging tree, lock or tree renamed aside; the processors' folder (`cache/processors`, not a model); a symbolic link (never followed: neither the link nor its target is removed or counted); an entry that is not a model; an entry that changed or appeared after the survey a person confirmed; a lock with no owner older than 60 s (nothing holds it; its reason names the `rm -r` that removes it) |
| `failed` | `[{path, error}]`: what could not be removed (empty when all went) |
| `error` | present when anything failed: the run exits 1 and the record still states exactly what was removed |

In a run the counts and bytes are what was actually removed. A model is removed in two steps: renamed aside to
`<name>.removing.<host>.<pid>` (one rename: it is gone from its name at once), then deleted; when the delete fails the
aside copy is what is left (named in `failed`), never a model without its manifest under its own name, and a later
`clean --cache` on the same machine removes it (`leftovers`). A store file that cannot be removed is named in `failed`
and the others still go.

`clean` surveys twice: once to show what it would remove, and again after the confirmation (the same path under
`-y`), so an import or a serve started while the prompt waited is seen; only what is unchanged since the confirmed
survey is removed. The holders are read once more just before each item goes (a model's install lock and a serve that answers; a
store file's download marker): one that appeared during a long delete keeps that item, named in `kept`.

A refusal deletes nothing, exits 1 and prints `{"schema", "engine", "error"}`: while an import holds a model's
install lock; while an import holds the download marker of an archive (`<archive>.download.lock`, held from the first
byte of the download to the end of its sha256 check, whatever the age of the partial); or, for the cache, while a
`neurobrix serve` answers on its socket (a pid file and a socket file left by a daemon that died are not a running
serve). The dry run refuses the same way and creates nothing. An OS error (a home that is missing or unreadable)
prints the record with `error` - `store` / `cache` null when the error came before them - and exits 1.

`config get|set <key> [<value>] --json` prints one record: `key`, `value`, `default` (for `set`, read back after
writing). An unknown key, a value its type refuses or a missing value prints `{"error": "..."}` (with `schema` and
`engine`) and exits 1. The known keys: `keep_archive` (boolean, default `false`) - keep the downloaded `.nbx` in the
store after `import` installs the model.
