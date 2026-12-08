#!/usr/bin/env python
"""The certification CENSUS: every kernel x shape x dtype key the catalogue demands of ONE
hardware profile, read from graphs, never from weights, without a card.

The doctrine (the owner, 2026-09-21): certification has three stages. CENSUS — each machine
enumerates, for its own hardware profile, the keys the catalogue demands; the keys are derived
the way the launcher derives them, through a shape-only pass that carries the machine's plan,
strategy, ladder rung and tile unit. CERTIFICATION — the keys are swept and oracle-proven on
synthetic tensors (`neurobrix autotune certify --census <this file>`). VERIFICATION — one judged
run per served mode at zero miss; a miss is a census defect.

How the shape-only pass works: the engine runs as a SHADOW (`triton/census.py`, requested by
the CLI under NBX_CENSUS=1 and installed by the Triton branch at the engine choice): no device
memory, no launch, no value, no weight file — the allocator answers fake pointers, the launcher
answers None, every autotuned kernel's `run` answers None behind the one wrapper that forms and
records its key (`_configs.run_with_notice`, the same door the live record uses), value reads
answer zero, and each component's parameters are shadow tensors shaped from the graph's own
param specs. The run is started with NO visible device (`CUDA_VISIBLE_DEVICES=`), which is the
door: whatever the stack does, no context can exist on a card. The profile is the census's
INPUT (`--hardware <profile>`); the plan, the strategy, the rung and the tile unit are the
engine's own for that profile, because the engine solves them itself from the profile and the
graphs.

A frozen dimension where a symbolic one is expected is detected BEFORE any key is harvested
(`tools/where_the_symbol_chain_breaks.py`: a declared input symbol whose chain breaks on a
literal written into a shape, or that no op ever carries): such a container is marked for
rebuild and contributes no key — Qwen3-Omni's view carried its build length 23, and a census
that harvested it would certify shapes the model can only meet at one request. The list this
produces is the hub's honest rebuild queue.

The proof (the only honest one): the census of a model already run must contain every key that
model's replay cache holds, and nothing it cannot reach. First landed 2026-09-21: TinyLlama, six
keys, shadow == live served set == replay set. `--prove <replay dir or census file>` runs that
comparison here.

    python tools/certified_census.py --hardware default-c5d28c27 --out nbx/campaigns/.../census.json
    python tools/certified_census.py --hardware default-c5d28c27 --models TinyLlama-1.1B-Chat-v1.0 --prove ~/.neurobrix/replay_cache/...

The request each model is shadowed at is DERIVED from the current container's build, by the
one derivation the regression matrix (the verification) uses too (`tools/container_request.
derived_request`): the family's judged request — the calibration section of `config/families/
<family>.yml` plus the campaign's media and bounds (`precision_zoo_campaign.request_args`) — at
the container's off-build size for a family whose request names one. A request-dependent
dimension (a prompt's token count, a step count, a height) enters the key exactly as the
launcher forms it: the key is EXACT today, nothing buckets it, so the census covers the requests
it is given and says so in `models[*].requests`.

A request table (`--requests-json`, whole requests per model) is accepted only where its SIZE
equals the derived one; its other flags (a prompt, a seed, a step count) are the table's. A
table that disagrees is REFUSED for that model, by name, before any shadow runs — never its
size taken silently, never the derived one either. Measured 2026-09-28: Sana_1600M_1024px_
MultiLing was rebuilt (build 960x1088); the census took 768x1024 from a table written from
the OLD container while the matrix derived 704x1088 from the new one — 72 keys certified for a
request the verification never makes, 42 keys the zero-miss verification met uncertified.
`--extra` may not carry a size flag for the same reason. The census's own extra request (the
family's tiling probe) is the census's, not the table's, and is kept.
"""
from __future__ import annotations

import shlex
import argparse
import datetime as _dt
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL_REV = "unset"                                           # the table's `tool` column, set by main()
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))

import precision_zoo_campaign as _zoo                       # noqa: E402  (run_group, CACHE)
import container_request as _request                             # noqa: E402  (the request the container's build gives)
import where_the_symbol_chain_breaks as _chain              # noqa: E402  (analyse)

# Honor NEUROBRIX_CACHE (cache_dir's env door), so a census can run over a
# redirected graph-only cache — the whole hub catalogue, extracted without
# weights — not only what sits in the default ~/.neurobrix/cache. _zoo.CACHE
# is hardcoded to the default and does not see the env.
from neurobrix.core.paths import cache_dir as _cache_dir
from one_name import cli_name  # noqa: E402  (the one name a command line passes; tools/one_name.py)
CACHE = _cache_dir()
FORMAT = "nbx-census/1"
#: The engine modes that hand keys to the Triton launcher — the served modes a census covers.
#: The ATen modes (compiled, sequential) launch no NeuroBrix kernel and form no key.
MODES = {"triton": ["--triton"], "triton-sequential": ["--triton-sequential"]}


def _family(model: str) -> str:
    return json.loads((CACHE / model / "manifest.json").read_text()).get("family", "")


def _device_count(hardware: str) -> int:
    """The profile's device count — the shadow's `device_count()` answer. A profile that does
    not load, or declares no device, refuses here: a one-card census taken in silence for a
    four-card profile would be wrong at every placement."""
    from neurobrix.triton.prism.loader import load_profile
    n = len(load_profile(hardware).devices)
    if n < 1:
        raise SystemExit(f"profile {hardware!r} declares no device; the census needs the machine's cards")
    return n


def frozen_dims(model: str) -> list:
    """Rows where a declared input symbol is LOST: its chain breaks on a literal equal to its
    build value that is not a weight extent (the tool's own 'clean' class — a literal that is
    also a weight extent is read one by one, never counted), or no op ever carries it."""
    rows = []
    for gp in sorted((CACHE / model / "components").glob("*/graph.json")):
        for r in _chain.analyse(gp):
            if r.get("error"):
                # A graph the analyser cannot read is not clean — it is unread. Said as a row
                # of its own; the model is then marked, never harvested as if inspected.
                rows.append({"component": gp.parent.name, "unreadable": r["error"]})
                continue
            b = r.get("first_break")
            # A literal standing in an output SHAPE where the input carried the symbol is a
            # lost dimension whatever else that number is: a buffer allocated at the build
            # length is frozen even when a weight shares the extent (chatterbox's 314).
            lost = r.get("never_carried") or (
                b and b.get("relation") == "v" and (b.get("lost_in") == "shape" or not b.get("literal_is_a_parameter_extent")))
            # A break on a DERIVED relation — the literal is k*v or v//k, not v — was silent.
            # The tool's reasoning for that is sound and is kept: an architecture constant can
            # coincide with an arithmetic of the symbol, so it cannot be CALLED a defect from
            # the graph alone. What was wrong is that it was called CLEAN: the row vanished,
            # the census printed `frozen: []`, and the model was harvested as if inspected.
            #
            # mochi-1-preview is the proof that the silence costs something. Its VAE breaks
            # height and width at `aten._unsafe_view::1` on `v*2` (28 for a build 14, 44 for
            # 22), 180 of its 353 five-dimensional activations carry concrete spatial dims,
            # and the consequence is measured: the profiler sizes `aten.silu::26` at
            # [1,256,84,56,88] = 0.20 GiB where the run allocates [1,128,84,480,848] = 8.15 GiB
            # — 1x128x84x480x848x2 is exactly the 8752988160 bytes the allocator refused. A
            # 40x under-estimate, a plan that cannot run, and `status: ok` over the top of it.
            #
            # So the row is REPORTED and left UNADJUDICATED rather than decided either way:
            # `?` rather than a plausible reconstruction, which is this register's own rule.
            derived = (not lost) and b and b.get("relation") and b.get("relation") != "v"
            if lost or derived:
                rows.append({"component": gp.parent.name, "symbol": r.get("symbol"), "name": r.get("name"),
                             "trace_value": r.get("trace_value"), "source": r.get("source"),
                             "never_carried": bool(r.get("never_carried")),
                             "adjudicated": bool(lost),
                             "first_break": b and {k: b.get(k) for k in ("op_uid", "op_type", "literal", "relation")}})
    return rows


def split_frozen(rows: list) -> tuple:
    """(adjudicated, unadjudicated) — a lost symbol against a derived-relation break.

    The first is a defect and queues a rebuild. The second is a QUESTION, and it is printed
    so somebody answers it; 20 of the 59 containers in this cache carry one and every single
    one of them read `frozen: []` before this split existed.
    """
    return ([r for r in rows if r.get("adjudicated") or r.get("unreadable")],
            [r for r in rows if not r.get("adjudicated") and not r.get("unreadable")])


def rungs_for(hardware: str) -> list:
    """Every rung of the commercial ladder up to the profile's card capacity (Hocine Benkelaya's tiling
    standard, 2026-09-21), the capacity itself when the ladder does not name it, then None — THE
    PROFILE'S OWN BUDGET, the plan with no door: the tile is a function of the rung, so a census that
    runs at every rung records every conv key family a user of this card model can meet, whatever the
    room reads when they run; a change of the budget rule never asks for a new census.

    The capacity: the Mac's M4 Pro (17.8 GB) plans above the ladder's 16 384 — CogVideoX-5b-I2V's
    guidance is split at every ladder rung and not at the card's own, so the run asked addmm at
    M=480 and the table held M=240 only (2026-10-14). None: a dedicated card with the whole of it
    free plans at the budget Prism derives from the profile (`memory_budget.budget_mb`: its capacity
    less the runtime's own context), which is under the nominal capacity the door would impose and
    no rung of the ladder — Wan2.2-I2V-A14B on the 32 GB V100 at the gate's request kept its guidance
    batch with the door at 32 768 MB (cross-attention softmax rows 393 216) where the card itself
    splits it (196 608 rows), and the W1 replay missed that key (2026-10-22)."""
    from neurobrix.triton.prism.loader import load_profile
    from neurobrix.triton.prism.memory_budget import memory_ladder_mb
    cap = max(int(d.memory_mb) for d in load_profile(hardware).devices)
    rungs = [r for r in memory_ladder_mb() if r <= cap]
    if cap not in rungs:
        rungs.append(cap)
    return rungs + [None]


def record_lines(path: Path) -> list:
    """The WHOLE lines of a shadow's key record (appended and flushed per key): a shadow killed in
    the middle of a write leaves a last line without its newline, which is a fragment of a key, never
    a key — dropped, and said on stderr."""
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    if lines and not text.endswith("\n"):
        print(f"[census] {path.name}: a last line without its newline dropped (a write cut short): "
              f"{lines[-1][:120]!r}", file=sys.stderr, flush=True)
        lines = lines[:-1]
    return lines


def write_json_atomic(path: Path, obj) -> None:
    """A report every reader can open whatever the exit: written beside itself, then replaced."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=1))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def shadow(model: str, request: list, mode: str, hardware: str, n_dev: int, timeout: int, log_dir: Path,
           rung_mb: int = 0, tag: str = "", walk_extents: bool = False) -> dict:
    """One shadow run; returns its keys and its fate. A failure is reported, never folded.
    `rung_mb` > 0 makes the plan budget itself at that rung (the NBX_PRISM_BUDGET_MB door).
    `walk_extents` opens the door to the value-derived extent walk (`census.walk_extent`): a
    stage whose length the flow learns only from VALUES — the speech tokens a vocoder receives
    — is run at every key class of that length instead of the one length a shadow makes. It
    costs many runs of that stage, so it is asked for on ONE rung: the classes of a request's
    own length do not move when the memory budget does."""
    suffix = (f".{tag}" if tag else "") + (f".r{rung_mb}" if rung_mb else "") + (".walk" if walk_extents else "")
    rec = log_dir / f"{model}.{mode}{suffix}.keys"
    log = log_dir / f"{model}.{mode}{suffix}.log"
    ops_rec = Path(str(rec) + ".ops")
    for old in (rec, ops_rec):
        if old.exists():
            old.unlink()
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": str(n_dev),
                "NBX_KEY_RECORD": str(rec),
                "PYTHONPATH": (f"{REPO / 'src'}{os.pathsep}{os.environ['PYTHONPATH']}"
                               if os.environ.get("PYTHONPATH") else str(REPO / "src")),
                # A shadow costs shapes: its host math is small, and a BLAS thread pool spinning
                # behind it burned 4 235 % CPU on one chatterbox shadow (64 threads at 24 % each)
                # and starved the certifiers on the cards (measured 2026-09-21 23:32). One thread.
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    if rung_mb:
        env["NBX_PRISM_BUDGET_MB"] = str(int(rung_mb))
    if walk_extents:
        env["NBX_CENSUS_EXTENTS"] = "1"
    cmd = [sys.executable, "-m", "neurobrix", "run", "--model", cli_name(model), *request, *MODES[mode], "--hardware", hardware]
    t0 = time.time()
    with open(log, "w") as fh:
        rc = _zoo.run_group(cmd, env, fh, timeout, cwd=str(REPO))
    keys = record_lines(rec)
    # (op uid, key line): the op each key was formed by, from the shadow's own record (census.set_op)
    op_keys = [tuple(l.split("\t", 1)) for l in record_lines(ops_rec) if "\t" in l]
    tail = ""
    if rc != 0:
        lines = [l for l in log.read_text(errors="replace").splitlines() if "Error" in l or "ERROR" in l]
        tail = (lines[-1] if lines else "")[:300]
    return {"mode": mode, "rung_mb": rung_mb, "rc": rc, "wall_s": round(time.time() - t0, 1), "keys": keys,
            "op_keys": op_keys, "error": tail,
            # shlex.join, not " ".join: this string is REPLAYED (verification runs the
            # census's own command), and a space-joined argv cannot be. Recorded that way,
            # `--prompt The quick brown fox ...` split at every space and only `The` reached
            # the flag — "unrecognized arguments" for 45 of the 59 censused models, found
            # 2026-09-23 when three of the ten verification cells failed rc=2. shlex.join is
            # the exact inverse of the shlex.split a shell does to it. The rack found the
            # same defect at four further sites the same day (6e921a3d, by an AST walk after
            # its own grep missed two of five).
            "command": shlex.join(cmd[2:])}


def _graph_sha(model: str) -> str:
    """A stable hash over every component graph.json of this model, so a
    rebuild (which changes a graph) invalidates exactly the keys harvested
    from it. Recorded per model in the census; a certifier or a later census
    diff can drop keys whose source graph_sha no longer matches the cache."""
    from neurobrix.kernels.census_table import container_sha     # the one hash Prism reads too
    return container_sha(CACHE / model)


def tiling_probe_spec(model: str, fam: str):
    """(spec, origin): the tiling probe the CONTAINER carries (topology.json
    extracted_values["_global"]["tiling_probe"] — the largest request the vendor documents, declared
    per model in the build's registry with its source and written by the build or the in-place
    pass; the owner's method, 2026-09-29 13:45), else the family profile's `census.tiling_probe`
    (Hocine Benkelaya's tiling standard, 2026-09-21), else ({}, None). No size lives in this tool's code."""
    topo = CACHE / model / "topology.json"
    if topo.exists():
        g = (json.loads(topo.read_text()).get("extracted_values") or {}).get("_global") or {}
        carried = g.get("tiling_probe")
        if carried:
            return dict(carried), "container"
    from neurobrix.core.runtime.output_dispatch import get_family_config
    spec = ((get_family_config(fam) or {}).get("census") or {}).get("tiling_probe") or {}
    return (dict(spec), "family") if spec else ({}, None)


def _tiling_probe(model: str, fam: str, request: list, log_dir: Path):
    """The request large enough to TILE (`tiling_probe_spec`: the container's, else the family's):
    an upscaler's input image resized to `image_px` a side, an image or video request at `height` x
    `width`. None when neither declares one."""
    spec, _origin = tiling_probe_spec(model, fam)
    if not spec:
        return None
    req = list(request)
    if spec.get("image_px") and "--input-image" in req:
        i = req.index("--input-image") + 1
        from PIL import Image
        px = int(spec["image_px"])
        out = log_dir / f"_probe_{px}px.png"
        if not out.exists():
            Image.open(req[i]).convert("RGB").resize((px, px)).save(out)
        req[i] = str(out)
        return req
    if spec.get("height") and spec.get("width"):
        for flag in ("--height", "--width"):
            if flag in req:
                j = req.index(flag)
                del req[j:j + 2]
        return req + ["--height", str(int(spec["height"])), "--width", str(int(spec["width"]))]
    return None


class RequestRefused(Exception):
    """A request the current container's build does not give — the census will not shadow it."""


def census_requests(model: str, fam: str, extra: list, table) -> list:
    """The model's ordinary request(s): DERIVED from the container's build (`container_request.
    derived_request`, the regression matrix's own derivation) plus `--extra`, or the table's,
    each of which must ask for the derived size. Raises RequestRefused naming the model, both
    sizes and how to regenerate the table; nothing is taken silently from either side."""
    try:
        derived = _request.derived_request(model, fam)
    except Exception as e:                    # said by name, never replaced by another request
        raise RequestRefused(f"{model}: the request cannot be derived from the container's build — "
                             f"{type(e).__name__}: {e}") from e
    want = _request.requested_size(derived)
    regen = (f"regenerate the table from the containers as they are now (`python tools/container_request.py "
             f"--models {model} --out <requests.json>`), or drop the model's entry and let the census derive it")
    stray = [f for f in _request.SIZE_FLAGS if f in extra]
    if stray:
        raise RequestRefused(
            f"{model}: --extra carries {', '.join(stray)} — a size is the container build's "
            f"({_request.size_text(want)}), never a flag appended to every request; drop it from --extra")
    if not table:
        # the gate cell's request too, when the model's container states gate values (container_request.gate_request):
        # the certified-only gate forms its keys (fewer frames are other shapes)
        gate = _request.gate_request(model, fam)
        if _request.requested_size(gate) != want:
            raise RequestRefused(f"{model}: the gate request asks for {_request.size_text(_request.requested_size(gate))}, "
                                 f"the judging request for {_request.size_text(want)} — a census table is taken for one "
                                 f"size per model; state the gate's frames and steps, not another size")
        return [derived + list(extra)] + ([gate + list(extra)] if gate != derived else [])
    reqs = []
    for i, req in enumerate(table):
        req = list(req) + list(extra)
        got = _request.requested_size(req)
        if got != want:
            raise RequestRefused(
                f"{model}: the request table asks for size {_request.size_text(got)} (request {i}) but the "
                f"current container's build gives {_request.size_text(want)} — the table was not derived from "
                f"this container (a rebuild since it was written?). A census at a size the verification "
                f"never runs certifies keys nobody asks for; {regen}.")
        reqs.append(req)
    return reqs


def census_model(model: str, hardware: str, modes: list, extra: list, requests: list, timeout: int,
                 log_dir: Path, rungs: list = ()) -> dict:
    fam = _family(model)
    row = {"family": fam, "status": "ok", "keys": 0, "modes": {}, "requests": [], "frozen": [], "_table": [],
           "derived_breaks": [],
           "graph_sha": _graph_sha(model)}
    try:
        # First, before the analyser and before any shadow: a refused request costs nothing.
        reqs = census_requests(model, fam, list(extra), requests)
    except RequestRefused as e:
        row.update(status="refused", refusal=str(e), requests=[shlex.join(r) for r in (requests or [])])
        return row
    _all_breaks = frozen_dims(model)
    frozen, unadjudicated = split_frozen(_all_breaks)
    row["derived_breaks"] = unadjudicated
    if any("unreadable" in r for r in frozen):
        row.update(status="unreadable", frozen=frozen)
        return row
    if frozen:
        # A frozen dimension is a rebuild item for the queue — and STILL a census: the shadow
        # runs and its keys are harvested (at the build value of the frozen dimension), so the
        # model is certified for what it can run today. Dropping it harvested nothing for 17
        # of 59 containers (2026-09-21).
        row.update(status="rebuild", frozen=frozen)
    probe = _tiling_probe(model, fam, reqs[0], log_dir)
    if probe is not None:
        reqs = list(reqs) + [probe]
        row["probe_origin"] = tiling_probe_spec(model, fam)[1]
    row["requests"] = [" ".join(r) for r in reqs]
    keys = set()
    for mode in modes:
        for ri, req in enumerate(reqs):
            _rungs = list(rungs) or [0]
            for rung in _rungs:
                res = shadow(model, req, mode, hardware, _device_count(hardware), timeout, log_dir, rung_mb=rung,
                             tag=("probe" if ri else ""),
                             # The value-derived extent walk runs on the model's own request at the
                             # top rung, always: taken without it, a census certified ONE speech
                             # length, and every audio model with a codec missed at the next one
                             # (chatterbox 32, openaudio 26, orpheus 22 misses, 2026-09-28). The
                             # reason it was once off — the 512-step tail cutting a waveform into
                             # thousands of buckets — is gone with the quarter-octave tail.
                             walk_extents=(not ri and rung == _rungs[-1]))
                res["request"] = "probe" if ri else "ordinary"
                refused = res["rc"] != 0 and "No plan fits" in (res.get("error") or "")     # Prism's capacity refusal
                if refused and (ri or rung != _rungs[-1]):
                    # A plan the solver refuses at a rung BELOW the top — a tiling probe anywhere, or
                    # the model's own request on a rung too small for it (Janus-Pro-7B and
                    # CogVideoX-5b-I2V at 4 GB, 2026-09-28) — is a legitimate arithmetic answer, not a
                    # failed shadow: no key exists for that plan, and the rungs that plan it are
                    # unaffected. Counted as a failure, it made the table keep the model's OLD rows and
                    # drop every key the other rungs formed. At the TOP rung (the profile's own budget)
                    # a refusal stays a failure: the model then cannot run on this class at all.
                    res["rc"] = 0
                    res["refused_at_rung"] = True
                row["modes"].setdefault(mode, []).append({k: v for k, v in res.items() if k not in ("keys", "op_keys")}
                                                         | {"keys": len(res["keys"])})
                keys.update(res["keys"])
                row["_table"].extend(table_rows(model, row["graph_sha"], mode, rung, res["keys"], res["op_keys"]))
                if res["rc"] != 0:
                    # A PROBE that fails is not the model failing. The probe is a SECOND
                    # request the census composes to reach the tiled shapes (a 4 096-pixel
                    # image); when the model's OWN request censused at every rung and only
                    # the probe broke, calling the model failed hides thirty-six harvested
                    # keys behind a word (PixArt x4 and Flex.1-alpha read as failed on
                    # 2026-09-22 with every ordinary rung green). It is its own status, so
                    # the gap it names — the tiled keys nobody has — stays visible without
                    # burying what was collected.
                    if ri:
                        if row["status"] == "ok":
                            row["status"] = "probe_failed"
                        elif row["status"] == "rebuild":
                            row["status"] = "rebuild+probe_failed"
                    else:
                        row["status"] = "failed" if "rebuild" not in row["status"] else "rebuild+failed"
    row["keys"] = len(keys)
    row["_keys"] = sorted(keys)
    return row


def tool_revision() -> str:
    """The census tool's tree, as the table's `tool` column: its commit, '+' when the tree differs."""
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "tools"],
                           capture_output=True, text=True).stdout.strip()
    return (head or "unknown") + ("+" if dirty else "")


def table_rows(model: str, container: str, mode: str, rung: int, keys: list, op_keys: list) -> list:
    """The census table's rows for one shadow run: one per key, with the graph ops the shadow recorded
    forming it — None for a key it formed outside any graph op (a flow's own call)."""
    from neurobrix.kernels import census_table as T
    ops_of = {}
    for op, line in op_keys:
        ops_of.setdefault(line, set()).add(op)
    rows = []
    for line in keys:
        kernel, _, key = line.partition("::")
        rows.append({"model": model, "container": container, "mode": mode,
                     "rungs_mb": [int(rung)] if rung else None, "ops": sorted(ops_of.get(line) or [None], key=lambda o: o or ""),
                     "kernel": kernel, "key": key, "dtype": T.dtypes_of(key), "tool": TOOL_REV})
    return rows


def census_memory_class(hardware: str) -> int:
    """The memory class (GB) the census is taken for: its profile's cards, one class. A census is
    per (profile, memory class) — a profile mixing classes has no single answer and is refused."""
    from neurobrix.triton.prism.loader import load_profile
    from neurobrix.triton.prism.structure import memory_class_gb
    classes = {memory_class_gb(d.memory_mb) for d in load_profile(hardware).devices}
    if len(classes) != 1 or None in classes:
        raise SystemExit(f"profile {hardware!r} spans memory classes {sorted(map(str, classes))}: "
                         "a census's coverage is per class — take it on a single-class profile")
    return classes.pop()


def directory_idents(vendor_profile: str, idents, memory_class: int) -> set:
    """The census idents the certified directory SERVES on this memory class — `--only-missing`'s
    own question (`entry_covers` on the entries the engine's loader accepts), asked with the
    directory named explicitly.

    It used to ask `lookup`, which resolves the vendor profile from the DRIVER; the census's main
    process sees no card, the resolution failed, and a bare `except: continue` turned every
    failure into "not served": the 2026-09-26 census printed "0 served, 743 to certify" over a
    directory holding thousands of entries. It also asked `any_class`, which calls an entry
    proven on a 32 GB card served to a 16 GB census. Nothing is swallowed here."""
    # the Triton branch's start-up installs nbxtensor's host services, the engine's certified directory among them
    # (neurobrix/triton/_nbxtensor_host.py); `import neurobrix` alone installs none, and the library then reads its own
    # empty store in the user's cache: every key "to certify"
    import neurobrix.triton  # noqa: F401
    from nbxtensor.ops import autotune_certified as C
    import importlib
    from nbxtensor.ops.autotune_cache import _autotuners
    vendor, _, profile = vendor_profile.partition("/")
    for mod_name in sorted({ident.partition("::")[0].rsplit(".", 1)[0]
                            for ident in idents if "." in ident.partition("::")[0]}):
        if not mod_name or mod_name.startswith("."):
            continue
        try:
            importlib.import_module(mod_name)
        except (ImportError, ValueError, TypeError):
            pass
    tuners = {qual: at for qual, at in _autotuners()}
    out = set()
    for ident in idents:
        qual, _, ktext = ident.partition("::")
        tuner = tuners.get(qual)
        if tuner is None:
            continue                          # no autotuner in this engine: nothing can serve it
        key = C.parse_key(ktext)
        if key is None:
            raise SystemExit(f"census key {ident!r} does not parse")
        entries = C._load(vendor, profile, qual, C.output_dtype(tuner, key), tuner) or {}
        if C.entry_covers(entries, C.key_repr(key), memory_class):
            out.add(ident)
    return out


def prove(census: dict, path: str) -> dict:
    """The census must contain every key the replay cache (or census file) holds, and nothing it
    cannot reach — the second half is the directory's job (`census_retire_unreachable.py`); here
    it is the keys the census has that the reference lacks, said in full."""
    src = Path(path)
    if src.is_dir():
        files = sorted(src.glob("*.json"))
        if len(files) != 1:
            raise SystemExit(f"--prove {src}: expected exactly one replay cache file, found {len(files)}")
        src = files[0]
    doc = json.loads(src.read_text())
    ref = set((doc.get("entries", doc) if isinstance(doc, dict) else {}).keys())
    have = set(census["entries"])
    return {"reference": str(src), "reference_keys": len(ref), "census_keys": len(have),
            "missing_from_census": sorted(ref - have), "beyond_reference": sorted(have - ref),
            "identical": ref == have}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hardware", required=True, help="the profile the census is taken for (config/hardware/<id>.yml)")
    ap.add_argument("--models", default=None, help="comma-separated; default: every container in the cache")
    ap.add_argument("--rungs", default="ladder", help="'ladder' (default): every rung up to the profile's capacity; 'none': the profile's own budget only; or a comma-separated list of MB")
    ap.add_argument("--modes", default="triton", help="comma-separated served modes: triton, triton-sequential")
    ap.add_argument("--extra", nargs="*", default=[], help="flags appended to every request")
    ap.add_argument("--requests-json", default=None, help='{"<model>": [[flags...], ...]} — whole requests per model; each must ask for the size '
                         'the current container\'s build gives (tools/container_request.py writes such a table)')
    ap.add_argument("--timeout", type=int, default=3600, help="per shadow run, seconds")
    ap.add_argument("--jobs", type=int, default=2, help="shadow runs in flight (CPU-bound, no card)")
    ap.add_argument("--directory", default=None, help="<vendor>/<profile> of the certified directory to measure coverage against")
    ap.add_argument("--prove", default=None, help="a replay cache dir/file or census file the census must contain")
    ap.add_argument("--table", required=True, help="<vendor>/<profile> of THE census table this census writes "
                         "(config/census/<vendor>/<profile>/<class>g.jsonl; the class is the --hardware profile's)")
    ap.add_argument("--out", default=None, help="a census report JSON beside the logs (optional: the table is the product)")
    ap.add_argument("--logs", required=True, help="where the shadow logs and key records go")
    a = ap.parse_args()
    from neurobrix import branch_door
    branch_door.choose("triton")     # the certified keys are the Triton kernels': their vendor files read whole
    global TOOL_REV
    TOOL_REV = tool_revision()
    vendor, _, profile = a.table.partition("/")
    if not vendor or not profile or "/" in profile:
        print(f"--table {a.table!r}: name the table as <vendor>/<profile>", file=sys.stderr)
        return 2
    table_cls = census_memory_class(a.hardware)
    if table_cls is None:
        print(f"--hardware {a.hardware}: its memory class cannot be read, so no table can be named", file=sys.stderr)
        return 2

    # Every input is refused BY NAME before anything runs (the tools audit, 2026-09-29): an empty
    # --models censused the whole cache, an empty --modes censused nothing and wrote every named
    # model's rows as none, a name absent from the cache ended in a traceback.
    if a.models is not None:
        models = [m.strip() for m in a.models.split(",")]
        if not a.models.strip() or any(not m for m in models):
            print(f"--models {a.models!r}: an empty name — name each model, or leave --models out for "
                  f"every container in the cache", file=sys.stderr)
            return 2
        absent = [m for m in models if not (CACHE / m / "manifest.json").exists()]
        if absent:
            print(f"--models: not in the cache {CACHE}: {', '.join(absent)}", file=sys.stderr)
            return 2
    else:
        models = sorted(p.name for p in CACHE.iterdir() if (p / "manifest.json").exists())
        if not models:
            print(f"the cache {CACHE} holds no container — a census of nothing is refused", file=sys.stderr)
            return 2
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    if not modes:
        print(f"--modes {a.modes!r}: no mode — a census that runs no shadow forms no key", file=sys.stderr)
        return 2
    for m in modes:
        if m not in MODES:
            print(f"unknown mode {m!r}; served modes are {sorted(MODES)}", file=sys.stderr)
            return 2
    per_model_requests = json.loads(Path(a.requests_json).read_text()) if a.requests_json else {}
    log_dir = Path(a.logs)
    log_dir.mkdir(parents=True, exist_ok=True)

    if a.rungs == "none":
        rungs = []
    elif a.rungs == "ladder":
        rungs = rungs_for(a.hardware)
    else:
        rungs = [int(x) for x in a.rungs.split(",") if x.strip()]
    print(f"[census] rungs: {rungs or 'the profile budget only'}", flush=True)

    # Every model's request is resolved BEFORE any shadow runs, so a stale table is refused at
    # once, by name, not hours into a census. A refused model is still written as a row (status
    # "refused", its reason) and the census's exit status says it; the others are censused.
    for m in models:
        try:
            census_requests(m, _family(m), list(a.extra), per_model_requests.get(m))
        except RequestRefused as e:
            print(f"[census] REFUSED {e}", flush=True)

    t0 = time.time()
    rows = {}
    # THE census table: a model whose own request censused replaces its rows (a rebuild replaces, never
    # adds) THE MOMENT its census ends — a certifier reading the table meanwhile certifies it without
    # waiting for the whole catalogue (the supervisor, 2026-09-28 21:56); a model whose census failed
    # keeps its previous rows, said — a failed shadow is not the knowledge that a model forms no key.
    from concurrent.futures import as_completed
    from neurobrix.kernels import census_table as _T
    table = _T.table_path(vendor, profile, table_cls)
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
            futs = {pool.submit(census_model, m, a.hardware, modes, a.extra, per_model_requests.get(m), a.timeout, log_dir, rungs): m
                    for m in models}
            for f in as_completed(futs):
                m = futs[f]
                rows[m] = f.result()
                r = rows[m]
                trows = r.pop("_table", [])
                if r["status"] == "refused":
                    continue                                  # said above, before the shadows
                print(f"[census] {m:44s} {r['family']:10s} {r['status']:8s} {r['keys']:5d} key(s)"
                      + (f"  frozen: {len(r['frozen'])} symbol(s)" if r["frozen"] else "")
                      + (f"  UNADJUDICATED: {len(r['derived_breaks'])} derived-relation break(s)"
                         if r.get("derived_breaks") else ""), flush=True)
                if r["status"] in ("ok", "rebuild", "probe_failed", "rebuild+probe_failed") and not trows:
                    # every shadow ran and none formed a key: not the knowledge that the model forms none
                    r["status"] = "no_keys"
                    print(f"[census] table {table.name}: {m} — no key formed by any shadow, its previous rows kept",
                          flush=True)
                elif r["status"] in ("ok", "rebuild", "probe_failed", "rebuild+probe_failed"):
                    removed, written = _T.replace_model(table, m, trows)
                    print(f"[census] table {table.name}: {m} — {removed} row(s) replaced by {written}", flush=True)
                else:
                    print(f"[census] table {table.name}: {m} — census {r['status']}, its previous rows kept", flush=True)

    except BaseException as e:
        # an exit through an exception still leaves a readable report that SAYS it was cut, so an
        # earlier run's report is never read as this one's (the tools audit, 2026-09-29)
        if a.out:
            write_json_atomic(Path(a.out), {"format": FORMAT, "hardware": a.hardware, "modes": modes,
                                            "interrupted": f"{type(e).__name__}: {e}",
                                            "models": {m: {k: v for k, v in r.items() if not k.startswith('_')}
                                                       for m, r in rows.items()}})
        raise

    entries = {}
    for m, r in rows.items():
        for ident in r.pop("_keys", []):
            qual, _, ktext = ident.partition("::")
            e = entries.setdefault(ident, {"kernel": qual, "key": ktext, "models": []})
            e["models"].append(m)
    from neurobrix import __version__ as engine_version
    census = {"format": FORMAT, "hardware": a.hardware, "engine_version": engine_version,
              "date": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
              "modes": modes, "rungs_mb": rungs, "wall_s": round(time.time() - t0, 1),
              "models": rows, "rebuild_queue": sorted(m for m, r in rows.items() if r["status"] == "rebuild"),
              "failed": sorted(m for m, r in rows.items() if r["status"] in ("failed", "unreadable", "rebuild+failed", "refused", "no_keys")),
              "refused": {m: r["refusal"] for m, r in sorted(rows.items()) if r["status"] == "refused"},
              "probe_failed": sorted(m for m, r in rows.items() if "probe_failed" in r["status"]),
              "entries": entries}
    if a.directory:
        cls = census_memory_class(a.hardware)
        served = directory_idents(a.directory, entries, cls)
        census["coverage"] = {"directory": a.directory, "memory_class_gb": cls,
                              "served": sum(1 for k in entries if k in served),
                              "to_certify": sorted(k for k in entries if k not in served)}
    if a.prove:
        census["proof"] = prove(census, a.prove)
    if a.out:
        write_json_atomic(Path(a.out), census)
    n_ok = sum(1 for r in rows.values() if r["status"] == "ok")
    print(f"\n[census] {len(entries)} key(s) from {n_ok} model(s); rebuild queue {len(census['rebuild_queue'])}; "
          f"failed {len(census['failed'])} (refused {len(census['refused'])}); {census['wall_s']} s; table {table}")
    if a.directory:
        c = census["coverage"]
        print(f"[census] directory {a.directory}, {c['memory_class_gb']} GB class: {c['served']} served, "
              f"{len(c['to_certify'])} to certify")
    if a.prove:
        p = census["proof"]
        print(f"[census] proof against {p['reference']}: {'IDENTICAL' if p['identical'] else 'DIFFERS'} — "
              f"{len(p['missing_from_census'])} missing from the census, {len(p['beyond_reference'])} beyond the reference")
        return 0 if p["identical"] else 1
    return 0 if not census["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
