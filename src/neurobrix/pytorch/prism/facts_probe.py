"""The hardware facts Prism's time estimate reads, MEASURED (the device's speeds by nbxtensor's backend.device_measure) — ONE code for the
measuring tool (`tools/profile_facts.py`, the full measurement a committed profile records) and for the first launch on
a machine (`autodetect`, `ensure_loader_rates`: the quick measurement a generated profile records), so a machine whose
profile and vendor file carry no measured facts is measured where it runs instead of planned without them (the
maintainer's S2, 2026-10-27 22:20).

  matmul_tflops.<dtype>   a square GEMM through the Triton matmul wrapper, 2*M*N*K / time, the best of the sizes
  memory_gbps             a device-to-device copy, (read + write) bytes / time
  h2d_gbps / d2h_gbps     a copy from page-locked host memory to the card and back
  h2d_pageable_gbps       the same from ordinary host memory
  host_matmul_gflops      a float32 GEMM on the host, host_memory_gbps a host-memory copy: the LIBRARY's measures
                          (`nbxtensor.backend.host_measure`), read by owed_facts.measure_host_facts
  storage_read_gbps       a sequential read of a named file, its pages dropped first
  gemv_gbps               a decode step's matrix-vector product on each engine, the weight bytes it streams / time
  vmm_chunk_bytes         the expandable pool's chunk (R16): the LIBRARY's rule for the card's memory class
                          (`nbxtensor.memory.chunk_rule`, `ruled_chunk`) is READ; a class it does not answer is swept
                          once (`sweep_chunk`) and kept: the device's allocation granularity x k, k the smallest whose
                          map + unmap costs no more than an ordinary allocation of the same bytes (its median plus its
                          spread) — the maintainer's criterion of 2026-11-02 06:40; absent when the device has no VMM
  expert_copy             the expert store's miss copy, measured by the library next to its kernel
                          (`nbxtensor.ops.moe_device_residency.measure_miss_copy`, autodetect's first launch)
  weight_load_gbps        the ENGINE'S OWN LOADER on a component's first block weights: bytes landed / time, per engine,
                          per stored dtype, to the card ("device") and to host memory ("host": the host-held path),
                          cold (the shards' pages dropped first) and warm (the same load again)
  compiled memory         at the first --compiled launch, what the device's compiled ops hold beyond the tensors a
                          plan prices, where its vendor file does not state it (`measure_compiled_memory`, design 1815
                          §5, RL15: once, announced, kept in `measured.memory`): the op workspace and the conv3d
                          workspace (peak allocated beyond input, weight and output; CUDA, ROCm, XPU) and, on MPS, the
                          private reserve (the driver's memory beyond torch's own at a small graph's peak)

R33: torch is imported by the compiled engine's loader measurement only; a Triton process never imports it here.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# The device's speeds are measured by the library (its kernels, its copies); the page cache is evicted by it too.
from nbxtensor.backend.device_measure import copies, matmul_tflops  # noqa: E402,F401  (read here as P.copies, ...)
from neurobrix.core.runtime.io_rate import evict  # noqa: E402


def matmul_tflops_for_engine(
    dtype: str,
    sizes: Sequence[int],
    warmup: int,
    rep: int,
    engine: Optional[str] = None,
) -> Dict[str, float]:
    """Measure square GEMM TFLOP/s on the requested engine.

    When engine == 'compiled' (--compiled / --sequential, from host_footprint.engine_of), measures via
    torch.mm directly so the PyTorch branch never depends on Triton's autotune.buckets ladder. Otherwise
    delegates to nbxtensor's Triton measure.
    """
    if engine != "compiled":
        return matmul_tflops(dtype, sizes, warmup, rep)
    import torch
    if torch.cuda.is_available():
        dev, sync = "cuda", torch.cuda.synchronize
    elif getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
        dev, sync = "mps", torch.mps.synchronize
    else:
        dev, sync = "cpu", (lambda: None)
    td = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    best = 0.0
    out: Dict[str, float] = {}
    for n in sizes:
        a = torch.ones((int(n), int(n)), device=dev, dtype=td)
        b = torch.ones((int(n), int(n)), device=dev, dtype=td)
        for _ in range(max(1, int(warmup))):
            torch.mm(a, b)
        sync()
        t0 = time.perf_counter()
        iters = max(1, int(rep))
        for _ in range(iters):
            torch.mm(a, b)
        sync()
        dt = max(time.perf_counter() - t0, 1e-9)
        tflops = (2.0 * (float(n) ** 3) * iters) / (dt * 1e12)
        out[str(n)] = tflops
        if tflops > best:
            best = tflops
    out["best"] = best
    return out


def gemv_gbps(dtype: str, engine: str, k: int, n: int, reps: int) -> float:
    """The weight bandwidth one decode step's matrix-vector product reaches on the ENGINE: x[1, k] @ W[n, k]^T, the
    linear of a generated token, timed over `reps` launches; W's bytes / time. A decode is weight-bound and an engine
    reaches a fraction of the device's copy bandwidth on it (Apple silicon, 2026-10-27 23:02: Triton on the M4 Pro ~1/15 —
    Janus-Pro-7B estimated 41-47 s at the device bandwidth, measured 445 s)."""
    if engine == "triton":
        raise ValueError("facts_probe: the PyTorch Prism measures compiled GEMV only (use triton.prism.facts_probe)")
    import numpy as np
    rng = np.random.default_rng(0)
    npd = {"float16": np.float16, "float32": np.float32, "bfloat16": np.float32}[dtype]
    xs = np.ascontiguousarray((rng.standard_normal((1, k)) * 0.1).astype(npd))
    ws = np.ascontiguousarray((rng.standard_normal((n, k)) * 0.05).astype(npd))
    import torch
    dev = "cuda" if torch.cuda.is_available() else "mps"
    td = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    x = torch.from_numpy(xs).to(dev).to(td)
    w = torch.from_numpy(ws).to(dev).to(td)
    sync = torch.cuda.synchronize if dev == "cuda" else torch.mps.synchronize
    for _ in range(10):
        torch.mm(x, w.t())
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        torch.mm(x, w.t())
    sync()
    ms = (time.perf_counter() - t0) / reps * 1e3
    nbytes = w.numel() * w.element_size()
    return round(nbytes / (ms * 1e-3) / 1e9, 1)


def block_keys(root: Path, comp: str, gb: float) -> Tuple[List[str], int, List[Path]]:
    """(keys, stored bytes, shard files) — the component's first block weights, in shard order, up to `gb` GB stored.
    Refuses a component with no shard or no block weight by name."""
    from neurobrix.nbx.weight_presence import is_block_key, read_safetensors_header as _read_header
    wdir = Path(root) / "components" / comp / "weights"
    shards = sorted(wdir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"weight_load_gbps {Path(root).name}:{comp}: no shard under {wdir}")
    keys, stored, used = [], 0, []
    for sh in shards:
        header, _ = _read_header(str(sh))
        for k, info in header.items():
            if k == "__metadata__" or not is_block_key(k):
                continue
            a, b = info["data_offsets"]
            keys.append(k)
            stored += b - a
            if sh not in used:
                used.append(sh)
            if stored >= gb * 1e9:
                break
        if stored >= gb * 1e9:
            break
    if not keys:
        raise RuntimeError(f"weight_load_gbps {Path(root).name}:{comp}: the component holds no block weight to load")
    return keys, stored, used


def stored_dtype(shards: Iterable[Path], keys: Iterable[str]) -> str:
    """The safetensors dtype holding most of `keys`' stored bytes ("BF16", "F32", "F16") — a loader's rate depends on
    what it converts from (bf16 widened on the card, fp32 narrowed by numpy, fp16 as is)."""
    from neurobrix.nbx.weight_presence import read_safetensors_header as _read_header
    want, by = set(keys), {}
    for sh in shards:
        h, _ = _read_header(str(sh))
        for k, v in h.items():
            if k in want:
                a, b = v["data_offsets"]
                by[v["dtype"]] = by.get(v["dtype"], 0) + b - a
    return max(by, key=by.get)


def _compiled_loader(root: Path, comp: str, used: List[Path]):
    import torch
    from neurobrix.core.io import WeightLoader
    # the compiled engine's device as torch names it on this machine (a CUDA card, or the Apple GPU)
    tdev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if tdev is None:
        raise RuntimeError("weight_load_gbps: no accelerator torch can see for the compiled engine's device load")

    def tsync():
        from neurobrix.core.device_utils import device_sync
        device_sync(tdev)

    def make(host: bool, only: set):
        def load() -> int:
            with WeightLoader(str(root)) as ld:
                w = ld.load_component(comp, "cpu" if host else tdev, torch.float16, only=only)
            if host:
                # the compiled engine's host-held path pins what it loads (pytorch/strategies/zero3.py,
                # lazy_sequential.py: `tensor.contiguous().pin_memory()`) — a mapped view not yet read is no load
                w = {k: t.contiguous().pin_memory() for k, t in w.items()}
            tsync()
            n = sum(t.numel() * t.element_size() for t in w.values())
            del w
            return n
        return load
    return make


def weight_load_gbps(root: Path, comp: str, gb: float) -> dict:
    """{"dtype": stored dtype, "stored_bytes", "weights", engine: {"device"|"host": {"cold": GB/s, "warm": GB/s}}} —
    the engine's own loader on the component's first block weights up to `gb` GB stored, bytes LANDED per second."""
    root = Path(root)
    keys, stored, used = block_keys(root, comp, gb)
    out = {"dtype": stored_dtype(used, keys), "stored_bytes": stored, "weights": len(keys)}

    def timed(load) -> float:
        t0 = time.perf_counter()
        landed = load()
        return round(landed / (time.perf_counter() - t0) / 1e9, 3)

    for engine in ("compiled",):                 # the compiled engine's loader (the Triton one's: the Triton Prism)
        make = _compiled_loader(root, comp, used)
        # one small load first, never timed: the engine's context, its conversion kernels' compilation and its pools
        # belong to the process, not to the load (the first triton bf16 load measured 0.01 GB/s cold without it)
        make(False, set(keys[:4]))()
        make(True, set(keys[:4]))()
        out[engine] = {}
        for where in ("device", "host"):
            evict(used)
            cold = timed(make(where == "host", set(keys)))
            warm = timed(make(where == "host", set(keys)))
            out[engine][where] = {"cold": cold, "warm": warm}
    return out


def vmm_first_replay(device: int):
    """(replay s, child s) of the chunk probe's first replay, made ahead; None where the device has no VMM."""
    from nbxtensor.memory import trace_replay as T
    return None if T.vmm_granularity(device) is None else T.first_replay(device)


def best_of_unconcluded(times) -> Tuple[int, dict]:
    """The best candidate of a sweep with no chunk (`chunk_by_replay`'s times; 0 is the driver segments): the lowest
    median replay, the larger chunk on a tie (fewer mappings, the cost the sweep measures), and its spread: plain data,
    kept beside the chunk and replaced by a sweep that concludes (the maintainer, row 167: the rack's busy 4-card fresh
    home wrote 0 on its four cards, kept for ever)."""
    import statistics
    import time as _time
    off = times[0]
    med0 = statistics.median(off)
    cands = {c: v for c, v in times.items() if c and v}
    best = min(cands, key=lambda c: (statistics.median(cands[c]), -c))
    spread = {"concluded": False, "off_median_s": round(med0, 3), "bound_s": round(med0 + max(off) - med0, 3),
                  "median_s": round(statistics.median(cands[best]), 3), "low_s": round(min(cands[best]), 3),
                  "high_s": round(max(cands[best]), 3), "replays": len(cands[best]),
                  "measured": _time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    return best, spread


def ruled_chunk(device: int, memory_mb) -> Optional[int]:
    """The expandable pool's chunk the LIBRARY's rule gives `device` for its memory class (`nbxtensor.memory.chunk_rule`,
    read from the profile's `memory_mb` exactly as the library's allocator reads it): READ, never swept (OWNER RESET
    22/11 point 1; the allocator takes it before any measured chunk, so a sweep of a class the rule answers was run and
    then ignored: 40-48 s of the reference GPU host's 61.7 s first launch). None: no VMM, no card size, or no entry for the class."""
    if not memory_mb:
        return None
    from nbxtensor.memory import chunk_rule
    return chunk_rule.vmm_chunk_bytes(int(device), int(memory_mb) * chunk_rule.MiB)


def sweep_chunk(device: int, reps: int, ks: Sequence[int],
                off_first: Optional[float] = None) -> Tuple[Optional[int], Optional[dict]]:
    """The expandable pool's chunk on `device` for a class the library's rule does not answer (`ruled_chunk` None),
    measured ONCE on a REAL run's allocations (R16; the maintainer 2026-11-02
    17:15): the library's recorded allocation trace (`nbxtensor.memory.trace_replay`) replayed through the allocator on
    this device alone, under the card size it was recorded on, with the range off (the driver segments) and then at
    each chunk = granularity x k, `ks` ascending; the chunk is the first whose median replay is within R16 OFF's median
    plus its spread. Returns (chunk, spread): (None, None) when the device has no VMM; (chunk, None) for a sweep that
    concluded; (its best candidate, its spread) for a sweep where no chunk keeps up with the segments (a busy machine,
    `best_of_unconcluded`, row 167), never a 0 as if measured. On the
    V100 16 GB, quiet: OFF 2.16-2.29 s, 16 MiB 2.7 s, 32 MiB 2.0 s -> 32 MiB (vmm_v100.md)."""
    from nbxtensor.memory import trace_replay as T
    gran = T.vmm_granularity(device)
    if gran is None:
        return None, None
    chunk, times = T.chunk_by_replay(device, gran, ks, reps, off_first=off_first)
    return (chunk, None) if chunk is not None else best_of_unconcluded(times)


def card_facts_in_a_child(index: int) -> dict:
    """`autodetect.runtime_card_facts` taken in its OWN short process that sees the card ALONE (the backend's
    `visible_env`, `nbxtensor.backend.install_help.one_device_env`, as the chunk probe's replay child): it reads the card
    as its device 0 and opens no context on any other. Reading what the runtime takes on a card means initialising it,
    and a launch holds a context only on the cards its plan names — neither the launching process nor this child may
    open one on every card of the profile for having completed it. The facts are written to the generated profile
    (`complete_runtime_card_facts`) and READ from it at every later launch. {} when the child cannot answer; a backend
    that cannot show one card alone is refused by name (`one_device_env`)."""
    import json
    import subprocess
    import sys
    from nbxtensor.backend.install_help import one_device_env
    code = ("import json; from neurobrix.pytorch.prism import autodetect as A; "
            "print('CARD_FACTS ' + json.dumps(A.runtime_card_facts(0)))")
    env = dict(one_device_env(int(index)), PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    said = [line[len("CARD_FACTS "):] for line in out.stdout.splitlines() if line.startswith("CARD_FACTS ")]
    return json.loads(said[-1]) if out.returncode == 0 and said else {}


def card_facts_reader(devices):
    """The reader of the runtime's card facts at a first launch (reset 22/11 point 1: a read, never a measure): THIS
    process's own reading (`autodetect.runtime_card_facts`) when it sees ONE card and the profile names one — its launch
    opens its context there whatever the plan names, so the read costs no child and no second context — else `card_facts_in_a_child`, one short
    process per card model that sees that card alone (no context on a card the plan may not name)."""
    from nbxtensor import device as _dev
    from neurobrix.pytorch.prism import autodetect as A
    try:
        one = _dev.count() == 1 and len(devices) == 1
    except _dev.NoGpuRuntime:   # no runtime here: the child answers {} as before, the shadow refuses by name
        one = False
    return A.runtime_card_facts if one else card_facts_in_a_child


def card_facts_readers(devices):
    """(read now, read after the chunk is written) — one of them None: `card_facts_reader`'s in-process reading is
    taken FIRST, before any measure of this process holds memory on the card (review finding-1: read after torch's GEMM and
    copies it kept 564 MiB against 306); the child, which reads the profile's chunk, after it is written."""
    reader = card_facts_reader(devices)
    return (None, reader) if reader is card_facts_in_a_child else (reader, None)


def complete_runtime_card_facts(devices, measure) -> dict:
    """The runtime's total and its own context on each card of a GENERATED profile that states neither
    (written at generation since 2026-10-27): measured now by `measure(index)` — `card_facts_in_a_child`: autodetect's own reading in its own process, {}
    when the runtime cannot answer — and set on the device entry. A
    profile generated before, or at a moment the runtime could not answer, stayed without them for ever and every
    plan on it was refused by name, telling the user to delete the file (the two-card `default-*` profile of the rack,
    2026-11-11). Identical cards (one `model`) are measured once: the first card of a model answers for the others
    (the launch-time cure, 2026-11-19). Returns {"runtime_card_facts": [device indices completed]} or {}."""
    done, of_model = [], {}
    for device in devices if measure is not None else ():     # None: no reader at this point (card_facts_readers)
        if device.get("unified_memory") or device.get("runtime_context_mb") is not None:
            continue
        model = device.get("model")
        facts = of_model.get(model) if model is not None else None
        if facts is None:
            facts = measure(int(device.get("index", 0)))
            if facts and model is not None:
                of_model[model] = facts
        if facts:
            device.update(facts)
            done.append(int(device.get("index", 0)))
    return {"runtime_card_facts": done} if done else {}


# ---------------------------------------------------------------------------------------------------------------------
# The compiled engine's memory beyond its tensors, measured once at the first --compiled launch (design 1815 §5)
# ---------------------------------------------------------------------------------------------------------------------
#: the torch device kind each platform's compiled engine runs on (ROCm's torch answers on `torch.cuda`)
TORCH_KIND = {"cuda": "cuda", "rocm": "cuda", "xpu": "xpu", "mps": "mps"}
#: the small fixed graphs: one fp32 activation for the op workspace (N, C, H, W), two conv3d inputs (N, C, T, H, W),
#: small then larger, with a 3x3x3 kernel of C to C channels; MPS's private reserve is read over the same ops
COMPILED_MEMORY_PROBE = {"activation": (2, 32, 128, 128), "groups": 8, "conv3d_inputs": ((1, 16, 4, 32, 32),
                                                                                         (1, 16, 8, 64, 64))}
#: an op whose bytes beyond its tensors stay under this share of its input holds no workspace (allocator rounding)
WORKSPACE_NOISE = 0.005
#: what the probing child prints before its answer
MEMORY_MARK = "COMPILED_MEMORY "


def _probe_ops():
    """{op type: the call of that op} the op workspace is measured over (the op types a graph names)."""
    import torch
    import torch.nn.functional as F
    g = COMPILED_MEMORY_PROBE["groups"]
    return {"aten::linalg_vector_norm": lambda x: torch.linalg.vector_norm(x, dim=1),
            "aten::_softmax": lambda x: torch.softmax(x, -1),
            "aten::native_layer_norm": lambda x: F.layer_norm(x, x.shape[-1:]),
            "aten::native_group_norm": lambda x: F.group_norm(x, g)}


def _nbytes(out) -> int:
    outs = out if isinstance(out, (tuple, list)) else (out,)
    return sum(int(t.numel()) * int(t.element_size()) for t in outs)


def _beyond(api, device, run, *tensors) -> int:
    """Bytes the device allocator's peak reached while `run(*tensors)` ran beyond what it held before and the output."""
    api.synchronize(device)
    api.reset_peak_memory_stats(device)
    before = int(api.memory_allocated(device))
    out = run(*tensors)
    api.synchronize(device)
    return int(api.max_memory_allocated(device)) - before - _nbytes(out)


def _ceil2(x: float) -> float:
    import math
    return math.ceil(x * 100) / 100


def op_workspace_measured(api, device) -> Dict[str, float]:
    """{op type: its workspace as a fraction of its input's bytes}, the ops that hold one (an op not named holds none)."""
    import torch
    out: Dict[str, float] = {}
    for op_type, run in _probe_ops().items():
        x = torch.randn(COMPILED_MEMORY_PROBE["activation"], device=device, dtype=torch.float32)
        xbytes = _nbytes(x)
        extra = _beyond(api, device, run, x)
        if extra > WORKSPACE_NOISE * xbytes:
            out[op_type] = _ceil2(extra / xbytes)
        del x
        api.empty_cache()
    return out


def conv3d_workspace_measured(api, device) -> Dict[str, float]:
    """{input_fraction, floor_bytes} of a conv3d's workspace (the price reads max(floor, fraction x input)): the floor
    is what the small input took beyond its tensors, the fraction what the larger one took over its input's bytes."""
    import torch
    import torch.nn.functional as F
    taken = []
    for shape in COMPILED_MEMORY_PROBE["conv3d_inputs"]:
        x = torch.randn(shape, device=device, dtype=torch.float32)
        w = torch.randn((shape[1], shape[1], 3, 3, 3), device=device, dtype=torch.float32)
        taken.append((max(0, _beyond(api, device, lambda a, b: F.conv3d(a, b, padding=1), x, w)), _nbytes(x)))
        del x, w
        api.empty_cache()
    (small, _), (large, large_in) = taken
    return {"compiled_conv3d_workspace_input_fraction": _ceil2(large / large_in),
            "compiled_conv3d_workspace_floor_bytes": int(small)}


def private_reserve_measured(api, device) -> int:
    """MB the MPS driver holds beyond torch's own allocations at the peak of the small fixed graph (the op probe's ops
    and a conv3d): `driver_allocated_memory() - current_allocated_memory()`, its largest reading, rounded up."""
    import math
    import torch
    import torch.nn.functional as F
    x = torch.randn(COMPILED_MEMORY_PROBE["activation"], device=device, dtype=torch.float32)
    v = torch.randn(COMPILED_MEMORY_PROBE["conv3d_inputs"][0], device=device, dtype=torch.float32)
    w = torch.randn((v.shape[1], v.shape[1], 3, 3, 3), device=device, dtype=torch.float32)
    steps = [lambda run=run: run(x) for run in _probe_ops().values()] + [lambda: x @ x.transpose(-1, -2),
                                                                 lambda: F.conv3d(v, w, padding=1)]
    peak = 0
    for step in steps:
        out = step()
        api.synchronize()
        peak = max(peak, int(api.driver_allocated_memory()) - int(api.current_allocated_memory()))
        del out
    return int(math.ceil(peak / (1 << 20)))


#: probe name (pytorch/prism/hardware_facts.MEASURED_ONCE) -> {measured key leaf: value} of this device
_MEASURES = {"op_workspace": lambda api, dev: {"compiled_op_workspace": op_workspace_measured(api, dev)},
             "conv3d_workspace": conv3d_workspace_measured,
             "private_reserve": lambda api, dev: {"compiled_private_reserve_mb": private_reserve_measured(api, dev)}}


def compiled_memory_here(kind: str, index: int, probes: Sequence[str]) -> Dict[str, dict]:
    """In THIS process (the probing child): {probe: {"values": {leaf: value}} | {"refused": why}} on torch device
    `kind`:`index`. A probe that fails is refused by name; nothing is guessed in its place."""
    import torch
    api = getattr(torch, kind)
    device = torch.device(kind) if kind == "mps" else torch.device(kind, int(index))
    answers: Dict[str, dict] = {}
    for name in probes:
        try:
            answers[name] = {"values": _MEASURES[name](api, device)}
        except Exception as exc:  # noqa: BLE001 — said by name, never swallowed: the key stays absent
            answers[name] = {"refused": f"{type(exc).__name__}: {exc}"}
    return answers


def compiled_memory_in_a_child(kind: str, index: int, probes: Sequence[str]) -> Dict[str, dict]:
    """`compiled_memory_here` in its own short process (what it allocates and the context it opens stay there); a
    child that does not answer refuses every probe by name."""
    import json
    import subprocess
    import sys
    code = ("import json, sys; from neurobrix.pytorch.prism import facts_probe as P; "
            "print(P.MEMORY_MARK + json.dumps(P.compiled_memory_here(sys.argv[1], int(sys.argv[2]), "
            "json.loads(sys.argv[3]))))")
    try:
        r = subprocess.run([sys.executable, "-c", code, kind, str(int(index)), json.dumps(list(probes))],
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        return {name: {"refused": f"the probing child did not run ({exc})"} for name in probes}
    said = [line[len(MEMORY_MARK):] for line in r.stdout.splitlines() if line.startswith(MEMORY_MARK)]
    if r.returncode != 0 or not said:
        why = f"the probing child failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}"
        return {name: {"refused": why} for name in probes}
    return json.loads(said[-1])


def _owed(device: dict, measured: Optional[dict]) -> list:
    """The probes a device of a generated profile (its YAML entry) still owes (`hardware_facts.measurements_owed`) over
    its vendor file as the loader hands it out; [] for a device with no vendor file (refused elsewhere, by its own
    reader)."""
    from neurobrix.core.config.loader import vendor_config_for_device
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    from neurobrix.pytorch.prism import hardware_facts
    vendor = str(getattr(device.get("brand"), "value", device.get("brand")) or "")
    try:
        cfg = vendor_config_for_device(vendor, device.get("architecture"), device.get("compute_capability"),
                                       model=device.get("model") or device.get("name"))
    except (OSError, ValueError):          # UnsupportedArchitectureError is a FileNotFoundError
        return []
    return hardware_facts.measurements_owed(PLATFORM_OF_VENDOR.get(vendor), cfg, measured)


def measure_compiled_memory(devices, first: dict, engine: Optional[str]) -> dict:
    """At a --compiled launch on a generated profile: the probes card 0's vendor file owes
    (`_owed`) run once in a child, each value logged and kept in `first` (card 0's measured
    block: `memory.<leaf>` and `memory_source.<leaf>`); a refused probe is said by name and writes nothing (its keys
    stay absent: their readers refuse or run uncertified, as before, and the next --compiled launch measures again).
    Returns {"compiled_memory": [keys kept]} or {}."""
    import logging
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    from neurobrix.pytorch.prism import hardware_facts, launch_lines
    owed = _owed(devices[0], first) if engine == "compiled" and devices else []
    if not owed:
        return {}
    log = logging.getLogger(__name__)
    kind = TORCH_KIND[PLATFORM_OF_VENDOR[str(getattr(devices[0].get("brand"), "value", devices[0].get("brand")))]]
    launch_lines.say("compiled_memory", f" ({', '.join(owed)})")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    kept = []
    for name, answer in compiled_memory_in_a_child(kind, int(devices[0].get("index", 0)), owed).items():
        if "values" not in answer:
            log.warning(f"[hardware facts] {name} not measured, refused by name: {answer.get('refused')}; "
                        f"{', '.join(hardware_facts.MEASURED_ONCE[name]['keys'])} stay absent")
            continue
        for leaf, value in answer["values"].items():
            first.setdefault("memory", {})[leaf] = value
            first.setdefault("memory_source", {})[leaf] = \
                f"measured {stamp} at the first --compiled launch on this machine ({name} probe, {kind})"
            log.info(f"[hardware facts] device 0: memory.{leaf} = {value}  <- measured once ({name} probe, {kind})")
            kept.append(f"memory.{leaf}")
    return {"compiled_memory": kept} if kept else {}
