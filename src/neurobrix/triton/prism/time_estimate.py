"""The estimated time of a candidate plan for a request (docs/design/prism-time-score.md §3), from the work each
component does (`triton/prism/work.py`), how many times the request runs it, and the hardware's MEASURED facts
(`tools/profile_facts.py`, recorded on the hardware profile with their source).

  compute    per use, on the device the plan places the component on: a roofline,
             max(flops / matmul throughput at the compute dtype, (weight + activation bytes) / memory bandwidth);
             on the host: the same roofline against the host's GEMM throughput and memory bandwidth
  movement   what the strategy moves: every component's weights loaded once over the host link; a strategy that
             streams weights per use (zero3, layer_streaming) moves them every use; one that loads on demand per phase
             (the lazy strategies) once per phase; cpu_streaming reads them from storage every use

A fact the estimate needs and the profile does not carry is refused by name (`MissingFact`), never defaulted: an
estimate built on an invented throughput would rank plans by the invention.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

from neurobrix.triton.prism.work import Work

#: strategies whose weights cross the host link at every use of a component
STREAM_EVERY_USE = frozenset({"zero3", "layer_streaming"})
#: strategies that load a component's weights on demand, once per phase that uses it
LOAD_PER_PHASE = frozenset({"component_placement_lazy", "lazy_sequential", "single_gpu_lifecycle"})
#: strategies that read a component's weights from storage at every use
STORAGE_EVERY_USE = frozenset({"cpu_streaming"})
#: strategies that hold every weight of a component on the accelerators: no expert store, no per-use expert traffic
RESIDENT_STRATEGIES = frozenset({"single_gpu", "single_gpu_lifecycle", "component_placement", "block_scatter",
                                 "pipeline_parallel", "weight_sharding", "op_level_tiling"})


class MissingFact(KeyError):
    """The profile does not carry a measured fact the estimate needs."""


@dataclass(frozen=True)
class DeviceFacts:
    matmul_flops: Mapping[str, float]       # FLOP/s per compute dtype ("float16", "float32", ...)
    memory_bps: float                       # device memory bandwidth, bytes/s
    h2d_bps: float                          # host -> device, page-locked, bytes/s
    h2d_pageable_bps: Optional[float] = None  # host -> device from pageable memory, bytes/s (`h2d_pageable_gbps`)
    #: the engine's own LOADER, GB landed/s (`weight_load_gbps`, tools/profile_facts.py): {engine: {stored dtype ("BF16",
    #: "F32", "F16"): {"device"|"host": {"cold": GB/s, "warm": GB/s}}}} — read + decode + convert + land; None: not measured
    load_rates: Optional[Mapping[str, Any]] = None
    #: the weight bandwidth a decode step's matrix-vector product reaches on each ENGINE (`gemv_gbps`,
    #: triton/prism/facts_probe.py): {engine: {dtype: GB/s}}; None: not measured
    gemv_rates: Optional[Mapping[str, Any]] = None
    #: the Triton expert store's miss copy, bytes/s — a kernel reading page-locked host memory over the link, measured at
    #: the first Triton launch (`measured.expert_copy.gbps`, `moe_device_residency.measure_miss_copy`); the compiled
    #: store copies with the DMA (`h2d_bps`). None: not measured
    expert_copy_bps: Optional[float] = None
    #: the device shares one memory pool with the host (Apple): an expert store maps its experts in place, nothing copied
    unified: bool = False


@dataclass(frozen=True)
class HostFacts:
    #: host FLOP/s (float32 GEMM) and host memory bandwidth, bytes/s (a copy in host memory): None until measured —
    #: they are measured when a plan placing a component on the host is priced (the ruling of 22/11/2026 17:43, line 5)
    #: and a host-placed component is refused by name without them (`plan_seconds`)
    matmul_flops: Optional[float]
    memory_bps: Optional[float]
    storage_bps: Optional[float] = None     # sequential read of a weight file, bytes/s
    #: what the loader really takes to RELOAD a streamed piece's weights onto the device, GB/s per engine and stored
    #: dtype — read from the container (page cache), decode, convert to the device dtype, upload
    #: (`weight_reload_gbps: {engine: {stored: GB/s}}`, measured by the engine itself at a real per-token reload,
    #: `autodetect.note_reload_rate`): a strategy that re-reads a generating component's weights every token pays it at
    #: every reload after the first
    reload_gbps: Optional[Mapping[str, Any]] = None
    #: what a sliced stretch whose inputs wait on the host moves through host memory per second — its slices cut from
    #: the host tensors and its outputs assembled (`host_slab_gbps`, measured in situ: mochi's VAE at an 8 GB rung on
    #: the M4 Pro, Apple silicon's diagnosis 4b 2026-10-28)
    slab_bps: Optional[float] = None


def device_facts(measured: Optional[Mapping[str, Any]], where: str) -> DeviceFacts:
    """A device's `measured:` block of the hardware profile (TFLOP/s and GB/s as `profile_facts.py` prints them)."""
    if not measured:
        raise MissingFact(f"{where}: no `measured:` facts on the hardware profile (tools/profile_facts.py)")
    try:
        pageable = measured.get("h2d_pageable_gbps")
        return DeviceFacts(matmul_flops={k: float(v) * 1e12 for k, v in measured["matmul_tflops"].items()},
                           memory_bps=float(measured["memory_gbps"]) * 1e9, h2d_bps=float(measured["h2d_gbps"]) * 1e9,
                           h2d_pageable_bps=float(pageable) * 1e9 if pageable is not None else None,
                           load_rates=measured.get("weight_load_gbps"), gemv_rates=measured.get("gemv_gbps"),
                           expert_copy_bps=(float(measured["expert_copy"]["gbps"]) * 1e9
                                            if (measured.get("expert_copy") or {}).get("gbps") else None))
    except KeyError as exc:
        raise MissingFact(f"{where}: the measured facts lack {exc.args[0]!r}") from exc


def _reload_table(r) -> Optional[Mapping[str, Any]]:
    """`weight_reload_gbps` as {engine: {stored: GB/s}}; a bare number says neither engine nor stored dtype — refused by
    name (a reload is the engine's loader at its stored width, never a rate shared across them)."""
    if r is None:
        return None
    if not isinstance(r, Mapping):
        raise MissingFact(f"host: `weight_reload_gbps: {r}` names no engine and no stored dtype — it is "
                          f"{{engine: {{stored: GB/s}}}}, as the engine measures it (autodetect.note_reload_rate)")
    return r


def reload_bps(host: Optional[HostFacts], engine: Optional[str], stored: Optional[str]) -> float:
    """The measured per-token reload rate of `engine`'s loader for weights stored as `stored`, bytes/s; refused by name
    when the profile does not state it — never the loader's whole-component warm rate in its place (Janus-Pro-7B native
    on a V100-16GB, 2026-11-02: priced at the warm 1.6 GB/s, measured ~1.0 GB/s per piece per token, layer_streaming
    chosen at 674 s estimated and run in 1 151 s against lazy_sequential's 555 s)."""
    eng = engine or "compiled"
    st = STORED_AS.get(str(stored), str(stored))
    try:
        return float(host.reload_gbps[eng][st]) * 1e9
    except (AttributeError, TypeError, KeyError) as exc:
        raise MissingFact(f"host: no measured `weight_reload_gbps.{eng}.{st}` — the rate the {eng} loader reloads a "
                          f"streamed piece at every token, measured by the engine itself at a real reload (a run of the "
                          f"plan: NBX_FORCE_STRATEGY=layer_streaming neurobrix run ..., written into the generated "
                          f"profile)") from exc


def host_facts(measured: Optional[Mapping[str, Any]]) -> HostFacts:
    """The host's measured facts; refused by name when the profile states none. The host GEMM and copy are None until
    measured (a plan with no host-placed component never reads them): refused where a host-placed component is priced."""
    if not measured:
        raise MissingFact("host: no measured `host_measured` block on the hardware profile (tools/profile_facts.py)")
    s = measured.get("storage_read_gbps")
    r = measured.get("weight_reload_gbps")
    sl = measured.get("host_slab_gbps")
    g, m = measured.get("host_matmul_gflops"), measured.get("host_memory_gbps")
    return HostFacts(matmul_flops=float(g) * 1e9 if g is not None else None,
                     memory_bps=float(m) * 1e9 if m is not None else None,
                     storage_bps=float(s) * 1e9 if s is not None else None,
                     reload_gbps=_reload_table(r),
                     slab_bps=float(sl) * 1e9 if sl is not None else None)


#: a component's allocation strategies whose weights land in HOST memory (pinned) and reach the card from there
HOST_HELD = frozenset({"zero3", "expert_store"})


#: a weights index's dtype name -> the safetensors name the loader rates are keyed by
STORED_AS = {"bfloat16": "BF16", "float32": "F32", "float16": "F16"}


def _loader_bps(f: DeviceFacts, engine: Optional[str], stored: Optional[str], where: str, state: str,
                dev: str) -> float:
    """The engine's measured loader rate for weights stored as `stored`, to `where` ("device" | "host") in `state`
    ("cold" | "warm"), bytes/s."""
    eng = engine or "compiled"
    st = STORED_AS.get(str(stored), str(stored))
    try:
        return float(f.load_rates[eng][st][where][state]) * 1e9
    except (TypeError, KeyError) as exc:
        raise MissingFact(f"{dev}: no measured `weight_load_gbps.{eng}.{st}.{where}.{state}` on the hardware profile — "
                          f"a load is read + decode + convert + land, not a bare copy (tools/profile_facts.py "
                          f"--weights)") from exc


def compute_seconds(work: Work, facts: DeviceFacts, dtype: str) -> float:
    """One use of a component on a device: the roofline of its flops and its bytes."""
    if dtype not in facts.matmul_flops:
        raise MissingFact(f"no measured matmul throughput at {dtype!r} (measured: {sorted(facts.matmul_flops)})")
    return max(work.flops / facts.matmul_flops[dtype], (work.weight_bytes + work.activation_bytes) / facts.memory_bps)


def decode_seconds(work: Work, facts: DeviceFacts, dtype: str, engine: Optional[str], dev: str) -> float:
    """One generated token of a component: weight-bound, its weights streamed at the bandwidth the ENGINE's decode
    product reaches (`gemv_gbps`), not the device's copy bandwidth — the Triton engine on the M4 Pro reaches ~1/15 of
    it (Janus-Pro-7B: 41-47 s estimated, 445 s measured, Apple silicon 2026-10-27 23:02)."""
    eng = engine or "compiled"
    try:
        gemv = float(facts.gemv_rates[eng][dtype]) * 1e9
    except (TypeError, KeyError) as exc:
        raise MissingFact(f"{dev}: no measured `gemv_gbps.{eng}.{dtype}` on the hardware profile — a decode streams "
                          f"its weights at what the engine's matrix-vector product reaches (tools/profile_facts.py)") from exc
    if dtype not in facts.matmul_flops:
        raise MissingFact(f"no measured matmul throughput at {dtype!r} (measured: {sorted(facts.matmul_flops)})")
    return max(work.flops / facts.matmul_flops[dtype], work.weight_bytes / gemv + work.activation_bytes / facts.memory_bps)


def _device_of(alloc: Any) -> str:
    dev = alloc[0] if isinstance(alloc, tuple) else str(alloc)
    for prefix in ("zero3:", "fgp:", "tp:"):
        if dev.startswith(prefix):
            dev = dev[len(prefix):]
            break
    return dev.split(",")[0].strip()


def on_host(alloc: Any) -> bool:
    """Whether an allocation places its component on the host: the branch of the estimate that reads the host's facts."""
    return _device_of(alloc).startswith("cpu")


def _devices_of(alloc: Any) -> list:
    """Every device string an allocation spans, in order (a `fgp:`/`tp:` list, a shard map's devices, or one device)."""
    out = []
    parts = alloc if isinstance(alloc, tuple) else (alloc,)
    for p in parts:
        if isinstance(p, str):
            d = p
            for prefix in ("zero3:", "fgp:", "tp:"):
                if d.startswith(prefix):
                    d = d[len(prefix):]
                    break
            for x in d.split(","):
                x = x.strip()
                if x and x not in out:
                    out.append(x)
        elif isinstance(p, dict):
            for x in p.values():
                if isinstance(x, str) and x not in out:
                    out.append(x)
    return out


def execution_order_for(allocations: Mapping[str, Any], flow: Optional[Mapping[str, Any]] = None,
                        order: Optional[Sequence[str]] = None) -> list:
    """Component names in flow/execution order, falling back to `allocations` order for any unmentioned key."""
    names = list(allocations.keys())
    if order is not None:
        raw = list(order)
    elif flow:
        raw = list(flow.get("order") or [])
        if not raw:
            raw = (list(flow.get("pre_loop") or [])
                   + list((flow.get("loop") or {}).get("components") or [])
                   + list(flow.get("post_loop") or []))
        for st in (flow.get("stages") or []):
            if isinstance(st, dict) and st.get("component"):
                raw.append(st["component"])
        gen = flow.get("generation") or {}
        for key in ("embed_component", "aligner_component", "lm_component", "head_component"):
            if gen.get(key):
                raw.append(gen[key])
    else:
        return names
    ordered = []
    seen = set()
    for c in raw:
        resolved = resolve_flow_name(c, names)
        if resolved in allocations and resolved not in seen:
            ordered.append(resolved)
            seen.add(resolved)
    for c in names:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered


def link_seconds(strategy: str, allocations: Mapping[str, Any], works: Mapping[str, Work], uses: Mapping[str, int],
                 links: Mapping[tuple, float], order: Optional[Sequence[str]] = None,
                 flow: Optional[Mapping[str, Any]] = None) -> float:
    """The device-to-device term (docs/design/prism-fastest-plan-that-fits.md §2c): for every boundary a plan crosses,
    the bytes crossing per use divided by the link's measured bandwidth (`links`: {(a, b): bytes/s}, both orders, from
    the profile's `interconnect` or its stated `pcie_fallback` — never a literal). Inside a scattered component
    (`fgp:` / `tp:` over n devices) the residual stream crosses n-1 boundaries per use at the component's output width;
    between two components placed on different devices the producer's output crosses once per use of the consumer.
    `weight_sharding` moves partial sums per sliced GEMM per step: not derived yet, refused by name."""
    if strategy == "weight_sharding":
        raise MissingFact("weight_sharding's partial sums per sliced GEMM are not derived yet: no link term")
    total = 0.0
    prev_dev, prev_comp = None, None
    for comp in execution_order_for(allocations, flow=flow, order=order):
        alloc = allocations[comp]
        devs = [d for d in _devices_of(alloc) if not d.startswith("cpu")]
        w, n = works.get(comp), int(uses.get(comp, 1))
        if w is None or not devs:
            prev_dev, prev_comp = (devs[-1] if devs else None), comp
            continue
        for a, b in zip(devs, devs[1:]):                      # the boundaries inside a scattered component
            total += n * w.output_bytes / _link(links, a, b)
        if prev_dev is not None and prev_dev != devs[0] and prev_comp in works:
            total += n * works[prev_comp].output_bytes / _link(links, prev_dev, devs[0])
        prev_dev, prev_comp = devs[-1], comp
    return total


def _link(links: Mapping[tuple, float], a: str, b: str) -> float:
    bps = links.get((a, b)) or links.get((b, a))
    if not bps:
        raise MissingFact(f"no measured bandwidth between {a} and {b} on the hardware profile (interconnect / pcie_fallback)")
    return float(bps)


def _miss_bps(f: DeviceFacts, engine: Optional[str], comp: str, stored: Optional[str] = None,
              dev: Optional[str] = None) -> Optional[float]:
    """The rate an expert store's miss is served at, bytes/s: on a unified device the store reads the expert IN PLACE in
    the container's mapped file, so a miss is a page-in from storage at the engine's measured COLD device load rate of
    the stored dtype (`weight_load_gbps`) — priced as free until 2026-11-08, DeepSeek-Coder-V2-Lite's Triton expert
    store was estimated at 18 s and chosen over layer_streaming (79-90 s) for a run of more than 2 400 s on the M4 Pro;
    on a discrete card the Triton store's copy kernel at its measured rate (`expert_copy_bps`, 5.5 GB/s on a V100 where
    the DMA moves 8.1 — priced at the DMA, a DeepSeek decode's misses were under-priced by a third, 2026-11-03), the
    compiled store's DMA (`h2d_bps`); refused by name when the rate is not measured."""
    if f.unified:
        return _loader_bps(f, engine, stored, "device", "cold", dev)
    if engine == "triton":
        if f.expert_copy_bps is None:
            raise MissingFact(f"{comp}: the Triton expert store's miss copy is not measured (`measured.expert_copy`, "
                              f"measured at the first Triton launch)")
        return f.expert_copy_bps
    return f.h2d_bps


def _triton_host_compute_seconds(w: Work, first: Optional[Work], n: int, passes: int,
                                 devices: Mapping[str, DeviceFacts], host: Optional[HostFacts],
                                 strategy: str, comp_dtype: str, engine: Optional[str]) -> float:
    gpu_dev, f = next(iter(devices.items()))
    if first is not None:
        sec = n * decode_seconds(w, f, comp_dtype, engine, gpu_dev) + compute_seconds(first, f, comp_dtype)
    else:
        sec = n * compute_seconds(w, f, comp_dtype)
    sec += passes * w.weight_bytes / f.h2d_bps
    if strategy in STORAGE_EVERY_USE and host is not None and host.storage_bps is not None:
        sec += passes * w.weight_bytes / host.storage_bps
    return sec


def _host_compute_seconds(comp: str, w: Work, first: Optional[Work], n: int, passes: int,
                          devices: Mapping[str, DeviceFacts], host: Optional[HostFacts],
                          strategy: str, comp_dtype: str, engine: Optional[str]) -> float:
    if engine == "triton" and devices:
        return _triton_host_compute_seconds(w, first, n, passes, devices, host, strategy, comp_dtype, engine)
    if host is None:
        raise MissingFact(f"{comp} is placed on the host and the host's facts are not measured")
    for key, v in (("host_matmul_gflops", host.matmul_flops), ("host_memory_gbps", host.memory_bps)):
        if v is None:
            raise MissingFact(f"{comp} is placed on the host and the host's `{key}` is not measured")
    roof = lambda x: max(x.flops / host.matmul_flops, (x.weight_bytes + x.activation_bytes) / host.memory_bps)
    sec = n * roof(w) + (roof(first) if first is not None else 0.0)
    if strategy in STORAGE_EVERY_USE:
        if host.storage_bps is None:
            raise MissingFact("cpu_streaming needs the measured storage read bandwidth")
        sec += passes * w.weight_bytes / host.storage_bps
    return sec


def plan_seconds(strategy: str, allocations: Mapping[str, Any], works: Mapping[str, Work], uses: Mapping[str, int],
                 devices: Mapping[str, DeviceFacts], host: Optional[HostFacts], dtype: str,
                 phases: Optional[Mapping[str, int]] = None, prompt: Optional[Mapping[str, Work]] = None,
                 links: Optional[Mapping[tuple, float]] = None, engine: Optional[str] = None,
                 stored: Optional[Mapping[str, str]] = None, held: Optional[Mapping[str, float]] = None,
                 resident: Optional[Mapping[str, float]] = None,
                 component_dtypes: Optional[Mapping[str, str]] = None,
                 order: Optional[Sequence[str]] = None,
                 flow: Optional[Mapping[str, Any]] = None) -> float:
    """The plan's estimated seconds for the request. `devices`: {device string ("cuda:0"): its facts}; `uses`: {component:
    runs per request}; `phases`: {component: phases that load it} for the strategies that load per phase (1 when
    absent); `prompt`: {component: the work of its one prompt pass} for a generating component whose `works` entry is
    the work of ONE token — the prompt pass runs once more, over the same loaded weights; `stored`: {component: the
    dtype most of its weights are stored in} (the weights index), which the loader rate is read for; `held`: {component:
    the fraction of its weights a streaming strategy keeps loaded between uses} (`LayerPartitioner.hybrid`) — loaded
    once, only the rest reloaded at every later use; `resident`: {component: the MB of a host-held component's weights
    its card keeps between uses} (the plan's zero3 grant, `PrismSolver._zero3_resident_budgets`) where the allocation
    does not carry it."""
    total = 0.0
    for comp, alloc in allocations.items():
        if comp not in works:
            continue
        w, n = works[comp], int(uses.get(comp, 1))
        first = (prompt or {}).get(comp)                      # the prompt pass, one more use of the same weights
        passes = n + (1 if first is not None else 0)
        comp_dtype = (component_dtypes or {}).get(comp, dtype)
        dev = _device_of(alloc)
        if dev.startswith("cpu"):
            total += _host_compute_seconds(comp, w, first, n, passes, devices, host, strategy, comp_dtype, engine)
            continue
        if dev not in devices:
            raise MissingFact(f"{comp} is placed on {dev!r}, whose facts are not measured")
        f = devices[dev]
        if first is not None:
            # a generating component: one prompt pass, then `n` weight-bound tokens at the engine's decode bandwidth
            total += n * decode_seconds(w, f, comp_dtype, engine, dev) + compute_seconds(first, f, comp_dtype)
        else:
            total += n * compute_seconds(w, f, comp_dtype)
        loads = passes if strategy in STREAM_EVERY_USE else (int((phases or {}).get(comp, 1))
                                                             if strategy in LOAD_PER_PHASE else 1)
        # A load is the engine's LOADER — read (storage or the page cache), decode, convert to the device dtype, land —
        # at its measured rate (`weight_load_gbps`), never a bare copy: the rule-13 proof (V100 rack, 2026-10-27) loaded
        # Wan2.2-I2V-A14B in 123-173 s and Qwen3-30B-A3B in 294-447 s against estimates at the H2D copy rate, and so
        # could not rank what a request really waits for. The first load is cold, a later one finds the page cache warm.
        how = getattr(alloc, "strategy", None) or strategy
        st = (stored or {}).get(comp)
        if st is None:
            raise MissingFact(f"{comp}: the weights index states no stored dtype the loader rate is read for")
        # host-held: the plan's zero3 placement — the component's strategy, or its device written `zero3:<card>` (how a
        # lazy plan states the component it streams from host memory, Qwen3-30B's expert store, Wan2.2's ratchet)
        dev_str = alloc[0] if isinstance(alloc, tuple) else str(alloc)
        host_held = how in HOST_HELD or strategy == "zero3" or str(dev_str).startswith("zero3:")
        if host_held:
            # the blocks land in page-locked host memory once; then, a ratchet streams the blocks beyond what the card
            # keeps at every pass, an expert store only the routed experts a use reads (priced per use below)
            total += w.weight_bytes / _loader_bps(f, engine, st, "host", "cold", dev)
            if not w.expert_bytes_per_use:
                kept_b = float((resident or {}).get(comp, getattr(alloc, "resident_weight_mb", 0.0)) or 0.0) * 2 ** 20
                total += passes * max(0.0, w.weight_bytes - kept_b) / f.h2d_bps
        elif strategy in STREAM_EVERY_USE:
            # a piece reloaded from the container at every use after the first (layer_streaming): at the engine's
            # measured reload rate (`weight_reload_gbps`), refused by name without it (the maintainer 2026-11-02 06:40)
            # the pieces held between uses (`held`, S5 2026-10-27) load once: only the rest is reloaded
            moved = w.weight_bytes * (1.0 - float((held or {}).get(comp, 0.0)))
            total += w.weight_bytes / _loader_bps(f, engine, st, "device", "cold", dev)
            if passes > 1 and moved > 0:
                total += (passes - 1) * moved / reload_bps(host, engine, st)
        else:
            total += w.weight_bytes / _loader_bps(f, engine, st, "device", "cold", dev) + \
                (loads - 1) * w.weight_bytes / _loader_bps(f, engine, st, "device", "warm", dev)
        if strategy not in RESIDENT_STRATEGIES and (w.expert_bytes_per_use or (first and first.expert_bytes_per_use)):
            # an expert store: the routed experts a use reads cross the host link at every use (per token for a
            # generating component, the prompt's set once) — unpriced, Qwen3-30B estimated 15 s against 174 s measured
            bps = _miss_bps(f, engine, comp, st, dev)
            if bps:
                total += n * w.expert_bytes_per_use / bps
                if first is not None:
                    total += first.expert_bytes_per_use / bps
    if links is not None:
        total += link_seconds(strategy, allocations, works, uses, links, order=order, flow=flow)
    return total


def resolve_flow_name(name: str, components) -> str:
    """The container component a flow names: the exact name, else the one component whose name ends with
    `.<name>` (the flow of GLM-4.1V names `language_model`, the component is `model.language_model`: the executor
    resolves by that suffix, graph_executor `key.endswith("." + leaf)`). Ambiguity or no match: the name as given
    (the caller then prices the component the flow names, or nothing)."""
    names = list(components or [])
    if name in names:
        return name
    hits = [c for c in names if c.endswith("." + name)]
    return hits[0] if len(hits) == 1 else name


def uses_per_request(flow: Mapping[str, Any], steps: Optional[int], tokens: Optional[int],
                     components=None) -> Dict[str, tuple]:
    """{component: (kind, runs)} for a request, read from the container's flow (topology.json) — never from a family:
    a component of an iterative process's loop runs `steps` times ("loop"); the flow's language model and its head
    (`generation.lm_component` / `head_component`) and a stage executed "autoregressive" run once at the prompt and
    once per generated token ("token", `tokens`); every other component once ("once"). `steps` / `tokens` are the
    request's (or the container's defaults); a flow that loops or generates without them is refused by name."""
    out: Dict[str, tuple] = {}
    for comp in list(flow.get("order") or []) + list(flow.get("pre_loop") or []) + list(flow.get("post_loop") or []):
        out.setdefault(comp, ("once", 1))
    loop = (flow.get("loop") or {}).get("components") or []
    if loop:
        if not steps:
            raise MissingFact(f"the flow loops over {loop} and the request names no step count")
        for comp in loop:
            out[comp] = ("loop", int(steps))
        if (flow.get("generation") or {}).get("boundary_ratio") and len(loop) >= 2:
            # A dual denoiser (Wan2.2-A14B's two experts, `pytorch/core/flow/iterative_process._setup_dual_denoiser`): EACH step
            # runs ONE expert, the high-noise one above the boundary, the low-noise one below — `steps` uses between
            # them, not `steps` each (the rule-13 proof priced Wan2.2's layer_streaming at twice its reloads, 2026-10-27).
            # Every term of a plan's time is linear in an expert's uses and the experts are alike, so the split is read
            # as even: the sum (the steps) is exact, and so is each expert's one cold load while both run.
            k = len(loop)
            for i, comp in enumerate(loop):
                out[comp] = ("loop", int(steps) // k + (1 if i < int(steps) % k else 0))
    gen = flow.get("generation") or {}
    token_comps = [c for c in (gen.get("lm_component"), gen.get("head_component")) if c]
    token_comps += [s["component"] for s in (flow.get("stages") or []) if s.get("execution") == "autoregressive"]
    # the flow names components as the executor resolves them (a `.<name>` suffix): GLM-4.1V's `language_model` is
    # `model.language_model` — unresolved, its per-token weight reloads went unpriced and layer_streaming estimated 2.5 s
    token_comps = [resolve_flow_name(c, components) for c in token_comps]
    for comp in list(out):
        if comp not in (components or out) and resolve_flow_name(comp, components) != comp:
            out[resolve_flow_name(comp, components)] = out.pop(comp)
    if token_comps:
        if not tokens:
            raise MissingFact(f"the flow generates with {token_comps} and the request names no token count")
        for comp in token_comps:
            out[comp] = ("token", int(tokens))
    return out
