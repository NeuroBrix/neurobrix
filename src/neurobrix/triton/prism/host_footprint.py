"""What a plan holds in HOST memory, per engine - priced from the plan Prism chose, never from a model's name.

The owner's rule (2026-09-27 14:27): the host footprint of a run is computed by Prism from the plan it
chose for this container on this hardware profile; a host ledger reserves what the plan says, and a
cell's measured peak (`host_peak_rss` in its matrix row) is the PROOF of the figure, never its source.

The holdings below are the runtime's own rules, read in both engines (2026-09-27) - each line names
where the rule lives, so a change there is a change to price here:

  steady - held for as long as the component is loaded:
    compiled, a component COMPUTED on the host (its device is "cpu"): its weights in float32 plus its
        activations and overhead (graph_executor.py: the host path runs fp32; dtype/engine.py);
    compiled, a component whose shards Prism mapped to "cpu" (zero3): those weights at the plan's
        dtype, pinned, for the whole run (strategies/zero3.py `_pin_cpu_weights`);
    triton, a component with shards on "cpu" (zero3, or a "cpu" staging placement): its BLOCK weights
        pinned; everything else and all compute stay on the card (triton/weight_loader.py
        `_load_to_pinned_cpu`, graph_executor.py re-routes compute to a card);
  transient - while a component loads:
    compiled, a component the plan holds as an EXPERT STORE on a unified device: only its dense part
        passes through the host as below; its routed experts are never loaded whole - the store maps
        them from the container's files and copies a missed expert into a cache slot on the device
        (`file_backed`: their keys). Their file pages are the page cache's, reclaimable, and the slots
        are the device plan's (the `device` term);
    compiled, every load - whole or streamed: one tensor at a time per worker (pytorch/core/io/weight_loader.py
        `_load_with_pinned_dma`), the pinned host cache emptied when the component's load ends (`load_component`,
        `load_component_with_shard_map`); a component HELD on the host (shards on "cpu": zero3, an expert store) is
        loaded to the host unpinned and then copied, one weight at a time, into ONE block registered once filled
        (pytorch/strategies/pinned_block.py) - its weights once, its steady term; Qwen3-Coder-30B native, 2026-11-06:
        anonymous peak 62.5 GB for 57.6 GB held, where the whole-component rule priced 115 GB of loading;
    compiled, a component the plan STREAMS (layer_streaming): the loader reads one tensor at a time per
        worker and keeps at most `io.pinned_uploads_in_flight` uploads outstanding, then empties the
        pinned host cache after each load (pytorch/core/io/weight_loader.py `_load_with_pinned_dma`). What a
        load holds is its file pages - at most the stored bytes of the largest single load, a segment
        or the non-block rest, and at most the shards its workers hold open at once - plus the tensors in flight: at most workers x (1 + uploads in flight)
        of them, the largest that many, as read, as converted and pinned. deepseek-moe-16b-chat on V100 (2026-10-10): RssFile 9.4 GB of an ~11 GB segment
        (16 GB card) and 14.7 GB of ~16.4 GB (32 GB card); the whole-component rule priced 61 670 MB;
    compiled, onto a device the loader does not pin for (anything but cuda/hip: mps, xpu, cpu - the
        loader's own `is_cuda` test): no pinned copy and nothing outlives the load. Per tensor, per
        worker: read through `safe_open`, converted, `.to(device)`, dropped. A load holds one tensor in
        flight per worker, the largest that many, as read and as converted; the device copy is the device
        plan's. Its file pages are clean and reclaimable, counted as available by the host reader this
        price is set against (nbxtensor/backend/host_memory.py), so not priced: the M4 read PixArt-XL-2's T5 (17.7 GB
        fp32) per tensor with 8 workers at a peak RSS of 15.6 GB and a peak phys_footprint of 0.59 GB.
        The passes do not add up under eager. Apple silicon, 2026-10-12: PixArt-XL-2 (T5 stored fp32, 18 GB)
        native priced 50 170 MB of host, 32 740 MB of it the CUDA rule's whole component read + pinned;
        Sana native rows priced ~12 GB measured 2.6-2.8 GB of host peak;
    triton: one shard at a time by nbxtensor's direct reader (triton/weight_loader.py, `load_into_arenas`), no file
        mapped, at the load's bound B (`core.workspace.direct_read_bound`: `io.direct_read_chunk_bytes`, never above
        the largest tensor read). A chunk converted on the host holds the workspace priced by the library's public
        door `nbxtensor.io.convert_workspace_bytes(stored, held, nbytes)` beside its source and output. Onto a card
        with memory of its own (nbxtensor io/direct.py `_staged`; bf16 held as fp16 converted on the card) a ring of
        `io.pinned_uploads_in_flight` page-locked slots of B, the read buffer of B beside them and the conversion
        workspace on B: (`io.pinned_uploads_in_flight` + 1) x B + ws(B). Onto a card that draws on the host's memory
        (`_into_host_memory`, every pair converted on the host) no ring: B for kept weights, or the read buffer
        R = `nbxtensor.io.convert_read_bound(B, chunk_bytes, converted)` and its workspace R + ws(R) for converted
        weights. A key the loader places WHOLE (`_place_whole`: every key of a streamed piece Prism holds on the host,
        read with `keep`, and every convolution weight read channels-innermost, `krsc`) is read in a run of at most B,
        or alone when larger, and its held form or channels-innermost copy is made beside that run: for W the largest
        such key of a component and H = int(w x W) its widest held size, max(B, W) + H, and
        max(B, W) + H + max(H, ws(W)) when the component converts a pair on the host (2 x W above the bound for a key
        held as stored). The load is priced at the largest of these (`triton_load_transient_bytes`);
  resident - what the planning process already holds when Prism prices: the interpreter, the CLI and
    the parsed container (NBXContainer.load keeps every component's graph and profile, 1.5-4.8x their
    JSON bytes, measured 2026-09-27 - not a constant, so it is read, not priced), passed in measured;
  output - what the output boundary holds while it saves: the largest graph output of the plan's
    components at the request, times what the family's save path holds per element
    (core/runtime/output_dispatch.py `host_bytes_per_output_element`: two float32 copies and the
    integer image for png/mp4, the waveform twice and PCM_16 for wav, nothing for text);
  base - what the engine's device work adds on top (its modules, device context, the compute libraries
    a run's first ops load): a MEASURED value of this machine, carried by the hardware profile per
    engine (`cpu.runtime_base_mb`); a profile without it prices no base and says so;
  device - on a UNIFIED device (the profile's `has_unified_memory`), the device plan itself: its bytes
    ARE host memory, so the plan's planned device memory is held on the host too. On a discrete card
    the pools are disjoint and this term is 0. Apple silicon, 2026-10-03: granite-speech triton planned
    18 085 MB on the device and 1 019 MB of host footprint from one 24 GB pool; a ledger reserving
    the 1 019 MB alone admits it beside a VM holding most of the machine, and the run swaps.

Under lazy loading one component is resident at a time, so steady is the largest component's; eager
loading holds them all. The compiled load is priced the same way, as a bound: the loader synchronises once
per component (pytorch/core/io/weight_loader.py `load_component`), so a component's pinned blocks can all be
outstanding until then, and afterwards they return to the allocator's free list, where the next component
reuses them only where sizes fit. An eager plan's sum is the most its passes can hold (none reused), a
lazy plan's largest pass what one component alone holds; the matrix's peaks lie between the two for
eager plans and at or under the largest pass for lazy ones (66 cells, 2026-09-27). layer_streaming re-reads a segment from disk per run, except the pieces Prism holds in host memory between runs (`plan.layer_stream_host_held`, a steady term), and KV
caches live on the card, except under cpu_execution, whose components are priced as host compute.

Pure arithmetic, no torch: Prism is torch-free (R33).
"""
from __future__ import annotations

from typing import Collection, Dict, Mapping, Optional, Sequence

import nbxtensor.dtype.itemsize as _itemsize
from nbxtensor.io import convert_read_bound, convert_workspace_bytes

from neurobrix.branch_door import engine_of as engine_of
from neurobrix.core.workspace import direct_read_bound, direct_read_chunk_bytes, pinned_uploads_in_flight

#: Bytes per element the compiled host path computes in.
HOST_COMPUTE_BYTES = 4

ENGINES = ("compiled", "triton")


def _on_host(device) -> bool:
    return str(device).startswith("cpu")


#: the (stored, held) pair the library converts on a card with memory of its own and in a key placed whole, never on
#: the host (nbxtensor io/direct.py `_staged`, io/safetensors.py `place_in_arena`: bf16 uploaded as stored and narrowed
#: in its own bytes); a card that draws on the host's memory converts it on the host (`_into_host_memory`)
_CONVERTED_ON_CARD = frozenset({("bfloat16", "float16")})


def triton_conversions(stored_dtypes: Mapping[str, Collection[str]],
                       compute_dtypes: Mapping[str, str]) -> Dict[str, set]:
    """{component: {(stored, held)}}: each stored floating dtype of a component (the weights index) with the dtype the
    Triton loader holds it at under the component's compute dtype (`weight_loader.stored_dtype_in_compute`, the
    loader's own rule)."""
    from nbxtensor.dtype import parse_dtype
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    out: Dict[str, set] = {}
    for name, compute in compute_dtypes.items():
        for stored in (stored_dtypes or {}).get(name) or ():
            held = stored_dtype_in_compute(parse_dtype(stored), parse_dtype(str(compute)))
            out.setdefault(name, set()).add((stored, held.name))
    return out


def _on_host_conversion(pair, unified: bool) -> bool:
    return pair[0] != pair[1] and (unified or pair not in _CONVERTED_ON_CARD)


def _workspace(pair, nbytes: int) -> int:
    """Host bytes `nbxtensor.io.convert_workspace_bytes` holds beside source and output to convert `nbytes` stored
    bytes of `pair` (`(stored, held)`). `nbytes` is rounded up to whole elements of `stored` when a component holds
    mixed dtypes."""
    stored, held = pair
    if nbytes < 1 or stored == held:
        return 0
    width = _itemsize.itemsize(stored)
    aligned = -(-nbytes // width) * width
    return convert_workspace_bytes(stored, held, aligned)


def triton_load_transient_bytes(key_sizes: Mapping[str, Mapping[str, int]], unified: bool,
                                whole: Optional[Mapping[str, Collection[str]]] = None,
                                conversions: Optional[Mapping[str, Collection[tuple]]] = None) -> int:
    """What the Triton loader holds in host memory while it loads (the module's `triton` transient rule), from
    {component: {weight: stored bytes}}. The bound B of a load is `core.workspace.direct_read_bound` of the largest
    tensor, the one the loader reads at; `conversions` {component: {(stored, held)}} (`triton_conversions`) the dtype
    pairs it converts; workspace is read from `nbxtensor.io.convert_workspace_bytes`.
      ring: onto a card with memory of its own (`unified` False) the staging ring of
        `core.workspace.pinned_uploads_in_flight()` slots of B, one read buffer of B beside it and the workspace of a
        chunk converted on the host: (slots + 1) x B + ws(B). Onto a card that draws on the host's memory (`unified`
        True) the read buffer alone (B for kept weights, or `nbxtensor.io.convert_read_bound(B, chunk_bytes, converted)`
        for a component converting weights on the host) and its workspace: max(B, R + ws(R)).
      whole: a key the loader places whole (`whole`: {component: keys}, `triton_whole_placed_keys`; nbxtensor
        io/safetensors.py `_place_whole`) is read in a run of at most B, or alone when larger, and its held form or
        channels-innermost copy is made beside the run: for W the largest such key of a component, H = int(w x W) its
        widest held size and ws(W) its conversion workspace, max(B, W) + H, and max(B, W) + H + max(H, ws(W)) when the
        component converts a pair on the host (2 x W above the bound for a key held as stored).
    The price is the largest of the ring and each component's whole. Nothing to read holds nothing."""
    largest = max((n for ks in key_sizes.values() for n in ks.values()), default=0)
    if largest < 1:
        return 0
    chunk_bytes = direct_read_chunk_bytes()
    bound = direct_read_bound(largest, chunk_bytes)
    pairs = {c: set(ps) for c, ps in (conversions or {}).items()}
    if unified:
        price = bound
        for name, ps in pairs.items():
            conv_pairs = [p for p in ps if _on_host_conversion(p, True)]
            if not conv_pairs:
                continue
            converted = sum((key_sizes.get(name) or {}).values())
            if converted < 1:
                continue
            read_buf = convert_read_bound(bound, chunk_bytes, converted)
            ws = max(_workspace(p, read_buf) for p in conv_pairs)
            price = max(price, read_buf + ws)
    else:
        conv_pairs = [p for ps in pairs.values() for p in ps if _on_host_conversion(p, False)]
        ws_ring = max((_workspace(p, bound) for p in conv_pairs), default=0)
        price = (pinned_uploads_in_flight() + 1) * bound + ws_ring
    for name, keys in (whole or {}).items():
        placed = max((n for k, n in (key_sizes.get(name) or {}).items() if k in keys), default=0)
        if not placed:
            continue
        ps = pairs.get(name) or set()
        widen = max((_itemsize.itemsize(h) / _itemsize.itemsize(s) for s, h in ps), default=1.0)
        held_bytes = int(widen * placed)
        converted = [p for p in ps if _on_host_conversion(p, False)]
        if converted:
            ws_whole = max(_workspace(p, placed) for p in converted)
            beside_bytes = held_bytes + max(held_bytes, ws_whole)
        else:
            beside_bytes = held_bytes
        price = max(price, max(bound, placed) + beside_bytes)
    return price


def unified_load(components, devices, compute_dtypes: Mapping[str, str], key_sizes: Mapping[str, Mapping[str, int]],
                 stored_dtypes: Mapping[str, Collection[str]]):
    """(the keys the Triton loader reads channels-innermost on `devices`, `krsc_weight_keys`; the MB it holds in flight
    of a unified pool beside the device plan, `triton_load_transient_bytes` with those keys placed whole and the pairs
    `compute_dtypes` converts): what a solve reads once its components' dtypes are resolved. No streamed piece is held
    on a unified device (`layer_partition.hold_on_host`)."""
    krsc = krsc_weight_keys(components, devices)
    held = triton_load_transient_bytes(key_sizes, unified=True, whole=krsc,
                                       conversions=triton_conversions(stored_dtypes, compute_dtypes))
    return krsc, held / 2**20


def triton_loads_unified(plan, devices) -> bool:
    """Whether every card the plan places a component or a shard on (`plan.components`: each one's device and shard
    map, the host left out) draws on the host's memory (`devices`: the solver's device states,
    `spec.has_unified_memory`): a Triton load then holds its read buffer, never a staging ring. One card of memory of its own among them, or none
    named, and the load is priced staged."""
    targets = set()
    for alloc in plan.components.values():
        targets.update(str(d) for d in [alloc.device, *(getattr(alloc, "shard_map", None) or {}).values()]
                       if d and not _on_host(d))
    cards = [d for d in devices or () if d.device_string in targets]
    return bool(cards) and all(getattr(getattr(d, "spec", None), "has_unified_memory", False) for d in cards)


def _triton_transient(plan, key_sizes, stored_dtypes, streamed_loads, krsc_keys, unified: bool,
                      transposition_bytes: Optional[Mapping[str, int]] = None) -> int:
    """The larger of the plan's Triton load (`triton_load_transient_bytes`: the keys it places whole and the pairs its
    components' dtypes convert) and of the slabs its expert stores lay out once loaded (`transposition_bytes`)."""
    computes = {name: str(alloc.dtype) for name, alloc in plan.components.items() if getattr(alloc, "dtype", None)}
    load = triton_load_transient_bytes(key_sizes, unified, triton_whole_placed_keys(plan, streamed_loads, krsc_keys),
                                       triton_conversions(stored_dtypes or {}, computes))
    return max(load, *(transposition_bytes or {}).values(), 0)


def triton_whole_placed_keys(plan, streamed_loads: Optional[Mapping[str, Sequence[Collection[str]]]],
                             krsc_keys: Optional[Mapping[str, Collection[str]]]) -> Dict[str, set]:
    """{component: the weight keys the Triton loader places whole}: every key of a streamed piece Prism holds in host
    memory (`plan.layer_stream_host_held[c]["pieces"]`, indices of the component's segments in `streamed_loads`; its
    load passes `keep`, triton/weight_loader.py `held_component_weights`), and every key read channels-innermost
    (`krsc_keys`, `krsc_weight_keys`)."""
    out: Dict[str, set] = {c: set(ks) for c, ks in (krsc_keys or {}).items() if ks}
    for name, entry in (getattr(plan, "layer_stream_host_held", None) or {}).items():
        segments = (streamed_loads or {}).get(name) or ()
        for i in (entry or {}).get("pieces") or ():
            out.setdefault(name, set()).update(segments[i])
    return out


def krsc_weight_keys(components, devices) -> Dict[str, set]:
    """{component: the weight keys the Triton loader reads channels-innermost on `devices`}: the library's rule over
    each component's graph (`launch_keys.krsc_conv_weights`, the one the executor hands the loader,
    graph_executor_triton `_krsc_loader_keys`), at the layout the planned devices' vendor files state
    (`conv.weight_layout`, what `launch_keys.conv_weight_layout` reads of the profile in force; KRSC when any device
    states it), each graph weight named by its loader key (`weight_name`). A device no vendor file describes runs
    no kernel of the library: its weights stay in the container's order, as with no profile in force."""
    from nbxtensor import tuning as _tuning
    from neurobrix.core.config.loader import UnsupportedArchitectureError, vendor_config_for_device
    _lk = _tuning.launch_keys()
    layouts = set()
    for d in devices or ():
        brand = getattr(getattr(d, "brand", None), "value", getattr(d, "brand", None))
        try:
            cfg = vendor_config_for_device(str(brand), getattr(d, "architecture", None),
                                           getattr(d, "compute_capability", None), model=getattr(d, "name", None))
        except UnsupportedArchitectureError:
            continue
        layout = (cfg.get("conv") or {}).get("weight_layout")
        if layout not in _lk.CONV_WEIGHT_LAYOUTS:
            raise ValueError(f"ZERO FALLBACK: the vendor file of {getattr(d, 'name', d)!r} states "
                             f"conv.weight_layout={layout!r}; every profile states one of {_lk.CONV_WEIGHT_LAYOUTS}")
        layouts.add(layout)
    if "KRSC" not in layouts:
        return {}
    out: Dict[str, set] = {}
    for c in components or ():
        graph = getattr(c, "graph", None) or {}
        tensors = graph.get("tensors") or {}
        names = {(tensors.get(t) or {}).get("weight_name") or t.split("::", 1)[1]
                 for t in _lk.krsc_conv_weights(graph, "KRSC")}
        if names:
            out[c.name] = names
    return out


def _steady(plan, key_sizes, shard_sizes, engine: str, dtype_bytes, is_block_key, file_held_bytes=None) -> Dict[str, int]:
    """{component: the host bytes it holds for as long as it is loaded} (the module's `steady` rules): a host-computed
    or host-sharded component's weights, and the streamed pieces Prism holds in host memory between runs
    (`plan.layer_stream_host_held`, `layer_partition.hold_on_host`) at the bytes the partition priced them. The routed
    experts a discrete store leaves in the container's files (`file_held_bytes`) are not held: their pages are the page
    cache's."""
    steady: Dict[str, int] = {}
    host_held = getattr(plan, "layer_stream_host_held", None) or {}
    for name, alloc in plan.components.items():
        mem = plan.component_memory.get(name)
        keys = key_sizes.get(name) or {}
        shards = shard_sizes.get(name) or {}
        host_shards = {s for s, d in (alloc.shard_map or {}).items() if _on_host(d)}
        held = int((host_held.get(name) or {}).get("bytes", 0))
        in_files = int((file_held_bytes or {}).get(name, 0))
        if engine == "compiled":
            if _on_host(alloc.device):
                if mem is None:
                    raise ValueError(f"ZERO FALLBACK: {name} computes on the host and has no priced memory")
                width = dtype_bytes[str(alloc.dtype)]
                held += mem.weight_bytes * HOST_COMPUTE_BYTES // width + mem.activation_bytes + mem.overhead_bytes
            elif host_shards and mem is not None:
                total = sum(shards.values())
                on_host = sum(shards.get(s, 0) for s in host_shards)
                held += max(0, (mem.weight_bytes * on_host // total if total else mem.weight_bytes) - in_files)
        elif host_shards or _on_host(alloc.device):
            held += max(0, sum(n for k, n in keys.items() if is_block_key(k)) - in_files)
        if held:
            steady[name] = int(held)
    return steady


def host_footprint(plan, key_sizes: Mapping[str, Mapping[str, int]],
                   shard_sizes: Mapping[str, Mapping[str, int]], engine: str,
                   base_mb: Optional[int], dtype_bytes: Mapping[str, int],
                   is_block_key, stored_dtypes: Optional[Mapping[str, set]] = None,
                   resident_bytes: int = 0, output_bytes: int = 0, device_bytes: int = 0,
                   streamed_loads: Optional[Mapping[str, Sequence[Collection[str]]]] = None,
                   load_workers: int = 0, pinned_in_flight: int = 0, file_backed: Optional[Mapping[str, Collection[str]]] = None,
                   device_weight_bytes: Optional[int] = None, unified: bool = False,
                   krsc_keys: Optional[Mapping[str, Collection[str]]] = None, file_held_bytes: Optional[Mapping[str, int]] = None, transposition_bytes: Optional[Mapping[str, int]] = None) -> Dict:
    """The host bytes `plan` holds on `engine`: {total, resident, base, steady (+ per component), transient}.

    key_sizes    {component: {weight key: stored bytes}}  (the weights index)
    shard_sizes  {component: {shard name: bytes}}         (the container's shards)
    stored_dtypes {component: {stored floating dtypes}}  (the weights index): what a load reads at, beside
                 the plan's dtype it pins at
    base_mb      what this engine's device work adds on this machine, or None (not measured)
    resident_bytes what the planning process holds when it prices (the caller measures it)
    output_bytes   what the output boundary holds (the largest graph output x the family's save cost)
    device_bytes   the device plan's bytes when the device draws on host memory (unified), 0 otherwise
    streamed_loads {component: [weight keys of each segment]} for the components the plan streams; the
                 keys no segment names load together as one more load (the compiled engine's rule)
    load_workers, pinned_in_flight  the loader's workers and its uploads outstanding per worker
                 (core.workspace), required when a component is streamed on the compiled engine
    file_backed  {component: weight keys} its loads never read: an expert store's routed experts, mapped
                 from the container's files on a unified device; every one must be sized by the index
    file_held_bytes {component: bytes at the plan's dtype} of the routed experts a discrete store leaves in the
                 container's files (`expert_topology.file_held_expert_bytes`): never part of its steady host bytes
    transposition_bytes {component: host bytes its expert store holds for a moment, once loaded, to lay its slabs out}
                 (`expert_topology.transposition_bytes`): a transient beside the loads, never their sum
    device_weight_bytes  on a unified device under a plan that loads on demand: the weights its dearest phase holds
                 (the KV cache that outlives its owner included). A Triton load's tensors in flight sit beside the
                 weights already landed, never beside the activations of the compute that follows the load, so the
                 load and the peak are priced as the larger of the two - Janus-Pro-7B triton on the idle Mac held
                 14 151 MB of device at its peak where the sum priced 1 600 MB of copies beside it (2026-10-28)
    unified      whether the cards the plan loads onto draw on the host's memory: a Triton load then holds its read
                 buffer alone, never a staging ring (`triton_load_transient_bytes`)
    krsc_keys    {component: weight keys} the Triton loader reads channels-innermost (`krsc_weight_keys`): with the
                 keys of the streamed pieces the plan holds on the host, the keys it places whole, priced at their
                 own rule (`triton_whole_placed_keys`, `triton_load_transient_bytes`)
    """
    if engine not in ENGINES:
        raise ValueError(f"ZERO FALLBACK: no host rules for engine {engine!r} (known: {ENGINES})")
    steady = _steady(plan, key_sizes, shard_sizes, engine, dtype_bytes, is_block_key, file_held_bytes)
    steady_bytes = (max(steady.values(), default=0) if plan.loading_mode == "lazy"
                    else sum(steady.values()))
    if engine == "compiled":
        def _passes_through(name, stored_bytes):
            alloc = plan.components.get(name)
            widths = [dtype_bytes[d] for d in ((stored_dtypes or {}).get(name) or ()) if d in dtype_bytes]
            pinned = stored_bytes
            if alloc is not None and widths and str(alloc.dtype) in dtype_bytes:
                pinned = stored_bytes * dtype_bytes[str(alloc.dtype)] // min(widths)
            return stored_bytes + pinned
        def _pins(name):
            # The loader's own test (pytorch/core/io/weight_loader.py `_load_weight_file`: `is_cuda`).
            if any(map(_on_host, (plan.components[name].shard_map or {}).values())):
                return False                       # held on the host: loaded there unpinned (zero3 / expert store)
            return str(plan.components[name].device).startswith(("cuda", "hip"))
        def _streams_through(name, loads, among=None):
            # `among`: the keys the loader reads (a unified store's file-backed experts are never read).
            keys = key_sizes.get(name) or {}
            if among is not None:
                keys = {k: n for k, n in keys.items() if k in among}
            if not keys:
                raise ValueError(f"ZERO FALLBACK: {name} is streamed and the weights index sizes none of its keys")
            pins = name in plan.components and _pins(name)
            if load_workers < 1 or (pins and pinned_in_flight < 1):
                raise ValueError(f"ZERO FALLBACK: {name} is loaded per tensor and no loader workers / uploads in "
                                 f"flight were given ({load_workers}, {pinned_in_flight})")
            named = set()
            sizes = []
            for load in loads:
                # A name the index does not size is a constant the graph holds (a rotary inv_freq), never read
                # from a shard; a segment that names weights yet sizes NONE reads another key space.
                read = [k for k in load if k in keys]
                if load and not read:
                    raise ValueError(f"ZERO FALLBACK: {name}: a segment's weights are all absent from the "
                                     f"weights index (another key space?): {sorted(load)[:3]}")
                named.update(read)
                sizes.append(sum(keys[k] for k in read))
            sizes.append(sum(n for k, n in keys.items() if k not in named))
            # In flight across the workers: each holds the tensor it reads (as read, as converted) and, where the
            # loader pins, at most `pinned_in_flight` uploads, so at most workers x (1 + in flight) distinct
            # tensors - the largest that many, each as read, converted and pinned (a bound: one tensor is never
            # all three at once). Where it does not pin, one tensor per worker, as read and as converted.
            alloc = plan.components.get(name)
            stored = set((stored_dtypes or {}).get(name) or ())
            converts = alloc is not None and bool(stored) and stored != {str(alloc.dtype)}

            def _cost(n):
                at_plan = _passes_through(name, n) - n
                if not pins:
                    return n + (at_plan if converts else 0)
                return n + at_plan + (at_plan if converts else 0)
            in_flight = sorted(keys.values(), reverse=True)[:load_workers * (1 + pinned_in_flight if pins else 1)]
            # The file pages a load maps: its stored bytes, and never more than the shards its workers hold
            # open at once (one each, `safe_open` per shard) - deepseek-moe on the 32 GB card: a 27.5 GB segment
            # read through 2 GB shards by 8 workers held 14.7 GB of RssFile.
            shards = sorted((shard_sizes.get(name) or {}).values(), reverse=True)
            mapped = min(max(sizes), sum(shards[:load_workers])) if shards else max(sizes)
            if not pins:
                # Clean file pages the host reclaims at will, and counts as AVAILABLE (nbxtensor/backend/host_memory.py:
                # "File-backed pages" on macOS) - the figure this price is set against; pricing them counts
                # them twice. The M4, 2026-10-12, PixArt-XL-2's T5 (17.7 GB fp32, 10 shards) read per tensor
                # by 8 workers: peak RSS 15.6 GB, peak phys_footprint 0.59 GB.
                mapped = 0
            return mapped + sum(_cost(n) for n in in_flight)
        def _loaded(name, stored_bytes):
            skipped = set((file_backed or {}).get(name) or ())
            if not skipped:
                return stored_bytes
            keys = key_sizes.get(name) or {}
            unsized = sorted(skipped - set(keys))
            if unsized:
                raise ValueError(f"ZERO FALLBACK: {name}: {len(unsized)} file-backed expert weight(s) are absent "
                                 f"from the weights index (another key space?): {unsized[:3]}")
            return stored_bytes - sum(keys[k] for k in skipped)
        def _whole(name):
            # The non-streamed load reads the component in one pass: one load of every key not file-backed.
            _loaded(name, 0)                       # refuses a file-backed key the index does not size
            skipped = set((file_backed or {}).get(name) or ())
            return set(key_sizes.get(name) or {}) - skipped
        held, kept = list((transposition_bytes or {}).values()), []
        for name, sh in shard_sizes.items():
            if not sh or key_sizes.get(name) == {}:      # every weight it reads is held by the component it is tied to
                continue
            if name in (streamed_loads or {}):
                passes = _streams_through(name, streamed_loads[name])
                (kept if name in plan.components and _pins(name) else held).append(passes)
            else:                                  # the whole component as one load, one tensor at a time
                read = _whole(name)
                (kept if name in plan.components and _pins(name) else held).append(
                    _streams_through(name, [read], among=read))
        # What a pinning load leaves in the caching host allocator adds up under eager, beneath any later
        # load; a per-tensor load gives everything back when it ends.
        if plan.loading_mode == "eager":
            transient = sum(kept) + max(held, default=0)
        else:
            transient = max(held + kept, default=0)
    else:
        transient = _triton_transient(plan, key_sizes, stored_dtypes, streamed_loads, krsc_keys, unified, transposition_bytes)
    base = int(base_mb) << 20 if base_mb is not None else 0
    if engine == "triton" and device_weight_bytes is not None:
        loaded_or_peak = max(int(device_bytes), int(device_weight_bytes) + transient)
    else:
        loaded_or_peak = int(device_bytes) + transient
    return {"engine": engine,
            "total_bytes": int(resident_bytes) + base + steady_bytes + loaded_or_peak + int(output_bytes),
            "resident_bytes": int(resident_bytes), "output_bytes": int(output_bytes), "device_bytes": int(device_bytes),
            "base_bytes": base, "base_measured": base_mb is not None,
            "steady_bytes": steady_bytes, "steady": steady, "transient_bytes": transient,
            "loading": plan.loading_mode}


import ctypes
from ctypes import wintypes


class _WinProcessMemoryCounters(ctypes.Structure):  # <psapi.h>, PROCESS_MEMORY_COUNTERS
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_WinProcessMemoryCountersPtr = ctypes.POINTER(_WinProcessMemoryCounters)


def process_footprint_now() -> int:
    """This process's memory NOW, as the host's memory guard counts it - the floor a price door adds a
    key's priced peak to, and the `resident` term of a plan's host footprint (what the planning process
    holds when it prices; solve()'s unified descent takes it off as already out of the reading). ONE
    reader for both: the resident term was read by its own function, ru_maxrss on macOS - a high-water
    mark, not what the process holds, so the descent took off more than the reading had excluded and
    the host ledger reserved it in full. DeepSeek-Coder-V2-Lite-Instruct on Apple silicon (2026-10-04 20:25,
    15.5-15.7 GB free): resident 5 025 MB, yet the plan read at least 12 288 MB free in that same
    process (it planned the 12 288 rung, base 0), so it held at most ~3.2 GB then; a host side of
    17 128 MB was accepted as 12 103 and no ledger could admit it. Linux: VmRSS (/proc/self/status). macOS: the physical footprint
    (`proc_pid_rusage`, `ri_phys_footprint` - what `footprint -f` reports and what a unified-memory
    guard kills on), never `ru_maxrss`, a high-water mark: the certifier read it ONCE at its start
    (425 MiB on Apple silicon, 2026-10-03) while the process sat at 1.1-1.7 GB between keys, so the door
    admitted up to ~1 GB more than its budget. Windows: the working set (psapi GetProcessMemoryInfo). Anywhere else:
    refused by name (ZERO FALLBACK)."""
    import os
    import sys
    if sys.platform.startswith("linux"):
        with open("/proc/self/status", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) << 10
        raise RuntimeError("ZERO FALLBACK: /proc/self/status carries no VmRSS")
    if sys.platform == "darwin":

        class _RusageInfoV0(ctypes.Structure):                      # <sys/resource.h>, RUSAGE_INFO_V0
            _fields_ = [("ri_uuid", ctypes.c_uint8 * 16), ("ri_user_time", ctypes.c_uint64),
                        ("ri_system_time", ctypes.c_uint64), ("ri_pkg_idle_wkups", ctypes.c_uint64),
                        ("ri_interrupt_wkups", ctypes.c_uint64), ("ri_pageins", ctypes.c_uint64),
                        ("ri_wired_size", ctypes.c_uint64), ("ri_resident_size", ctypes.c_uint64),
                        ("ri_phys_footprint", ctypes.c_uint64), ("ri_proc_start_abstime", ctypes.c_uint64),
                        ("ri_proc_exit_abstime", ctypes.c_uint64)]
        info = _RusageInfoV0()
        rc = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 0, ctypes.byref(info))
        if rc != 0:
            raise RuntimeError(f"ZERO FALLBACK: proc_pid_rusage returned {rc}")
        return int(info.ri_phys_footprint)
    if sys.platform == "win32":
        # the process's working set (psapi GetProcessMemoryInfo, through ctypes: psutil is no dependency) - the physical
        # memory the process holds, the analogue of VmRSS
        c = _WinProcessMemoryCounters()
        c.cb = ctypes.sizeof(_WinProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetLastError.argtypes = []
        kernel32.GetLastError.restype = wintypes.DWORD
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, _WinProcessMemoryCountersPtr, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(c), c.cb):
            raise RuntimeError(f"ZERO FALLBACK: GetProcessMemoryInfo failed ({kernel32.GetLastError()})")
        return int(c.WorkingSetSize)
    raise RuntimeError(f"ZERO FALLBACK: no reader of a process's footprint on {sys.platform}")


def summary(hf: Mapping) -> str:
    """The one line a run and `--explain-plan` print for the plan's host figure - the line the regression
    matrix reads into a cell's row as the estimate its measured peak judges."""
    base = f"{hf['base_bytes'] / 2**20:.0f} MB" if hf["base_measured"] else "UNMEASURED on this profile"
    held = ", ".join(f"{k} {v / 2**20:.0f} MB" for k, v in hf["steady"].items())
    return (f"{hf['total_bytes'] / 2**20:.0f} MB on the {hf['engine']} engine = resident "
            f"{hf.get('resident_bytes', 0) / 2**20:.0f} MB + engine {base}"
            f" + held {hf['steady_bytes'] / 2**20:.0f} MB ({hf['loading']})"
            f" + loading {hf['transient_bytes'] / 2**20:.0f} MB + output {hf.get('output_bytes', 0) / 2**20:.0f} MB"
            + (f" + device plan {hf['device_bytes'] / 2**20:.0f} MB (unified)" if hf.get("device_bytes") else "")
            + (f"  [held: {held}]" if held else ""))


def streamed_loads(plan, partitions, components, topology: Optional[Mapping] = None) -> Dict:
    """The host estimate's view of what a plan loads at a time: each streamed component's segments as weight-key sets
    (only the partitions this plan WON, `plan.layer_stream_plan`, out of `partitions` {component: its partition}), and the
    loader's pinned uploads in flight (core.workspace, the loader's own source) - for every plan, as a load the loader
    does not pin for is per tensor whether streamed or not. Its reads in flight are `load_ceiling`'s. `components` are the
    neural components: a parameter the graph EMBEDS (`constant: True`, its bytes in graph.json - HAT's RGB `mean`) is
    loaded with the graph by every executor, never from a shard: a segment reading only that is no load (the footprint
    refused it as reading "another key space", 2026-10-22). The partition keeps pricing it as it did: its cuts do not
    move. A weight the container declares TIED (`topology`, `core.runtime.tied_weights`) is read under the name it is stored
    by, and never by this component when another one stores it: canary's language model runs its head on the token table
    its embedding component loads."""
    from neurobrix.core.runtime.tied_weights import ties_across, ties_within
    parts, topology = partitions or {}, topology or {}
    graphs = {getattr(c, "name", None): getattr(c, "graph", None) or {} for c in (components or [])}

    def embedded(name):
        return {t.get("weight_name") or tid for tid, t in (graphs.get(name, {}).get("tensors") or {}).items()
                if t.get("is_parameter") and t.get("constant")}

    def read(name, names):
        within = ties_within(topology, name)
        return {within.get(n, n) for n in set(names) - embedded(name) - set(ties_across(topology, name))}
    return {"streamed_loads": {name: [read(name, seg.weight_names) for seg in parts[name].segments]
                               for name in (plan.layer_stream_plan or ())},
            "pinned_in_flight": pinned_uploads_in_flight()}
