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
    compiled, every load - whole or streamed (core/io/weight_loader.py `_load_with_pinned_dma`, core/io/
        direct_safetensors.py): one shard per loader worker (the weight reader's `map`: at most `load_workers` at
        once, never more than the component's shards), read by positioned reads into buffers of the load's own -
        never a mapping, so no file page is held - at most the load's bound at a time (`core.workspace.
        direct_read_bound`: `io.direct_read_chunk_bytes`, never above the largest tensor read). Onto a card (the
        loader's `is_cuda` test) a worker holds one read's buffer and its ring of `io.pinned_uploads_in_flight` pinned
        slots of the bound, each a block of PyTorch's caching host allocator, which rounds a block up to a power of
        two (ATen CachingHostAllocator.h) and reuses it only for its own class: a worker that reads more than one
        shard may leave a ring of each smaller class in that cache until the load ends, and the classes halve, so at
        most the largest once more. A conversion that keeps the width runs on the card, one that changes it on the
        host from the read's buffer straight into the slot: no other host copy. The pinned host cache is emptied when
        the component's load ends (`load_component`, `load_component_with_shard_map`); a component HELD on the host
        (shards on "cpu": zero3, an expert store) is loaded to the host unpinned and then copied, one weight at a
        time, into ONE block registered once filled (pytorch/strategies/pinned_block.py) - its weights once, its
        steady term; Qwen3-Coder-30B native, 2026-11-06: anonymous peak 62.5 GB for 57.6 GB held, where the
        whole-component rule priced 115 GB of loading. V100, 2026-12-14, a cold run with the pages evicted: the
        mapped reader this replaced peaked at 3030 MB of host (TinyLlama-1.1B) and 3148 MB (granite-3.1-1b-a400m),
        this one at 1286 MB and 1497 MB, priced on the v100-32g profile at 1744 MB and 1999 MB (loading 384 and
        576 MB: two 64 MiB slots and a read per worker, the two components' loads added under eager);
    compiled, a component the plan STREAMS (layer_streaming): each segment, and the keys no segment names, is one
        load as above, the largest priced;
    compiled, onto a device the loader does not pin for (anything but cuda/hip: mps, xpu, cpu - the loader's own
        `is_cuda` test): a worker holds the run it reads (the bound, or a lone tensor larger: the largest that many
        tensors, one per worker) and, where the load converts, the converted tensor beside it, moved to the device
        and dropped; the device copy is the device plan's;
    triton: one tensor at a time, as read and as converted (triton/weight_loader.py);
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
per component (core/io/weight_loader.py `load_component`), so a component's pinned blocks can all be
outstanding until then, and afterwards they return to the allocator's free list, where the next component
reuses them only where sizes fit. An eager plan's sum is the most its passes can hold (none reused), a
lazy plan's largest pass what one component alone holds; the matrix's peaks lie between the two for
eager plans and at or under the largest pass for lazy ones (66 cells, 2026-09-27). layer_streaming re-reads a segment from disk per run, except the pieces Prism holds in host memory between runs (`plan.layer_stream_host_held`, a steady term), and KV
caches live on the card, except under cpu_execution, whose components are priced as host compute.

Pure arithmetic, no torch: Prism is torch-free (R33).
"""
from __future__ import annotations

from typing import Collection, Dict, Mapping, Optional, Sequence

from neurobrix.branch_door import engine_of as engine_of
from neurobrix.core.workspace import direct_read_bound
from neurobrix.pytorch.prism.disk_stream_plan import effective_key_sizes

#: Copies of one tensor the triton loader holds: as read and as converted (triton/weight_loader.py).
TRITON_COPIES_PER_TENSOR = 2
#: Bytes per element the compiled host path computes in.
HOST_COMPUTE_BYTES = 4

ENGINES = ("compiled", "triton")


def pinned_class(nbytes: int) -> int:
    """The bytes PyTorch's caching host allocator holds for a pinned block of `nbytes`: rounded up to a power of two
    (ATen/core/CachingHostAllocator.h, `roundSize`), the class it reuses the block for."""
    return 1 << max(0, int(nbytes) - 1).bit_length()


def _on_host(device) -> bool:
    return str(device).startswith("cpu")


def triton_load_copies_bytes(key_sizes: Mapping[str, Mapping[str, int]]) -> int:
    """What the Triton loader holds in host memory for the tensor it loads at one moment: the largest tensor, as read
    and as converted (`TRITON_COPIES_PER_TENSOR`), from {component: {weight: stored bytes}}."""
    return TRITON_COPIES_PER_TENSOR * max((n for ks in key_sizes.values() for n in ks.values()), default=0)


def _steady(plan, key_sizes, shard_sizes, engine: str, dtype_bytes, is_block_key) -> Dict[str, int]:
    """{component: the host bytes it holds for as long as it is loaded} (the module's `steady` rules): a host-computed
    or host-sharded component's weights, and the streamed pieces Prism holds in host memory between runs
    (`plan.layer_stream_host_held`, `layer_partition.hold_on_host`) at the bytes the partition priced them."""
    steady: Dict[str, int] = {}
    host_held = getattr(plan, "layer_stream_host_held", None) or {}
    for name, alloc in plan.components.items():
        mem = plan.component_memory.get(name)
        keys = key_sizes.get(name) or {}
        shards = shard_sizes.get(name) or {}
        host_shards = {s for s, d in (alloc.shard_map or {}).items() if _on_host(d)}
        held = int((host_held.get(name) or {}).get("bytes", 0))
        if engine == "compiled":
            if _on_host(alloc.device):
                if mem is None:
                    raise ValueError(f"ZERO FALLBACK: {name} computes on the host and has no priced memory")
                width = dtype_bytes[str(alloc.dtype)]
                held += mem.weight_bytes * HOST_COMPUTE_BYTES // width + mem.activation_bytes + mem.overhead_bytes
            elif host_shards and mem is not None:
                total = sum(shards.values())
                on_host = sum(shards.get(s, 0) for s in host_shards)
                held += mem.weight_bytes * on_host // total if total else mem.weight_bytes
        elif host_shards or _on_host(alloc.device):
            held += sum(n for k, n in keys.items() if is_block_key(k))
        if held:
            steady[name] = int(held)
    return steady


def host_footprint(plan, key_sizes: Mapping[str, Mapping[str, int]],
                   shard_sizes: Mapping[str, Mapping[str, int]], engine: str,
                   base_mb: Optional[int], dtype_bytes: Mapping[str, int],
                   is_block_key, stored_dtypes: Optional[Mapping[str, set]] = None,
                   resident_bytes: int = 0, output_bytes: int = 0, device_bytes: int = 0,
                   streamed_loads: Optional[Mapping[str, Sequence[Collection[str]]]] = None,
                   load_workers: int = 0, pinned_in_flight: int = 0, read_chunk_bytes: Optional[int] = None,
                   file_backed: Optional[Mapping[str, Collection[str]]] = None,
                   device_weight_bytes: Optional[int] = None) -> Dict:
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
    read_chunk_bytes the loader's read size (`io.direct_read_chunk_bytes`, its own source when None): the bound of a
                 load, with its largest tensor (`core.workspace.direct_read_bound`)
    file_backed  {component: weight keys} its loads never read: an expert store's routed experts, mapped
                 from the container's files on a unified device; every one must be sized by the index
    device_weight_bytes  on a unified device under a plan that loads on demand: the weights its dearest phase holds
                 (the KV cache that outlives its owner included). A Triton load's tensors in flight sit beside the
                 weights already landed, never beside the activations of the compute that follows the load, so the
                 load and the peak are priced as the larger of the two - Janus-Pro-7B triton on the idle Mac held
                 14 151 MB of device at its peak where the sum priced 1 600 MB of copies beside it (2026-10-28)
    """
    if engine not in ENGINES:
        raise ValueError(f"ZERO FALLBACK: no host rules for engine {engine!r} (known: {ENGINES})")
    steady = _steady(plan, effective_key_sizes(key_sizes, getattr(plan, "disk_stream_tensors", None)), shard_sizes, engine, dtype_bytes, is_block_key)
    steady_bytes = (max(steady.values(), default=0) if plan.loading_mode == "lazy"
                    else sum(steady.values()))
    if engine == "compiled":
        def _at_plan(name, stored_bytes):
            # a tensor of `stored_bytes` converted to the plan's dtype (from its narrowest stored dtype: the widest
            # conversion)
            alloc = plan.components.get(name)
            widths = [dtype_bytes[d] for d in ((stored_dtypes or {}).get(name) or ()) if d in dtype_bytes]
            if alloc is not None and widths and str(alloc.dtype) in dtype_bytes:
                return stored_bytes * dtype_bytes[str(alloc.dtype)] // min(widths)
            return stored_bytes
        def _pins(name):
            # The loader's own test (core/io/weight_loader.py `_load_weight_file`: `is_cuda`).
            if any(map(_on_host, (plan.components[name].shard_map or {}).values())):
                return False                       # held on the host: loaded there unpinned (zero3 / expert store)
            return str(plan.components[name].device).startswith(("cuda", "hip"))
        def _streams_through(name, loads, among=None):
            # `among`: the keys the loader reads (a unified store's file-backed experts are never read).
            keys = effective_key_sizes(key_sizes, getattr(plan, "disk_stream_tensors", None)).get(name) or {}
            if among is not None:
                keys = {k: n for k, n in keys.items() if k in among}
            if not keys:
                raise ValueError(f"ZERO FALLBACK: {name} is streamed and the weights index sizes none of its keys")
            pins = name in plan.components and _pins(name)
            if load_workers < 1 or (pins and pinned_in_flight < 1):
                raise ValueError(f"ZERO FALLBACK: {name} is loaded per tensor and no loader workers / uploads in "
                                 f"flight were given ({load_workers}, {pinned_in_flight})")
            for load in loads:
                # A name the index does not size is a constant the graph holds (a rotary inv_freq), never read
                # from a shard; a segment that names weights yet sizes NONE reads another key space.
                if load and not any(k in keys for k in load):
                    raise ValueError(f"ZERO FALLBACK: {name}: a segment's weights are all absent from the "
                                     f"weights index (another key space?): {sorted(load)[:3]}")
            # One shard per worker (the module's rule): a worker's read buffer and, where the loader pins, its ring
            # of `pinned_in_flight` slots of the bound, each at its pinned class (a second ring of the smaller
            # classes where a worker reads more than one shard); where it does not pin, the run it reads - the bound
            # or a lone tensor larger, never more than a shard - and the tensor converted from it.
            shards = shard_sizes.get(name) or {}
            workers = min(load_workers, len(shards)) if shards else load_workers
            bound = direct_read_bound(max(keys.values()), read_chunk_bytes)
            if pins:
                classes = 2 if len(shards) > workers else 1
                return workers * (bound + pinned_in_flight * classes * pinned_class(bound))
            alloc = plan.components.get(name)
            stored = set((stored_dtypes or {}).get(name) or ())
            converts = alloc is not None and bool(stored) and stored != {str(alloc.dtype)}
            shard = max(shards.values()) if shards else None

            def _run(n):
                run = max(bound, n)
                return run if shard is None else min(run, max(shard, n))
            return sum(_run(n) + (_at_plan(name, n) if converts else 0)
                       for n in sorted(keys.values(), reverse=True)[:workers])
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
        held, kept = [], []
        for name, sh in shard_sizes.items():
            if not sh:
                continue
            if name in (streamed_loads or {}):
                passes = _streams_through(name, streamed_loads[name])
                (kept if name in plan.components and _pins(name) else held).append(passes)
            else:                                  # the whole component as one load, one tensor at a time
                read = _whole(name)
                (kept if name in plan.components and _pins(name) else held).append(
                    _streams_through(name, [read], among=read))
        # What a pinning load leaves in the caching host allocator adds up under eager, beneath any later
        # load; a host-read load gives everything back when it ends.
        if plan.loading_mode == "eager":
            transient = sum(kept) + max(held, default=0)
        else:
            transient = max(held + kept, default=0)
    else:
        transient = triton_load_copies_bytes(key_sizes)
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


def streamed_loads(plan, partitions, components) -> Dict:
    """The host estimate's view of what a plan loads at a time: each streamed component's segments as weight-key sets
    (only the partitions this plan WON, `plan.layer_stream_plan`, out of `partitions` {component: its partition}), and the
    loader's pinned uploads in flight (core.workspace, the loader's own source) - for every plan, as a load the loader
    does not pin for is per tensor whether streamed or not. Its reads in flight are `load_ceiling`'s. `components` are the
    neural components: a parameter the graph EMBEDS (`constant: True`, its bytes in graph.json - HAT's RGB `mean`) is
    loaded with the graph by every executor, never from a shard: a segment reading only that is no load (the footprint
    refused it as reading "another key space", 2026-10-22). The partition keeps pricing it as it did: its cuts do not
    move."""
    from neurobrix.core.workspace import pinned_uploads_in_flight
    parts = partitions or {}
    graphs = {getattr(c, "name", None): getattr(c, "graph", None) or {} for c in (components or [])}

    def embedded(name):
        return {t.get("weight_name") or tid for tid, t in (graphs.get(name, {}).get("tensors") or {}).items()
                if t.get("is_parameter") and t.get("constant")}
    return {"streamed_loads": {name: [set(seg.weight_names) - embedded(name) for seg in parts[name].segments]
                               for name in (plan.layer_stream_plan or ())},
            "pinned_in_flight": pinned_uploads_in_flight()}
