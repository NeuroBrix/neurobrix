"""Execute one component a segment at a time, holding the weights of the segments the plan's window holds: the one
computing and, where the plan holds more than one (`layer_stream_prefetch`), the ones loading ahead of it.

The rung below every rung that keeps a component whole. `lazy_sequential`
reduces the requirement from sum(components) to max(component);
`cpu_streaming` does the same on the host. Neither helps a model that is ONE
component larger than the budget - measured 2026-09-09,
`DeepSeek-Coder-V2-Lite-Instruct` is a single `model` component of 17777 MB of
live weights. This rung cuts the component itself.

Prism decides WHERE to cut (`prism/layer_partition.py`, from dataflow, never
from a module name) and this executes what it decided. The segments are
carried in the plan rather than recomputed here, because the executor's graph
may have been transformed since Prism read it and a boundary recomputed on a
different graph is not the boundary the budget was accepted under.

ZERO SEMANTIC, and no vendor: it names no backend and no brand. It runs
wherever the allocation points; the one device fact it asks is whether torch
gives the device a second stream to load on (`_TransferStream.on`).

The PyTorch branch's (RED_LINES.md lines 16-22): the Triton engine's is its twin's
(`neurobrix.triton.strategies.layer_streaming`); a Triton segment executor reaching
here is refused by name.
"""

from __future__ import annotations

from functools import partial
import math
import os
from pathlib import Path
from neurobrix.core.module.weights.user_lora import run_segment_with_user_lora

import torch

from typing import Any, Callable, Dict, List, Mapping, Optional, Set

from neurobrix.core.memory.observed_demand import stretch_bounds
from neurobrix.core.runtime.graph_executor import output_key
from neurobrix.pytorch.core.device_utils import tensor_bytes_on
from neurobrix.pytorch.strategies.base import ExecutionStrategy
import logging
_log = logging.getLogger(__name__)


_ABSENT = object()


def _piece_input(values: Dict[str, Any], name: str) -> Any:
    """A piece's input by the name the executor strips from `input::<name>`: flat first (a seam
    tensor id, a plain component input), then a DOTTED component input walked through the nested
    dict the synthesizer builds (`added_cond_kwargs.resolution`) - the same resolution
    `GraphExecutor` applies to its own inputs. A symbol CARRIER is a component input and may be
    dotted; looked up flat it was refused as "nothing before it produced them"."""
    if name in values:
        return values[name]
    cur: Any = values
    for part in name.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return _ABSENT
    return cur


def _place_values(values: Dict[str, Any], seg_exec: Any, needed: List[str], final: Set[str], *,
                  swapped: bool = True, staged: bool = False, pinned: bool = True) -> None:
    """Bring what a piece reads to its device. `swapped`: park every other value on the host, the component's own
    outputs (`final`) excepted. `staged`, a component with a stretch staged from the host: park what this piece reads
    in slices, a component output included (`_declared_outputs` brings it back)."""
    if not (swapped or staged):
        return
    from neurobrix.pytorch.strategies.value_parking import to_device, to_host
    park = to_host if pinned else partial(to_host, pinned=False)
    dev = getattr(seg_exec, "device", None)
    # a sliced stretch reads some of its inputs only in slices: those stay on the host, each pass
    # uploading its slice (`ChunkedPiece.sliced_input_names`, the rule Prism prices)
    by_slice = set(seg_exec.sliced_input_names()) if hasattr(seg_exec, "sliced_input_names") else set()
    reads = set(needed) - by_slice
    for n in list(values):
        if n in reads:
            values[n] = to_device(values[n], dev)
        elif (staged and n in by_slice) or (swapped and n not in final):
            values[n] = park(values[n])


def _declared_outputs(component_name: str, declared: List[str], tensors: Dict[str, Any],
                      values: Dict[str, Any], *, device: Any = None) -> Dict[str, Any]:
    """The component's outputs out of the values its pieces left; one no piece returned is refused by name.
    `device`: where they are owed when a stretch staged from the host may have left one parked."""
    # The component's declared outputs, keyed as a whole run keys them (`output_name`,
    # else the tid) - not the last piece's dict, which holds only what the last piece
    # produced and, in the triton engine, the protected tids beside them.
    from neurobrix.pytorch.strategies.value_parking import is_parked, to_device
    result: Dict[str, Any] = {}
    for tid in declared:
        key = output_key(tensors.get(tid), tid)
        if key not in values:
            raise RuntimeError(
                f"layer_streaming: '{component_name}' declares output {key!r} and no "
                f"piece returned it")
        val = values[key]
        result[key] = to_device(val, device) if is_parked(val, device) else val
    return result


def _stretch_ran(base: Any, seg_exec: Any, dag: Dict[str, Any]) -> Dict[str, Any]:
    """The stretch a piece runs, as `stretch_bounds` names it; one staged from the host has no token axis to name.
    `order`: the ops of the component `base` runs, in the order they run, where its graph names one (`not_finer`)."""
    spec, order = getattr(seg_exec, "_spec", None), (getattr(base, "_dag", None) or {}).get("execution_order")
    ran = ({"first_op": spec.first_op, "last_op": spec.last_op, "priced_bytes": spec.peak_device_bytes}
           if spec is not None else stretch_bounds(getattr(seg_exec, "_chunk", None), dag))
    return {**ran, "order": order} if order else ran


def _reset_segment_peak(seg_exec) -> None:
    """The compiled branch on CUDA counts its peak from the segment's start, so the line says THIS segment's worst
    op: an allocator keeps what that op needed, and the figures at the end cannot tell it from a fragmented cache."""
    dev = str(getattr(seg_exec, "device", "") or "")
    if str(getattr(seg_exec, "mode", "")).startswith("triton"):
        raise RuntimeError("ZERO FALLBACK: layer streaming: the Triton branch's strategies are neurobrix.triton.strategies")
    from neurobrix.pytorch.core.runtime.graph_executor_torch import reset_cuda_peak
    reset_cuda_peak(dev)                     # the run's peak kept before the counter restarts (none kept on MPS)


def _segment_memory_line(seg_exec) -> str:
    """`_device_line` and, on Windows, the host commit figures (`core.host_memory.commit_line`): a run refused by
    the OS for commit (os error 1455) shows what it had committed against the limit, segment by segment."""
    from neurobrix.core.host_memory import commit_line
    device = _device_line(seg_exec)
    commit = commit_line()
    return f"{device}; {commit}" if commit else device


def _device_line(seg_exec) -> str:
    """The device memory a streamed segment leaves when it has computed, before its release - said per segment so a
    per-second trace can tell live tensors from an allocator's cache (Apple silicon, 2026-10-15 01:58: Allegro's first
    transformer segment held 1.3 GB of weights while the footprint sat at 19 GB wired during its compute). The
    compiled branch reads torch's allocator (CUDA allocated / reserved, MPS allocated / driver)."""
    dev = str(getattr(seg_exec, "device", "") or "")
    # read after the device's queue drained: the line follows the run's last LAUNCH (Apple silicon, 2026-10-15 04:21:
    # MPS printed it the second the segment's weights arrived)
    from neurobrix.core.device_utils import device_sync
    if dev:
        device_sync(dev)
    from neurobrix.core.device_utils import device_allocator_figures
    f = device_allocator_figures(dev or None)
    if "allocated_mb" not in f:
        return f"no device allocator figures on {dev or 'this device'}"
    if "reserved_mb" in f:
        return (f"device allocated {f['allocated_mb']:.0f} MB, reserved {f['reserved_mb']:.0f} MB, "
                f"peak allocated {f['peak_allocated_mb']:.0f} MB")
    return f"device allocated {f['allocated_mb']:.0f} MB, driver {f['driver_mb']:.0f} MB"


def _weights_bytes(executor) -> int:
    """The bytes of the weights an executor holds now (torch)."""
    n = 0
    for t in (getattr(executor, "_weights", None) or {}).values():
        if t is not None:
            n += int(t.nbytes)
    return n


#: (component, engine) -> [(bytes, seconds) of each run's reloads]: the draws a steady reload rate is read from
_RELOAD_DRAWS: Dict[tuple, list] = {}


def _note_reload(executor, nbx_path, component: str, reloaded_bytes: int, seconds: float) -> None:
    """The engine's own measure of its per-token reload, handed to the active generated profile
    (`autodetect.note_reload_rate`): the fact Prism prices a streamed piece's reload with, BEFORE the run. The maintainer's row 167
    (2026-11-19) REPLACES the ruling of 2026-11-02 09:50 that "a rate a neighbour can disturb is no fact": a measured
    fact is kept once measured and never paid twice, and a measure that cannot conclude keeps its best figure with
    its spread. Three consecutive runs whose rates agree within
    the steadiness gate (`autodetect.STEADY_SPREAD`) give their median; three that do not are KEPT with their spread and
    date, priced at their low draw (`note_reload_rate(spread=)`), and replaced by the first steady three - never
    dropped, which made every later launch on a busy machine probe again (the catalogue's kept homes, 2026-11-19)."""
    from neurobrix.pytorch.prism import autodetect as _ad
    stored = _ad.stored_major(nbx_path, component)
    if stored is None or seconds <= 0:
        return
    engine = "compiled"
    draws = _RELOAD_DRAWS.setdefault((component, engine), [])
    draws.append((int(reloaded_bytes), float(seconds)))
    if len(draws) < 3:
        return
    last = draws[-3:]
    rates = sorted(b / s for b, s in last)
    med = rates[1]
    b = sum(x[0] for x in last)
    where = f"{os.path.basename(str(nbx_path))}:{component}"
    if rates[-1] - rates[0] > _ad.STEADY_SPREAD * med:
        if _ad.note_reload_rate(_ad.ACTIVE_HARDWARE_ID, engine, stored, b, b / med,
                                f"{where}, 3 runs not steady ({', '.join(f'{r / 1e9:.3f}' for r in rates)} GB/s)",
                                spread=(rates[0] / 1e9, rates[-1] / 1e9)):
            _log.debug(f"   [Reload] {component}: per-token reload not steady ({', '.join(f'{r / 1e9:.3f}' for r in rates)}"
                       f" GB/s over the last three runs): kept at its low draw until a steady measure")
        return
    _ad.note_reload_rate(_ad.ACTIVE_HARDWARE_ID, engine, stored, b, b / med, f"{where}, median of 3 steady runs")


class _TransferStream:
    """torch's second stream on one device, the one a streamed piece's weights load on while the device computes the
    piece before it, and the events that order the two streams. Made only where torch gives the device a stream of its
    own (`on`): its "cuda" device type, CUDA and HIP."""

    def __init__(self, device):
        import torch
        self._torch, self._device = torch, device
        self._stream = torch.cuda.Stream(device=device)

    @classmethod
    def on(cls, device) -> Optional["_TransferStream"]:
        """The transfer stream of `device`, or None where its loads have no second stream to run on."""
        import torch
        dev = torch.device(device) if device is not None else None
        return cls(dev) if dev is not None and dev.type == "cuda" else None

    def load(self, fn: Callable[[], None], after: Any) -> Any:
        """`fn` (a piece's load) issued on the transfer stream once the compute work `after` marks has finished (the
        piece whose place it takes, None for the first ones), and the event its copies complete at."""
        torch = self._torch
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            if after is not None:
                self._stream.wait_event(after)
            fn()
            ready = torch.cuda.Event()
            ready.record(self._stream)
        return ready

    def compute_waits(self, ready: Any) -> None:
        """The compute stream waits for `ready` (a piece's copies) before the work queued next: the host does not."""
        self._torch.cuda.current_stream(self._device).wait_event(ready)

    def computed(self) -> Any:
        """The compute stream's work so far, finished: the host waits, so the memory of a piece about to be released
        is never handed to the next load while a kernel still reads it. Returns the event the next load waits on."""
        done = self._torch.cuda.Event()
        done.record(self._torch.cuda.current_stream(self._device))
        done.synchronize()
        return done


class _PieceWindow:
    """The streamed pieces of one run whose weights the device holds at once: the piece computing and up to
    `depth - 1` pieces loading ahead of it, in piece order, on a transfer stream (`_TransferStream`) by one loader
    thread. A piece's copies gate only its own compute (`acquire`: the compute stream waits on its event); the piece
    that takes a released piece's place loads after that piece's compute has finished (`release`). Prism priced the
    window (`Partition.prefetch_depth`: any `depth` consecutive pieces fit beside the activations).

    Without a transfer stream, or at depth 1, each piece loads when its turn comes and nothing runs beside it.

    `load(i)` loads piece i, `free(i)` releases it after its run, `needs(i)` says whether piece i must load (a held
    piece already loaded does not). A context manager: leaving it waits for the loader and releases every piece it
    loaded that never ran (a run that raised), so no weights outlive the run the plan priced."""

    def __init__(self, load: Callable[[int], None], free: Callable[[int], None], needs: Callable[[int], bool],
                 count: int, depth: int, transfer: Optional[_TransferStream],
                 ssd_prefetch: Optional[Callable[[int], None]] = None):
        self._load, self._free, self._needs = load, free, needs
        self._transfer = transfer if depth > 1 else None
        self._depth = depth if self._transfer is not None else 1
        self._order: List[int] = [i for i in range(count) if needs(i)] if self._transfer is not None else []
        self._next = 0                       # the position in `_order` of the next piece to load
        self._loading: Dict[int, Any] = {}   # piece -> the future of its load
        self._pool: Any = None
        self._ssd_prefetch = ssd_prefetch

    def __enter__(self) -> "_PieceWindow":
        if self._transfer is not None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nbx-piece-load")
            for _ in range(self._depth):
                self._submit(None)
        return self

    def _submit(self, after: Any) -> None:
        if self._next < len(self._order):
            i = self._order[self._next]
            self._next += 1
            self._loading[i] = self._pool.submit(self._transfer.load, lambda: self._load(i), after)

    def acquire(self, i: int) -> None:
        """Piece i's weights on the device before its first op: loaded now (no window), or its load awaited and the
        compute stream ordered after its copies. Schedules SSD->RAM readahead for the next disk-backed piece."""
        if self._transfer is None:
            if self._needs(i):
                self._load(i)
        else:
            future = self._loading.pop(i, None)
            if future is not None:
                self._transfer.compute_waits(future.result())
        if self._ssd_prefetch is not None:
            self._ssd_prefetch(i)

    def release(self, i: int) -> None:
        """Piece i has run: released (`free`), and the next piece of the window starts loading in its place."""
        if self._transfer is None or i not in self._order:
            self._free(i)
            return
        done = self._transfer.computed()
        self._free(i)
        self._submit(done)

    def __exit__(self, *exc: Any) -> None:
        if self._pool is None:
            return
        self._pool.shutdown(wait=True)
        for i in sorted(self._loading):
            self._free(i)
        self._loading.clear()


class LayerStreamingStrategy(ExecutionStrategy):
    """The segments of the plan's window resident at a time, inside a single component."""

    #: The window's segments' weights resident at a time, loaded and released around
    #: each segment. That is managing its own residency, and it is why this
    #: strategy needs the same runtime hook zero3 uses.
    manages_weight_residency = True

    #: And it loads them ITSELF, per segment, inside `segmented_run`. That is a NARROWER
    #: claim than the flag above and the two must not be conflated: zero3 also manages its
    #: own residency, but it does so THROUGH the loader - `load_component_weights`
    #: partitions its blocks onto pinned host - so zero3 needs the whole-component load to
    #: happen. This strategy needs it NOT to happen, because `segmented_run` calls
    #: `load_weights` per segment and the whole-component load defeats the entire point.
    #:
    #: Without this, `_ensure_weights_loaded` loaded the component whole and then installed
    #: the segmentation, in that order - so every class-1 MoE model died before any segment
    #: ran: `live_tracked=0MB`, one allocation of 32 332 025 856 bytes on a 16 151 MB card,
    #: and not one LAYERDIAG line. The predicate's own docstring named that outcome as the
    #: thing it existed to prevent; it gated the install and not the load.
    loads_own_weights = True

    def __init__(self, context, strategy_name: str):
        super().__init__(context, strategy_name)
        self._segment_executors: Dict[str, List[Any]] = {}
        self._installed_pieces: Dict[str, List[Any]] = {}   # the pieces `install_for_executor` runs, per component
        self._installed: set = set()
        self._cut_verified: set = set()
        self._non_block: Dict[str, set] = {}
        self._read_by_the_flow: Optional[frozenset] = None      # `_flow_read`
        #: Per streamed component, the tids each piece's ops produce, in piece order.
        self._produced: Dict[str, List[set]] = {}
        #: component -> the stretch of its last run that failed (`observed_demand.failed_piece`)
        self.failed_pieces: Dict[str, Dict[str, Any]] = {}
        self._last_read: Dict[str, Dict[str, int]] = {}   # component -> {input name: last piece reading it}
        self._disk_shard_maps = None
        self._wired_disk_specs: Dict[str, Dict[str, Dict[str, Any]]] = {}   # component -> its streamed tensors' specs
        self._host_tiers: Dict[str, Any] = {}   # component -> its pieces held in host RAM (`_host_tier`)
        self._ssd_rings: Dict[str, Any] = {}    # component -> bounded SSDReadaheadRing for disk-backed pieces
        self._ssd_piece_spans: Dict[str, Dict[int, tuple]] = {}

    # -- segment executors -------------------------------------------------

    def _segments_for(self, component_name: str) -> Optional[List[List[str]]]:
        raw = (getattr(self.context, "layer_segments", None) or {}).get(component_name)
        if not raw:
            return None
        return [list(pair) for pair in raw]

    def _nbx_path(self, component_name: str) -> str:
        """Delegates to the strategy brick - one resolver for every strategy."""
        return self.resolve_artifact_path(component_name)


    def _graph_prism_cut(self, component_name: str, base: Any) -> Dict[str, Any]:
        """The base executor's graph as Prism cut it, or a refusal.

        The SAME normalisation, with the SAME MoE declaration, over the base executor's graph. A
        streamed base holds no weights and never compiles, so its graph is the one loaded (plus
        the MoE fusion its load performed for an `llm` family); the 26 refusals Apple silicon counted
        were exactly the boundaries on a fused op. The declaration comes from the PLAN: the vlm
        flows declare a MoE LM only after its pieces are built. The normalisation leaves an
        already-normalised graph unchanged (unit-gated); a base compiled whole would carry the
        sequence's other in-place rewrites and be refused - unreachable for a weightless base.

        The door: the graph must BE the graph Prism cut (`graph_fingerprint`), not merely contain
        its boundary ids - a fusion made on one side only can leave every boundary of a
        few-piece plan on an untouched op (register 106). Checked when the pieces are built AND
        again before the component first runs, after its flow has declared what it declares: a
        flow that fuses what the plan did not is refused rather than run on unfused pieces. The RoPE fusion is asked
        with the run's own fp32 pins and census (`normalize_for_branch`), the terms the plan asked from the container:
        a pin or a measurement the plan did not foresee is refused here, never run over a fused chain.
        """
        from neurobrix.core.optim.passes.normalize import graph_fingerprint
        from neurobrix.core.runtime.precision_contract import measured_by_this_run
        from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch
        dag = getattr(base, "_dag", None)
        if not isinstance(dag, dict):
            raise RuntimeError(
                f"layer_streaming: '{component_name}' has no graph to cut")
        dag = normalize_for_branch(dag, base.mode, base.family,
                                   declared_moe=(getattr(self.context, "layer_moe", None) or {})
                                   .get(component_name),
                                   component_name=component_name,
                                   fp32_op_uids=getattr(getattr(base, "_dtype_engine", None), "fp32_op_uids", frozenset()),
                                   measured=measured_by_this_run(getattr(base, "_cache_path", None), component_name,
                                                                 dag, getattr(base, "dtype", "float32")))
        planned = (getattr(self.context, "layer_graphs", None) or {}).get(component_name)
        here = graph_fingerprint(dag)
        if planned is None:
            raise RuntimeError(
                f"layer_streaming: the plan carries no fingerprint of the graph "
                f"'{component_name}' was cut on, so the graph cut here cannot be shown to be "
                f"the same one. Re-plan with a solver that records it.")
        if planned != here:
            raise RuntimeError(
                f"layer_streaming: '{component_name}'s graph is not the one Prism cut "
                f"(planned {planned}, here {here} - op count first). A fusion or rewrite ran "
                f"on one side only; executing its boundaries here would run pieces nothing "
                f"budgeted.")
        return dag

    def _flow_read(self, nbx_path) -> frozenset:
        """The components whose executor the flow reads outside a graph, read from the container once."""
        if self._read_by_the_flow is None:
            from neurobrix.core.runtime.flow_reads import components_read_by_the_flow, index_of
            self._read_by_the_flow = components_read_by_the_flow(self.context.topology, index_of(nbx_path))
        return self._read_by_the_flow

    def _ensure_flow_reads(self, component_name: str, base: Any) -> None:
        """Hold the component's non-block weights on its BASE executor, once, when the flow reads a table, a tied
        weight or its head there (`flow_reads.components_read_by_the_flow`, the plan's own reader) -
        what a whole executor holds and a streamed base did not: Apple silicon's 30 "requires
        embed_tokens weight" refusals. Prism budgets these bytes as resident beside the pieces. Idempotent (a held
        key is not reloaded), and called on every entry, so a base unloaded between phases gets
        them back."""
        nbx_path = self._nbx_path(component_name)
        if component_name not in self._flow_read(nbx_path):
            return                    # the flow reads nothing of this component: nothing to hold
        streamed_keys = self._wire_disk_stream_sources(component_name, base)
        if component_name not in self._non_block:            # read once, not per step
            all_keys = base.non_block_keys(nbx_path, component_name)
            self._non_block[component_name] = [k for k in all_keys if k not in streamed_keys]
        if not self._non_block[component_name]:
            return
        n = base.load_flow_read_weights(nbx_path, component_name,
                                        keys=self._non_block[component_name])
        if n and os.environ.get("NBX_LAYER_DIAG") == "1":
            _log.debug(f"   [LAYERDIAG] '{component_name}': {n} non-block weights resident on the "
                       f"base for the flow's by-name reads")

    def _build_segment_executors(self, component_name: str) -> List[Any]:
        """One executor per segment, each carrying that segment's graph.

        `ExecutorFactory.create` takes a dag directly, so a segment goes
        through exactly the path a component does - same binding, same
        dispatch. And because `GraphExecutor.consumed_weight_names` reads the
        executor's OWN dag, a segment executor asks the loader for precisely
        its own weights with nothing further to arrange.
        """
        from neurobrix.pytorch.prism.layer_partition import build_segment_graph, Segment
        base = self.context.component_executors.get(component_name)
        if base is None:
            raise RuntimeError(
                f"ZERO FALLBACK: no executor for '{component_name}'")
        declared_moe = (getattr(self.context, "layer_moe", None) or {}).get(component_name)
        if declared_moe is not None:
            base.set_moe_config(bool(declared_moe))
        dag = self._graph_prism_cut(component_name, base)

        bounds = self._segments_for(component_name)
        if not bounds:
            raise RuntimeError(
                f"layer_streaming was chosen for '{component_name}' but the "
                f"plan carries no segments for it")

        order_index = {op_uid: i for i, op_uid
                       in enumerate(dag.get("execution_order") or [])}
        missing = [b for pair in bounds for b in pair if b not in order_index]
        if missing:
            # The graph moved under the plan. Refusing is the only honest
            # answer: executing different boundaries than the ones the budget
            # was accepted under is exactly the failure this rung exists to
            # avoid.
            raise RuntimeError(
                f"layer_streaming: the plan's segment boundaries are not in "
                f"'{component_name}'s graph ({len(missing)} of "
                f"{2 * len(bounds)} op ids absent, e.g. {missing[0]!r}). The "
                f"graph was transformed after Prism read it; re-plan rather "
                f"than execute boundaries that no longer mean what they meant.")

        self._nbx_path(component_name)       # refused here, before any segment is built, when no artefact holds the weights

        # A segment executor is the COMPONENT's executor with a different
        # graph. Built from the base executor's own resolved configuration
        # rather than through the factory, which wants a ComponentAllocation
        # the strategy context does not carry - and because copying the
        # resolved values is the only way to guarantee a segment runs under
        # exactly the contract its component runs under: same family, same
        # vendor and arch, same device, same dtype, same mode.
        subs = [build_segment_graph(dag, Segment(index=index, first_op=first_op, last_op=last_op,
                                                 op_count=order_index[last_op] - order_index[first_op] + 1),
                                    order_index)
                for index, (first_op, last_op) in enumerate(bounds)]
        # Each piece takes over the values it is the LAST piece to read (`GraphExecutor._consumed_input_tids`), and
        # frees each at its last use inside it, as the whole run does and as Prism's live curve prices it. Handed
        # nothing, a piece held every value it received to its end beside the strategy's own reference: mochi-1-preview
        # native at the 8 GB rung peaked each transformer piece above its price by what it received (+719 / +219 /
        # +408 MB for 782 / 283 / 472 MB received, 2026-10-28). The component's declared outputs and the tensors its
        # base protects are never handed over.
        kept = set(dag.get("output_tensor_ids") or ()) | set(getattr(base, "_persistent_tensor_ids", None) or ())
        last_reader = {n: i for i, sub in enumerate(subs) for n in (sub.get("segment_input_names") or [])}
        executors = []
        for index, sub in enumerate(subs):
            handed = frozenset(f"input::{n}" for n in (sub.get("segment_input_names") or [])
                               if last_reader[n] == index and n not in kept
                               and f"input::{n}" in (sub.get("input_tensor_ids") or ()))
            executors.append(self._piece_executor(base, sub, component_name, base, consumed_inputs=handed))
        pieces = self._slice_stretches(component_name, base, dag, bounds, executors)
        pieces = self._host_stage_stretches(component_name, base, dag, bounds, pieces)
        self._forward_operation_split(component_name, base, pieces)
        return pieces

    @staticmethod
    def _forward_operation_split(component_name: str, base: Any, pieces: List[Any]) -> None:
        """The plan's operation split (`operation_split`: banded convolutions, fused
        upsample->conv pairs, residual chains) runs in the PIECES, which run every op of a
        streamed component - never in the base, whose `run` walks them.

        The runtime registers it on the base (`OperationSplitter.register_into_graph_executor`);
        nothing carried it further, so a streamed component ran every planned band whole.
        Measured 2026-10-05 on SANA-Video_2B_720p, 16 GB V100, triton certified-only: the plan
        banded `aten.convolution::3` of each transformer block, the census keyed the bands
        (11, 6720, 10|11, 42, ...) and the piece launched (11, 6720, 21, 42) - a refused key,
        and in the compiled engine the full intermediate the band exists to avoid.

        Each piece takes the interceptors of its own ops, now and at any later registration
        on the base (forwarded like `register_op_interceptors`). Refused by name: a group of
        interceptors that hand each other a proxy split across two pieces (the proxy would
        cross a seam no executor carries), and an op the plan tiles that no piece holds (its
        band would silently run whole - the failure this exists to end).

        An interceptor that reads the executor running its op (a residual chain's node: its weights, its graph)
        says so by `bound_to(executor)`: each piece takes the one bound to itself. The base's own reads the whole
        component, which holds no weight while its pieces stream."""
        held = [set((getattr(p, "_dag", None) or {}).get("execution_order") or []) for p in pieces]

        def forward(interceptors: Dict[str, Any], groups, planned) -> None:
            groups = [tuple(g) for g in groups]
            for g in groups:
                where = sorted(i for i, ops in enumerate(held) if any(u in ops for u in g))
                if len(where) > 1:
                    raise RuntimeError(
                        f"layer_streaming: '{component_name}'s operation split group {list(g)} "
                        f"is split across pieces {where} of the plan; its interceptors hand "
                        f"each other a proxy that cannot cross a seam")
            nowhere = sorted(u for u in planned if u in interceptors
                             and not any(u in ops for ops in held))
            if nowhere:
                raise RuntimeError(
                    f"layer_streaming: '{component_name}'s plan tiles {nowhere[:4]}"
                    f"{'...' if len(nowhere) > 4 else ''}, which no piece of the streamed graph "
                    f"holds - the band would never run")
            for piece, ops in zip(pieces, held):
                mine = {u: f.bound_to(piece) if hasattr(f, "bound_to") else f
                        for u, f in interceptors.items() if u in ops}
                if mine:
                    piece.register_op_uid_interceptors(
                        mine, groups=[g for g in groups if g[0] in ops],
                        planned=[u for u in planned if u in mine])

        def drop(op_uids) -> None:
            uid_set = set(op_uids)
            for piece, ops in zip(pieces, held):
                mine = [u for u in uid_set if u in ops]
                if mine:
                    drop_fn = getattr(piece, "drop_op_uid_interceptors", None)
                    if drop_fn is None:
                        raise RuntimeError(
                            f"ZERO FALLBACK: layer_streaming: '{component_name}' piece "
                            f"{type(piece).__name__} holds op_uid interceptor(s) {mine[:4]} "
                            f"but lacks drop_op_uid_interceptors")
                    drop_fn(mine)

        forward(dict(getattr(base, "_op_uid_interceptors", None) or {}),
                list(getattr(base, "_op_uid_groups", None) or []),
                set(getattr(base, "_op_uid_planned", None) or ()))
        LayerStreamingStrategy._follow(
            base, component_name,
            op_uid=lambda interceptors, groups=(), planned=(): forward(
                interceptors, groups, set(planned)),
            op_uid_drop=drop)

    @staticmethod
    def _follow(executor: Any, component_name: str, **followers: Callable) -> None:
        """Subscribe `followers` to `executor`'s later interceptor registrations through its
        explicit hook (`GraphExecutor.follow_interceptor_registrations`). An executor that takes
        registrations without that hook is refused by name: a registration it could not forward
        would run the pieces without it."""
        hook = getattr(executor, "follow_interceptor_registrations", None)
        if hook is not None:
            hook(f"layer_streaming:{component_name}", **followers)
            return
        takes = [n for n in ("register_op_uid_interceptors", "register_op_interceptors")
                 if getattr(executor, n, None) is not None]
        if takes:
            raise RuntimeError(
                f"layer_streaming: '{component_name}'s executor takes {takes} without the "
                f"follow_interceptor_registrations hook - a later registration would never reach "
                f"the executors that run its ops")

    def _slice_stretches(self, component_name: str, base: Any, dag: Dict[str, Any],
                         bounds: List[List[str]], executors: List[Any]) -> List[Any]:
        """The pieces Prism planned in slices of a token axis (`layer_chunks`), each run by a
        `ChunkedPiece` over its own executor: the piece loads the stretch's weights once and
        every pass of it borrows them. A planned stretch that is not one of the plan's pieces is
        refused - the budget was accepted on that piece."""
        chunks = (getattr(self.context, "layer_chunks", None) or {}).get(component_name) or []
        if not chunks:
            return executors
        from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
        at = {(f, l): i for i, (f, l) in enumerate(bounds)}
        for chunk in chunks:
            i = at.get((chunk["first_op"], chunk["last_op"]))
            if i is None:
                raise RuntimeError(
                    f"layer_streaming: '{component_name}'s plan slices the stretch "
                    f"{chunk['first_op']!r}..{chunk['last_op']!r} along {chunk['symbol']}, which "
                    f"is not one of its pieces")
            executors[i] = ChunkedPiece(
                dag, executors[i], {"pinned": self._parking(component_name)["pinned"], **chunk},
                lambda sub, lender: self._piece_executor(base, sub, component_name, lender))
        return executors

    def _host_stage_stretches(self, component_name: str, base: Any, dag: Dict[str, Any],
                              bounds: List[List[str]], executors: List[Any]) -> List[Any]:
        """Wrap segments listed in `layer_host_staged[component_name]` in a `HostStagedPiece`."""
        specs = (getattr(self.context, "layer_host_staged", None) or {}).get(component_name) or []
        if not specs:
            return executors
        from neurobrix.pytorch.core.module.operation_split_host import HostStagedPiece
        at = {(f, l): i for i, (f, l) in enumerate(bounds)}
        for spec in specs:
            i = at.get((spec["first_op"], spec["last_op"]))
            if i is None:
                raise RuntimeError(
                    f"layer_streaming: '{component_name}'s plan host-stages "
                    f"{spec['first_op']!r}..{spec['last_op']!r}, which is not one of its pieces")
            executors[i] = HostStagedPiece(
                dag, executors[i], spec,
                lambda sub, lender: self._piece_executor(base, sub, component_name, lender))
        return executors

    @staticmethod
    def _piece_executor(base: Any, sub: Dict[str, Any], component_name: str, lender: Any,
                        consumed_inputs: frozenset = frozenset()) -> Any:
        """An executor over a piece's graph `sub`, borrowing what `lender` holds; `consumed_inputs`, the `input::`
        tids its caller hands over to each run (`GraphExecutor._consumed_input_tids`)."""
        seg_exec = type(base)(
            family=getattr(base, "family", None),
            vendor=getattr(base, "vendor", None),
            arch=getattr(base, "arch", None),
            device=getattr(base, "device", None),
            dtype=getattr(base, "dtype", None),
            mode=getattr(base, "mode", "compiled"),
            vendor_profile=getattr(base, "vendor_profile", None),
        )
        cache_path = getattr(base, "_cache_path", None)
        if cache_path is not None:
            seg_exec._cache_path = cache_path
        # Set BEFORE the graph loads: loading resolves the compiled engines' precision
        # contract (`_init_from_dag`), and a piece must resolve its COMPONENT's - through the
        # base, on the whole graph its calibration record was measured on, at the piece's own
        # compute dtype. Resolved on a piece's graph the record was refused ("measured on
        # another graph") and every piece ran the conservative contract: GLM-4.1V streamed,
        # same tokens, logits off from whole. A piece's op uids index the whole's sets.
        seg_exec._contract_from = base
        # And it loads under its COMPONENT's runtime state - the request's resolution and the
        # component handler, which the runtime and the factory give the base only - read at
        # each load (`GraphExecutor._component_from`): a computable buffer is computed from it.
        seg_exec._component_from = base
        seg_exec._flow_reads_weights = False
        # A piece computes under its COMPONENT's plan figure, which the factory gives the base only: the attention
        # scores budget its device's compiled attention is cut at (`ComponentAllocation.attention_scores_budget_bytes`).
        # Unset, a streamed transformer's pieces reached their attention with no budget and were refused on Apple
        # silicon (Allegro 720x1280, 2026-10-15 16:02).
        seg_exec._attention_scores_budget_bytes = getattr(base, "_attention_scores_budget_bytes", None)
        seg_exec.captured_phases = getattr(base, "captured_phases", None)
        # A piece loads what its own ops consume, and BORROWS any key it consumes that its
        # lender holds: the base's non-block weights, resident for the flow's by-name reads
        # (`_ensure_flow_reads`) - one copy; before, every piece reloaded every non-block weight
        # with every run, the embedding into pieces that never read it, in no plan's budget. A
        # pass of a sliced stretch (`ChunkedPiece`) borrows its whole stretch's from the piece.
        seg_exec._borrow_from = lender
        stray = sorted(set(consumed_inputs) - set(sub.get("input_tensor_ids") or ()))
        if stray:
            raise ValueError(f"ZERO FALLBACK: {component_name}: inputs handed to a piece that reads none of them: "
                             f"{stray[:3]}")
        seg_exec._consumed_input_tids = frozenset(consumed_inputs)
        seg_exec.load_graph_from_dict(sub)
        seg_exec._component_name = component_name
        return seg_exec

    # -- the strategy API --------------------------------------------------

    def execute_component(
        self,
        component_name: str,
        phase: str = "loop",
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run the component one segment at a time.

        Values flow by NAME: a segment declares `segment_input_names`, which
        are the tensor ids the executor will look up after stripping the
        `input::` prefix, and its outputs come back keyed by tensor id. So a
        segment's outputs feed the next segment's inputs with no renaming.
        """
        # A component is streamed when the PLAN carries segments for it.
        # Not a device-string prefix: several places parse an allocation by
        # splitting on ":" and taking the index, and a three-part device
        # reached `int('mps')`.
        import os as _os
        if _os.environ.get("NBX_LAYER_DIAG") == "1":
            _log.debug(f"[LAYERDIAG] execute_component({component_name}) "
                       f"segments={self._segments_for(component_name)!r} "
                       f"ctx_keys={list((getattr(self.context,'layer_segments',None) or {}).keys())}")
        if not self._segments_for(component_name):
            executor = self.context.component_executors.get(component_name)
            if executor is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: no executor for '{component_name}'")
            self.load_weights(component_name)
            return executor.run(self.prepare_inputs(component_name, inputs or {}))

        if component_name not in self._segment_executors:
            self._segment_executors[component_name] = \
                self._build_segment_executors(component_name)
            _base = self.context.component_executors.get(component_name)
            if _base is not None:
                _base.strategy_uninstall = lambda: self.uninstall_for_executor(component_name, None)
                _base.strategy_reload_contract = lambda: self.reload_contract_for_executor(component_name, _base)
        self._ensure_flow_reads(component_name,
                                self.context.component_executors.get(component_name))
        if component_name not in self._cut_verified:
            # Once, before the first run: the flow has declared what it declares by now.
            self._graph_prism_cut(component_name,
                                  self.context.component_executors.get(component_name))
            self._cut_verified.add(component_name)
        return self._run_pieces(component_name,
                                self.context.component_executors.get(component_name),
                                self._segment_executors[component_name], inputs)

    def _parking(self, component_name: str) -> Dict[str, bool]:
        """What `_place_values` does with the component's values between its pieces, as the plan says: `swapped`, parked
        on the host (`layer_stream_swapped`); `staged`, a stretch reads and makes them there (`layer_stream_host_staged`);
        `pinned`, page-locked (`layer_stream_swapped_pinned`, true where the plan says nothing)."""
        ctx = self.context
        return {"swapped": component_name in (getattr(ctx, "layer_swapped", None) or ()),
                "staged": bool((getattr(ctx, "layer_host_staged", None) or {}).get(component_name)),
                "pinned": bool((getattr(ctx, "layer_swapped_pinned", None) or {}).get(component_name, True))}

    def _inputs_of_the_pieces(self, component_name: str, inputs: Dict[str, Any],
                              parking: Dict[str, bool]) -> Dict[str, Any]:
        """The component's inputs on its card. Swapped or host-staged, a tensor stays where Prism left it, the host
        included, and `_place_values` moves it when a piece reads it; a dict, which `_place_values` passes by, is
        brought here."""
        stays = parking["swapped"] or parking["staged"]
        return {**inputs, **self.prepare_inputs(
            component_name, {n: v for n, v in inputs.items() if isinstance(v, dict) or not stays})}

    def _run_pieces(self, component_name: str, base: Any, pieces: List[Any],
                    inputs: Optional[Dict[str, Any]], *args, **kwargs) -> Dict[str, Any]:
        """Run the component's pieces in order, one resident at a time, and answer as the WHOLE
        component would: its declared outputs, keyed as a whole run keys them, and - on the
        base, for every reader of its run (`get_hidden_states`) - the tensors the whole run
        keeps.

        Values flow by NAME: a piece declares `segment_input_names`, the tensor ids the
        executor looks up after stripping the `input::` prefix, and its outputs come back keyed
        by tensor id, so a piece's outputs feed the next piece's inputs with no renaming.

        What a whole run keeps beyond its outputs is what its base was asked to protect
        (`enable_hidden_states_capture`: the pre-head tensor of a graph whose output is the
        logits). That tid lives INSIDE a piece, never crosses a seam, and was protected on the
        base, which runs no op - so no piece kept it and the base's reader found nothing:
        Janus-Pro-7B streamed on Apple silicon fed its text-vocab logits to gen_head as the hidden
        (addmm M = 102400 / 4096 = 25), while whole it reads the (B, T, 4096) hidden. Each
        protected tid is now protected on the piece that PRODUCES it, and read from that piece
        after it runs and BEFORE it unloads - unloading drops the arena and the capture both.
        """
        dag = getattr(base, "_dag", None) or {}
        tensors = dag.get("tensors") or {}
        declared = list(dag.get("output_tensor_ids") or [])
        protected = set(getattr(base, "_persistent_tensor_ids", None) or ())
        kept = protected | set(declared)
        nbx_path = self._nbx_path(component_name)

        # A protected tid no piece produces cannot be kept by any of them: the graph the
        # pieces were cut from is not the one the base protected on. Refused by name rather
        # than leaving the base's reader to find nothing.
        if component_name not in self._produced:           # once: the pieces' graphs are fixed
            self._produced[component_name] = [
                {tid for op in ((p._dag or {}).get("ops") or {}).values()
                 for tid in (op.get("output_tensor_ids") or [])} for p in pieces]
        produced_by = self._produced[component_name]
        all_produced = set().union(*produced_by)
        orphan = sorted(t for t in protected - all_produced if not t.startswith("input::"))
        if orphan:
            raise RuntimeError(
                f"layer_streaming: '{component_name}' protects {orphan[:3]} on its base and "
                f"no piece produces it, so none can keep it for the base's readers")

        if component_name not in self._last_read:          # once: the pieces' graphs are fixed
            self._last_read[component_name] = {
                n: i for i, p in enumerate(pieces) for n in ((p._dag or {}).get("segment_input_names") or [])}
        last_read = self._last_read[component_name]
        final = {output_key(tensors.get(t), t) for t in declared} | set(declared)

        self.failed_pieces.pop(component_name, None)
        capture: Dict[str, Any] = {}
        base._pieces_capture = capture        # rebuilt every run: a decode step reads its own
        # The values between the pieces wait on the host (Prism `layer_stream_swapped`): before each piece, what it
        # reads comes to its device and every other value - the declared outputs excepted - is parked. The rule
        # Prism's `LayerPartitioner._greedy_swapped` priced: a piece holds its weights, its inputs and what it makes.
        parking = self._parking(component_name)
        values: Dict[str, Any] = self._inputs_of_the_pieces(component_name, inputs or {}, parking)
        # The pieces Prism holds between the component's runs (`layer_stream_resident`): loaded at the first run, kept
        # loaded until the component is released (`uninstall_for_executor`); the others load and unload around each run.
        held = (getattr(self.context, "layer_resident", None) or {}).get(component_name) or frozenset()
        with self._piece_window(component_name, pieces, held, nbx_path) as window:
            for i, (seg_exec, produced) in enumerate(zip(pieces, produced_by)):
                sub = seg_exec._dag
                needed = sub.get("segment_input_names") or []
                _place_values(values, seg_exec, needed, final, **parking)
                feed = self._piece_feed(values, needed, component_name, sub.get("segment_index"))
                # what this piece takes over leaves `values` now: the piece holds the only reference and frees it at its
                # last use (`_build_segment_executors`)
                # - only where it IS the last reader of the pieces as they run: a stretch run in slices replaces its segment
                # after the hand-over was decided on the segments (`_slice_stretches`), and may read a value a segment before it
                # was handed (MiniCPM-o-4_5 triton on the M4 Pro: segment 3 of llm.model found aten.mul::16 popped, 2026-11-06)
                for tid in getattr(seg_exec, "_consumed_input_tids", None) or ():
                    if last_read.get(tid[len("input::"):]) == i:
                        values.pop(tid[len("input::"):], None)
                for tid in protected & produced:
                    seg_exec.protect_tensor_id(tid)
                # This piece's weights, and only this piece's: the executor asks its own dag
                # what it consumes.
                # (the reload a token pays is measured once, at the machine's first launch: arena_probe.reloads)
                window.acquire(i)
                _reset_segment_peak(seg_exec)
                try:
                    out = run_segment_with_user_lora(base, seg_exec, feed, *args, **kwargs)
                    capture.update(seg_exec.tensors_of_last_run(kept & produced))
                    _log.debug(f"   [{component_name}] segment {sub.get('segment_index')} computed: "
                               f"{_segment_memory_line(seg_exec)}")
                except Exception:
                    self._keep_failed(component_name, base, pieces, seg_exec, sub)
                    raise
                finally:
                    # Released before the piece that takes its place in the window loads - a held piece keeps its
                    # weights (`_piece_window`). This is the residency the plan was budgeted against.
                    window.release(i)
                lost = sorted(t for t in protected & produced if t not in capture)
                if lost:
                    raise RuntimeError(
                        f"layer_streaming: segment {sub.get('segment_index')} of "
                        f"'{component_name}' produced {lost[:3]}, protected on its base, and did "
                        f"not keep it: the base's readers would find nothing")
                if os.environ.get("NBX_LAYER_DIAG") == "1":
                    _log.debug(f"   [LAYERDIAG] seg{sub.get('segment_index')} "
                               f"type={type(out).__name__} repr={repr(out)[:160]}")
                    _log.debug(f"   [LAYERDIAG] seg{sub.get('segment_index')} "
                               f"declares {len(sub.get('output_tensor_ids') or [])} outputs, "
                               f"returns {len(out)} keys; "
                               f"returned={sorted(out)[:4]}; "
                               f"kept={sorted(kept & produced)[:4]}")
                values.update(out)
                # A segment output that is also a declared component output with an
                # output_name (e.g. hidden_tap on aten.add::218::out_0) is keyed by
                # its output_name in `out`, while downstream segments request it by
                # its tensor id (`segment_input_names`). Alias both keys in `values`.
                for _tid in sub.get("output_tensor_ids") or ():
                    _key = output_key(tensors.get(_tid), _tid)
                    if _key != _tid and _key in out:
                        values[_tid] = out[_key]
                # `values` is now the only holder of what this piece made: kept bound to the end of the next piece's run,
                # this piece's own result dict held every output on the device beside it, the ones parked on the host
                # included (HAT-S at 2048 px on 16 GB: piece 1 held piece 0's 4 096 MB attention mask and two 2 304 MB maps
                # the plan had parked, 2026-10-22).
                del out, feed
                # A value no later piece reads is released after its last reader, as the whole run frees a
                # tensor after its last use: held to the end, every seam the component crossed stayed beside
                # the pieces Prism priced without it (its live curve frees it).
                for n in [n for n, j in last_read.items() if j == i and n in values and n not in final]:
                    del values[n]

        return _declared_outputs(component_name, declared, tensors, values,
                                 device=getattr(base, "device", None) if parking["staged"] else None)

    @staticmethod
    def _piece_feed(values: Dict[str, Any], needed: List[str], component_name: str,
                    index: Any) -> Dict[str, Any]:
        """{name: value} of what the piece `index` reads (`_piece_input`), refused by name where nothing before it made one."""
        feed = {n: _piece_input(values, n) for n in needed}
        missing = [n for n, v in feed.items() if v is _ABSENT]
        if missing:
            raise RuntimeError(f"layer_streaming: segment {index} of '{component_name}' needs {missing[:3]} and "
                               f"nothing before it produced them")
        return feed

    def _keep_failed(self, component_name: str, base, pieces, seg_exec, sub) -> None:
        """Record the piece that failed while it still holds its weights: what is live at a refusal less these is what it ran."""
        on_card = [base, *(p for p in pieces if p is seg_exec or getattr(p, "_weights_loaded", False))]
        dev = getattr(seg_exec, "device", None)
        stretch = _stretch_ran(base, seg_exec, sub)
        entry = {
            **stretch,
            "weight_bytes": (tensor_bytes_on(
                [t for e in on_card for t in (getattr(e, "_weights", None) or {}).values()], dev) if dev is not None else 0),
        }
        if (stretch.get("slice") is None and stretch.get("first_op") and not stretch.get("priced_bytes")
                and any(p is not seg_exec and getattr(p, "_weights_loaded", False) for p in pieces)):
            seg_tensors = list((getattr(seg_exec, "_weights", None) or {}).values())
            entry["segment_weight_bytes"] = (tensor_bytes_on(seg_tensors, dev) if dev is not None else sum(
                int(getattr(t, "nbytes", 0) or (t.numel() * t.element_size() if hasattr(t, "numel") and hasattr(t, "element_size") else 0))
                for t in seg_tensors))
        self.failed_pieces[component_name] = entry

    def uninstall_for_executor(self, component_name: str, executor) -> None:
        """The component is released (`RuntimeExecutor._unload_component_weights`): its held pieces
        (`layer_stream_resident`) release their weights with it. The segmentation stays installed - the next load
        finds it (`install_for_executor` is idempotent) and the held pieces load again at their first run."""
        for seg_exec in [*(self._segment_executors.get(component_name) or ()),
                         *(self._installed_pieces.get(component_name) or ())]:
            if (getattr(seg_exec, "_weights_loaded", False)
                    or getattr(seg_exec, "_compiled_seq", None) is not None
                    or getattr(seg_exec, "_triton_seq", None) is not None):
                seg_exec.unload_weights()
        if not getattr(self.context, "keep_host_tier", False):
            self.release_host_tier(component_name)

    def reload_contract_for_executor(self, component_name: str, executor: Any) -> None:
        """Reload every built piece executor of `component_name` under `executor`'s new precision contract."""
        seen: set = set()
        pieces: List[Any] = []
        for seg in [*(self._segment_executors.get(component_name) or ()),
                    *(self._installed_pieces.get(component_name) or ())]:
            if id(seg) not in seen:
                seen.add(id(seg))
                pieces.append(seg)
        for seg in pieces:
            seg.reload_from_source_graph()
        self._ensure_flow_reads(component_name, executor)

    def release_host_tier(self, component_name: str) -> None:
        """The host memory of the component's pieces held in host RAM (`layer_stream_host_held`) given back: the next
        run reads them from the container again. In a one-shot run, when the component is released
        (`uninstall_for_executor`: `RuntimeExecutor._unload_component_weights`, and the base's `cleanup` on an executor
        that does not persist); in a serving daemon (`context.keep_host_tier`) only at the model's unload, the daemon's
        stop or a re-plan (`RuntimeExecutor.release_host_tiers`), whatever the card keeps between requests. Never at
        the end of a run. The pieces' decoded graph constants (`host_held.drop_decoded_constants`) go with it, every
        piece's, held or not: what the plan kept on the host for its pieces never outlives it."""
        from neurobrix.core.runtime.host_held import drop_decoded_constants
        tier = self._host_tiers.get(component_name)
        if tier is not None:
            tier.release()
        ring = getattr(self, "_ssd_rings", {}).pop(component_name, None)
        if ring is not None:
            ring.close()
        getattr(self, "_ssd_piece_spans", {}).pop(component_name, None)
        for seg_exec in [*(getattr(self, "_segment_executors", {}).get(component_name) or ()),
                         *(getattr(self, "_installed_pieces", {}).get(component_name) or ())]:
            drop_decoded_constants(seg_exec)

    def _host_tier(self, component_name: str):
        """The component's pieces Prism holds in host RAM between its runs (`core/runtime/host_held.py`), made at its
        first run from the plan (`layer_stream_host_held`) and the pinned-memory cap of the plan's host RAM
        (`cpu_config.pinned_cap_mb`, the cap Prism chose the page-locked share within)."""
        if component_name not in self._host_tiers:
            from neurobrix.core.runtime.host_held import HostHeldPieces
            from neurobrix.pytorch.prism.cpu_config import pinned_cap_mb
            ram = int(getattr(self.context, "cpu_ram_mb", 0) or 0)
            cap = int(pinned_cap_mb(ram) * 2 ** 20) if ram > 0 else None
            entry = (getattr(self.context, "layer_host_held", None) or {}).get(component_name) or {}
            self._host_tiers[component_name] = HostHeldPieces(component_name, entry, cap)
        return self._host_tiers[component_name]

    def disk_stream_plan_for(self, component_name: str) -> Dict[str, int]:
        """Return `{tensor_name: chunk_bytes}` planned for disk-backed chunk streaming of `component_name`."""
        return dict((getattr(getattr(self, "context", None), "disk_stream_tensors", None) or {}).get(component_name) or {})

    @staticmethod
    def _locate_disk_stream_specs(nbx_path: str, component_name: str, roles: Mapping[str, str],
                           chunk_bytes: Mapping[str, int]) -> Dict[str, Dict[str, Any]]:
        """{key: its disk-stream spec} for `roles` ({key: kind}), each located in its shard by the weights index and
        the shard's header (`expert_files.locate`): the spec `disk_tensor_stream` reads, the Triton plan's form."""
        from neurobrix.core.runtime.expert_files import locate
        from neurobrix.pytorch.torch_dtypes import from_safetensors as _from_sf
        spans = locate(nbx_path, component_name, roles)
        built = {}
        for key, kind in roles.items():
            sp = spans[key]
            dt = getattr(torch, _from_sf(sp.dtype))
            need = math.prod(int(d) for d in sp.shape) * dt.itemsize
            if int(sp.nbytes) != need:
                raise ValueError(
                    f"ZERO FALLBACK: disk-stream span {key!r} declared {sp.nbytes} bytes != expected {need} bytes"
                )
            if not os.path.isfile(sp.shard):
                raise ValueError(f"ZERO FALLBACK: disk-stream shard missing for {key!r}: {sp.shard}")
            fsize = os.path.getsize(sp.shard)
            if fsize <= 0 or int(sp.offset) < 0 or int(sp.offset) + need > fsize:
                raise ValueError(
                    f"ZERO FALLBACK: disk-stream span {key!r} [{sp.offset}:{sp.offset + need}] exceeds shard size {fsize}"
                )
            built[key] = {
                "kind": kind,
                "weight_key": key,
                "chunk_bytes": int(chunk_bytes.get(key) or 0),
                "shard_path": sp.shard,
                "base_offset": sp.offset,
                "shape": list(sp.shape),
                "sf_dtype": sp.dtype,
            }
        return built

    def _wire_disk_stream_sources(self, component_name: str, executor: Any) -> Dict[str, int]:
        """Populate disk-stream attributes and the streamed tensors' disk-stream specs on `executor`."""
        streamed_keys = self.disk_stream_plan_for(component_name)
        if not streamed_keys:
            return {}
        executor.disk_stream_strategy = self
        executor.disk_stream_component = component_name
        loader = getattr(executor, "weight_loader", None)
        if loader is not None:
            loader.evict_streamed_pages = True

        nbx_path = self._nbx_path(component_name)
        from neurobrix.core.runtime.flow_reads import disk_role, index_of
        stored = index_of(nbx_path)
        tensors_meta = stored(component_name)
        if not tensors_meta:
            return streamed_keys
        roles = {key: disk_role(self.context.topology, stored, component_name, key,
                                (tensors_meta.get(key) or {}).get("shape") or ()) for key in sorted(streamed_keys)}
        unresolved = [key for key, role in roles.items() if role is None]
        if unresolved:
            raise RuntimeError(
                f"ZERO FALLBACK: disk_stream_tensors for '{component_name}' contains key(s) "
                f"{unresolved} with no resolvable embedding or head streaming role"
            )

        head_key = next((key for key, role in roles.items() if role == "lm_head"), None)
        bias_key = None
        if head_key is not None:
            cand_bias = "bias" if head_key == "weight" else (head_key[:-len(".weight")] + ".bias" if head_key.endswith(".weight") else None)
            bias_key = cand_bias if cand_bias and cand_bias in tensors_meta else None
            if bias_key is not None:
                roles[bias_key] = "bias"
        located = self._locate_disk_stream_specs(nbx_path, component_name, roles, streamed_keys)
        specs = {k: v for k, v in located.items() if k != bias_key}
        if bias_key is not None:
            # the head's bias, added by `run_disk_stream_tensors` to the streamed projection
            head_out = int(located[head_key]["shape"][0])
            bias_shape = list(located[bias_key]["shape"])
            if bias_shape != [head_out]:
                raise ValueError(
                    f"ZERO FALLBACK: streamed head bias '{bias_key}' shape {bias_shape} != [{head_out}]"
                )
            specs[head_key]["bias"] = located[bias_key]
        if specs:
            from neurobrix.pytorch.strategies.disk_tensor_stream import disk_stream_supported
            if not disk_stream_supported():
                raise RuntimeError("ZERO FALLBACK: disk streaming requires mmap.madvise(MADV_DONTNEED)")
        self._wired_disk_specs[component_name] = specs
        executor.disk_stream_specs = specs
        return streamed_keys

    def get_disk_shard_maps(self):
        if self._disk_shard_maps is None:
            from neurobrix.pytorch.mapped_pages import ShardMaps
            from neurobrix.pytorch.strategies.disk_tensor_stream import disk_stream_supported
            if not disk_stream_supported():
                raise RuntimeError("ZERO FALLBACK: disk streaming gives each read span's mapped pages back "
                                   "(mmap.madvise(MADV_DONTNEED)), which this platform's mmap does not carry")
            self._disk_shard_maps = ShardMaps(no_cache=True)
        return self._disk_shard_maps

    def run_disk_stream_tensors(
        self, component_name: str, inputs: Dict[str, Any], *, device: str = "cpu", compute_dtype: Any = None
    ) -> Dict[str, Any]:
        """Execute the disk-stream specs wired for `component_name` whose input `inputs` holds (`token_ids` for an
        embedding, `input` for a projection); a projection whose spec carries its head's `bias` gets it added."""
        specs = self._wired_disk_specs.get(component_name) or {}
        fed = {k: s for k, s in specs.items() if s.get("input_key", "token_ids" if s["kind"] == "embed" else "input") in inputs}
        if not fed:
            return {}
        from neurobrix.pytorch.mapped_pages import read_mapped_tensor
        from neurobrix.pytorch.strategies.disk_tensor_stream import execute_disk_stream_tensors
        out = execute_disk_stream_tensors(self.get_disk_shard_maps(), fed, inputs, device=device,
                                          compute_dtype=compute_dtype)
        for name, spec in fed.items():
            bias = spec.get("bias")
            if bias is not None:
                b = read_mapped_tensor(self.get_disk_shard_maps(), bias["shard_path"], bias["base_offset"],
                                       tuple(bias["shape"]), bias["sf_dtype"], device=str(out[name].device))
                out[name] = out[name] + b.to(out[name].dtype)
        return out

    def make_disk_stream_embed_ref(self, specs: Dict[str, Any], *, device: str, compute_dtype: Any = None):
        from neurobrix.pytorch.strategies.disk_tensor_stream import DiskStreamEmbedRef
        return DiskStreamEmbedRef(self, specs, device, compute_dtype=compute_dtype)

    def run_disk_stream_embed(self, specs: Dict[str, Any], input_ids, *, device: str, compute_dtype: Any = None):
        """Stream embedding rows for `input_ids` from `specs` without loading the full table."""
        from neurobrix.pytorch.strategies.disk_tensor_stream import (
            row_bytes_for_stream,
            stream_embedding_rows,
        )
        embed_candidates = [s for s in specs.values() if s.get("kind") == "embed"]
        if not embed_candidates:
            return None
        if len(embed_candidates) > 1:
            raise RuntimeError(f"ZERO FALLBACK: ambiguous disk-stream embed specs {[s.get('weight_key') for s in embed_candidates]}")
        embed_spec = embed_candidates[0]
        if isinstance(input_ids, torch.Tensor):
            if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
                raise ValueError(f"ZERO FALLBACK: disk-streamed embedding requires integer ids, got {input_ids.dtype}")
            ids = input_ids.reshape(-1).tolist()
        else:
            ids = list(input_ids)
        rows, hidden_dim = embed_spec["shape"]
        _, row_b, target_dtype = row_bytes_for_stream(embed_spec["sf_dtype"], hidden_dim, compute_dtype)
        cb = int(embed_spec.get("chunk_bytes") or 0)
        if cb > 0 and len(ids) > 0 and len(ids) * row_b > cb:
            step = max(1, cb // max(1, row_b))
            out = torch.empty((len(ids), int(hidden_dim)), dtype=target_dtype, device=str(device))
            for i in range(0, len(ids), step):
                sub = ids[i:i + step]
                out[i:i + len(sub)] = stream_embedding_rows(
                    self.get_disk_shard_maps(), embed_spec["shard_path"], embed_spec["base_offset"],
                    sub, rows, hidden_dim, embed_spec["sf_dtype"],
                    device=str(device), compute_dtype=compute_dtype,
                )
        else:
            out = stream_embedding_rows(
                self.get_disk_shard_maps(),
                embed_spec["shard_path"],
                embed_spec["base_offset"],
                ids,
                rows,
                hidden_dim,
                embed_spec["sf_dtype"],
                device=str(device),
                compute_dtype=compute_dtype,
            )
        if hasattr(input_ids, "shape") and len(input_ids.shape) == 2:
            return out.reshape(int(input_ids.shape[0]), int(input_ids.shape[1]), int(hidden_dim))
        return out

    def _ssd_ring_for(self, component_name: str, device: Any) -> Any:
        """Bounded 2-slot SSD->RAM readahead ring for disk-backed pieces of `component_name` (inert on Metal/MPS)."""
        rings = getattr(self, "_ssd_rings", None)
        if rings is None:
            rings = self._ssd_rings = {}
        ring = rings.get(component_name)
        if ring is None or not ring.active:
            from neurobrix.pytorch.prism.cpu_config import pinned_cap_mb
            from neurobrix.pytorch.strategies.ssd_readahead import SSDReadaheadRing
            ram = int(getattr(self.context, "cpu_ram_mb", 0) or 0)
            cap_mb = float(pinned_cap_mb(ram)) if ram > 0 else 0.0
            ring = SSDReadaheadRing(max_slots=2, pinned_cap_mb=cap_mb, device=str(device or "cuda:0"), no_cache=True)
            rings[component_name] = ring
        return ring

    def _piece_ssd_spans(self, component_name: str, pieces: List[Any], nbx_path: str) -> Dict[int, tuple]:
        """Map each piece index to its safetensors `ShardSpan` tuple (scanned once, ordered by NeuroTax)."""
        cache = getattr(self, "_ssd_piece_spans", None)
        if cache is None:
            cache = self._ssd_piece_spans = {}
        if component_name in cache:
            return cache[component_name]
        wdir = Path(str(nbx_path)) / "components" / component_name / "weights"
        shard_paths = [str(p) for p in sorted(wdir.glob("*.safetensors"))] if wdir.is_dir() else []
        if not shard_paths:
            cache[component_name] = {}
            return {}
        from neurobrix.pytorch.strategies.ssd_readahead import scan_shard_spans
        per_piece_keys: Dict[int, set] = {}
        all_keys: set = set()
        for idx, seg in enumerate(pieces):
            fn = getattr(seg, "consumed_weight_names", None)
            if not callable(fn):
                continue
            keys = set(fn() or ())
            if keys:
                per_piece_keys[idx] = keys
                all_keys.update(keys)
        if not all_keys:
            cache[component_name] = {}
            return {}
        spans_map = scan_shard_spans(shard_paths, keys=all_keys, order_by_neurotax=True)
        out: Dict[int, tuple] = {}
        for idx, keys in per_piece_keys.items():
            matched = tuple(spans_map[k] for k in spans_map if k in keys)
            if matched:
                out[idx] = matched
        cache[component_name] = out
        return out

    @staticmethod
    def _align_ring_dtypes(tensors: Dict[str, Any], seg_exec: Any) -> Dict[str, Any]:
        """Align floating host tensors to `seg_exec`'s placement torch dtype (MOTEUR.md 5: compiled_weight_dtype)."""
        fn = getattr(seg_exec, "_placement_torch_dtype", None)
        target_dt = fn() if callable(fn) else getattr(seg_exec, "dtype", None)
        if isinstance(target_dt, str):
            from neurobrix.pytorch.torch_dtypes import canonical_name
            target_dt = getattr(torch, canonical_name(target_dt))
        if not isinstance(target_dt, torch.dtype):
            return tensors
        return {
            k: (t.to(dtype=target_dt) if (getattr(t, "is_floating_point", lambda: False)() and t.dtype != target_dt) else t)
            for k, t in tensors.items()
        }

    def _load_from_ssd_ring(self, ring: Any, slot_key: tuple, component_name: str, seg_exec, nbx_path: str) -> bool:
        """Load `seg_exec` from a prefetched `SSDReadaheadRing` slot when complete; release slot and host_held on exit."""
        tensors = ring.acquire(slot_key)
        q_mode = str(getattr(seg_exec, "quantize_weights", "none") or "none").strip().lower()
        fn = getattr(seg_exec, "consumed_weight_names", None)
        needed = set(fn() or ()) if callable(fn) else set()
        if not (tensors and q_mode == "none" and needed and needed.issubset(tensors.keys())):
            ring.release(slot_key)
            return False
        aligned = self._align_ring_dtypes(tensors, seg_exec)
        is_pinned = any(bool(getattr(t, "is_pinned", lambda: False)()) for t in aligned.values())
        transient = type("_RingHeldPiece", (), {"host": aligned, "pinned": is_pinned})()
        try:
            seg_exec.load_weights(nbx_path, component_name, host_held=transient)
        finally:
            dev = str(getattr(seg_exec, "device", "cpu"))
            if is_pinned and dev.split(":", 1)[0] != "cpu":
                self.synchronize_device(dev)
            setattr(seg_exec, "host_held", None)
            transient.host = None
            ring.release(slot_key)
        return True

    def _load_piece(self, component_name: str, index: int, seg_exec, nbx_path: str) -> None:
        """Piece `index`'s weights loaded for its run: host tier, prefetched SSD->RAM slot, or container."""
        held = self._host_tier(component_name).pieces.get(index)
        if held is not None:
            seg_exec.load_weights(nbx_path, component_name, host_held=held)
            return
        ring = getattr(self, "_ssd_rings", {}).get(component_name)
        slot_key = (component_name, index)
        if ring is not None and slot_key in ring and self._load_from_ssd_ring(ring, slot_key, component_name, seg_exec, nbx_path):
            return
        seg_exec.load_weights(nbx_path, component_name)

    def _piece_window(self, component_name: str, pieces: List[Any], held, nbx_path: str) -> _PieceWindow:
        """The window one run of the component's pieces loads through (`_PieceWindow`): as deep as the plan priced it
        (`layer_stream_prefetch`, one piece when absent), on the pieces' device's transfer stream where it has one.
        Also schedules SSD->RAM readahead via `SSDReadaheadRing` for the next disk-backed piece `i+1` (neither VRAM
        resident nor already host-held) while piece `i` computes on GPU (0 extra VRAM bytes)."""
        depth = int((getattr(self.context, "layer_prefetch", None) or {}).get(component_name) or 1)
        host_held_indices = frozenset(self._host_tier(component_name).pieces.keys())
        dev = getattr(pieces[0], "device", None) if pieces else None
        ring = self._ssd_ring_for(component_name, dev) if pieces else None
        piece_spans = self._piece_ssd_spans(component_name, pieces, nbx_path) if (ring is not None and ring.active) else {}

        def needs(i: int) -> bool:
            return i not in held or not getattr(pieces[i], "_weights_loaded", False)

        def free(i: int) -> None:
            if i in held:
                pieces[i].release_run_tensors()
            else:
                _evict_piece_weights(pieces[i])

        def ssd_prefetch(i: int) -> None:
            if ring is None or not ring.active or not piece_spans:
                return
            for nxt in range(i + 1, len(pieces)):
                if nxt in held and getattr(pieces[nxt], "_weights_loaded", False):
                    continue
                if nxt in host_held_indices:
                    continue
                spans = piece_spans.get(nxt)
                if spans:
                    ring.prefetch((component_name, nxt), spans)
                break

        transfer = _TransferStream.on(dev) if depth > 1 and pieces else None
        return _PieceWindow(lambda i: self._load_piece(component_name, i, pieces[i], nbx_path), free, needs,
                            len(pieces), depth, transfer, ssd_prefetch=ssd_prefetch if piece_spans else None)

    def install_for_executor(self, component_name: str, executor) -> bool:
        """Make this component's own executor run segment by segment.

        Called by `RuntimeExecutor._ensure_weights_loaded` for any strategy
        that declares `manages_weight_residency`. It exists because an
        autoregressive flow never enters `execute_component` at all - the
        flow handler calls `executor.run` directly, and `executor.py` says so
        itself. zero3 uses this same hook for the same reason.

        So the segmenting is installed ON the executor: `run` is replaced by
        one that walks the segments, holding one segment's weights at a time.
        Idempotent, and a component with no segments in the plan is left
        exactly as it was.
        """
        if not self._segments_for(component_name):
            streamed_keys = self._wire_disk_stream_sources(component_name, executor)
            if streamed_keys:
                all_keys = executor.non_block_keys(self._nbx_path(component_name), component_name)
                if all_keys and all(k in streamed_keys for k in all_keys):
                    return True
            # Not a streamed component - it stays whole and the runtime must load it.
            # Saying so is the caller's only way to tell the two apart.
            return False
        # The executor's own `cleanup()` releases the held pieces too, before it frees the base they borrow from.
        executor.strategy_uninstall = lambda: self.uninstall_for_executor(component_name, None)
        executor.strategy_reload_contract = lambda: self.reload_contract_for_executor(component_name, executor)
        if component_name in self._installed:
            self._ensure_flow_reads(component_name, executor)   # a base unloaded between phases
            return True
        self._installed.add(component_name)

        segments = self._build_segment_executors(component_name)
        self._installed_pieces[component_name] = segments

        # The base holds no constant of its graph: a graph's constants are placed with its weights
        # (`GraphExecutor.load_weights`), and this strategy never loads the base whole. Each piece places
        # those its own ops read, with its weights. A second copy on the base was 1080 MB of a 16 GB card
        # on DeepSeek-Coder-V2-Lite-Instruct (2026-09-22, `NBX_MALLOC_TRACE`).
        #
        # What the flow reads by name from this executor, which it holds like a whole one.
        self._ensure_flow_reads(component_name, executor)

        def segmented_run(inputs=None, *args, **kwargs):
            if component_name not in self._cut_verified:
                # Once, before the first run: the flow has declared what it declares by now
                # (the vlm flows' `set_moe_config` comes after this install).
                self._graph_prism_cut(component_name, executor)
                self._cut_verified.add(component_name)
            return self._run_pieces(component_name, executor, segments, inputs,
                                    *args, **kwargs)

        executor.run = segmented_run

        # An interceptor registered on this executor must reach the SEGMENTS, because
        # this executor no longer runs an op - `run` is `segmented_run` above. The
        # compiled engine's KV cache is registered by op TYPE (`register_op_interceptors`)
        # on the component's executor AFTER the strategy is installed, so the call itself
        # is forwarded. Measured 2026-10-08 on the M4 Pro, TinyLlama-1.1B native greedy:
        # unforwarded, whole ' Paris.', streamed 'The' and eleven newlines. One instance
        # for all segments, deliberately: it indexes layers as `call_count % num_layers` on
        # a counter it never resets, so segments run in order inside one decode step
        # continue the count - the segmenting is invisible to the cache.
        def register_op_types_on_segments(interceptors):
            for seg_exec in segments:
                fn = getattr(seg_exec, "register_op_interceptors", None)
                if fn is None:
                    raise RuntimeError(
                        "layer_streaming: a segment executor cannot take an op-type "
                        "interceptor registration. Its compiled decode would silently run "
                        "with no KV cache, which reads as a model defect and is not one.")
                fn(interceptors)
        before = dict(getattr(executor, "_op_interceptors", None) or {})
        if before:
            register_op_types_on_segments(before)
        LayerStreamingStrategy._follow(
            executor, component_name, op=register_op_types_on_segments,
            op_drop=_segment_drop_follower(segments, component_name, "drop_op_interceptors"))

        _log.debug(f"   [layer_streaming] '{component_name}': {len(segments)} "
                   f"segments, one resident at a time")
        return True

    def prepare_inputs(self, component_name: str,
                       inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self.transfer_dict(inputs, self.context.get_device(component_name))



def _evict_piece_weights(seg_exec: Any) -> None:
    """Evict a non-held piece's weights between passes while preserving its compiled sequence."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.strategies.chunked_piece import SlicedPiece
    if isinstance(seg_exec, (GraphExecutor, SlicedPiece)):
        seg_exec.unload_weights(keep_compiled=True)
    else:
        seg_exec.unload_weights()


def _segment_drop_follower(segments, component_name: str, method: str):
    def _drop(op_types, *, owner):
        for seg_exec in segments:
            fn = getattr(seg_exec, method, None)
            if fn is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: layer_streaming: '{component_name}' segment "
                    f"{type(seg_exec).__name__} lacks {method}")
            fn(op_types, owner=owner)
    return _drop
