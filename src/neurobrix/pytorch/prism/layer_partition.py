"""Cut a component into segments that each fit a memory budget.

WHY THIS EXISTS

The strategy cascade's last rung, `cpu_streaming`, streams one COMPONENT at
a time. That is the finest grain it has, and it is not fine enough: measured
2026-09-09, `DeepSeek-Coder-V2-Lite-Instruct` is a single `model` component
whose live weights are 17777 MB, and no rung below the component exists. A
model larger than the budget in ONE component has nowhere to go.

This module supplies the missing grain. It answers one question - where can
this graph be cut so that each piece's weights fit - and it answers it from
DATAFLOW.

HOW THE BOUNDARIES ARE FOUND

Not from a list of layer types. Not from `parent_module`, which every graph
carries and which would make this module a catalogue of other people's
naming conventions. The only inputs are:

  * `execution_order`  - the topological order the engine replays
  * each op's `input_tensor_ids` / `output_tensor_ids`
  * `tensors[tid]["is_parameter"]` and its shape/dtype

A cut between two ops costs whatever must survive it: the activations
produced at or before the cut and consumed after it. For a stack of repeated
blocks those minima fall between blocks - but nothing here needs to know
that, and a graph shaped some other way is cut wherever ITS minima are.

WHAT IT REFUSES

A single op whose own weights exceed the budget cannot be served by cutting,
because a cut cannot run half an op. That is a real impossibility and it is
reported with its arithmetic rather than approximated.
"""

from __future__ import annotations

import itertools
import math
import os

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
from neurobrix.core.aten_names import STORAGE_SHARERS, VIEW_OP_TYPES, ZERO_ALLOC_OP_TYPES
from neurobrix.core.runtime.liveness import STATE_OUT_PREFIX, ViewStorage
from neurobrix.core.runtime.operand_layout import OperandLayouts
from neurobrix.core.runtime.sequence_steps import SEQUENCE_KEYS
from neurobrix.pytorch.prism.operand_rules import TorchRules
from neurobrix.core.runtime.symbols import (OutputSource, lengths_read, mentioned_symbols, op_symbols, source_of,
                                            source_tensor)
from neurobrix.pytorch import dtype_rules as _dtypes


def tensor_bytes(tensor: Dict[str, Any]) -> Optional[int]:
    """Bytes for one tensor, or None when the graph does not say.

    A symbolic or negative dimension means the size is not known: None says
    so. The width is read by this branch's dtype rules (`pytorch/torch_dtypes`);
    a dtype they do not carry is refused by name, never guessed.
    """
    n = 1
    for dim in (tensor.get("shape") or []):
        if not isinstance(dim, int) or dim < 0:
            return None
        n *= dim
    return n * _dtypes().itemsize(tensor.get("dtype"))


@dataclass
class Segment:
    """One streamable piece of a component."""
    index: int
    first_op: str
    last_op: str
    op_count: int
    weight_names: Set[str] = field(default_factory=set)
    weight_bytes: int = 0
    live_bytes_at_exit: int = 0

    @property
    def weight_mb(self) -> float:
        return self.weight_bytes / (1024 * 1024)


@dataclass
class Partition:
    """What the whole component costs when streamed this way."""
    segments: List[Segment]
    total_weight_bytes: int
    peak_resident_bytes: int
    peak_live_bytes: int
    refusal: Optional[str] = None
    #: The stretches run in slices of a token axis (`LayerPartitioner._chunk_regions`), each one
    #: segment of its own: {"first_op", "last_op", "symbol", "slice", "count", "passes",
    #: "peak_bytes"}. Empty when every piece runs whole - every plan before this brick.
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    #: The values between pieces wait on the HOST (`LayerPartitioner._greedy_swapped`): a piece holds on
    #: the device its weights, the inputs it reads and what it produces; the strategy parks every other
    #: value (`LayerStreamingStrategy._run_pieces`). False: every value stays on the device.
    swapped: bool = False
    #: The pieces held loaded BETWEEN the component's runs (`LayerPartitioner.hybrid`), by index: loaded at its first
    #: run, released with the component. Every other piece streams through the window. Empty: every piece streams.
    resident: List[int] = field(default_factory=list)
    #: How many streamed pieces hold their weights on the device at once: the piece computing and the ones loading
    #: ahead of it (`prefetch_depth`, `LayerStreamingStrategy._piece_window`). Each piece's weights are priced at its
    #: share of what the activations leave, so any `prefetch_depth` consecutive pieces fit together. 1: one at a time.
    prefetch_depth: int = 1
    #: The request's symbol values the cut was priced at: what a measure of one of its pieces is a measure OF.
    sizes: Dict[str, int] = field(default_factory=dict)
    #: The budget the cut was made under, no larger than one the card refused (`LayerPartitioner.capped`).
    budget_bytes: int = 0
    #: The memory of the card the cut was made for, in MB: what tells a measure of a smaller card of the same chip.
    card_mb: float = 0.0
    #: The chains of ops cut in slices whose whole values stay in host RAM (`LayerPartitioner._staged_from_host`), each
    #: one segment of its own, as `HostStagedSpec.to_dict` writes it. Empty: no op needed it.
    host_staged: List[Dict[str, Any]] = field(default_factory=list)
    #: Whether the values parked on the host are page-locked: the solver's answer once it knows the host's budget
    #: (`HostRamLedger`). None: the strategy's own rule, page-locked.
    swapped_pinned: Optional[bool] = None
    #: The most the host holds at once of values parked by a cut with `host_staged` chains allowed
    #: (`LayerPartitioner._host_traffic`); 0 for every other cut.
    peak_host_parked_bytes: int = 0
    #: The bytes such a cut moves between its pieces per run, (to the device, back to the host), beside those its
    #: `host_staged` chains count themselves; (0, 0) for every other cut.
    swapped_moved_bytes: Tuple[int, int] = (0, 0)

    @property
    def fits(self) -> bool:
        return self.refusal is None


def _refused_swapped(refusal: str) -> Partition:
    """The answer of a cut that parks the values between its pieces and does not fit: no piece, and the reason."""
    return Partition(segments=[], total_weight_bytes=0, peak_resident_bytes=0, peak_live_bytes=0, swapped=True,
                     refusal=refusal)


def piece_constant_bytes(graph: Dict[str, Any], part: Partition, price: Callable[[Dict[str, Any]], int]) -> int:
    """The host bytes of the graph constants `part`'s pieces keep DECODED on the host between their
    loads (`host_held.decoded_constant`), every piece its own copy, held in host RAM or not: the constants its load
    decodes (`host_held.decoded_constants_of`) on its own graph as the strategy cuts it (`build_segment_graph`: those
    its ops read, as inputs or from their attributes only). A stretch run in slices keeps one copy, its holder's, which
    holds every pass's (`host_held._keeper`). Priced from the graph's constant table by `price` (the solver's
    `_graph_constant_bytes` at the branch's store): the stored dtype narrowed as the store narrows it, the host form
    `graph_executor_torch.load_constant` keeps."""
    from neurobrix.core.runtime.host_held import decoded_constants_of
    order_index = {u: i for i, u in enumerate(graph.get("execution_order") or [])}
    return sum(price({"tensors": decoded_constants_of(build_segment_graph(graph, seg, order_index))})
               for seg in part.segments)


def host_pieces(partitions: Dict[str, Partition], budget_bytes: int,
                pinned_cap_bytes: int) -> Dict[str, Dict[str, Any]]:
    """The streamed pieces held in HOST memory between their component's runs, so a run reads them from RAM and not
    from the container: of `partitions` (the re-entered components the plan streams), every piece the card does not
    hold (`Partition.resident`) is a candidate, the largest first across the components, each taken while the held
    bytes stay within `budget_bytes`; a piece that does not fit leaves the room to a smaller one (the disk serves it).
    Largest first because a piece held saves its bytes on every run whatever its place: the pieces of a stack are near
    one size, so what the budget leaves unused is under one piece. The same order the card's choice takes
    (`LayerPartitioner._held_pieces`). The first pieces whose sum stays within `pinned_cap_bytes` are the ones meant
    page-locked (`pinned`), the rest pageable. {component: {"pieces", "bytes", "pinned", "pinned_bytes"}}, empty when
    none fits."""
    streamed = [(name, i, seg.weight_bytes) for name, part in sorted(partitions.items())
                for i, seg in enumerate(part.segments) if i not in set(part.resident)]
    out: Dict[str, Dict[str, Any]] = {}
    held = pinned = 0
    for name, i, size in sorted(streamed, key=lambda s: -s[2]):
        if size <= 0 or held + size > budget_bytes:
            continue
        held += size
        entry = out.setdefault(name, {"pieces": [], "bytes": 0, "pinned": [], "pinned_bytes": 0})
        entry["pieces"].append(i)
        entry["bytes"] += size
        if pinned + size <= pinned_cap_bytes:
            pinned += size
            entry["pinned"].append(i)
            entry["pinned_bytes"] += size
    for entry in out.values():
        entry["pieces"].sort()
        entry["pinned"].sort()
    return out


def hold_on_host(plan, partitions: Optional[Dict[str, Partition]], reentered: Callable[[], Set[str]],
                 host_budget_mb: float, profile) -> bool:
    """Prism's host tier for a streamed plan: records on `plan.layer_stream_host_held` the pieces `host_pieces` holds in
    host memory, and says it in the plan's reason; True when it holds any (the caller prices the plan again).

    The budget is the host RAM Prism plans by (`host_budget_mb`: the measured free memory, at most the installed, rounded
    DOWN onto the memory ladder, `PrismSolver._host_budget_mb` - the law zero3's host check holds, whose rounding is the
    margin, less what the plan's host-RAM ledger counts beside the footprint: the graph constants its pieces keep decoded,
    `host_ram_ledger.decoded_constants_mb`), less what the plan already holds and loads on the host beyond what this
    process holds now (`plan.host_footprint`: total less resident, the moment's reading already excludes the resident).
    The page-locked share is bounded by the pinned-memory cap of the profile's CPU (`cpu_config.pinned_cap_mb`), less
    the page-locked values the plan parks between its pieces (`Partition.swapped_pinned`).

    Nothing is held for a plan that streams no re-entered component (a piece read once per request gains nothing
    held), on a unified device (the host IS the card's memory, which the rung already prices), or without a priced
    footprint."""
    from neurobrix.pytorch.prism.cpu_config import pinned_cap_mb
    names = set(getattr(plan, "layer_stream_plan", None) or ())
    fp = getattr(plan, "host_footprint", None) or {}
    if (not names or not fp or not partitions
            or any(getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or ()))):
        return False
    names &= set(reentered())
    budget = int(host_budget_mb * (1 << 20)) - (int(fp.get("total_bytes", 0)) - int(fp.get("resident_bytes", 0)))
    cpu = getattr(profile, "cpu", None)
    cap = int(pinned_cap_mb(cpu.ram_mb) * (1 << 20)) if cpu is not None else 0
    cap -= max((p.peak_host_parked_bytes for p in partitions.values() if getattr(p, "swapped_pinned", None)), default=0)
    held = host_pieces({n: p for n, p in partitions.items() if n in names}, budget, max(0, cap))
    plan.layer_stream_host_held = held
    for name, entry in sorted(held.items()):
        part = partitions[name]
        on_card = sum(part.segments[i].weight_bytes for i in part.resident)
        plan.selection_reason = (
            f"{plan.selection_reason} - {name}: {len(entry['pieces'])} streamed piece(s) ({entry['bytes'] / 2 ** 20:,.0f}"
            f" MB) held in host RAM between runs, {(part.total_weight_bytes - on_card - entry['bytes']) / 2 ** 20:,.0f}"
            f" MB read from the disk per run")
    return bool(held)


def prefetch_depth(device) -> int:
    """How many streamed pieces a layer-streamed component holds on `device` (a `DeviceSpec`) at once under the compiled
    engine: the piece computing and the ones loading ahead of it on a transfer stream
    (`LayerStreamingStrategy._piece_window`). The device's vendor file states it, `memory.layer_stream_prefetch_depth`,
    refused by name when absent; `NBX_PRISM_PREFETCH_DEPTH` sets it for this process. One piece at a time wherever a load
    has nothing to overlap with: a device whose memory is the host's and a device torch gives no second stream (anything
    but CUDA and HIP)."""
    from neurobrix.core.config.loader import vendor_config_for_device
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    if device is None:
        raise RuntimeError("ZERO FALLBACK: a streamed piece's window is read from the vendor file of the device it "
                           "runs on, and this plan names no device for it")
    brand = str(getattr(device.brand, "value", device.brand))
    cfg = vendor_config_for_device(brand, device.architecture, device.compute_capability, model=device.name)
    stated = (cfg.get("memory") or {}).get("layer_stream_prefetch_depth")
    if stated is None:
        raise RuntimeError(f"ZERO FALLBACK: {brand}/{device.architecture}: no memory.layer_stream_prefetch_depth (how "
                           f"many streamed pieces the device holds at once), so no streamed piece is priced on it")
    depth = int(os.environ.get("NBX_PRISM_PREFETCH_DEPTH") or stated)
    if depth < 1:
        raise ValueError(f"a streamed window holds at least the piece computing, not {depth}")
    if device.has_unified_memory or PLATFORM_OF_VENDOR.get(brand) not in ("cuda", "rocm"):
        return 1
    return depth


def record_partitions(plan, partitions: Dict[str, Partition]) -> None:
    """The cut of each streamed component written on `plan` as the strategy executes it: its segments
    (`layer_stream_plan`), the stretches run in slices (`layer_stream_chunks`), whether its values between pieces wait
    on the host (`layer_stream_swapped`), the pieces held between runs (`layer_stream_resident`) and how many pieces it
    holds at once when more than one (`layer_stream_prefetch`), said in the plan's reason."""
    plan.layer_stream_plan = {name: [[seg.first_op, seg.last_op] for seg in part.segments] for name, part in partitions.items()}
    plan.layer_stream_segment_weights = {name: [int(seg.weight_bytes) for seg in part.segments] for name, part in partitions.items()}
    plan.layer_stream_chunks = {name: [dict(c) for c in part.chunks] for name, part in partitions.items() if part.chunks}
    # the request each cut was priced at and the budget it was made under, what a piece that runs out is recorded with
    # (`observed_demand.failed_stretch`)
    plan.layer_stream_sizes = {name: dict(part.sizes) for name, part in partitions.items()}
    plan.layer_stream_limits = {name: (part.budget_bytes / _MB, part.card_mb) for name, part in partitions.items()
                                if part.budget_bytes}
    plan.layer_stream_swapped = sorted(name for name, part in partitions.items() if part.swapped)
    # the chains read from the host in slices, and whether what waits there is page-locked
    plan.layer_stream_host_staged = {name: [dict(c) for c in part.host_staged] for name, part in partitions.items()
                                     if part.host_staged}
    plan.layer_stream_swapped_pinned = {name: part.swapped_pinned for name, part in partitions.items()
                                        if part.swapped_pinned is not None}
    plan.layer_stream_resident = {name: list(part.resident) for name, part in partitions.items() if part.resident}
    depths = {name: int(getattr(part, "prefetch_depth", 1)) for name, part in partitions.items()}
    plan.layer_stream_prefetch = {name: depth for name, depth in depths.items() if depth > 1}
    for name, depth in sorted(plan.layer_stream_prefetch.items()):
        plan.selection_reason = (f"{plan.selection_reason} - {name}: {depth - 1} piece(s) loading ahead of the one "
                                 f"computing, {depth} pieces' weights held at once")


def window_peak(segments: Sequence[Segment], depth: int) -> int:
    """The most weight `depth` consecutive segments hold together: what the streaming window holds at its worst while
    one piece computes and the next `depth - 1` load (`LayerStreamingStrategy._piece_window`)."""
    sizes = [s.weight_bytes for s in segments]
    return max((sum(sizes[i:i + depth]) for i in range(max(1, len(sizes) - depth + 1))), default=0)


class LayerPartitioner:
    """Partition one component graph into budget-sized segments."""

    #: what this branch's engine copies of a value that does not lie row-major (`operand_layout.LayoutRules`), the
    #: one rule of both walks (`_walk_liveness`, `_value_intervals`)
    _layout_rules = TorchRules()
    #: (first, last, bytes) of the stretches the card refuted: what each was seen to need over its price here; none
    #: while `_refuted_prices` prices them
    _refuted: Sequence[Tuple[int, int, int]] = ()
    #: (first, last, price of the worst slice or None where it forbids none, bytes over it) of the refused host chains
    _refused_chains: Sequence[Tuple[int, int, Optional[int], int]] = ()

    def __init__(self, graph: Dict[str, Any],
                 weight_sizes: Optional[Dict[str, int]] = None,
                 symbol_map: Optional[Dict[str, int]] = None,
                 compute_dtype_bytes: Optional[int] = None,
                 widths: Optional[Dict[str, int]] = None,
                 token_split: bool = False, swap_values: bool = False, beyond_walls: bool = False,
                 op_extra: Optional[Dict[str, int]] = None,
                 intercepted_op_types: Optional[Iterable[str]] = None,
                 intercepted_op_uids: Optional[Iterable[str]] = None,
                 cached_keys: bool = False, prefetch_depth: int = 1,
                 allocator_expandable: Any = None, seen: Iterable[Dict[str, Any]] = (),
                 host_outputs: bool = False, allow_host_staged_ops: bool = False):
        self._dag = graph
        self._allocator_expandable: Any = (
            allocator_expandable if (allocator_expandable is None or callable(allocator_expandable))
            else bool(allocator_expandable)
        )
        # How many pieces the device holds at once (`prefetch_depth`, the device's vendor file): a plain cut prices
        # each piece at its share of what the activations leave; 1 prices one piece at a time.
        if int(prefetch_depth) < 1:
            raise ValueError(f"a streamed window holds at least the piece computing, not {prefetch_depth}")
        self._depth = int(prefetch_depth)
        self._set_intercepted(graph, intercepted_op_types, intercepted_op_uids, cached_keys)
        # {op uid: bytes} an op holds WHILE it runs beside its inputs and outputs, priced by the solver at the request
        # (`PrismSolver._conv_band_bytes`: a band-streamed conv's largest band - its input buffer and output - beside
        # its whole output): added to that op's figure on the op peak curve, as the activation walk adds it.
        self._op_extra = dict(op_extra or {})
        # Whether a stretch may enclose its same-axis neighbour and keep its slice-only inputs on the host
        # (`_new_region`, `_fit_slice`): the solver's last stretch rung, after the parked rung declined -
        # every plan the cuts before it make is the one it was.
        self._beyond = bool(beyond_walls)
        # Whether a refusal on what the pieces hold may be answered by parking the values between pieces
        # on the host (`_greedy_swapped`). The solver turns it on only once the cuts that move nothing
        # have refused: a parked value crosses the host link twice.
        self._swap = bool(swap_values)
        # Whether a refusal on the activations may be answered by running a stretch of the graph in
        # slices of a token axis (`_chunk_regions`). The solver turns it on only once the cuts that
        # cost nothing - between ops, and the guidance branches one pass each - have refused: a
        # sliced stretch recomputes what its later passes read.
        self._token_split = bool(token_split)
        # Whether a stretch no slice of which fits beside its whole output may assemble that output on the host, where
        # the values between pieces already wait (`_Region.host_outputs`): the solver's last stretch rung.
        self._out_ok = bool(host_outputs) and self._swap and self._token_split
        # Whether an op that does not fit even alone, every other value parked, may be read from the host a slice at a
        # time (`_staged_from_host`): the solver's third rung, once every cut before it refused.
        self._host_staged_ok = bool(allow_host_staged_ops) and self._swap
        # Tensors the runtime keeps past their last reader (the strategy's protected ids): a sliced
        # stretch must hand them out whole.
        self.protected: FrozenSet[str] = frozenset()
        self._axes: Dict[str, Any] = {}
        self._op_syms: Optional[Dict[str, Any]] = None
        self._pass_peak_memo: Dict[Tuple[Tuple[str, ...], str, int], int] = {}
        self._regions_used: Optional[Tuple[List["_Region"], int]] = None
        self.tensors: Dict[str, Any] = graph.get("tensors") or {}
        self._weight_views: Optional[Dict[str, Tuple[str, List[str]]]] = None
        # Activations are sized AT THE REQUEST when the caller gives the request's symbol map: the
        # profiler's resolver (symbolic_shape at the request's symbols) and its compute-dtype rule,
        # the same numbers Prism's placement estimate uses. Without it a tensor's `shape` is the
        # BUILD's - SANA-Video's VAE input [1,128,9,14,22] where a 1280x512 request makes
        # 21x64x160, ~77x more - and every segment was cut for the build, not the run (the same
        # bug written twice: the profiler already resolved it). No map = the build, said so by
        # the caller's absence of one, as before.
        self._symbol_map = symbol_map
        self._compute_dtype_bytes = compute_dtype_bytes
        # {tensor_id: bytes per element} each activation is EXECUTED at (pytorch/prism/runtime_widths),
        # the width the placement estimate prices it at - a segment is cut at what the plan pays
        self._widths = widths or {}
        self._resolver = None
        if symbol_map is not None:
            if compute_dtype_bytes is None:
                raise ValueError("ZERO FALLBACK: sizing at a request needs the plan's compute dtype width")
            from neurobrix.pytorch.prism.profiler import ActivationProfiler
            self._resolver = ActivationProfiler(graph)
        self.ops: Dict[str, Any] = graph.get("ops") or {}
        self.order: List[str] = list(graph.get("execution_order") or [])
        #: {op uid: the tensors that give the lengths it reads}, for the lengths born in the graph
        self._lengths: Dict[str, List[str]] = lengths_read(graph)
        # Authoritative sizes when the caller has the weights index; the
        # graph's own shape/dtype otherwise. The index wins because it
        # records what is STORED, which is what a load actually costs.
        self.weight_sizes = weight_sizes or {}
        # an op's operand casts (`ExecutedWidths.casts`), at THIS partitioner's symbols: a pass's sub-partitioner sizes
        # them at its slice. Sana_1600M_4Kpx native, M4 Pro, 2026-11-06: conv::62's fp32 input cast asked 4.00 GiB the
        # sliced stretch had not priced (12.9 GB priced, ~19 GiB held), and the run died there.
        casts = (getattr(self._widths, "casts", None) if self._resolver is not None else None) or {}
        self._casts: Dict[str, Dict[str, int]] = {}
        for uid, pairs in casts.items():
            sizes = self._casts.setdefault(uid, {})
            for t, w in pairs:
                shape = self._resolver._resolve_shape(self.tensors.get(t) or {}, symbol_map)
                sizes[t] = sizes.get(t, 0) + math.prod(int(d) for d in shape) * int(w)
            self._op_extra[uid] = self._op_extra.get(uid, 0) + sum(sizes.values())
        self._sizes = {str(k): int(v) for k, v in (self._symbol_map or {}).items()}
        self._refused_rows: List[Tuple[int, int, str, int]] = []
        self._budget_cap: Optional[int] = None
        self._refuted = self._refuted_prices(seen)

    def _set_intercepted(self, graph, op_types: Optional[Iterable[str]], op_uids: Optional[Iterable[str]],
                         cached_keys: bool) -> None:
        """The ops an interceptor runs instead of the graph, by type and by uid: those named, or else a cache's
        attentions and the graph's recurrent ops."""
        if op_types is None:
            if cached_keys:
                from neurobrix.pytorch.prism.chunked_region import SDPA_OP_TYPES
                self._intercepted_op_types: FrozenSet[str] = SDPA_OP_TYPES
            else:
                self._intercepted_op_types = frozenset()
        else:
            self._intercepted_op_types = frozenset(op_types)
        if op_uids is None:
            from neurobrix.core.state.recurrent_spec import recurrent_intercepted_op_uids
            self._intercepted_op_uids: FrozenSet[str] = recurrent_intercepted_op_uids(graph)
        else:
            self._intercepted_op_uids = frozenset(op_uids)

    def _keep_refused(self, one: Dict[str, Any], first: int, last: int) -> None:
        """What a stretch that ran out at these sizes forbids the next cut, whatever its price: the budget it was cut
        under is a ceiling (`capped`), and the rows of the widest slice it ran - its axis shared out in `count` slices
        (`chunk_extents`), not the slice asked - are one too many (`_finest`). A measure of a smaller card of the same
        chip (`smaller_card`) forbids nothing here."""
        if one.get("smaller_card"):
            return
        if one.get("budget_mb"):
            cap = int(float(one["budget_mb"]) * _MB)
            self._budget_cap = cap if self._budget_cap is None else min(self._budget_cap, cap)
        if one.get("slice") is not None and one["symbol"] in self._sizes:
            unit = int(one["unit"])
            total = self._sizes[one["symbol"]] // unit
            count = -(-total // int(one["slice"]))
            self._refused_rows.append((first, last, one["symbol"], -(-total // count) * unit - 1))

    def capped(self, budget_bytes: int) -> int:
        """`budget_bytes`, no larger than the smallest budget a cut of this request ran out under."""
        return budget_bytes if self._budget_cap is None else min(budget_bytes, self._budget_cap)

    def _parked_piece_bytes(self, first: int, last: int) -> int:
        """The activations of the piece `first`..`last` as `_greedy_swapped` prices them."""
        _n, _w, in_bytes, run_peak, _l = next(itertools.islice(self._parked_walk(first), last - first, None))
        return in_bytes + run_peak

    def _refuted_prices(self, seen: Iterable[Dict[str, Any]]) -> List[Tuple[int, int, int]]:
        """What each stretch that ran out of device memory at this request (`observed_demand.stretches_of`) held over
        the price this partitioner gives that same stretch: for a sliced stretch, in its same slice; for a piece run
        whole (`slice is None`), over its static peak, lifting `op_peak_curve` on `first..last` and keeping the excess
        in `self._refuted` for any sliced region that encloses an op of `first..last`. Nothing once the price covers
        the measure; a measure made at other sizes, or on ops this graph no longer has, says nothing here."""
        from neurobrix.pytorch.prism.chunked_region import plan_region, region_carriers
        index = {uid: i for i, uid in enumerate(self.order)}
        refuted, whole = [], []
        for one in seen:
            first, last = index.get(one["first_op"]), index.get(one["last_op"])
            if first is None or last is None or last < first or one["sizes"] != self._sizes:
                continue
            self._keep_refused(one, first, last)
            if one.get("priced_bytes"):
                priced = int(one["priced_bytes"])
                self._refused_chains = [*self._refused_chains, (first, last, None if one.get("smaller_card") else priced,
                                                                int(float(one["activation_mb"]) * _MB) - priced)]
                continue
            if one.get("slice") is None:
                static_peak = self._parked_piece_bytes(first, last) if self._swap else max(self.op_peak_curve()[first:last + 1])
                over = int(float(one["activation_mb"]) * _MB) - static_peak
                if over > 0:
                    whole.append((first, last, over))
                    refuted.append((first, last, over))
                continue
            ax = self._axis(one["symbol"], int(one["unit"]))
            plan, _why = plan_region(ax, first, last, protected=self.protected, carriers=region_carriers(
                self._dag, self.order[first:last + 1], self._op_symbols()))
            over = 0 if plan is None else int(float(one["activation_mb"]) * _MB) - self._region_peak(
                ax, plan, int(one["slice"]), bool(one.get("host_reads")), bool(one.get("host_outputs")))
            if over > 0:
                refuted.append((first, last, over))
        for i, over in {i: max(o for f, l, o in whole if f <= i <= l) for f, l, _ in whole for i in range(f, l + 1)}.items():
            self._op_extra[self.order[i]] = self._op_extra.get(self.order[i], 0) + over
        if whole:
            self._curve_memo = self._op_peak_memo = self._beside_memo = None
        return refuted

    def _activation_bytes(self, tid: str, t: Dict[str, Any]) -> int:
        if self._resolver is None:
            return tensor_bytes(t) or 0
        # the width by the tensor's id in the graph - its key, which an entry need not repeat inside it
        if tid in self._widths:
            return math.prod(int(d) for d in self._shape(tid)) * int(self._widths[tid])
        return self._resolver._compute_size(self._shape(tid), t)

    def _shape(self, tid: str) -> Sequence[int]:
        t = self.tensors[tid]
        return t.get("shape") or () if self._resolver is None else self._resolver._resolve_shape(t, self._symbol_map)

    # -- dataflow ---------------------------------------------------------

    def _last_use(self) -> Dict[str, int]:
        """tensor id -> index of the op after which it is dead: the PROFILER's liveness
        (`profiler.dag_last_uses`), one rule for both walks of the same graph. This copy recorded
        consumers only, so an output no op reads (a layer norm's statistics, an attention's
        log-sum-exp, a RoPE `copy_` result) was never freed and the curve climbed to the last op:
        Wan2.2-I2V-A14B's transformer at 480x832x81, 108 800 MB of "activations alone" (Apple silicon's
        refusal, 2026-10-04); this rule prices 7 737 MB."""
        from neurobrix.pytorch.prism.profiler import dag_last_uses
        index = {uid: i for i, uid in enumerate(self.order)}
        last = {tid: index[uid] for tid, uid in dag_last_uses(self._dag).items() if uid in index}
        # a tensor that gives a length lives to the last op that reads the length: a piece past a cut is handed it
        # (`build_segment_graph`)
        for uid, tids in self._lengths.items():
            for tid in tids:
                last[tid] = max(last.get(tid, -1), index[uid])
        return last

    def live_activation_curve(self) -> List[int]:
        """Bytes of activation alive after each op in the order.

        This is the cost of cutting THERE, and its minima are where the
        graph comes apart. The liveness is the profiler's (`dag_last_uses`): a graph output is
        never freed, and a stride-0 broadcast view allocates nothing (`ZERO_ALLOC_OP_TYPES`).

        The transpose of a WEIGHT keeps its bytes on this curve, though the placement estimate
        prices it at zero on the Triton engines (`profiler.weight_transposes_read_in_place`: the
        contraction reads the view in place). Here the figure is the cost of a CUT: between the
        transpose and the contraction that reads it, a seam would carry the weight out of the
        piece that loaded it. Its bytes on the curve are what keeps that seam from looking free.
        """
        if getattr(self, "_curve_memo", None) is not None:
            return list(self._curve_memo)
        self._walk_liveness()
        return list(self._curve_memo)

    def op_peak_curve(self) -> List[int]:
        """Bytes of activation alive WHILE each op runs: what was live before it plus the outputs it
        allocates, its inputs not yet freed - the profiler's rule (`estimate_peak_memory`: allocate,
        record the peak, then free). This is what a piece must RESERVE; `live_activation_curve` is
        what a CUT carries, and its maximum is not the peak.

        The two differ by the op's inputs at their last use: an FFN's activation reads the
        projection's output and writes one of the same size, both alive while it runs. Reserving the
        after-op figure, layer streaming priced Allegro's transformer at its derived request on a
        16 GB V100 (guidance batch 2, 720x1280, 88 frames) at 7 012 MB of activations where the
        profiler prices 12 541 - the gelu's [2, 79 200, 9 216] fp32 input and output, 5 569 MB each,
        counted once - and the Triton run died at aten.gelu::16 asking 5 569 MB with 11 050 MB live
        (split16, 2026-10-05).

        A view (`aten_names.VIEW_OP_TYPES`, the rule of both walks) allocates nothing while it runs:
        its output IS its input's storage, so its in-op figure is the live set before it. Counted as a new buffer, Ming-Lite-Omni-1.5's
        vision tower on the busy Mac read 9 878 MB at an `_unsafe_view` of a 4 420 MB bmm output -
        the same buffer twice - and the plan that streams it was refused."""
        if getattr(self, "_op_peak_memo", None) is None:
            self._walk_liveness()
        return list(self._op_peak_memo)

    def _walk_liveness(self) -> None:
        """One walk of the order, filling `live_activation_curve`, `op_peak_curve`, and per-op pool events."""
        last = self._last_use()
        outputs = set(self._dag.get("output_tensor_ids") or [])
        curve, during, live, op_events = [], [], 0, []
        alive: Dict[str, int] = {}
        beside: Dict[str, int] = {}
        owner: Dict[str, str] = {}
        refs: Dict[str, int] = {}
        storage = ViewStorage(self._layout_rules)
        for i, op_uid in enumerate(self.order):
            live, evs = self._step_liveness(i, op_uid, alive, beside, owner, refs, storage, last, outputs, live)
            during.append(beside.pop("_during"))
            curve.append(live)
            op_events.append(evs)
        self._curve_memo = list(curve)
        self._op_peak_memo = list(during)
        self._beside_memo = beside
        self._op_events_memo = op_events

    def _step_liveness(self, i: int, op_uid: str, alive: Dict[str, int], beside: Dict[str, int],
                       owner: Dict[str, str], refs: Dict[str, int], storage: ViewStorage,
                       last: Dict[str, int], outputs: Set[str], live: int) -> Tuple[int, List[Tuple]]:
        """Advance liveness and record real pool alloc/free events for one op."""
        op = self.ops.get(op_uid) or {}
        zero = op.get("op_type") in ZERO_ALLOC_OP_TYPES
        before = live
        new_allocs: List[Tuple] = []
        src0 = (op.get("input_tensor_ids") or (None,))[0]
        for tid in op.get("output_tensor_ids") or []:
            t = self.tensors.get(tid)
            if t is None or t.get("is_parameter") or tid in alive:
                continue
            alive[tid] = 0 if zero else self._activation_bytes(tid, t)
            live += alive[tid]
            storage.laid(op_uid, op, tid, self._shape)
            storage.made(op_uid, op, tid, alive, self._shape)
            shares = (op.get("op_type") in STORAGE_SHARERS and not op_uid.startswith(STATE_OUT_PREFIX)
                      and src0 in alive and not storage.layouts.is_copied_by(op, tid, self._shape))
            root = owner.get(src0, src0) if shares else tid
            owner[tid] = root
            refs[root] = refs.get(root, 0) + 1
            if not shares and alive[tid] > 0:
                new_allocs.append(("alloc", ("a", tid), alive[tid]))
        extra = self._op_extra.get(op_uid, 0) + storage.layouts.copied(
            op, self._shape, lambda tid: self._activation_bytes(tid, self.tensors[tid]))
        beside[op_uid] = extra
        beside["_during"] = (before if op.get("op_type") in VIEW_OP_TYPES else live) + extra
        evs: List[Tuple] = ([("alloc", ("x", op_uid), extra)] if extra > 0 else []) + new_allocs
        if extra > 0:
            evs.append(("free", ("x", op_uid)))
        for tid in (*(op.get("input_tensor_ids") or []), *(op.get("output_tensor_ids") or []),
                    *self._lengths.get(op_uid, ())):
            if tid in alive and last.get(tid) == i and tid not in outputs:
                live += storage.freed(tid, alive[tid]) - alive.pop(tid)
                root = owner.get(tid, tid)
                refs[root] = refs.get(root, 1) - 1
                if refs[root] <= 0:
                    evs.append(("free", ("a", root)))
        return live, evs

    def _held_beside(self, op_uid: str) -> int:
        """What an op holds while it runs beside its inputs and its outputs: what the solver priced (`op_extra`), its
        operands' casts, and the copies its kernel makes of the ones that do not lie row-major."""
        if getattr(self, "_beside_memo", None) is None:
            self._walk_liveness()
        return self._beside_memo.get(op_uid, 0)

    def _op_weight_names(self, op_uid: str) -> Set[str]:
        names: Set[str] = set()
        if self._weight_views is None:
            self._weight_views = weight_views(self._dag)
        for tid in (self.ops.get(op_uid) or {}).get("input_tensor_ids") or []:
            # a view of weights alone is made in the reading piece from its weights (`weight_views`)
            for root in (self._weight_views[tid][1] if tid in self._weight_views else [tid]):
                t = self.tensors.get(root)
                if t is not None and t.get("is_parameter"):
                    names.add(t.get("weight_name") or root)
        return names

    def _bytes_for(self, name: str) -> int:
        if name in self.weight_sizes:
            return int(self.weight_sizes[name])
        # fall back to the graph's own description of that parameter
        for tid, t in self.tensors.items():
            if t.get("is_parameter") and (t.get("weight_name") or tid) == name:
                return tensor_bytes(t) or 0
        return 0

    # -- the partition ----------------------------------------------------

    def hybrid(self, budget_bytes: int) -> Partition:
        """The cut for a component the flow RE-ENTERS (a language model per token, a denoiser per step): the pieces the
        budget holds beside the streaming window stay loaded between runs (`Partition.resident`), and only the rest is
        reloaded at every run. Of the cuts `partition` takes at the plain cut's budget and at each halving of its weight
        part down to the cut's floor, the one that reloads the fewest bytes per run (then the fewest pieces); the plain
        cut, every piece streamed, when none holds a piece. At the worst moment the device holds the held pieces, the
        streamed pieces of its window (`Partition.prefetch_depth`, the largest ones) and the activations' peak, all within
        `budget_bytes`. Janus-Pro-7B's language model on the busy Mac (16 732 MB free):
        two pieces both re-read per token, 716 reloads in 38 min, where 190 MB was missing (2026-10-27).
        A cut that runs stretches in slices or parks values on the host is kept as it is."""
        budget_bytes = self.capped(budget_bytes)
        plain = self.partition(budget_bytes)
        if not plain.fits or len(plain.segments) < 2 or plain.chunks or plain.swapped:
            return plain
        best, best_streamed = plain, plain.total_weight_bytes
        floor = self._cut_floor()
        cut = budget_bytes
        while True:
            live = plain.peak_live_bytes
            cut = live + (cut - live) // 2
            if cut < floor:
                break
            part = self.partition(cut)
            if not part.fits or part.chunks or part.swapped:
                break
            # the window holds the device's `prefetch_depth` streamed pieces whatever the cut they came from: priced
            # against the whole budget beside the held ones (`_held_pieces`), not against the smaller cut
            part.prefetch_depth = self._depth
            held, peak = self._held_pieces(part, budget_bytes)
            streamed = part.total_weight_bytes - sum(part.segments[i].weight_bytes for i in held)
            if held and (streamed < best_streamed
                         or (streamed == best_streamed and len(part.segments) < len(best.segments))):
                part.resident, part.peak_resident_bytes = sorted(held), peak
                best, best_streamed = part, streamed
        self._regions_used = None
        if best.resident and self._allocator_expandable is not None:
            exp = self._allocator_expandable() if callable(self._allocator_expandable) else self._allocator_expandable
            if exp is not None:
                self._fit_held_to_pool(best, budget_bytes, bool(exp))
                if not best.resident:
                    return plain
        return best

    @staticmethod
    def expandable_segments_for(spec: Any) -> Optional[bool]:
        """Whether `spec`'s caching pool uses expandable segments (None where the vendor file declares none)."""
        if spec is None:
            return None
        from neurobrix.pytorch.core.runtime.torch_allocator import PROFILE_KEY
        from neurobrix.pytorch.prism.attention_scratch import vendor_memory
        from neurobrix.pytorch.prism.caching_pool_replay import expandable_segments
        from neurobrix.pytorch.prism.sequence_graph_reserve import allocator_settings
        memory = vendor_memory(spec)
        if not memory.get(PROFILE_KEY):
            return None
        return expandable_segments(allocator_settings(memory))

    def _segment_op_events(self, segs: List[Segment]) -> List[List[Tuple]]:
        """Slice the per-op events recorded by `_walk_liveness` into each segment's range."""
        if getattr(self, "_op_events_memo", None) is None:
            self._walk_liveness()
        op_to_idx = {uid: i for i, uid in enumerate(self.order)}
        out: List[List[Tuple]] = []
        for seg in segs:
            evs: List[Tuple] = []
            for i in range(op_to_idx[seg.first_op], op_to_idx[seg.last_op] + 1):
                evs.extend(self._op_events_memo[i])
            out.append(evs)
        return out

    @staticmethod
    def _replay_held_reserved(seg_weights: List[List[Tuple[str, int]]], seg_op_events: List[List[Tuple]],
                              held_set: Set[int], depth: int, expandable: bool,
                              budget_bytes: Optional[int] = None) -> int:
        """Replay passes through torch's caching pool (held pieces stay resident after pass 0) until
        `pool.reserved` stabilizes or exceeds `budget_bytes`."""
        from neurobrix.pytorch.prism.caching_pool_replay import CachingPool

        n = len(seg_weights)
        pool = CachingPool(expandable)
        loaded: Set[int] = set()

        def _load(j: int) -> None:
            if 0 <= j < n and j not in loaded:
                for wn, sz in seg_weights[j]:
                    pool.alloc(("w", j, wn), sz)
                loaded.add(j)

        pass_idx = 0
        while True:
            before = pool.reserved
            open_keys: Set[Tuple] = set()
            for idx in range(n):
                for j in range(idx, min(idx + depth, n)):
                    _load(j)
                for ev in seg_op_events[idx]:
                    key = (pass_idx, ev[1])
                    if ev[0] == "alloc":
                        pool.alloc(key, ev[2])
                        open_keys.add(key)
                    else:
                        pool.free(key)
                        open_keys.discard(key)
                if idx not in held_set:
                    for wn, _sz in seg_weights[idx]:
                        pool.free(("w", idx, wn))
                    loaded.discard(idx)
            for key in open_keys:
                pool.free(key)
            if (budget_bytes is not None and pool.reserved > budget_bytes) or (pass_idx >= 1 and pool.reserved == before):
                return pool.reserved
            pass_idx += 1

    def _fit_held_to_pool(self, part: Partition, budget_bytes: int, expandable: bool) -> None:
        """Drop held pieces until multi-pass caching pool replay fits `budget_bytes`."""
        segs = part.segments
        seg_op_events = self._segment_op_events(segs)
        order_rank = {k: i for i, k in enumerate(self.weight_sizes)}
        seg_weights = [
            [(wn, sz) for wn in sorted(s.weight_names, key=lambda n: (order_rank.get(n, len(order_rank)), n))
             if (sz := self._bytes_for(wn)) > 0]
            for s in segs
        ]
        depth = max(1, int(part.prefetch_depth))
        drop_order = sorted(part.resident, key=lambda i: (segs[i].weight_bytes, -i))
        n_held = len(drop_order)

        tried: Dict[int, int] = {}

        def _try(m: int) -> int:
            res = tried.get(m)
            if res is None:
                res = self._replay_held_reserved(
                    seg_weights, seg_op_events, set(drop_order[m:]), depth, expandable, budget_bytes
                )
                tried[m] = res
            return res

        def _apply(m: int, res: int) -> None:
            held = set(drop_order[m:])
            streamed = sorted((s.weight_bytes for i, s in enumerate(segs) if i not in held), reverse=True)
            alloc_peak = sum(segs[i].weight_bytes for i in held) + sum(streamed[:depth]) + part.peak_live_bytes
            part.resident, part.peak_resident_bytes = sorted(held), max(alloc_peak, res)

        if n_held == 0:
            part.resident, part.peak_resident_bytes = [], 0
            return
        if (res0 := _try(0)) <= budget_bytes:
            return _apply(0, res0)
        if n_held == 1:
            part.resident, part.peak_resident_bytes = [], 0
            return
        if (res1 := _try(1)) <= budget_bytes:
            return _apply(1, res1)
        lo, hi, hi_res, step = 1, n_held, None, 2
        while lo + step < n_held:
            cand = lo + step
            if (res := _try(cand)) <= budget_bytes:
                hi, hi_res = cand, res
                break
            lo, step = cand, step * 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if (res := _try(mid)) <= budget_bytes:
                hi, hi_res = mid, res
            else:
                lo = mid
        best, best_res = (hi, hi_res) if hi_res is not None else (n_held, None)
        while best > 2:
            improved = False
            for cand_m in range(max(2, best - 6), best):
                if (res := _try(cand_m)) <= budget_bytes:
                    best, best_res = cand_m, res
                    improved = True
                    break
            if not improved:
                break
        if best_res is not None:
            return _apply(best, best_res)
        part.resident, part.peak_resident_bytes = [], 0

    def _held_pieces(self, part: Partition, budget_bytes: int) -> Tuple[Set[int], int]:
        """The pieces of `part` held between runs - the largest first, each while the device still holds the held
        ones, the streamed window (its `prefetch_depth` largest streamed pieces) and the activations within
        `budget_bytes` - and that peak."""
        segs = part.segments
        live = part.peak_live_bytes

        def peak(held: Set[int]) -> int:
            streamed = sorted((s.weight_bytes for i, s in enumerate(segs) if i not in held), reverse=True)
            window = sum(streamed[:part.prefetch_depth]) + live
            return sum(segs[i].weight_bytes for i in held) + window

        held: Set[int] = set()
        for i in sorted(range(len(segs)), key=lambda i: -segs[i].weight_bytes):
            if peak(held | {i}) <= budget_bytes:
                held.add(i)
        return held, peak(held)

    def _cut_floor(self) -> int:
        """The lowest cut the greedy can take: the activations' peak (reserved in every piece) plus
        the most weight a single op reads (an op is never split across pieces) - or, when stretches
        run in slices (`_chunk_regions`), the peak those slices leave plus the most weight one op
        or one stretch reads (a stretch is one piece). Below it `partition` refuses by construction;
        at or above it the op that reads the most fits in a piece."""
        if self._regions_used is not None:
            regions, reserve = self._regions_used
            return reserve + self._weights_floor(regions)
        peaks = self.op_peak_curve()
        one_op = max((sum(self._bytes_for(n) for n in self._op_weight_names(uid)) for uid in self.order),
                     default=0)
        return (max(peaks) if peaks else 0) + one_op

    def partition(self, budget_bytes: int) -> Partition:
        """The first cut that fits, those that read nothing from the host in slices before the one that does: a component
        the pieces, the parked values or the token slices hold keeps that cut under the solver's third rung too."""
        part = self._partition_whole_reads(budget_bytes)
        if part.fits or not self._host_staged_ok or self._resolver is None:
            return part
        staged = self._greedy_swapped(self.capped(budget_bytes), host_staged=True)
        if not staged.fits:
            staged.refusal = f"{part.refusal} Nor with its ops read from the host in slices: {staged.refusal}"
        return staged

    def _partition_whole_reads(self, budget_bytes: int) -> Partition:
        """The cut between ops (`_greedy_on` over the activation curve); when it refuses and the
        solver allows it, the same cut over the curve that running some stretches in slices of a
        token axis leaves (`_chunk_regions`), each such stretch a piece of its own. A piece change
        parks no arena beside the next one: that pool is the Triton allocator's, priced by the
        Triton twin (`triton/prism/layer_partition`); the PyTorch engine has none.

        A device that holds several pieces at once (`prefetch_depth`) is cut first for that window, each piece at its
        share of the weights' room; when that cut refuses, one piece at a time, as every cut below is priced."""
        self._regions_used = None
        budget_bytes = self.capped(budget_bytes)
        part = self._greedy_on(self.live_activation_curve(), budget_bytes,
                               peaks=self.op_peak_curve(), depth=self._depth)
        if not part.fits and self._depth > 1:
            part = self._greedy_on(self.live_activation_curve(), budget_bytes,
                                   peaks=self.op_peak_curve())
        if part.fits or not (self._token_split or self._swap):
            return part
        if not self._token_split or self._resolver is None:      # the slices need the request's resolver
            if not self._swap:
                return part                    # slices asked for, no resolver bound: the refusal as it was
            parked = self._greedy_swapped(budget_bytes)
            if not parked.fits:
                parked.refusal = f"{part.refusal} Nor with the values between pieces parked on the host: {parked.refusal}"
            return parked
        if self._swap:
            parked = self._greedy_swapped(budget_bytes)
            if parked.fits:
                return parked
            part.refusal = f"{part.refusal} Nor with the values between pieces parked on the host: {parked.refusal}"
        regions, why = self._chunk_regions(budget_bytes)
        if regions is None:
            part.refusal = (f"{part.refusal} Nor does running a stretch of it in slices of a token "
                            f"axis: {why}.")
            return part
        if self._swap:
            again = self._greedy_swapped(budget_bytes, regions)
            if again.fits:
                self._regions_used = (regions, max(r.peak_bytes for r in regions))
                again.chunks = [r.record() for r in regions]
            else:
                again.refusal = (f"{part.refusal} Running {len(regions)} stretch(es) in slices of a token axis with the "
                                 f"values between pieces parked still refuses: {again.refusal}")
            return again
        eff, reserve = self._effective_curve(regions)
        again = self._greedy_on(self.live_activation_curve(), budget_bytes, regions,
                                reserve, peaks=eff)
        if again.fits:
            self._regions_used = (regions, reserve)
            again.chunks = [r.record() for r in regions]
        else:
            again.refusal = (f"{part.refusal} Running {len(regions)} stretch(es) in slices of a token "
                             f"axis still refuses: {again.refusal}")
        return again

    def _value_intervals(self) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, str]]:
        """({tid: index of the op that produces it}, {tid: index of its last use}, {tid: bytes}, {view tid: the
        activation whose buffer it lives in}) of every activation - the liveness of `_walk_liveness` (the profiler's
        rule) as intervals, a VIEW of an activation held as its root's buffer: no bytes of its own, the root's last
        use extended to the view's (counted as a buffer of its own, a parked piece read HAT-S's 6 912 MB
        `aten.view::10` twice, 2026-10-22)."""
        # a function of the graph, the request and the protected ids alone: computed once per protected set (the
        # region search asked it 2 031 times for HAT-L at 2048 px, 425 of a 574 s plan, 2026-10-22)
        memo_key = frozenset(self.protected)
        memo = self.__dict__.setdefault("_intervals_memo", {})
        if memo_key in memo:
            return memo[memo_key]
        last = dict(self._last_use())
        prod: Dict[str, int] = {}
        size: Dict[str, int] = {}
        root: Dict[str, str] = {}
        layouts = OperandLayouts(self._layout_rules)
        for i, uid in enumerate(self.order):
            op = self.ops.get(uid) or {}
            zero = op.get("op_type") in ZERO_ALLOC_OP_TYPES
            ins = op.get("input_tensor_ids") or []
            state_out = uid.startswith(STATE_OUT_PREFIX)
            # a view or a stride-0 broadcast (`STORAGE_SHARERS`) of a live activation lives in its root's buffer -
            # `ViewStorage.made`, the walks' rule: an `expand` shares its source's, so a view taken on it extends the
            # real root's life, not a 0-byte expand's (a view on an expand lost its root, 2026-12-24)
            shares = op.get("op_type") in STORAGE_SHARERS and bool(ins) and ins[0] in size and not state_out
            for tid in op.get("output_tensor_ids") or []:
                t = self.tensors.get(tid)
                if t is None or t.get("is_parameter") or tid in prod:
                    continue
                prod[tid] = i
                if not state_out:
                    layouts.made(uid, op, tid, self._shape)
                # ... unless the engine copies what the view shows: a buffer of its own, at its own bytes
                copied = shares and layouts.is_copied_by(op, tid, self._shape)
                if shares and not copied:
                    root[tid] = root.get(ins[0], ins[0])
                    size[tid] = 0
                else:
                    size[tid] = 0 if zero and not copied else self._activation_bytes(tid, t)
        for tid in self._dag.get("input_tensor_ids") or []:
            t = self.tensors.get(tid)
            if t is not None and not t.get("is_parameter") and tid not in size:
                prod[tid] = -1
                size[tid] = self._activation_bytes(tid, t)
        for tid, r in root.items():
            if last.get(tid, -1) > last.get(r, -1):
                last[r] = last[tid]
        memo[memo_key] = (prod, last, size, root)
        return prod, last, size, root

    def _parked_walk(self, s: int):
        """Yield (weight_names, weight_bytes, in_bytes, run_peak, act_bytes) extending from op `s`."""
        outputs = set(self._dag.get("output_tensor_ids") or [])
        prod, last, size, root = self._value_intervals()
        names, inputs, active = set(), set(), {}
        wbytes = in_bytes = act_bytes = run_peak = 0
        for i in range(s, len(self.order)):
            uid = self.order[i]
            op = self.ops.get(uid) or {}
            new = self._op_weight_names(uid) - names
            names, wbytes = names | new, wbytes + sum(self._bytes_for(m) for m in new)
            reads = dict.fromkeys(root.get(t, t) for t in (*(op.get("input_tensor_ids") or []), *self._lengths.get(uid, ())))
            new_in = [t for t in reads if t in size and prod.get(t, -1) < s and t not in inputs]
            inputs.update(new_in)
            in_bytes += sum(size[t] for t in new_in)
            outs = {t: size[t] for t in op.get("output_tensor_ids") or [] if t in size and t not in active}
            active.update(outs)
            act_bytes += sum(outs.values())
            run_peak = max(run_peak, act_bytes + self._held_beside(uid))
            act_bytes -= sum(active.pop(t) for t in [t for t in active if last.get(t, -1) <= i and t not in outputs])
            yield names, wbytes, in_bytes, run_peak, act_bytes

    def _greedy_swapped(self, budget_bytes: int, regions: Sequence["_Region"] = (), host_staged: bool = False) -> Partition:
        """The cut when the values between pieces wait on the HOST: a piece holds on the device its
        weights, every input it reads that an earlier piece (or the caller) produced - uploaded when it
        starts, held to its end - and the tensors it produces while they live (their in-op figure: an
        op's inputs not yet freed beside its outputs). Everything else is parked
        (`LayerStreamingStrategy._run_pieces`, the same rule). A piece grows while that sum fits;
        one op that cannot fit alone is refused by name. SwapAdvisor's swap plan, decided before the
        run from the dataflow graph (Huang et al., ASPLOS 2020), at the granularity of a piece.
        `host_staged`: an op that cannot fit alone starts a chain read from the host in slices (`_staged_from_host`)."""
        n = len(self.order)
        segments: List[Segment] = []
        peak_resident = peak_live = total = 0
        starts = {r.first: r for r in regions}
        staged: List[Dict[str, Any]] = []
        s = 0
        while s < n:
            chain = self._region_parked(starts[s], budget_bytes) if s in starts else None
            names, wbytes, in_bytes, act_bytes, run_peak, e = set(), 0, 0, 0, 0, -1
            for i, (op_names, op_w, op_in, op_peak, op_act) in (() if chain is not None else enumerate(self._parked_walk(s), s)):
                if i in starts and i > s:
                    break                      # a stretch starts: the plain piece ends before it
                need = op_w + op_in + op_peak
                if need > budget_bytes:
                    if i == s and host_staged:
                        chain = self._staged_from_host(s, budget_bytes)
                        break
                    if i == s:
                        return _refused_swapped(f"op {self.order[i]!r} holds {need / _MB:.1f} MB on its own with the values "
                                                f"between pieces parked (weights {op_w / _MB:.1f}, the inputs it reads "
                                                f"{op_in / _MB:.1f}, its live set {op_peak / _MB:.1f}), over the "
                                                f"{budget_bytes / _MB:.1f} MB budget")
                    break
                names, wbytes, in_bytes, run_peak, act_bytes, e = op_names, op_w, op_in, op_peak, op_act, i
            if chain is not None and chain.refusal is not None:
                return chain
            if chain is not None:
                segments.append(replace(chain.segments[0], index=len(segments)))
                staged += chain.host_staged
                total += chain.total_weight_bytes
                peak_resident = max(peak_resident, chain.peak_resident_bytes)
                peak_live = max(peak_live, chain.peak_live_bytes)
                s += segments[-1].op_count
                continue
            segments.append(Segment(index=len(segments), first_op=self.order[s], last_op=self.order[e],
                                    op_count=e - s + 1, weight_names=names, weight_bytes=wbytes,
                                    live_bytes_at_exit=act_bytes))
            total += wbytes
            peak_resident = max(peak_resident, wbytes + in_bytes + run_peak)
            peak_live = max(peak_live, in_bytes + run_peak)
            s = e + 1
        return self._handed_back(Partition(
            segments=segments, total_weight_bytes=total, peak_resident_bytes=peak_resident, peak_live_bytes=peak_live,
            swapped=True, sizes=self._sizes, host_staged=staged), budget_bytes)

    def _handed_back(self, part: Partition, budget_bytes: int) -> Partition:
        """`part` with what its values take on the host, and with the values the component returns counted together on
        the card, where they all are once its last chain is done; refused when those are over the budget."""
        owed = self._owed_from_host(part.host_staged)
        if owed > budget_bytes:
            return _refused_swapped(f"the values the component returns hold {owed / _MB:.1f} MB together, over the "
                                    f"{budget_bytes / _MB:.1f} MB budget")
        part.peak_resident_bytes, part.peak_live_bytes = max(part.peak_resident_bytes, owed), max(part.peak_live_bytes, owed)
        if self._host_staged_ok:
            parked, *moved = self._host_traffic(part.segments, part.host_staged)
            part.peak_host_parked_bytes, part.swapped_moved_bytes = parked, tuple(moved)
        return part

    def _region_parked(self, region: "_Region", budget_bytes: int) -> Partition:
        """A stretch run in slices, one segment priced parked (`_region_peak`: the buffers it reads, its outputs, its
        accumulators and its worst pass); refused by its ops when it is over the budget."""
        rw = sum(self._bytes_for(m) for m in region.weight_names)
        if rw + region.peak_bytes > budget_bytes:
            return _refused_swapped(f"the stretch {region.first_op!r}..{region.last_op!r} holds "
                                    f"{(rw + region.peak_bytes) / _MB:.1f} MB in slices of {region.slice} "
                                    f"with the values between pieces parked, over the {budget_bytes / _MB:.1f} MB budget")
        return Partition(
            segments=[Segment(index=0, first_op=region.first_op, last_op=region.last_op,
                              op_count=region.last - region.first + 1, weight_names=set(region.weight_names),
                              weight_bytes=rw, live_bytes_at_exit=0)],
            total_weight_bytes=rw, peak_resident_bytes=rw + region.peak_bytes, peak_live_bytes=region.peak_bytes,
            swapped=True)

    def _staged_from_host(self, s: int, budget_bytes: int) -> Partition:
        """The chain of ops from op `s` that runs in slices read from the host and written back there, one segment: the
        longest one whose weights and worst slice fit the budget (`plan_host_staged_stretch`). It stops before an op an
        interceptor runs in the graph's place, whose state one slice would not see. Refused by the op's name."""
        # the planner reads this module's segment graphs: imported when asked
        from neurobrix.pytorch.core.module.operation_split_host import HostStagedRefusal, plan_host_staged_stretch
        n = len(self.order)
        ours = next((i for i in range(s, n) if self._intercepted(self.order[i])), n)
        if ours == s:
            return _refused_swapped(f"op {self.order[s]!r} is run by the component's cache or state, which reads its "
                                    f"inputs whole, over the {budget_bytes / _MB:.1f} MB budget")
        shapes, widths = self._extents_and_widths()
        room, spec = budget_bytes, None
        while spec is None:
            spec = plan_host_staged_stretch(
                self._dag, s, ours - 1, shapes, widths,
                lambda uid: sum(self._bytes_for(m) for m in self._op_weight_names(uid)), room,
                protected=sorted(self.protected), beside={u: self._held_beside(u) for u in self.order[s:ours]},
                casts=self._casts)
            if isinstance(spec, HostStagedRefusal):
                return _refused_swapped(spec.message())
            over = self._over_a_refused_chain(s, self.order.index(spec.last_op, s), spec.peak_device_bytes)
            held = spec.weight_bytes + spec.peak_device_bytes
            if over is not None and (over < 0 or held + over > budget_bytes):
                room, spec = min(held - 1, budget_bytes - max(over, 0)), None
        last = self.order.index(spec.last_op, s)
        names = set().union(*(self._op_weight_names(uid) for uid in self.order[s:last + 1]))
        return Partition(
            segments=[Segment(index=0, first_op=spec.first_op, last_op=spec.last_op, op_count=last - s + 1,
                              weight_names=names, weight_bytes=spec.weight_bytes)],
            total_weight_bytes=spec.weight_bytes, peak_resident_bytes=spec.weight_bytes + spec.peak_device_bytes,
            peak_live_bytes=spec.peak_device_bytes, swapped=True, host_staged=[spec.to_dict()])

    def _over_a_refused_chain(self, first: int, last: int, peak: int) -> Optional[int]:
        """What a chain over ops `first`..`last` holds beside its price, as the chains of these ops that ran out of
        device memory at this request held over theirs; -1 where its worst slice, `peak` bytes, is priced no smaller
        than one this card refused (a smaller card's measure forbids no slice); None where none of its ops ran in such
        a chain."""
        ran = [(priced, over) for f, l, priced, over in self._refused_chains if f <= last and first <= l]
        if not ran:
            return None
        refused = [priced for priced, _over in ran if priced is not None]
        return -1 if refused and peak >= min(refused) else max(0, *(over for _priced, over in ran))

    def _intercepted(self, uid: str) -> bool:
        return uid in self._intercepted_op_uids or (self.ops.get(uid) or {}).get("op_type") in self._intercepted_op_types

    def _extents_and_widths(self) -> Tuple[Dict[str, Sequence[int]], Dict[str, int]]:
        """Every tensor's extents and bytes per element at the request priced; a stored one at what its weight holds on
        the device."""
        if getattr(self, "_extents_memo", None) is None:
            shapes = {tid: tuple(int(n) for n in self._shape(tid)) for tid in self.tensors}
            widths: Dict[str, int] = {}
            for tid, t in self.tensors.items():
                count = max(1, math.prod(shapes[tid]))
                held = self._bytes_for(t.get("weight_name") or tid) if t.get("is_parameter") else 0
                widths[tid] = int(self._widths.get(tid) or (held or self._activation_bytes(tid, t)) // count)
            self._extents_memo = shapes, widths
        return self._extents_memo

    def _owed_from_host(self, staged: Sequence[Dict[str, Any]]) -> int:
        """The bytes the device holds once the component returned, where a chain wrote one of the values it returns on the
        host: it comes back whole (`layer_streaming._declared_outputs`), beside the others. 0 where none did."""
        returned = set(self._dag.get("output_tensor_ids") or ())
        back = returned & {t for spec in staged for t in spec["host_output_tids"]}
        if not back:
            return 0
        _, _, size, root = self._value_intervals()
        return (sum(self._activation_bytes(t, self.tensors[t]) for t in back)
                + sum(size.get(t, 0) for t in {root.get(t, t) for t in returned - back}))

    def _host_traffic(self, segments: Sequence[Segment], staged: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
        """(the most the host holds at once of the values parked between pieces, the bytes that go to the device between
        pieces, those that come back), as the strategy places them (`layer_streaming._place_values`): a piece brings what
        it reads and parks every other value still read, a component's output staying where it was made; no copy stays on
        the host, so a value read then parked crosses twice. A chain staged from the host reads its sliced inputs there
        and writes its outputs there, whose own crossings its spec counts."""
        prod, last, size, root = self._value_intervals()
        outputs = {root.get(t, t) for t in self._dag.get("output_tensor_ids") or []}
        chains = {spec["first_op"]: spec for spec in staged}
        # each value a chain writes is a buffer of its own on the host, a view beside its source too
        apart: Dict[str, int] = {}
        for spec in staged:
            for t in spec["host_output_tids"]:
                apart[root.get(t, t)] = apart.get(root.get(t, t), 0) + self._activation_bytes(t, self.tensors[t])
        apart = {t: max(0, n - size[t]) for t, n in apart.items()}
        peak = up = down = first = 0
        on_card: Set[str] = set()
        for seg in segments:
            after, spec = first + seg.op_count, chains.get(seg.first_op)
            sliced = {root.get(t, t) for t in (spec["sliced_input_tids"] if spec else ())}
            waiting = {t for t, at in prod.items() if at < first and (last.get(t, -1) >= first or t in outputs)}
            whole = waiting & {root.get(t, t) for uid in self.order[first:after] for t in
                               (*((self.ops.get(uid) or {}).get("input_tensor_ids") or ()), *self._lengths.get(uid, ()))} - sliced
            parked = (on_card & waiting) - whole - (outputs - sliced)
            peak = max(peak, sum(size[t] for t in waiting - whole) + sum(apart.get(t, 0) for t in waiting)
                       + (spec["out_host_bytes"] if spec else 0))
            up, down = up + sum(size[t] for t in whole - on_card), down + sum(size[t] for t in parked)
            on_card = whole | ((on_card & waiting) - parked) | (set() if spec else {t for t, at in prod.items() if first <= at < after})
            first = after
        return peak, up, down

    def _greedy_on(self, curve: List[int], budget_bytes: int,
                   regions: Sequence["_Region"] = (), reserve: Optional[int] = None,
                   peaks: Optional[List[int]] = None, depth: int = 1) -> Partition:
        """Greedy left-to-right: extend while the segment's weights fit.

        Greedy is right here because the order is fixed - the engine replays
        it - so the only freedom is where to cut, and taking as much as fits
        before each cut minimises the number of loads. It is not an
        optimisation problem with a better answer hiding in it.

        `regions`: stretches run in slices (`_chunk_regions`). Each is one piece of its own - cut
        before its first op and after its last - and `reserve` is the activations' peak with them
        sliced (`_effective_curve`).

        `curve` is what each cut carries (`live_activation_curve`, a piece's `live_bytes_at_exit`);
        `peaks` what each op holds while it runs (`op_peak_curve`), the activations every piece
        reserves. None: `curve` stands for both (a caller with no op inside its ops' live sets).

        `depth`: how many pieces the device holds at once (`prefetch_depth`): each piece's weights get `1 / depth` of
        what the activations leave, so any `depth` consecutive pieces fit beside them (`window_peak`).
        """
        peaks = curve if peaks is None else peaks
        peak_live = max(peaks) if peaks else 0
        if reserve is not None:
            peak_live = max(peak_live, reserve)
        starts = {r.first: r for r in regions}

        # The weights get the budget MINUS what the activations will hold.
        # Sizing segments against the whole budget and then adding the
        # activations on top announced a peak ABOVE the budget - 521.5 MB
        # against 500, 9042.5 against 9000, measured on the first version of
        # this method. The number this returns is the number the strategy
        # promises, so it has to be the one that is actually held.
        weight_budget = (budget_bytes - peak_live) // depth
        if weight_budget <= 0:
            return Partition(
                segments=[], total_weight_bytes=0, peak_resident_bytes=0,
                peak_live_bytes=peak_live,
                refusal=(
                    f"activations alone peak at "
                    f"{peak_live / (1024*1024):.1f} MB, at or over the "
                    f"{budget_bytes / (1024*1024):.1f} MB budget. Cutting "
                    f"between ops cannot help: no weight has been loaded "
                    f"yet at that peak. This needs a smaller batch or "
                    f"context, which is the caller's to choose."))

        segments: List[Segment] = []
        cur_names: Set[str] = set()
        cur_bytes = 0
        cur_first: Optional[str] = None
        cur_ops = 0
        total = 0

        def close(last_index: int) -> None:
            nonlocal cur_names, cur_bytes, cur_first, cur_ops, total
            segments.append(Segment(
                index=len(segments), first_op=cur_first,
                last_op=self.order[last_index], op_count=cur_ops,
                weight_names=set(cur_names), weight_bytes=cur_bytes,
                live_bytes_at_exit=curve[last_index]))
            total += cur_bytes
            cur_names, cur_bytes, cur_first, cur_ops = set(), 0, None, 0

        i = 0
        while i < len(self.order):
            op_uid = self.order[i]
            region = starts.get(i)
            if region is not None:
                # A sliced stretch is ONE piece: every pass re-reads its weights.
                if cur_first is not None:
                    close(i - 1)
                names = region.weight_names
                add = sum(self._bytes_for(n) for n in names)
                if add > weight_budget:
                    return Partition(
                        segments=[], total_weight_bytes=0, peak_resident_bytes=0,
                        peak_live_bytes=peak_live,
                        refusal=(
                            f"the stretch {region.first_op!r}..{region.last_op!r} run in slices of "
                            f"{region.symbol} reads {add / (1024*1024):.1f} MB of weights, over the "
                            f"{weight_budget / (1024*1024):.1f} MB left once activations are reserved "
                            f"({peak_live / (1024*1024):.1f} MB of a "
                            f"{budget_bytes / (1024*1024):.1f} MB budget)"))
                cur_first, cur_names, cur_bytes = op_uid, set(names), add
                cur_ops = region.last - region.first + 1
                close(region.last)
                i = region.last + 1
                continue

            names = self._op_weight_names(op_uid)
            new = {n for n in names if n not in cur_names}
            add = sum(self._bytes_for(n) for n in new)

            if add > weight_budget:
                one = sum(self._bytes_for(n) for n in names)
                return Partition(
                    segments=[], total_weight_bytes=0,
                    peak_resident_bytes=0, peak_live_bytes=peak_live,
                    refusal=(
                        f"op {op_uid!r} reads {one / (1024*1024):.1f} MB of "
                        f"weights on its own, over the "
                        f"{weight_budget / (1024*1024):.1f} MB left for "
                        f"weights once activations are reserved "
                        f"({peak_live / (1024*1024):.1f} MB of a "
                        f"{budget_bytes / (1024*1024):.1f} MB budget). "
                        f"A cut cannot "
                        f"run half an op, so no partition of this graph "
                        f"fits. Serving it needs the op's own weights "
                        f"sharded, which is a different rung."))

            if cur_first is not None and cur_bytes + add > weight_budget:
                close(i - 1)
                new, add = names, sum(self._bytes_for(n) for n in names)

            if cur_first is None:
                cur_first = op_uid
            cur_names |= new
            cur_bytes += add
            cur_ops += 1
            i += 1

        if cur_first is not None:
            close(len(self.order) - 1)

        # What is resident at the worst moment: the window's segments' weights plus
        # the activations alive while one runs. This is the number the
        # strategy ANNOUNCES, and it is the number it holds.
        peak_resident = window_peak(segments, depth) + peak_live

        return Partition(segments=segments, total_weight_bytes=total,
                         peak_resident_bytes=peak_resident,
                         peak_live_bytes=peak_live, prefetch_depth=depth, sizes=self._sizes)

    # -- stretches run in slices of a token axis --------------------------

    def _stitched(self, ax, plan) -> Set[str]:
        """The outputs of `plan` a run with `host_outputs` assembles on the host (`chunked_region.stitched_outputs`)."""
        from neurobrix.pytorch.prism.chunked_region import stitched_outputs
        return stitched_outputs(plan, self.ops, ax.graph_outputs)

    def _host_moved_bytes(self, plan, reads: bool = True) -> int:
        """What a stretch whose inputs wait on the host moves through host memory at the request: the inputs it reads in
        slices, cut from their host tensors (`ChunkedPiece._run_pass` take_slice), and its outputs assembled whole
        (put_slice) - the term the slicing adds to such a stretch's time (Apple silicon's diagnosis 4b, 2026-10-28: 2.4-2.9 s of
        cuts and 0.5-1.3 s of assembly per host-read stretch of mochi's VAE, against 0.1 s on the device). `reads`: False for a stretch
        that takes its inputs whole on the device and only assembles its outputs on the host."""
        from neurobrix.pytorch.prism.chunked_region import sliced_reads
        return int(sum(self._bytes_at(t, self._symbol_map) for t in (sliced_reads(plan, self.ops) if reads else ()))
                   + sum(self._bytes_at(t, self._symbol_map) for t in plan.outputs if t in self.tensors))

    def _bytes_at(self, tid: str, symbol_map: Dict[str, int]) -> int:
        """One activation's bytes at `symbol_map` (the request's, or a slice's)."""
        t = self.tensors.get(tid) or {}
        shape = self._resolver._resolve_shape(t, symbol_map)
        if tid in self._widths:
            numel = 1
            for d in shape:
                numel *= int(d)
            return numel * int(self._widths[tid])
        return self._resolver._compute_size(shape, t)

    def _axis(self, sym: str, unit: int = 1):
        from neurobrix.pytorch.prism.chunked_region import TokenAxis
        if (sym, unit) not in self._axes:
            self._axes[(sym, unit)] = TokenAxis(
                self._dag, sym, unit,
                intercepted_op_types=self._intercepted_op_types,
                intercepted_op_uids=self._intercepted_op_uids,
            )
        return self._axes[(sym, unit)]

    def _op_symbols(self) -> Dict[str, Any]:
        if self._op_syms is None:
            self._op_syms = op_symbols(self._dag)
        return self._op_syms

    def _op_weight_bytes(self, i: int) -> int:
        return sum(self._bytes_for(n) for n in self._op_weight_names(self.order[i]))

    def _weights_floor(self, regions: Sequence["_Region"]) -> int:
        """The most weight one piece must hold: one op's outside every stretch, or one stretch's."""
        inside: Set[int] = set()
        for r in regions:
            inside.update(range(r.first, r.last + 1))
        one_op = max((self._op_weight_bytes(i) for i in range(len(self.order)) if i not in inside),
                     default=0)
        return max([one_op] + [sum(self._bytes_for(n) for n in r.weight_names) for r in regions])

    def _parked_op_curve(self) -> List[int]:
        """What each op holds when the values between pieces wait on the host and it is a piece of its own: the
        buffers it reads (each view's root once) and the outputs it makes - the least any parked cut can give it."""
        if getattr(self, "_parked_curve_memo", None) is None:
            prod, last, size, root = self._value_intervals()
            out: List[int] = []
            for i, uid in enumerate(self.order):
                op = self.ops.get(uid) or {}
                reads = {root.get(t, t) for t in op.get("input_tensor_ids") or [] if root.get(t, t) in size}
                outs = {t for t in op.get("output_tensor_ids") or [] if t in size}
                out.append(sum(size[t] for t in reads | outs) + self._held_beside(uid))
            self._parked_curve_memo = out
        return list(self._parked_curve_memo)

    def _effective_curve(self, regions: Sequence["_Region"]) -> Tuple[List[int], int]:
        """What each op holds while it runs (`op_peak_curve`) with these stretches sliced, and the
        peak to reserve. Inside a stretch the live set is its sliced peak (`_Region.peak_bytes`);
        outside, the op's own figure - the stretch hands out exactly the tensors the whole ops
        would. Values parked on the host (`swap_values` with `token_split`): the op's figure as a piece of its
        own (`_parked_op_curve`)."""
        eff = list(self._parked_op_curve() if (self._swap and self._token_split) else self.op_peak_curve())
        reserve = 0
        for r in regions:
            for i in range(r.first, r.last + 1):
                eff[i] = r.peak_bytes
            reserve = max(reserve, r.peak_bytes)
        return eff, max([reserve] + eff) if eff else reserve

    def _pass_peak(self, cp, sym: str, c: int, chunked: bool, unit: int = 1) -> int:
        """The live activations of one pass at slice `c` (in units of `unit` of the symbol): its own curve
        (its ops alone, its targets kept) plus the contiguous slices of the stretch's inputs it is fed."""
        from neurobrix.pytorch.prism.chunked_region import pass_graph
        key = (tuple(cp.ops), sym, unit, c if chunked else 0)
        if key not in self._pass_peak_memo:
            sm = dict(self._symbol_map)
            if chunked:
                sm[sym] = c * unit
            sub = LayerPartitioner(pass_graph(self._dag, cp), {}, symbol_map=sm,
                                   compute_dtype_bytes=self._compute_dtype_bytes, widths=self._widths)
            peaks = sub.op_peak_curve()
            self._pass_peak_memo[key] = max(peaks) if peaks else 0
        return self._pass_peak_memo[key]

    def _accumulator_bytes(self, tid: str, symbol_map: Dict[str, int]) -> int:
        """What summing a contraction's slices holds at once (`chunked_region.accumulate`): the
        running sum and the sum that replaces it, in the accumulator the engines' DtypeEngine
        names (`torch_dtypes.contraction_accumulator_bytes`, the width form of
        `contraction_accumulator_dtype`), plus the partial cast to it when the op stores
        narrower. The store once summed (`chunked_region.store`) is no wider than one of them."""
        store = self._bytes_at(tid, symbol_map)
        numel = 1
        for d in self._resolver._resolve_shape(self.tensors.get(tid) or {}, symbol_map):
            numel *= int(d)
        if numel == 0:
            return 0
        width = store // numel
        acc = _dtypes().contraction_accumulator_bytes(width)
        return numel * (2 * acc + (acc if acc != width else 0))

    def _region_peak(self, ax, plan, c: int, host: bool = False, host_out: bool = False) -> int:
        """What a stretch run in slices of `c` holds at its worst: everything live before it (held
        until its last pass), its outputs assembled whole, each contraction's accumulator and the
        sum that replaces it (`_accumulator_bytes`, its store included), and the worst pass - its
        slice's activations plus the slices of the inputs it reads that carry the axis (a
        contiguous copy each, a broadcast's too). `host_out`: its sliced outputs are assembled on the host
        (`chunked_region.stitched_outputs`), and only their slice, inside the pass, is on the device."""
        sm = self._symbol_map
        if self._swap and self._token_split:
            # the values between pieces wait on the host: before it, the stretch holds the buffers it READS, brought
            # whole to the device (each view's root once), never what else is live (`LayerStreamingStrategy._run_pieces`)
            # - and of those, an input read only in slices stays on the host, its slices uploaded pass by pass
            # (`chunked_region.sliced_reads`; counted in `fed` below)
            from neurobrix.pytorch.prism.chunked_region import sliced_reads
            _prod, _last, size, root = self._value_intervals()
            on_host = sliced_reads(plan, self.ops) if host else set()
            before = sum(size.get(r, 0) for r in {root.get(t, t) for t in plan.inputs if t not in on_host})
        else:
            curve = self.live_activation_curve()
            before = curve[plan.first - 1] if plan.first > 0 else 0
        off = self._stitched(ax, plan) if host_out else set()
        outs = sum(self._bytes_at(t, sm) for t in plan.outputs if t not in plan.contractions and t not in off)
        acc = sum(self._accumulator_bytes(t, sm) for t in plan.contractions)
        # a stretch with a halo runs each slice widened by its margin on both sides (`RegionPlan.margin`, clipped at
        # the axis' ends): what a slice of c holds is what c + 2 * margin holds
        total = sm.get(plan.symbol)
        total = None if total is None else int(total) // plan.unit
        c = c + 2 * plan.margin if total is None else min(int(total), c + 2 * plan.margin)
        sliced = dict(sm)
        sliced[plan.symbol] = c * plan.unit
        worst = 0
        for cp in plan.passes:
            fed = 0
            if cp.chunked:
                reads = set()
                inside = set()
                for uid in cp.ops:
                    op = self.ops.get(uid) or {}
                    reads.update(t for t in op.get("input_tensor_ids") or [] if t not in inside)
                    inside.update(op.get("output_tensor_ids") or [])
                # and the carriers of the stretch's symbols, sliced into every pass beside them
                reads.update(t for t in plan.layouts if t not in plan.outputs)
                for t in reads:
                    if t in plan.layouts and t not in plan.outputs:
                        fed += self._bytes_at(t, sliced)
            worst = max(worst, self._pass_peak(cp, plan.symbol, c, cp.chunked, plan.unit) + fed)
        over = max((o for first, last, o in self._refuted if first <= plan.last and plan.first <= last), default=0)
        return before + outs + acc + worst + over

    def _chunk_regions(self, budget_bytes: int) -> Tuple[Optional[List["_Region"]], str]:
        """The stretches to run in slices of a token axis so the cut between ops fits, or (None,
        why not). Activations first: the curve's hottest op not yet in a stretch is enclosed in
        one (`_new_region`), a stretch over the target is sliced finer, until every op's live set
        leaves room for the most weight one piece must hold."""
        from neurobrix.pytorch.prism.chunked_region import token_symbols
        syms = token_symbols(self._dag, self._symbol_map)
        if not syms:
            return None, "no symbol of this graph is bound from a dimension of one of its inputs"
        regions: List[_Region] = []
        while True:
            eff, _ = self._effective_curve(regions)
            target = budget_bytes - self._weights_floor(regions)
            h = max(range(len(eff)), key=lambda i: eff[i]) if eff else 0
            if not eff or eff[h] <= target:
                if not regions:
                    return None, "the activations are not what binds"
                return regions, ""
            owner = next((r for r in regions if r.first <= h <= r.last), None)
            if owner is not None:
                why = self._slice_finer(owner, target)
                if why:
                    return None, why
                continue
            best: Optional[_Region] = None
            whys: List[str] = []
            from neurobrix.pytorch.prism.chunked_region import axis_units
            # every token symbol, and each in the unit its graph divides it by (a window's rows)
            units_memo = self.__dict__.setdefault("_axis_units_memo", {})
            for sy in syms:
                if sy not in units_memo:
                    units_memo[sy] = axis_units(self._dag, sy)
            # the neighbours as walls first; enclosing one only where no stretch fits without it (`_new_region`): the
            # cut that changes the least, as every rung of the ladder is tried after the cheaper ones
            # and a stretch's inputs whole on the device before the host holds them (`_fit_slice`)
            # and its outputs assembled on the device before the host assembles them (`_out_ok`), the last stage
            for out, absorb, host_ok in ((o, a, h_) for o in (False, True) for a in (False, True) for h_ in (False, True)):
                if (absorb or host_ok) and not self._beyond or out and not self._out_ok:
                    continue
                if host_ok and not (self._swap and self._token_split):
                    continue
                for sym, unit in [(sy, u) for sy in syms for u in [1] + units_memo[sy]]:
                    ax = self._axis(sym, unit)
                    if not ax.fits_units(self._symbol_map):
                        if not absorb:
                            whys.append(f"{sym} in units of {unit}: the request is not a whole number of the units "
                                        f"{ax.units} its graph divides its symbols by")
                        continue
                    got, why = self._new_region(ax, h, eff, target, regions, absorb=absorb, host_ok=host_ok,
                                                host_out=out)
                    if got is None:
                        whys.append(f"{sym}{'' if unit == 1 else f' in units of {unit}'}"
                                    f"{', its neighbours enclosed' if absorb else ''}"
                                    f"{', its slice-only inputs on the host' if host_ok else ''}"
                                    f"{', its outputs assembled on the host' if out else ''}: {why}")
                    elif best is None or (got.count, got.peak_bytes) < (best.count, best.peak_bytes):
                        best = got
                if best is not None:
                    break
            if best is None:
                return None, (f"{self.order[h]!r} holds {eff[h] / _MB:.1f} MB of activations "
                              f"against {target / _MB:.1f} MB - " + "; ".join(whys))
            # a neighbour the new stretch contains whole is absorbed (`_new_region`): its ops run in the new one's slices
            regions[:] = [r for r in regions if not (best.first <= r.first and r.last <= best.last)]
            regions.append(best)
            regions.sort(key=lambda r: r.first)

    def _slice_finer(self, owner: "_Region", target: int) -> str:
        """`owner` run in finer slices so that it fits `target`, or why no slice does: its outputs whole on the device
        first and, where they leave no slice, assembled on the host, from the widest slice again."""
        ax, plan, upper = owner.axis, owner.plan, owner.slice - 1
        c, host = self._fit_slice(ax, plan, target, upper, owner.host_reads,
                                  host_only=None if self._beyond else False, host_out=owner.host_outputs)
        out = owner.host_outputs
        if c is None and self._out_ok and not out and self._stitched(ax, plan):
            upper, out = int(self._symbol_map[owner.symbol]) // plan.unit - 1, True
            c, host = self._fit_slice(ax, plan, target, upper, owner.host_reads, host_out=True)
        if c is None:
            where = f"the stretch {owner.first_op!r}..{owner.last_op!r}"
            if self._finest(ax, plan) < 1:
                return f"{where} {_RAN_OUT} {owner.symbol}"
            return (f"{where} peaks at {self._region_peak(ax, plan, 1) / _MB:.1f} MB in slices of one {owner.symbol}, "
                    f"over the {target / _MB:.1f} MB its activations may hold")
        self._size(owner, c, host, out)
        return ""

    def _size(self, region: "_Region", c: int, host: bool, out: bool) -> None:
        """`region` run in slices of `c`, its slice-only inputs (`host`) and its outputs (`out`) on the host or not."""
        region.host_reads, region.host_outputs = host, out
        region.set_slice(c, self._region_peak(region.axis, region.plan, c, host, out), self._symbol_map)
        region.host_moved_bytes = self._host_moved_bytes(region.plan, host) if host or out else 0

    def _fit_slice(self, ax, plan, target: int, upper: int, host_first: bool = False,
                   host_only: Optional[bool] = None, host_out: bool = False) -> Tuple[Optional[int], bool]:
        """(the largest slice that fits, whether its slice-only inputs stay on the host). With the values between pieces
        parked, a stretch's inputs read only in slices may stay on the host, each pass uploading its slice - taken only
        where no slice fits with them whole on the device: the host copy and the uploads cost time a stretch that fits
        does not need (HAT-S at 2048 px on 16 GB ran 1.7x slower with every stretch reading from the host, 2026-10-22)."""
        if host_only is not None:      # the region search's stage asks one way only
            if host_only:
                return ((self._largest_slice(ax, plan, target, upper, True, host_out), True)
                        if self._swap and self._token_split else (None, False))
            return self._largest_slice(ax, plan, target, upper, False, host_out), False
        if not host_first:
            c = self._largest_slice(ax, plan, target, upper, False, host_out)
            if c is not None or not (self._swap and self._token_split):
                return c, False
        if self._swap and self._token_split:
            return self._largest_slice(ax, plan, target, upper, True, host_out), True
        return None, False

    def _finest(self, ax, plan) -> int:
        """The largest slice of `plan` strictly finer than every one that ran out of device memory where it runs
        (`_refused_rows`); 0: one ran out in slices of one. Without a measure, the whole axis."""
        total = int(self._symbol_map[plan.symbol]) // plan.unit
        return min((rows // plan.unit for first, last, sym, rows in self._refused_rows
                    if sym == plan.symbol and first <= plan.last and plan.first <= last), default=total)

    def _largest_slice(self, ax, plan, target: int, upper: int, host: bool = False, host_out: bool = False) -> Optional[int]:
        """The largest slice in [1, upper] whose stretch peak is at most `target`, or None - finer than every slice the
        card refused there (`_finest`), whatever its price: a price under the measure is what it ran out at."""
        upper = min(upper, self._finest(ax, plan))
        if upper < 1 or self._region_peak(ax, plan, 1, host, host_out) > target:
            return None
        lo, hi = 1, upper
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._region_peak(ax, plan, mid, host, host_out) <= target:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _new_region(self, ax, h: int, eff: List[int], target: int, regions: Sequence["_Region"],
                    absorb: bool = True, host_ok: bool = True, host_out: bool = False) -> Tuple[Optional["_Region"], str]:
        """A stretch around op `h` run in slices of `ax.sym`: the ops over the target around it
        (none may mix the axis), widened to the seams where the least is live - before its first op
        and after its last - among the ops that do not mix the axis either."""
        from neurobrix.pytorch.prism.chunked_region import MIX, NORM, plan_region, region_carriers
        if ax.verdicts[h].kind == MIX:
            return None, f"{self.order[h]} mixes the axis ({ax.verdicts[h].reason})"
        # An existing stretch on THIS axis is no wall: a seam may enclose it whole, and the two run as one, in one
        # slicing - what passed between them never exists whole (HAT-L at 2048 px on 16 GB: the stretch making the
        # overlapping-window cross attention's unfolded K and V stopped at the attention's own stretch, and handed
        # them out whole, 15 840 MB, 2026-10-22). A seam inside one is refused (below); another axis' stretch is a wall.
        taken: Set[int] = set()
        for r in regions:
            if not absorb or r.axis.sym != ax.sym or r.axis.unit != ax.unit:
                taken.update(range(r.first, r.last + 1))

        def free(i: int) -> bool:
            return 0 <= i < len(self.order) and i not in taken and ax.verdicts[i].kind != MIX

        # A group norm over the axis (`NORM`) runs on slices only as the stretch's FIRST op, its input read whole from
        # outside: growing backward a stretch takes one and stops there; growing forward it stops before one.
        def back(i: int, at: int) -> bool:
            return free(i) and ax.verdicts[at].kind != NORM

        def fwd(i: int) -> bool:
            return free(i) and ax.verdicts[i].kind != NORM

        def cuts_one(L: int, R: int) -> bool:
            return any((r.first < L <= r.last) or (r.first <= R < r.last) for r in regions)

        lo = hi = h
        while back(lo - 1, lo) and eff[lo - 1] > target:
            lo -= 1
        while fwd(hi + 1) and eff[hi + 1] > target:
            hi += 1
        span_lo, span_hi = lo, hi
        while back(span_lo - 1, span_lo):
            span_lo -= 1
        while fwd(span_hi + 1):
            span_hi += 1
        curve = self.live_activation_curve()

        def before(i: int) -> int:
            return curve[i - 1] if i > 0 else 0

        # A seam farther from the hot ops is worth taking only where less is live there than at
        # every seam nearer them: it adds ops (their weights, and recomputation in later passes)
        # for nothing otherwise. The record lows walking outward, under the target.
        def record_lows(seq: Sequence[int], value: Callable[[int], int]) -> List[int]:
            out: List[int] = []
            low: Optional[int] = None
            for i in seq:
                v = value(i)
                if v <= target and (low is None or v < low):
                    out.append(i)
                    low = v
            return out

        if self._swap and self._token_split:
            # Parked on the host, a seam carries only what crosses it: the buffers produced before the stretch that it
            # reads (brought whole to the device) and the outputs read after it (assembled whole). Both are read from the
            # value intervals without planning the stretch; the three seams each side that let the least cross are
            # planned (`plan_region`, priced by `_region_peak`), nearest first among equals.
            prod_, last_, size_, root_ = self._value_intervals()

            def cross_in(L: int) -> int:
                seen = set()
                for i in range(L, hi + 1):
                    for t in (self.ops.get(self.order[i]) or {}).get("input_tensor_ids") or []:
                        r = root_.get(t, t)
                        if r in size_ and prod_.get(r, -1) < L:
                            seen.add(r)
                return sum(size_[r] for r in seen)

            def cross_out(R: int) -> int:
                seen = set()
                for i in range(lo, R + 1):
                    for t in (self.ops.get(self.order[i]) or {}).get("output_tensor_ids") or []:
                        if t in size_ and last_.get(t, -1) > R:
                            seen.add(t)
                # an output crossing out is ASSEMBLED whole by the stitch: a broadcast view's full extent, not its 0
                return sum(self._activation_bytes(t, self.tensors[t]) for t in seen)
            ends_l = [r.first for r in regions if span_lo <= r.first <= lo]
            ends_r = [r.last for r in regions if hi <= r.last <= span_hi]
            cin = {L: cross_in(L) for L in list(range(lo, max(span_lo, lo - 64) - 1, -1)) + ends_l}
            cout = {R: cross_out(R) for R in list(range(hi, min(span_hi, hi + 64) + 1)) + ends_r}
            lefts = sorted(cin, key=lambda L: (cin[L], lo - L))[:3]
            rights = sorted(cout, key=lambda R: (cout[R], R - hi))[:3]
            pairs = sorted(((L, R) for L in lefts for R in rights), key=lambda p: (cin[p[0]] + cout[p[1]], p[1] - p[0]))
        else:
            lefts = record_lows(range(lo, span_lo - 1, -1), before)
            rights = record_lows(range(hi, span_hi + 1), lambda i: curve[i])
            pairs = sorted(((L, R) for L in lefts for R in rights),
                           key=lambda p: (max(before(p[0]), curve[p[1]]), before(p[0]) + curve[p[1]],
                                          p[1] - p[0]))
        total = int(self._symbol_map[ax.sym]) // ax.unit
        why = f"no seam around {self.order[h]} leaves the stretch under {target / _MB:.1f} MB"
        for L, R in pairs:
            if cuts_one(L, R):
                continue
            plan, no = plan_region(ax, L, R, protected=self.protected,
                                   carriers=region_carriers(self._dag, self.order[L:R + 1],
                                                            self._op_symbols()))
            if plan is None:
                why = no
                continue
            reg, why = self._sized_region(ax, plan, L, R, target, total - 1, host_ok, host_out)
            if reg is not None:
                return reg, ""
        return None, why

    def _sized_region(self, ax, plan, L: int, R: int, target: int, upper: int, host_ok: bool,
                      host_out: bool) -> Tuple[Optional["_Region"], str]:
        """The stretch L..R `plan` runs in slices of at most `upper`, in the largest that fits `target`, or why none."""
        where = f"{self.order[L]}..{self.order[R]}"
        if host_out and not self._stitched(ax, plan):
            return None, f"{where} makes no output its slices can assemble on the host"
        c, host = self._fit_slice(ax, plan, target, upper, host_only=host_ok, host_out=host_out)
        if c is None and self._finest(ax, plan) < 1:
            return None, f"{where} {_RAN_OUT} {ax.sym}"
        if c is None:
            peak = self._region_peak(ax, plan, 1, self._swap and self._token_split, host_out)
            return None, f"{where} peaks at {peak / _MB:.1f} MB in slices of one"
        names: Set[str] = set()
        for uid in self.order[L:R + 1]:
            names |= self._op_weight_names(uid)
        reg = _Region(axis=ax, plan=plan, weight_names=names)
        self._size(reg, c, host, host_out)
        return reg, ""


_MB = 1024 * 1024
_RAN_OUT = "ran out of device memory in slices of one"


@dataclass
class _Region:
    """One stretch run in slices of a token axis, as the partitioner sized it."""
    axis: Any
    plan: Any
    weight_names: Set[str]
    slice: int = 0
    count: int = 0
    peak_bytes: int = 0
    #: the inputs it reads only in slices stay on the host, each pass uploading its slice (`chunked_region.sliced_reads`)
    #: - chosen only where no slice fits with them whole on the device (`LayerPartitioner._fit_slice`)
    host_reads: bool = False
    #: its sliced outputs are assembled on the host (`chunked_region.stitched_outputs`) - chosen only where no slice
    #: fits beside them whole on the device
    host_outputs: bool = False
    #: with either: the bytes its slices cut from host tensors and its outputs assembled (`_host_moved_bytes`)
    host_moved_bytes: int = 0

    @property
    def first(self) -> int:
        return self.plan.first

    @property
    def last(self) -> int:
        return self.plan.last

    @property
    def first_op(self) -> str:
        return self.plan.first_op

    @property
    def last_op(self) -> str:
        return self.plan.last_op

    @property
    def symbol(self) -> str:
        return self.plan.symbol

    def set_slice(self, c: int, peak: int, symbol_map: Dict[str, int]) -> None:
        total = int(symbol_map[self.symbol]) // self.plan.unit
        self.slice, self.count, self.peak_bytes = int(c), -(-total // int(c)), int(peak)

    def record(self) -> Dict[str, Any]:
        return {"first_op": self.first_op, "last_op": self.last_op, "symbol": self.symbol,
                "unit": self.plan.unit, "slice": self.slice, "count": self.count,
                "passes": len(self.plan.passes), "peak_bytes": self.peak_bytes, "host_reads": self.host_reads,
                "host_outputs": self.host_outputs,
                # what each slice recomputes beside the rows it keeps, and the norms read whole once: the time the
                # slicing adds (`PrismSolver._estimate_times`)
                "margin": int(self.plan.margin), "cyclic": bool(self.plan.cyclic),
                "host_moved_bytes": int(self.host_moved_bytes),
                "norm_inputs": sorted(self.plan.norms.values())}


def rewire_arg(arg: Any, rewire: Dict[str, str]) -> Any:
    """One op argument with every tensor id it references mapped through `rewire` - every form
    the engines resolve: `tensor` / `tensor_ref` (`tensor_id`), `tensor_tuple` (`tensor_ids`, the
    list `aten::cat` takes), and nested `list` (`value`); an untyped dict's `tensor_id` too. Returns
    the argument unchanged, or a copy.

    The ONE walk, shared by the triton sequence's in-place rewrites (`TritonSequence._rewire_arg`)
    and a streamed piece's seam aliasing (`build_segment_graph`). The second walked `tensor_id`
    only: a seam inside a `tensor_tuple` kept its raw id, the piece held it under `input::<tid>`,
    and triton-sequential met None - Flex.1-alpha's joint attention `aten.cat::19` concatenated
    512 text queries with nothing, and the next `mul` failed `(1, 24, 512, 128)` against the
    4 608-token RoPE table (Apple silicon's two Flex rows, df2588e7)."""
    if not isinstance(arg, dict):
        return arg
    arg_type = arg.get("type")
    # A `tensor_id` is rewired whatever the dict's `type` says (`tensor`, `tensor_ref`, or none -
    # the seam builder always rewired untyped ones, and the union of the two walks it replaces
    # is what this one must cover).
    if arg.get("tensor_id") in rewire:
        arg = dict(arg)
        arg["tensor_id"] = rewire[arg["tensor_id"]]
    elif arg_type == "tensor_tuple":
        tids = arg.get("tensor_ids", [])
        new_tids = [rewire.get(t, t) for t in tids]
        if new_tids != tids:
            arg = dict(arg)
            arg["tensor_ids"] = new_tids
    elif arg_type == "list":
        items = arg.get("value", [])
        new_items = [rewire_arg(item, rewire) for item in items]
        if new_items != items:
            arg = dict(arg)
            arg["value"] = new_items
    return arg


def is_seam_tensor(meta: Optional[Dict[str, Any]]) -> bool:
    """A streamed piece's SEAM input: an intermediate the previous piece produced, aliased to
    `input::<tid>` by `build_segment_graph`. It enters a piece in the dtype its producing op gave it
    - never cast to the compute dtype or re-aligned to the graph's recorded (build) dtype, as a
    model input or a leaf would be: that narrowed fp32 islands at every piece's entry (PixArt T5
    pieces rel L2 0.46 % from whole, register 105). ONE rule, read by every site that casts a
    component input or re-aligns a leaf, in every engine (R30): TritonDtypeEngine, the torch
    sequential input resolver and leaf re-alignment, and the compiled input map. Pure Python - the
    triton branch may read it (R33)."""
    return bool((meta or {}).get("seam_alias_of"))


def weight_views(graph: Dict[str, Any]) -> Dict[str, Tuple[str, List[str]]]:
    """{tensor id: (its producing op, the parameters it is a view of)} for every VIEW of weights alone
    (`aten_names.VIEW_OP_TYPES` reading only parameters or such views - a linear's `aten::t`, a weight's
    `view`). Such a value is never a seam's: each piece that reads it makes it itself from the weight
    it loads (`build_segment_graph`), and the partitioner counts that weight for the reading op
    (`LayerPartitioner._op_weight_names`). Carried across a seam it outlived the weights its piece
    unloaded - HAT-S at 2048 px on 16 GB: the next piece's addmm read a linear's transposed weight at
    an address its piece had freed (2026-10-22)."""
    tensors = graph.get("tensors") or {}
    ops = graph.get("ops") or {}
    out: Dict[str, Tuple[str, List[str]]] = {}
    for uid in graph.get("execution_order") or []:
        op = ops.get(uid) or {}
        if op.get("op_type") not in VIEW_OP_TYPES:
            continue
        ins = list(op.get("input_tensor_ids") or [])
        if not ins:
            continue
        roots: List[str] = []
        for t in ins:
            if (tensors.get(t) or {}).get("is_parameter"):
                roots.append(t)
            elif t in out:
                roots.extend(out[t][1])
            else:
                roots = []
                break
        if roots:
            for t in op.get("output_tensor_ids") or []:
                out[t] = (uid, roots)
    return out


def build_segment_graph(graph: Dict[str, Any], segment: Segment,
                        order_index: Optional[Dict[str, int]] = None,
                        pass_ops: Optional[Sequence[str]] = None,
                        outputs: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One segment as a standalone, executable graph.

    The point of returning a GRAPH rather than an op range is that the whole
    engine already knows how to run a graph. A segment executed this way goes
    through the same executor, the same binding, the same dispatch as any
    component - the only difference is that it holds one segment's weights.

    Its inputs are the tensors produced BEFORE it and read INSIDE it; its
    outputs are the tensors produced inside it and read AFTER it, plus any of
    the component's own outputs it produces. Those two sets are exactly what
    must cross the seam, and they are computed here rather than assumed.

    `pass_ops` / `outputs`: one PASS of a stretch run in slices (pytorch/prism/chunked_region.py) - a
    subset of the segment's ops, in order, and the tensors it hands out - instead of the whole
    range and what is read after it. Everything else (seam aliasing, carried symbols) is the
    segment's rule, unchanged.
    """
    tensors: Dict[str, Any] = graph.get("tensors") or {}
    ops: Dict[str, Any] = graph.get("ops") or {}
    order: List[str] = list(graph.get("execution_order") or [])
    if order_index is None:
        order_index = {op_uid: i for i, op_uid in enumerate(order)}

    first = order_index[segment.first_op]
    last = order_index[segment.last_op]
    inside = list(pass_ops) if pass_ops is not None else order[first:last + 1]
    # A view of weights alone read here and made before: made here as well, from the weight this piece loads
    # (`weight_views`), its producers first in graph order.
    views = weight_views(graph)
    made_here = {t for u in inside for t in ((ops.get(u) or {}).get("output_tensor_ids") or [])}
    remake: Set[str] = set()
    pending = [t for u in inside for t in ((ops.get(u) or {}).get("input_tensor_ids") or [])
               if t in views and t not in made_here]
    while pending:
        t = pending.pop()
        uid = views[t][0]
        if uid in remake:
            continue
        remake.add(uid)
        pending.extend(i for i in ((ops.get(uid) or {}).get("input_tensor_ids") or []) if i in views)
    if remake:
        inside = [u for u in order if u in remake and u not in inside] + inside
    # ...and one no op here reads is not made here: its readers make it (it would load a weight for nothing).
    component_outs = set(graph.get("output_tensor_ids") or [])
    while True:
        read_here = {t for u in inside for t in ((ops.get(u) or {}).get("input_tensor_ids") or [])}
        idle = [u for u in inside
                if (ops.get(u) or {}).get("output_tensor_ids")
                and all(t in views and t not in read_here and t not in component_outs
                        for t in (ops.get(u) or {}).get("output_tensor_ids"))]
        if not idle:
            break
        inside = [u for u in inside if u not in idle]

    produced_here: Set[str] = set()
    for op_uid in inside:
        produced_here.update((ops.get(op_uid) or {}).get("output_tensor_ids") or [])

    # Inputs: read here, not produced here, not a parameter.
    seg_inputs: List[str] = []
    for op_uid in inside:
        for tid in (ops.get(op_uid) or {}).get("input_tensor_ids") or []:
            t = tensors.get(tid)
            if tid in produced_here or tid in seg_inputs:
                continue
            if t is not None and t.get("is_parameter"):
                continue
            seg_inputs.append(tid)
    # ...and the tensors that give the lengths its ops read, made in an earlier piece (`core/runtime/symbols`).
    lengths = lengths_read(graph)
    seg_inputs += dict.fromkeys(t for u in inside for t in lengths.get(u, ()) if t not in produced_here and t not in seg_inputs)

    # Outputs: produced here and read later, or an output of the component.
    component_outputs = set(graph.get("output_tensor_ids") or [])
    read_later: Set[str] = set()
    for op_uid in order[last + 1:]:
        read_later.update((ops.get(op_uid) or {}).get("input_tensor_ids") or [])
        read_later.update(lengths.get(op_uid, ()))
    seg_outputs = [tid for tid in produced_here
                   if (tid in read_later and tid not in views) or tid in component_outputs]
    if outputs is not None:
        stray = [t for t in outputs if t not in produced_here]
        if stray:
            raise ValueError(f"build_segment_graph: outputs {stray[:3]} are not produced by its ops")
        seg_outputs = list(outputs)

    keep = set(produced_here)
    for op_uid in inside:
        op = ops.get(op_uid) or {}
        for tid in op.get("input_tensor_ids") or []:
            if (tensors.get(tid) or {}).get("is_parameter"):
                keep.add(tid)
        # A tensor may be referenced ONLY from an op's attributes - a
        # constant an op reads without listing it as an input. Keeping just
        # what `input_tensor_ids` names dropped those, and the segment then
        # lowered differently from the same ops in the whole graph: measured
        # on TinyLlama, `aten.scaled_dot_product_attention::0` refused inside
        # a segment while lowering cleanly outside one.
        attrs = op.get("attributes")
        if isinstance(attrs, dict):
            for arg in (attrs.get("args") or []):
                if isinstance(arg, dict) and arg.get("tensor_id"):
                    keep.add(arg["tensor_id"])
            kw = attrs.get("kwargs")
            if isinstance(kw, dict):
                for arg in kw.values():
                    if isinstance(arg, dict) and arg.get("tensor_id"):
                        keep.add(arg["tensor_id"])

    # A seam tensor has to be BINDABLE. The executor finds its inputs by the
    # `input::` prefix and strips seven characters to get the name it looks up
    # in the caller's dict, so `aten.add::42::out_0` - which is what a seam
    # tensor is called - can never be handed in. Each one is therefore aliased
    # to `input::<tid>`: the prefix makes the executor see it, and stripping
    # the prefix gives back the tid, so the caller passes {tid: value} and
    # nothing has to invent or remember a second name.
    #
    # A tensor the component itself was given already carries the prefix and
    # is left exactly as it is.
    alias_of: Dict[str, str] = {}
    for tid in seg_inputs:
        if tid.startswith("input::"):
            keep.add(tid)
            continue
        alias = "input::" + tid
        src = tensors.get(tid) or {}
        alias_of[tid] = alias
        keep.add(alias)

    seg_tensors: Dict[str, Any] = {
        tid: tensors[tid] for tid in keep if tid in tensors}
    for tid, alias in alias_of.items():
        src = tensors.get(tid) or {}
        seg_tensors[alias] = {
            "tensor_id": alias,
            "shape": src.get("shape"),
            "dtype": src.get("dtype"),
            "device": src.get("device"),
            "producer_op_uid": None,
            "output_index": None,
            "consumer_op_uids": list(src.get("consumer_op_uids") or []),
            "is_parameter": False,
            "is_input": True,
            "weight_name": None,
            "input_name": tid,
            "output_name": None,
            "seam_alias_of": tid,
            # The seam carries the SYMBOLIC shape, not only the concrete one.
            # Without it every dim crossing a segment boundary arrives as a
            # literal, and a later segment has nothing to bind its symbols from
            # - which is not a shape bug that shows up as a wrong number, it is
            # the engine's own refusal:
            #   UnboundSymbolError: symbol 's0' (batch, binds from
            #   input::input_ids::dim_0) is not bound at runtime. Bound: ['s2','s3']
            # `input_ids` is read by the embedding in segment 0 and by nothing
            # after it, so s0 and s1 lost their source at the first boundary
            # while `position_ids` (a graph input throughout) kept s2 and s3.
            # Principle 1 is not suspended at a seam.
            "symbolic_shape": src.get("symbolic_shape"),
        }

    # Ops are shared with the full graph, so the rewrite copies rather than
    # mutating: a partition must not damage the graph it was cut from.
    seg_ops: Dict[str, Any] = {}
    for op_uid in inside:
        op = ops.get(op_uid)
        if op is None:
            continue
        if not alias_of:
            seg_ops[op_uid] = op
            continue
        new_op = dict(op)
        new_op["input_tensor_ids"] = [alias_of.get(t, t)
                                      for t in (op.get("input_tensor_ids") or [])]
        attrs = op.get("attributes")
        if isinstance(attrs, dict):
            new_attrs = dict(attrs)
            if attrs.get("args"):
                new_attrs["args"] = [rewire_arg(arg, alias_of) for arg in attrs["args"]]
            if isinstance(attrs.get("kwargs"), dict):
                new_attrs["kwargs"] = {k: rewire_arg(v, alias_of)
                                       for k, v in attrs["kwargs"].items()}
            # Every OTHER tensor id the op carries in its attributes. A fused op
            # does not take all of its inputs positionally: `custom::moe_fused`
            # names its hidden states, its gate scores and its pre-computed
            # routing by tid in `attributes`, and the runtime resolves those
            # attributes to arena SLOTS - so an id left un-aliased points at a
            # slot the seam never fills.
            #
            # Measured 2026-09-22, DeepSeek-Coder-V2-Lite-Instruct under
            # `layer_streaming`: segment 0 ran and returned its five outputs,
            # segment 1 then raised
            #     RuntimeError: MoE fused: hidden_states is None (slot N).
            #     Killed by liveness analysis before fused op.
            # which is not what happened - nothing killed it. The tensor was
            # present under `input::<tid>` while the attribute still asked for
            # `<tid>`. All four class-1 MoE models failed this way.
            #
            # Data-driven, and it has to be: the rewrite knows only "this value
            # IS a tensor id this seam is aliasing". It names no op, no
            # attribute and no family, so a fused op added later is covered the
            # day it is written. A weight id is never in `alias_of` - a seam
            # carries activations - so expert weight lists pass through
            # untouched.
            for key, val in attrs.items():
                if key in ("args", "kwargs"):
                    continue
                if isinstance(val, str) and val in alias_of:
                    new_attrs[key] = alias_of[val]
                elif isinstance(val, list) and any(
                        isinstance(v, str) and v in alias_of for v in val):
                    new_attrs[key] = [alias_of.get(v, v) if isinstance(v, str)
                                      else v for v in val]
            new_op["attributes"] = new_attrs
        seg_ops[op_uid] = new_op

    out = {k: v for k, v in graph.items()
           if k not in ("tensors", "ops", "execution_order",
                        "input_tensor_ids", "output_tensor_ids", *SEQUENCE_KEYS)}
    out["tensors"] = seg_tensors
    out["ops"] = seg_ops
    out["execution_order"] = inside
    # What the executor will bind, in its own vocabulary.
    out["input_tensor_ids"] = [alias_of.get(t, t) for t in seg_inputs]
    # What the caller must hand in, keyed as the executor will look it up.
    out["segment_input_names"] = [t[7:] for t in out["input_tensor_ids"]]
    # A seam tensor is an INTERMEDIATE, and must not look like one of the
    # component's own outputs. The executor narrows `output_tensor_ids` to the
    # entries whose `output_name` is a PRIMARY output name, keeping all of
    # them only when none matches - so a single seam tensor that inherited a
    # primary name from the component's metadata silently discarded every
    # other seam tensor. Measured: segment 0 declared 4 outputs and its `run`
    # returned 1, and the next segment then had no inputs.
    #
    # The component's REAL outputs keep their name - in the last segment that
    # is what the caller reads.
    for tid in seg_outputs:
        if tid in component_outputs:
            continue
        t = out["tensors"].get(tid)
        if t is not None and t.get("output_name"):
            t = dict(t)
            # REMOVE the key, do not set it to None. A reader using
            # `.get("output_name", tid)` gets its default only when the key is
            # absent; a present-but-null name returned None and collapsed
            # every seam output onto one key.
            t.pop("output_name", None)
            t["seam_intermediate"] = True
            out["tensors"][tid] = t
    out["output_tensor_ids"] = sorted(seg_outputs)
    out["segment_index"] = segment.index

    # EVERY SYMBOL A SEGMENT USES BINDS WHERE THE WHOLE COMPONENT BINDS IT.
    #
    # A symbol binds from a component INPUT (`input::attention_mask::dim_1`), and a segment's
    # inputs are the tensors crossing its seam. The first repair re-sourced each symbol to a seam
    # dim carrying the SAME symbol id, and kept the original source when none did - which then
    # refused. It could not serve a build that minted two ids for one extent: PixArt's T5 binds
    # seq_len twice, `s1` from attention_mask and `s3` from input_ids; the hidden states carry
    # `s3`, a later piece uses `s1`, and Apple silicon's 2048x1024 render died after 1 821 s:
    #     UnboundSymbolError: symbol 's1' (seq_len, binds from input::attention_mask::dim_1)
    #     is not bound at runtime ... Bound: ['s0', 's3']          (Apple silicon, 8e786e70)
    #
    # So the segment CARRIES the component input its symbols bind from: that input is declared as
    # one of the segment's inputs, the symbol keeps its original source, and the streaming
    # strategy - which holds the component's inputs for the whole run - hands it in. Every piece
    # then binds every symbol from exactly the tensor the whole component binds it from: nothing
    # is equated, nothing re-sourced, a value-sourced symbol (`::val_`) reads the same data. A
    # carried input no op reads is a binding source only, and it is already resident (the strategy
    # holds the component's inputs for the whole run), so it adds a REFERENCE, not bytes. Its entry
    # handling is a model input's, once per piece: an integer carrier on the device (the T5 case) is
    # passed as is; a floating carrier not in the compute dtype is cast per piece, and a `::val_`
    # carrier is read to the host per piece - not measured, and not counted by
    # `live_activation_curve`, which has never counted component inputs. A symbol whose source is
    # NOT a component input keeps it and refuses by name, as before: that dim genuinely does not
    # cross. A source form this function does not know is refused HERE, at partition time.
    sym_ctx = graph.get("symbolic_context")
    if isinstance(sym_ctx, dict) and isinstance(sym_ctx.get("symbols"), dict):
        used = mentioned_symbols([out["tensors"], out["ops"]], sym_ctx["symbols"])
        component_inputs = set(graph.get("input_tensor_ids") or [])
        carried: List[str] = []
        table = {}                 # the segment's OWN copy: a partition must not damage the graph it was cut from
        for sid, info in sym_ctx["symbols"].items():
            src = source_of(info)
            if isinstance(src, OutputSource):
                # a length an op makes: bound when that op returned where it runs here, else an axis of the tensor the
                # earlier piece hands over; no concern of a piece that reads it nowhere
                tid = source_tensor(graph, src)
                if tid in produced_here:
                    table[sid] = dict(info)
                elif tid in alias_of:
                    table[sid] = {**info, "source": f"{alias_of[tid]}::dim_{src.dim}", "constraints": {"min": 0}}
                continue
            table[sid] = dict(info) if isinstance(info, dict) else info
            if sid not in used:
                continue
            if src is None:
                raise ValueError(
                    f"symbol {sid!r} ({info.get('name')}) used in segment {segment.index} has a source this "
                    f"partitioner cannot carry: {info.get('source')!r}. Refused at partition time rather than left "
                    f"to refuse at runtime, pointing at the wrong place.")
            src_tid = src.tensor_id
            if (src_tid in component_inputs and src_tid not in out["input_tensor_ids"]
                    and src_tid not in carried):
                carried.append(src_tid)
        for tid in carried:
            meta = dict(tensors.get(tid) or {})
            meta["symbol_carrier"] = True
            out["tensors"][tid] = meta
            out["input_tensor_ids"].append(tid)
            out["segment_input_names"].append(tid[7:])
        out["symbol_carriers"] = carried
        out["symbolic_context"] = {**sym_ctx, "symbols": table}

    return out


# The seam is bindable: each incoming tensor is aliased to `input::<tid>`, so
# `GraphExecutor._graph_input_tids` sees it and `run` strips the prefix back to
# the tid the caller passes. `segment_input_names` on the returned graph is
# exactly the key set the caller must provide, and outputs come back keyed by
# tensor id (graph_executor.py: `output_name if output_name else tid`), so a
# segment's outputs feed the next segment's inputs with no renaming at all.


