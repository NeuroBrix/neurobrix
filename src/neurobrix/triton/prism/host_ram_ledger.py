"""One host-RAM ledger for Prism: sums every host-RAM holder of a plan against `_host_budget_mb`.

One ledger, no second budget:
- `zero3` copies (`weight_mb` when staying zero3, or `dense_mb + pinned` when settled as an expert store; at
  entry time `dense_mb` only when an expert store fits the card and can read unpinned experts from files);
- `lazy_sequential+zero3` and `cpu` component holders (peaked across the flow's phases when the strategy loads
  on demand, else summed);
- PR #119 streamed pieces held in host RAM (`ExecutionPlan.layer_stream_host_held` / `HostHeldPieces`, summed
  as steady host-RAM holders so they stay counted across phases and requests);
- the graph constants every streamed piece keeps decoded on the host between its loads
  (`core/runtime/host_held.decoded_constant`), in the `extra_mb` slot (`decoded_constants_mb`, one entry per streamed
  component, summed as steady holders like the held pieces: both are given back with the plan's host tier).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from neurobrix.triton.prism.zero3_window import Zero3GrantRefused, zero3_grant_mb, zero3_window_mb as _zw_window_mb


class HostDenseBudgetError(RuntimeError):
    """Refusal when a discrete expert store's dense weights exceed the remaining host budget."""

    def __init__(self, component: str, dense_mb: float, room_mb: float, others_mb: float = 0.0):
        self.component, self.dense_mb, self.room_mb, self.others_mb = component, dense_mb, room_mb, others_mb
        super().__init__(
            f"ZERO FALLBACK: '{component}' needs {dense_mb:.0f} MB on the host for its dense weights, "
            f"leaving {room_mb:.0f} MB against the host budget (already holding {others_mb:.0f} MB)"
        )


class HostPageReleaseUnsupportedError(RuntimeError):
    """Refusal when compiled file-backed experts are needed on a platform lacking mmap.madvise(MADV_DONTNEED)."""

    def __init__(self, component: str):
        self.component = component
        super().__init__(
            f"ZERO FALLBACK: '{component}' cannot map file-backed experts on this platform without "
            "mmap.madvise(MADV_DONTNEED)"
        )


class UnifiedExpertStoreRoomError(RuntimeError):
    """Refusal when a unified expert store's remaining card room falls below its dense + top_k floor."""


@dataclass
class HostRamLedger:
    """Breakdown of a plan's host-RAM holders in MB against `budget_mb`."""
    components_mb: Dict[str, float] = field(default_factory=dict)
    host_held_mb: Dict[str, float] = field(default_factory=dict)
    extra_mb: Dict[str, float] = field(default_factory=dict)
    total_mb: float = 0.0
    budget_mb: float = 0.0

    @property
    def fits(self) -> bool:
        return self.total_mb <= self.budget_mb


def host_held_pieces_mb(
    layer_stream_host_held: Optional[Mapping[str, Any]],
    *,
    exclude: Optional[str] = None,
) -> Dict[str, float]:
    """Return `{component: MB}` for `ExecutionPlan.layer_stream_host_held` or `HostHeldPieces` entries."""
    if not layer_stream_host_held:
        return {}
    mib = 1024 * 1024
    out: Dict[str, float] = {}
    for comp, entry in layer_stream_host_held.items():
        if comp == exclude or entry is None:
            continue
        if isinstance(entry, Mapping):
            nbytes = int(entry.get("bytes", 0) or 0)
            if nbytes <= 0 and isinstance(entry.get("pieces"), Mapping):
                nbytes = sum(int(getattr(p, "nbytes", 0) or 0) for p in entry["pieces"].values())
        elif hasattr(entry, "pieces"):
            nbytes = sum(int(getattr(p, "nbytes", 0) or 0) for p in entry.pieces.values())
        else:
            nbytes = 0
        if nbytes > 0:
            out[str(comp)] = nbytes / mib
    return out


def price_host_ram_ledger(
    component_mb: Mapping[str, float],
    budget_mb: float,
    *,
    loads_on_demand: bool = False,
    single_component_only: bool = False,
    phase_peak_mb_fn: Optional[Callable[[Mapping[str, float]], float]] = None,
    layer_stream_host_held: Optional[Mapping[str, Any]] = None,
    extra_mb: Optional[Mapping[str, float]] = None,
    exclude: Optional[str] = None,
) -> HostRamLedger:
    """Sum or phase-peak every host-RAM holder of a plan against `budget_mb`."""
    merged = {k: float(v) for k, v in component_mb.items() if k != exclude and float(v) > 0}
    if single_component_only:
        comp_total = max(merged.values(), default=0.0)
    elif loads_on_demand and phase_peak_mb_fn is not None:
        comp_total = float(phase_peak_mb_fn(merged))
    else:
        comp_total = sum(merged.values())
    held_mb = host_held_pieces_mb(layer_stream_host_held, exclude=exclude)
    extras = {k: float(v) for k, v in (extra_mb or {}).items() if float(v) > 0}
    return HostRamLedger(
        components_mb=merged,
        host_held_mb=held_mb,
        extra_mb=extras,
        total_mb=comp_total + sum(held_mb.values()) + sum(extras.values()),
        budget_mb=float(budget_mb),
    )


def decoded_constants_mb(
    partitions: Optional[Mapping[str, Any]], cut_graphs: Optional[Mapping[str, Any]], allocations: Mapping[str, Any],
    devices, *,
    ops: Mapping[str, Callable], mode: str, exclude: Optional[str] = None,
) -> Dict[str, float]:
    """{`decoded_constants:<component>`: MB} of the graph constants a `layer_streaming` plan's pieces keep DECODED on
    the host between their loads (`host_held.decoded_constant`), every piece, held in host RAM or not, until the plan's
    host tier is given back: `layer_partition.piece_constant_bytes` on each streamed component's partition
    (`partitions`, the ones its rung cut) over the graph it was cut on (`cut_graphs`: the branch's normalized graph,
    whose fused ops its pieces name; the container's raw graph has none of them), at the store of the device the
    component streams to (`stores_fp64`) and, under the Triton engine, at the dtype its decode keeps from the
    component's run dtype (`run_dtype`). The ledger's `extra_mb` entries for them: priced here only, counted once."""
    from neurobrix.triton.prism.layer_partition import piece_constant_bytes
    by_dev = {d.device_string: d for d in devices or ()}
    out: Dict[str, float] = {}
    for name, part in (partitions or {}).items():
        alloc = allocations.get(name)
        if name == exclude or alloc is None:
            continue
        graph = (cut_graphs or {}).get(name)
        if not graph:
            raise RuntimeError(f"ZERO FALLBACK: streamed component {name!r} has a partition but not the graph it was "
                               f"cut on; its decoded constants cannot be priced")
        where = alloc[0] if isinstance(alloc, tuple) else str(getattr(alloc, "device", alloc))
        if where not in by_dev:
            raise RuntimeError(f"ZERO FALLBACK: streamed component {name!r} is placed on {where!r}, which is none of "
                               f"the plan's devices {sorted(by_dev)}; its decoded constants cannot be priced")
        fp64 = ops["stores_fp64"](by_dev[where])
        compute = ops["run_dtype"](name) if ops["engine_of"](mode) == "triton" else None
        nbytes = piece_constant_bytes(graph, part, lambda g: ops["constant_bytes"](g, fp64), compute)
        if nbytes > 0:
            out[f"decoded_constants:{name}"] = nbytes / (1024 * 1024)
    return out


def swapped_parked_mb(
    partitions: Optional[Mapping[str, Any]], allocations: Mapping[str, Any], container, *,
    ops: Mapping[str, Callable], exclude: Optional[str] = None, holding: Optional[str] = None,
) -> Dict[str, float]:
    """{`swapped_parked:<components>`: MB} of the values a `layer_streaming` plan parks on the host between its pieces
    and around the chains it cuts from there (`Partition.peak_host_parked_bytes`): one entry, the most that components
    running in one phase hold together, a component giving its own back when its run ends. {} when nothing is parked."""
    parked = {name: int(getattr(part, "peak_host_parked_bytes", 0)) for name, part in (partitions or {}).items()
              if name != exclude and name in allocations and getattr(part, "peak_host_parked_bytes", 0)}
    if not parked:
        return {}
    return {f"swapped_parked:{','.join(sorted(parked))}": ops["phase_peak"](container, parked, holding=holding) / (1024 * 1024)}


def discrete_entry_host_mb(
    allocations, comp_mem, devices, profile, container, strategy: str, name: str, alloc, *,
    ops: Mapping[str, Callable], topologies: Mapping, mode: str,
) -> float:
    """MB of host RAM held by component `name` for entry checks or settled plan ledger."""
    mem = comp_mem[name]
    if hasattr(alloc, "strategy"):
        if alloc.strategy == "cpu" or getattr(alloc, "device", None) == "cpu":
            return float(mem.total_mb)
        if alloc.strategy in ("zero3", "expert_store") and not ops["is_unified"](alloc.device, profile):
            return ops["host_held"](ops["floor"](name, mem.weight_mb, 1.0), mem.weight_mb, alloc)
        return 0.0
    where = alloc[0] if isinstance(alloc, tuple) else str(alloc)
    if where == "cpu":
        return float(mem.total_mb)
    if not (isinstance(where, str) and where.startswith("zero3:")):
        return 0.0
    dev_str = where[6:]
    if ops["is_unified"](dev_str, profile):
        return 0.0
    floor = ops["floor"](name, mem.weight_mb, 1.0)
    dev = next((d for d in (devices or []) if d.device_string == dev_str), None)
    if dev is None or floor is None:
        return ops["host_held"](floor, mem.weight_mb, None)
    mib = 1024 * 1024
    costs = {}
    for n, a in allocations.items():
        w = a[0] if isinstance(a, tuple) else str(a)
        m = comp_mem[n]
        if w == dev_str:
            costs[n] = int(ops["whole_mb"](container, n, m, dev) * mib)
        elif w == where:
            costs[n] = int(ops["live_act_mb"](m, dev) * mib + m.overhead_bytes)
    held_mb = (ops["phase_peak"](container, costs, holding=name)
               if ops["loads_on_demand"](strategy) else sum(costs.values())) / mib
    dtype_str = ops["comp_dtype"](container, name)
    mult = dev.get_cost_multiplier(dtype_str)
    store = ops["store_budget"](name, mem.weight_mb * mult, ops["usable_mb"](dev) - held_mb, mult)
    can_read = ops["can_read_files"](topologies.get(name), container, dtype_str, ops["engine_of"](mode))
    if store is not None and can_read:
        return floor[0]
    return ops["host_held"](floor, mem.weight_mb, None)


def solver_host_ram_ledger(
    allocations, comp_mem, devices, profile, container, *,
    strategy: str, ops: Mapping[str, Callable], topologies: Mapping, mode: str,
    exclude: Optional[str] = None, holding: Optional[str] = None,
    single_component_only: bool = False,
    layer_stream_host_held: Optional[Mapping[str, Any]] = None,
    stream_partitions: Optional[Mapping[str, Any]] = None,
    stream_graphs: Optional[Mapping[str, Any]] = None,
    disk_stream_tensors: Optional[Mapping[str, Any]] = None,
) -> HostRamLedger:
    """Compute the plan-wide host-RAM ledger for candidate allocations or a settled `ExecutionPlan`: a
    `layer_streaming` plan's streamed pieces held in host RAM (`layer_stream_host_held`), the constants they keep
    decoded (`decoded_constants_mb` over `stream_partitions`, on the graphs they were cut on: `stream_graphs`) and the
    values they park there (`swapped_parked_mb`) beside the components' holders."""
    from neurobrix.triton.disk_stream_specs import disk_stream_saved_mb as _disk_stream_saved_mb, subtract_disk_stream_saved_mb as _subtract_saved_mb
    per_comp = {
        name: _subtract_saved_mb(discrete_entry_host_mb(
            allocations, comp_mem, devices, profile, container, strategy, name, alloc,
            ops=ops, topologies=topologies, mode=mode,
        ), _disk_stream_saved_mb(container, name, disk_stream_tensors) if strategy == "layer_streaming" else 0.0, name)
        for name, alloc in allocations.items()
        if name in comp_mem
    }
    cpu = getattr(profile, "cpu", None)
    budget = float(ops["host_mb"](profile)) if (cpu and cpu.ram_mb > 0) else float("inf")
    mib = 1024 * 1024
    return price_host_ram_ledger(
        per_comp,
        budget,
        loads_on_demand=ops["loads_on_demand"](strategy),
        single_component_only=single_component_only,
        phase_peak_mb_fn=lambda m: (
            ops["phase_peak"](container, {k: int(round(v * mib)) for k, v in m.items()}, holding=holding) / mib
        ),
        layer_stream_host_held=layer_stream_host_held,
        extra_mb=({**decoded_constants_mb(stream_partitions, stream_graphs, allocations, devices, ops=ops,
                                          mode=mode, exclude=exclude),
                   **swapped_parked_mb(stream_partitions, allocations, container, ops=ops, exclude=exclude,
                                       holding=holding)} if strategy == "layer_streaming" else None),
        exclude=exclude,
    )


def _dealt_on(alloc, where: str) -> bool:
    """Whether `alloc` is dealt over several cards and `where` holds one of its parts."""
    cards = set((getattr(alloc, "shard_map", None) or {}).values())
    return len(cards) >= 2 and where in cards


def pinned_tables_mb(mem, dev, dtype: str) -> float:
    """The MB of `dev` the driver takes to map the host copy a streamed component pins: the page-table share of the
    pinned bytes, at the width `dtype` is held in, that its vendor file or family states
    (`memory.pinned_host_page_table_share`), held under no process's name; 0 where neither states one."""
    from neurobrix.core.config.loader import declared_memory_fact
    spec = dev.spec
    share, _why = declared_memory_fact("pinned_host_page_table_share", getattr(spec.brand, "value", spec.brand),
                                       spec.architecture, getattr(spec, "compute_capability", None),
                                       model=getattr(spec, "name", None))
    return (share or 0.0) * mem.weight_mb * dev.get_cost_multiplier(dtype)


def zero3_device_costs(
    plan, by_name: Mapping[str, Any], dev, profile, granted: Mapping[str, int],
    lm: Optional[str], kv_priced: int, kv_planned: int, *,
    is_unified: Callable, live_act_mb: Callable, graph_constants_mb: Callable, comp_dtype: Callable, dealt_mb: Callable, container,
) -> Dict[str, int]:
    """Per-component device byte costs while settling a zero3/expert_store component: a zero3 component or
    an expert store its activations and overhead, the page tables of its pinned host copy, its grant when it came first,
    an expert store on a unified device its graph constants; a component dealt over several cards the part `dev` holds, its share of the planned cache in it
    (`dealt_mb`); any other component its whole cost."""
    mib = 1024 * 1024
    costs: Dict[str, int] = {}
    for n, m in plan.component_memory.items():
        a = plan.components.get(n)
        if _dealt_on(a, dev.device_string):
            costs[n] = int(dealt_mb(container, n, m, dev, a, kv_cache_bytes=kv_planned if n == lm and plan.kv_cache_plan is not None else None) * mib)
            continue
        if a is not None and a.strategy in ("zero3", "expert_store"):
            c = int(live_act_mb(m, by_name.get(a.device, dev)) * mib) + int(m.overhead_bytes) + granted.get(n, 0)
            if not is_unified(a.device, profile):
                c += int(pinned_tables_mb(m, by_name.get(a.device, dev), comp_dtype(container, n)) * mib)
            elif a.strategy == "expert_store":
                c += int(graph_constants_mb(container, n, by_name.get(a.device) or dev) * mib)
        else:
            c = int(m.total_bytes)
        if n == lm:
            c = max(c - kv_priced, 0) + kv_planned
        costs[n] = c
    return costs


def settle_candidate_host_budget(
    build_plan: Callable, settle_zero3: Callable, host_ledger: Callable, solver_state: Dict[str, Any],
    container, strat_name: str, strat_allocs, strat_devices,
    component_memory, component_dtypes, kv_cache_plan, profile, operation_split_priced,
):
    """Build and settle `plan` for a candidate strategy, declining if settled host RAM exceeds `_host_budget_mb`."""
    import copy as _copy
    import dataclasses as _dc

    cand_mem = component_memory
    _z3_priced = solver_state.get("_zero3_op_split_priced") or None
    if strat_name == "operation_split" and operation_split_priced:
        _priced_map = operation_split_priced
    elif _z3_priced:
        _priced_map = {n: v for n, v in _z3_priced.items() if n in strat_allocs and _is_zero3_alloc(strat_allocs[n])}
    else:
        _priced_map = None
    if _priced_map:
        cand_mem = {
            n: (_dc.replace(m, activation_bytes=_priced_map[n][0], peak_op_uid=_priced_map[n][1],
                            activation_estimate_bytes=None)
                if n in _priced_map else m)
            for n, m in component_memory.items()
        }
    plan = build_plan(strat_allocs, cand_mem, strat_devices, component_dtypes, profile, strat_name)
    plan.kv_cache_plan = kv_cache_plan
    kept = {k: _copy.copy(solver_state[k]) for k in ("_zero3_residency", "_expert_mult") if k in solver_state}

    def _decline(reason: str):
        for k in ("_zero3_residency", "_expert_mult"):
            solver_state.pop(k, None)
        solver_state.update(kept)
        return None, None, reason

    try:
        settle_zero3(container, plan, strat_devices, profile)
    # Typed refusals make this zero3/unified placement infeasible here; declining records the reason
    # in _rejected and lets Prism step down cleanly.
    except (Zero3GrantRefused, HostDenseBudgetError, HostPageReleaseUnsupportedError, UnifiedExpertStoreRoomError) as exc:
        return _decline(str(exc))
    ledger = host_ledger(
        plan.components, plan.component_memory, strat_devices, profile, container,
        strategy=plan.strategy,
        single_component_only=(plan.strategy == "cpu_streaming"),
        layer_stream_host_held=getattr(plan, "layer_stream_host_held", None),
        disk_stream_tensors=getattr(plan, "disk_stream_tensors", None),
    )
    if not ledger.fits:
        parked = sum(mb for key, mb in (getattr(ledger, "extra_mb", None) or {}).items() if key.startswith("swapped_parked:"))
        return _decline(f"settled host RAM {ledger.total_mb:.0f} MB exceeds host budget {ledger.budget_mb:.0f} MB"
                        + (f", {parked:.0f} MB of it values parked between pieces" if parked else ""))
    return plan, cand_mem, None


def peer_store_device_floors(
    z3, current_name: str, plan, by_name: Mapping[str, Any], dev, container, *,
    granted: Mapping[str, int], floor_fn: Callable, comp_dtype_fn: Callable,
) -> Dict[str, int]:
    """Minimum device byte floors for store-capable `z3` peers on the same device not yet granted."""
    import math
    mib = 1024 * 1024
    cur_dev = plan.components[current_name].device
    idx = z3.index(current_name)
    peers: Dict[str, int] = {}
    for peer in z3[idx + 1:]:
        if peer in granted:
            continue
        p_alloc = plan.components[peer]
        if p_alloc.device != cur_dev:
            continue
        p_dev = by_name.get(p_alloc.device, dev)
        p_mult = p_dev.get_cost_multiplier(comp_dtype_fn(container, peer))
        p_floor = floor_fn(peer, plan.component_memory[peer].weight_mb * p_mult, p_mult)
        if p_floor is not None:
            peers[peer] = int(math.ceil((p_floor[0] + p_floor[1]) * mib))
    return peers


def streaming_window_mb(ops: Mapping[str, Callable], container, name: str, dev, profile) -> float:
    """Streaming window MB on `dev` for `name` (0 on unified devices)."""
    if ops["is_unified"](dev.device_string, profile):
        return 0.0
    return float(ops["window_mb"](container, name, dev, profile))


def _resolve_granted_windows(
    ops: Mapping[str, Callable], plan, dev, profile, container,
    granted: Mapping[str, int], granted_windows: Optional[Mapping[str, int]],
) -> Mapping[str, int]:
    """Return `{component: window_bytes}` on `dev` for granted ordinary zero3 peers that stream blocks."""
    if granted_windows is not None:
        return granted_windows
    if not granted:
        return {}
    import math
    mib = 1024 * 1024
    out: Dict[str, int] = {}
    for g, g_bytes in granted.items():
        a = plan.components.get(g)
        m = plan.component_memory.get(g)
        if a is None or m is None or a.strategy != "zero3" or a.device != dev.device_string:
            continue
        g_mult = dev.get_cost_multiplier(ops["comp_dtype"](container, g))
        if g_bytes < int(m.weight_mb * g_mult * mib):
            w_mb = streaming_window_mb(ops, container, g, dev, profile)
            if w_mb > 0:
                out[g] = int(math.ceil(w_mb * mib))
    return out


def _ungranted_peer_windows(
    ops: Mapping[str, Callable], plan, dev, profile, container,
    granted: Mapping[str, int], name: str,
) -> Dict[str, int]:
    """Return `{component: window_bytes}` on `dev` for ungranted non-store zero3 peers."""
    import math
    mib = 1024 * 1024
    out: Dict[str, int] = {}
    floor_fn = ops.get("floor")
    for u, a in plan.components.items():
        if u == name or u in granted or a.strategy != "zero3" or a.device != dev.device_string:
            continue
        if floor_fn is not None and u in plan.component_memory:
            u_mult = dev.get_cost_multiplier(ops["comp_dtype"](container, u))
            if floor_fn(u, plan.component_memory[u].weight_mb * u_mult, u_mult) is not None:
                continue
        w_mb = streaming_window_mb(ops, container, u, dev, profile)
        if w_mb > 0:
            out[u] = int(math.ceil(w_mb * mib))
    return out


def zero3_device_peak_mb(
    ops: Mapping[str, Callable], plan, container, dev, costs: Mapping[str, int],
    lm: Optional[str], kv_planned: int, name: str, *,
    granted_windows: Optional[Mapping[str, int]] = None,
    self_window_mb: float = 0.0,
    ungranted_windows: Optional[Mapping[str, int]] = None,
) -> float:
    """Peak device MB around `name`, charging `self_window_mb` and any co-resident zero3 peer windows. Around an expert
    store (`ops["floor"]` prices one), or beside a component dealt over several cards, with the outputs the flow carries
    from the earlier phases (`_phase_peak_carried_mb`): the cache, or the cut, takes the room to the last slot, so an
    output left out is memory granted twice."""
    mib = 1024 * 1024
    dev_str = dev.device_string
    def _dev_costs(c_map: Mapping[str, int]) -> Dict[str, int]:
        return {
            comp: c for comp, c in c_map.items()
            if plan.components.get(comp) is not None
            and (plan.components[comp].device == dev_str or _dealt_on(plan.components[comp], dev_str))
        }
    lm_alloc = plan.components.get(lm) if lm is not None else None
    lm_on_dev = lm_alloc is not None and lm_alloc.device == dev_str
    kv_outliving = kv_planned if lm_on_dev else 0
    on_demand = ops["loads_on_demand"](plan.strategy)
    mem = plan.component_memory.get(name)
    mult = dev.get_cost_multiplier(ops["comp_dtype"](container, name))
    carries = (mem is not None and ops["floor"](name, mem.weight_mb * mult, mult) is not None) or any(
        _dealt_on(a, dev_str) for a in plan.components.values())
    def _peak(c_map: Mapping[str, int]) -> int:
        local = _dev_costs(c_map)
        if on_demand and carries:
            return int(ops["phase_peak_carried_mb"](container, local, outliving=kv_outliving, owner=lm if lm_on_dev else None, holding=name) * mib)
        if on_demand:
            return int(ops["phase_peak"](container, local, outliving=kv_outliving, owner=lm if lm_on_dev else None, holding=name))
        return sum(local.values())
    best_mb = _peak(costs) / mib + max(0.0, float(self_window_mb))
    for w_map in (granted_windows, ungranted_windows):
        for g, win_b in (w_map or {}).items():
            if win_b <= 0 or g not in costs or g == name:
                continue
            a = plan.components.get(g)
            if a is not None and a.device == dev.device_string:
                best_mb = max(best_mb, _peak({**costs, g: costs[g] + int(win_b)}) / mib)
    return best_mb


def whole_held_bytes(mem: Mapping[str, Any], transient, live_act_mb: Callable, sliced: Optional[Mapping[str, float]] = None) -> int:
    """What components held whole on one card keep there: every persistent one's weights together, and beside them the
    dearest pass (they run one after another): a persistent one's activation, or a `transient` one's weights and
    activation, loaded for its pass alone and released before the next.
    `sliced`: the MB a tiled or streamed component holds, its weights and one tile or chunk, in place of its whole
    activation."""
    def loaded(m) -> int:
        return int(m.weight_bytes + m.overhead_bytes)

    def activation(n, m) -> int:
        if sliced and n in sliced:
            return max(int(sliced[n] * 1024 * 1024) - loaded(m), 0)
        return int(live_act_mb(m) * 1024 * 1024)
    kept = {n: m for n, m in mem.items() if n not in transient}
    return sum(loaded(m) for m in kept.values()) + max(
        max((activation(n, m) for n, m in kept.items()), default=0),
        max((loaded(m) + activation(n, m) for n, m in mem.items() if n in transient), default=0))


def eager_held_mb(plan, container, dev, held_mb: Mapping[str, float], lm: Optional[str], kv_planned: int, *,
                  whole_held: Callable, kv_priced: Callable, unloaded) -> float:
    """The most `dev` holds under an eager plan (every component whole there from the start to the end): the figure the
    plan was accepted on and its cache was sized beside (`whole_held`), with that cache as granted. `held_mb`:
    what each component holds as the plan places it, read for the tiled and the streamed ones. `unloaded`: the
    components this request never loads."""
    parts = {n: plan.component_memory[n] for n in held_mb if n not in unloaded}
    granted = kv_planned if lm in parts else 0
    priced = kv_priced(container) if granted else 0
    cut = {*(getattr(plan, "component_tiling", None) or {}), *(getattr(plan, "component_stream", None) or {})} & held_mb.keys()
    whole = whole_held(plan.strategy, parts, priced, container, dev, {n: held_mb[n] for n in cut})
    return (whole + granted) / (1024 * 1024)


def held_with_grants_mb(ops: Mapping[str, Callable], plan, container, dev, held_mb: Mapping[str, float],
                        lm: Optional[str], kv_priced: int, kv_planned: int) -> float:
    """The most `dev` holds at one moment under a settled plan that keeps a zero3 component or an expert store there:
    the grant's own peak (`zero3_device_costs`, `zero3_device_peak_mb`) read with every grant in place, so a plan the
    grant fills to its last MB reads as it was granted. Only the component whose pass runs streams a window; the
    others keep their resident part. `held_mb`: what the plan holds of each component the grant does not size, as
    placed: the cost of a tiled or a streamed one."""
    import math
    from types import SimpleNamespace
    mib, where = 1024 * 1024, dev.device_string
    unified = bool(getattr(getattr(dev, "spec", None), "has_unified_memory", False))
    here = {n: a for n, a in plan.components.items() if where in (a.devices or []) and n in plan.component_memory}
    on_card = SimpleNamespace(strategy=plan.strategy, components=here, kv_cache_plan=getattr(plan, "kv_cache_plan", None),
                              component_memory={n: plan.component_memory[n] for n in here})
    cut = {*(getattr(plan, "component_tiling", None) or {}), *(getattr(plan, "component_stream", None) or {})} & held_mb.keys()
    granted, windows = {}, {}
    for n, a in here.items():
        if n in held_mb:
            continue
        resident = float(a.resident_weight_mb or 0.0)
        granted[n] = int((resident + float(a.expert_cache_mb or 0.0)) * mib)
        weight_mb = plan.component_memory[n].weight_mb * dev.get_cost_multiplier(ops["comp_dtype"](container, n))
        if str(a.strategy) == "zero3" and not unified and resident < weight_mb:
            windows[n] = _zw_window_mb(ops["zero3_blocks"](container, n), resident)
    costs = zero3_device_costs(
        on_card, {where: dev}, dev, None, granted, lm, kv_priced, kv_planned, is_unified=lambda _where, _profile: unified,
        live_act_mb=ops["live_act_mb"], graph_constants_mb=ops["graph_constants_mb"], comp_dtype=ops["comp_dtype"],
        dealt_mb=ops["dealt_mb"], container=container,
    )
    costs.update({n: int(held_mb[n] * mib) for n in cut})
    window_bytes = {n: int(math.ceil(w * mib)) for n, w in windows.items()}
    return max(zero3_device_peak_mb(ops, on_card, container, dev, costs, lm, kv_planned, n, granted_windows=window_bytes,
                                    self_window_mb=windows.get(n, 0.0)) for n in here)


def zero3_device_room(
    ops: Mapping[str, Callable], plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    name: str, window_mb: float, granted_windows: Optional[Mapping[str, int]] = None,
) -> Tuple[float, float]:
    """Return `(held_mb, room_mb)` for `name`, charging co-resident granted zero3 windows on `dev`."""
    costs = zero3_device_costs(
        plan, by_name, dev, profile, granted, lm, kv_priced, kv_planned,
        is_unified=ops["is_unified"], live_act_mb=ops["live_act_mb"],
        graph_constants_mb=ops["graph_constants_mb"], comp_dtype=ops["comp_dtype"],
        dealt_mb=ops["dealt_mb"], container=container,
    )
    windows = _resolve_granted_windows(ops, plan, dev, profile, container, granted, granted_windows)
    ungranted = _ungranted_peer_windows(ops, plan, dev, profile, container, granted, name)
    held_mb = zero3_device_peak_mb(
        ops, plan, container, dev, costs, lm, kv_planned, name,
        granted_windows=windows, self_window_mb=0.0, ungranted_windows=ungranted,
    )
    peak_mb = zero3_device_peak_mb(
        ops, plan, container, dev, costs, lm, kv_planned, name,
        granted_windows=windows, self_window_mb=window_mb, ungranted_windows=ungranted,
    )
    return held_mb, ops["usable_mb"](dev) - peak_mb


def _peer_held_mb(
    ops: Mapping[str, Callable], z3, name: str, plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    granted_windows: Optional[Mapping[str, int]] = None, self_window_mb: float = 0.0,
    include_peer_windows: bool = True,
    peer_floors: Optional[Mapping[str, int]] = None,
    extra_windows: Optional[Mapping[str, int]] = None,
) -> Optional[float]:
    """Device MB held around `name` when ungranted store-capable peers reserve their minimum device floors."""
    peers = peer_floors if peer_floors is not None else peer_store_device_floors(
        z3, name, plan, by_name, dev, container,
        granted=granted, floor_fn=ops["floor"], comp_dtype_fn=ops["comp_dtype"],
    )
    if not peers:
        return None
    p_granted = {**granted, **peers}
    p_costs = zero3_device_costs(
        plan, by_name, dev, profile, p_granted, lm, kv_priced, kv_planned,
        is_unified=ops["is_unified"], live_act_mb=ops["live_act_mb"],
        graph_constants_mb=ops["graph_constants_mb"], comp_dtype=ops["comp_dtype"],
        dealt_mb=ops["dealt_mb"], container=container,
    )
    windows = _resolve_granted_windows(ops, plan, dev, profile, container, granted, granted_windows) if include_peer_windows else {}
    if include_peer_windows:
        ungranted = extra_windows if extra_windows is not None else _ungranted_peer_windows(ops, plan, dev, profile, container, p_granted, name)
    else:
        ungranted = {}
    return zero3_device_peak_mb(
        ops, plan, container, dev, p_costs, lm, kv_planned, name,
        granted_windows=windows, self_window_mb=self_window_mb, ungranted_windows=ungranted,
    )


def _solo_store_avail_mb(
    ops: Mapping[str, Callable], plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    name: str, room_mb: float, window_mb: float, windows: Mapping[str, int],
) -> float:
    """Room available on `dev` for `name`'s store before peer store floor reservations."""
    avail = room_mb + window_mb
    ungranted = _ungranted_peer_windows(ops, plan, dev, profile, container, granted, name)
    if not windows and not ungranted:
        return avail
    _, w_room = zero3_device_room(
        ops, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
        name, 0.0, granted_windows=windows,
    )
    return min(avail, w_room)


def _unified_expert_store_room_fraction(dev) -> float:
    """`memory.unified_expert_store_room_fraction` of `dev`'s vendor file as it resolves (its own figure, else the
    engine's policy, `config/vendors/policies.yml`)."""
    from neurobrix.triton.prism.attention_scratch import vendor_memory
    share = vendor_memory(dev.spec).get("unified_expert_store_room_fraction")
    if share is None or not 0.0 < float(share) <= 1.0:
        raise ValueError(f"ZERO FALLBACK: memory.unified_expert_store_room_fraction of {dev.spec.brand}/{dev.spec.architecture} "
                         f"is {share!r}; a share in (0, 1] is stated in its vendor file or in policies.yml")
    return float(share)


def store_budget_with_peers(
    ops: Mapping[str, Callable], z3, name: str, plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    room_mb: float, window_mb: float, weight_mb: float, mult: float,
    granted_windows: Optional[Mapping[str, int]] = None,
):
    """Size `name`'s expert store reserving peer store minimum device floors on the same card first."""
    windows = _resolve_granted_windows(ops, plan, dev, profile, container, granted, granted_windows)
    avail = _solo_store_avail_mb(
        ops, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
        name, room_mb, window_mb, windows,
    )
    store = ops["store_budget"](name, weight_mb, avail, mult)
    if store is None:
        return None
    p_held = _peer_held_mb(
        ops, z3, name, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
        granted_windows=windows, self_window_mb=0.0,
    )
    floor = ops["floor"](name, weight_mb, mult)
    if p_held is None:
        if floor is not None and store[1] < floor[1]:
            return None
        chosen = store
    else:
        p_store = ops["store_budget"](name, weight_mb, ops["usable_mb"](dev) - p_held, mult)
        if p_store is None or (floor is not None and p_store[1] < floor[1]):
            return None
        chosen = p_store
    if ops["is_unified"](dev.device_string, profile):
        dense_mb, cache_mb = chosen
        floor_mb = floor[1] if floor is not None else 0.0
        frac = _unified_expert_store_room_fraction(dev)
        cap_mb = max(floor_mb, max(0.0, room_mb - dense_mb) * frac)
        if cache_mb > cap_mb:
            chosen = (dense_mb, float(cap_mb))
    return chosen


def _feasible_peer_routes(
    ops: Mapping[str, Callable], z3, name: str, plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    windows: Mapping[str, int], window_mb: float,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Split ungranted store-capable peers into feasible store floors and ordinary-window fallbacks."""
    import math
    mib = 1024 * 1024
    usable = ops["usable_mb"](dev)
    extra_windows = _ungranted_peer_windows(ops, plan, dev, profile, container, granted, name)
    peer_floors = peer_store_device_floors(
        z3, name, plan, by_name, dev, container,
        granted=granted, floor_fn=ops["floor"], comp_dtype_fn=ops["comp_dtype"],
    )
    feasible: Dict[str, int] = {}
    for peer, floor_b in peer_floors.items():
        p_costs = zero3_device_costs(
            plan, by_name, dev, profile, {**granted, **feasible, peer: floor_b}, lm, kv_priced, kv_planned,
            is_unified=ops["is_unified"], live_act_mb=ops["live_act_mb"],
            graph_constants_mb=ops["graph_constants_mb"], comp_dtype=ops["comp_dtype"],
            dealt_mb=ops["dealt_mb"], container=container,
        )
        peak_mb = zero3_device_peak_mb(
            ops, plan, container, dev, p_costs, lm, kv_planned, name,
            granted_windows=windows, self_window_mb=window_mb, ungranted_windows=extra_windows,
        )
        if peak_mb <= usable:
            feasible[peer] = floor_b
        else:
            w_mb = streaming_window_mb(ops, container, peer, dev, profile)
            if w_mb > 0:
                extra_windows[peer] = int(math.ceil(w_mb * mib))
    return feasible, extra_windows


def zero3_room_with_peers(
    ops: Mapping[str, Callable], z3, name: str, plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Mapping[str, int], lm: Optional[str], kv_priced: int, kv_planned: int,
    held_mb: float, room_mb: float, window_mb: float, weight_mb: float, mult: float,
    granted_windows: Optional[Mapping[str, int]] = None,
) -> Tuple[float, float, float, float]:
    """Return `(base_held_mb, base_room_mb, peer_held_mb, peer_room_mb)` for zero3 fallback."""
    windows = _resolve_granted_windows(ops, plan, dev, profile, container, granted, granted_windows)
    feasible, extra_windows = _feasible_peer_routes(
        ops, z3, name, plan, by_name, dev, profile, container,
        granted, lm, kv_priced, kv_planned, windows, window_mb,
    )
    usable = ops["usable_mb"](dev)
    if feasible:
        p_base = _peer_held_mb(
            ops, z3, name, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
            granted_windows=windows, self_window_mb=0.0, include_peer_windows=False,
            peer_floors=feasible, extra_windows=extra_windows,
        )
        p_held = _peer_held_mb(
            ops, z3, name, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
            granted_windows=windows, self_window_mb=0.0, include_peer_windows=True,
            peer_floors=feasible, extra_windows=extra_windows,
        )
        p_peak = _peer_held_mb(
            ops, z3, name, plan, by_name, dev, profile, container, granted, lm, kv_priced, kv_planned,
            granted_windows=windows, self_window_mb=window_mb, include_peer_windows=True,
            peer_floors=feasible, extra_windows=extra_windows,
        )
        return p_base, usable - p_base, p_held, usable - p_peak
    costs = zero3_device_costs(
        plan, by_name, dev, profile, granted, lm, kv_priced, kv_planned,
        is_unified=ops["is_unified"], live_act_mb=ops["live_act_mb"],
        graph_constants_mb=ops["graph_constants_mb"], comp_dtype=ops["comp_dtype"],
        dealt_mb=ops["dealt_mb"], container=container,
    )
    base_held = zero3_device_peak_mb(ops, plan, container, dev, costs, lm, kv_planned, name)
    if not windows and not extra_windows:
        return base_held, usable - base_held, held_mb, room_mb
    w_held = zero3_device_peak_mb(
        ops, plan, container, dev, costs, lm, kv_planned, name,
        granted_windows=windows, self_window_mb=0.0, ungranted_windows=extra_windows,
    )
    w_peak = zero3_device_peak_mb(
        ops, plan, container, dev, costs, lm, kv_planned, name,
        granted_windows=windows, self_window_mb=window_mb, ungranted_windows=extra_windows,
    )
    return base_held, usable - base_held, max(held_mb, w_held), min(room_mb, usable - w_peak)


def discrete_store_can_read_files(
    container, topologies: Mapping,
    mode: str, comp_name: str, comp_alloc, can_read_fn: Callable, engine_of_fn: Callable,
) -> bool:
    """True when `comp_name` can read its routed experts from the container's files."""
    topo = (topologies or {}).get(comp_name)
    return bool(can_read_fn(topo, container, comp_alloc.dtype, engine_of_fn(mode)))


def place_discrete_stores(
    discrete_stores, profile, place_fn: Callable,
    container=None, topologies: Optional[Mapping] = None,
    mode: str = "compiled",
    can_read_fn: Optional[Callable] = None, engine_of_fn: Optional[Callable] = None,
) -> None:
    """Reserve dense host weights only for file-compatible stores before assigning host pinning;
    incompatible stores keep full routed-weight reservations until pinned."""
    cpu = getattr(profile, "cpu", None)
    if cpu and cpu.ram_mb > 0:
        for name, alloc, _mult in discrete_stores:
            if can_read_fn is None or discrete_store_can_read_files(
                container, topologies or {}, mode, name, alloc,
                can_read_fn, engine_of_fn,
            ):
                alloc.expert_host_pinned_mb = 0.0
    for name, alloc, mult in discrete_stores:
        place_fn(name, alloc, mult)


def apply_unified_expert_files(
    alloc, plan, name: str, store, usable_mb: float, held_mb: float, room_mb: float,
    consts_mb: float, mib: int = 1024 * 1024,
) -> None:
    """Validate card room and update plan memory for a unified file-backed expert store."""
    if store is None:
        raise UnifiedExpertStoreRoomError(
            f"ZERO FALLBACK: '{name}' was placed as an expert store on {alloc.device} and its "
            f"room is {room_mb:.0f} MB (usable {usable_mb:.0f} MB - held "
            f"{held_mb:.0f} MB with the KV cache as planned), below its dense part and the "
            f"widest top_k experts - the floor it was accepted at"
        )
    alloc.expert_files = True
    m = plan.component_memory[name]
    before_mb = alloc.memory_mb
    alloc.memory_mb = m.activation_mb + m.overhead_bytes / mib + store[0] + store[1] + consts_mb
    plan.total_memory_mb += alloc.memory_mb - before_mb


def apply_zero3_residency(
    ops: Mapping[str, Callable], z3, name: str, plan, by_name: Mapping[str, Any], dev, profile, container,
    granted: Dict[str, int], residency: Dict[str, str], lm: Optional[str], kv_priced: int, kv_planned: int,
    held_mb: float, room_mb: float, window_mb: float, weight_mb: float, mult: float, mib: int = 1024 * 1024,
    granted_windows: Optional[Mapping[str, int]] = None,
) -> None:
    """Grant ordinary zero3 residency leaving room for peer floors, co-resident windows, and non-block weights."""
    import math
    base_held, base_room, peer_held, peer_room = zero3_room_with_peers(
        ops, z3, name, plan, by_name, dev, profile, container,
        granted, lm, kv_priced, kv_planned, held_mb, room_mb, window_mb, weight_mb, mult,
        granted_windows=granted_windows,
    )
    alloc = plan.components[name]
    usable = ops["usable_mb"](dev)
    peer_cap = usable - peer_held
    blocks = ops["zero3_blocks"](container, name)
    who = f"'{name}' on {alloc.device} (usable {usable:.0f} MB - held {base_held:.0f} MB with the KV cache as planned)"
    resident, eff_win = zero3_grant_mb(blocks, base_room, weight_mb, who)
    if resident > peer_cap:
        resident = float(int(max(0.0, peer_cap)))
        eff_win = _zw_window_mb(blocks, resident)
        if resident + eff_win > base_room:
            resident = float(int(max(0.0, min(resident, base_room - eff_win))))
            eff_win = _zw_window_mb(blocks, resident)
        if resident + eff_win > base_room:
            raise Zero3GrantRefused(
                f"zero3 grant refused: {who} streams its weights through a {eff_win:.0f} MB window and its "
                f"room there is {max(base_room, 0.0):.0f} MB: nothing of it stays resident and the window does not fit"
            )
    alloc.resident_weight_mb = resident
    granted[name] = int(alloc.resident_weight_mb * mib)
    if isinstance(granted_windows, dict) and alloc.strategy == "zero3" and eff_win > 0 and alloc.resident_weight_mb < weight_mb:
        granted_windows[name] = int(math.ceil(eff_win * mib))
    residency[name] = f"usable {usable:.0f} MB - held {base_held:.0f} MB - window {eff_win:.0f} MB"
    cap_zero3_op_split_residency(name, alloc, plan, dev, weight_mb, blocks, ops.get("zero3_op_split_priced"), granted, granted_windows, residency, mib, priced_op_split_cuts=ops.get("priced_op_split_cuts"))


def _is_zero3_alloc(alloc) -> bool:
    """Whether `alloc` (tuple or ComponentAllocation) is a zero3 placement."""
    dev = alloc[0] if isinstance(alloc, tuple) else getattr(alloc, "device", "")
    return (isinstance(dev, str) and dev.startswith("zero3:")) or getattr(alloc, "strategy", None) == "zero3"


def resolve_zero3_op_split_target(
    comp_name: str, alloc, device_caps: Mapping[str, int], include_zero3,
    profile, is_unified: Callable, window_fn: Callable, container,
    component_memory: Optional[Mapping[str, Any]] = None,
) -> Optional[Tuple[int, int]]:
    """Return `(comp_vram_bytes, c3_resident_bytes)` for `_detect_operation_split_pairs`, or None to skip.

    For `zero3:` allocations, skips unless `comp_name in include_zero3` (Echelon 0/1 inertia), skips
    unified-memory devices (Metal), and prices `_c3_resident = resident_weight_mb + window_mb` bounded
    by `weight_bytes` (never whole weights).
    """
    assigned = alloc[0] if isinstance(alloc, tuple) else alloc.device
    if _is_zero3_alloc(alloc):
        if comp_name not in include_zero3:
            return None
        raw = assigned[len("zero3:"):] if isinstance(assigned, str) and assigned.startswith("zero3:") else assigned
        if is_unified(raw, profile):
            return None
        comp_vram = device_caps.get(raw, 0)
        if comp_vram == 0:
            return None
        res_mb = float(getattr(alloc, "resident_weight_mb", 0.0) or 0.0)
        win_mb = float(window_fn(container, comp_name, res_mb))
        c3_res = int((res_mb + win_mb) * 1024 * 1024)
        if component_memory and comp_name in component_memory:
            c3_res = min(c3_res, int(component_memory[comp_name].weight_bytes))
        return comp_vram, c3_res
    comp_vram = device_caps.get(assigned, 0)
    if comp_vram == 0:
        return None
    c3_res = int(getattr(alloc, "memory_mb", 0) * 1024 * 1024) if not isinstance(alloc, tuple) else 0
    return comp_vram, c3_res


def cap_zero3_op_split_residency(
    name: str, alloc, plan, dev, weight_mb: float, blocks: dict,
    z3_priced: Optional[Mapping[str, Tuple[int, str]]],
    granted: Dict[str, int], granted_windows: Optional[Mapping[str, int]],
    residency: Dict[str, str], mib: int = 1024 * 1024,
    *, priced_op_split_cuts: Optional[Mapping[str, int]] = None,
) -> None:
    """Re-verify an operation-split zero3 component against its real op budget after
    resident-weight granting (Order 504 Amendment D): if `_c3_resident = resident_weight_mb + window_mb`
    pushes the cut operation over `op_budget_bytes`, lower `resident_weight_mb` (never ship a plan
    with a known overflow; refuse via `Zero3GrantRefused` if even 0 resident MB overflows)."""
    import math
    from neurobrix.triton import operation_split_sizes as op_sizes

    if alloc.strategy != "zero3" or not ((z3_priced and name in z3_priced) or (priced_op_split_cuts and name in priced_op_split_cuts)):
        return
    comp_vram = int(dev.spec.memory_mb * mib)
    res_mb = float(getattr(alloc, "resident_weight_mb", 0.0) or 0.0)
    eff_win = float(_zw_window_mb(blocks, res_mb))
    comp_w_bytes = int(plan.component_memory[name].weight_bytes)
    c3_res_bytes = min(int((res_mb + eff_win) * mib), comp_w_bytes)
    if z3_priced and name in z3_priced:
        split_peak_bytes = int(z3_priced[name][0])
    elif priced_op_split_cuts and name in priced_op_split_cuts:
        if int(priced_op_split_cuts[name]) <= op_sizes.op_budget_bytes(comp_vram, c3_res_bytes):
            return
        split_peak_bytes = int(plan.component_memory[name].activation_bytes)
    else:
        return
    if split_peak_bytes <= op_sizes.op_budget_bytes(comp_vram, c3_res_bytes):
        return
    op_budget_zero_mb = op_sizes.op_budget_bytes(comp_vram, 0) / mib
    split_peak_mb = split_peak_bytes / mib
    capped = float(int(max(0.0, op_budget_zero_mb - split_peak_mb - eff_win)))
    eff_win = float(_zw_window_mb(blocks, capped))
    if capped + eff_win + split_peak_mb > op_budget_zero_mb:
        capped = float(int(max(0.0, op_budget_zero_mb - split_peak_mb - eff_win)))
        eff_win = float(_zw_window_mb(blocks, capped))
    final_c3 = min(int((capped + eff_win) * mib), comp_w_bytes)
    final_budget = op_sizes.op_budget_bytes(comp_vram, final_c3)
    if split_peak_bytes > final_budget:
        raise Zero3GrantRefused(
            f"zero3 op-split grant refused: '{name}' on {alloc.device} has split op peak "
            f"{split_peak_mb:.0f} MB over op budget {max(final_budget / mib, 0.0):.0f} MB "
            f"(window {eff_win:.0f} MB)"
        )
    alloc.resident_weight_mb = capped
    granted[name] = int(alloc.resident_weight_mb * mib)
    if isinstance(granted_windows, dict) and eff_win > 0 and alloc.resident_weight_mb < weight_mb:
        granted_windows[name] = int(math.ceil(eff_win * mib))
    residency[name] = (
        f"op-split cap: op_budget {op_budget_zero_mb:.0f} MB - split_peak {split_peak_mb:.0f} MB "
        f"- window {eff_win:.0f} MB"
    )


def attach_zero3_op_split_plans(plan, solver_state: Mapping[str, Any]) -> None:
    """Attach winning operation_split rung plans and Echelon 2 zero3 operation_split plans onto `plan`."""
    from_rung = solver_state.get("_operation_split_from_rung")
    if from_rung:
        plan.operation_split = {**(plan.operation_split or {}), **from_rung}
    from_z3 = solver_state.get("_zero3_op_split_plans")
    if from_z3:
        keep = {
            cn: op_p for cn, op_p in from_z3.items()
            if cn in plan.components and plan.components[cn].strategy == "zero3"
        }
        if keep:
            plan.operation_split = {**(plan.operation_split or {}), **keep}



def memory_for_zero3_candidate(
    component_memory: Mapping[str, Any], strat_allocs: Mapping[str, Any],
    z3_priced: Optional[Mapping[str, Tuple[int, str]]],
) -> Mapping[str, Any]:
    """Apply Echelon 2 cut activation memory ONLY to components placed under `zero3:`,
    keeping host/CPU and non-zero3 candidates on their exact uncut `component_memory`."""
    import dataclasses as _dc

    if not z3_priced or not strat_allocs:
        return component_memory
    priced_map = {n: v for n, v in z3_priced.items() if n in strat_allocs and _is_zero3_alloc(strat_allocs[n])}
    if not priced_map:
        return component_memory
    return {
        n: (_dc.replace(m, activation_bytes=priced_map[n][0], peak_op_uid=priced_map[n][1],
                        activation_estimate_bytes=None)
            if n in priced_map else m)
        for n, m in component_memory.items()
    }


def zero3_op_split_components(
    plan, container, neural_components, profile, input_config,
    solver_state: Mapping[str, Any], ops: Mapping[str, Callable],
) -> frozenset:
    """Discrete `zero3:` components of `plan` handed to Step 7b `_detect_operation_split_pairs`:
    either `_compute_memory` lowered their price via an op-split cut (`_priced_op_split_cuts`,
    which `_detect_operation_split_pairs` then filters at the real `op_budget_bytes`), or they
    have a 3-D convolution exceeding `op_budget_bytes(comp_vram, _c3_resident)`.
    Always empty on unified memory (Metal) and for `zero3:` components whose uncut ops already fit."""
    from neurobrix.triton import operation_split_sizes as op_sizes
    from neurobrix.triton.prism.profiler import ActivationProfiler

    if any(getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or ())):
        return frozenset()
    device_caps = {dev.get_device_string(): int(dev.memory_mb * 1024 * 1024) for dev in profile.devices}
    priced_cuts = solver_state.get("_priced_op_split_cuts") or {}
    include = set()
    for comp in neural_components:
        alloc = plan.components.get(comp.name)
        if alloc is None or not _is_zero3_alloc(alloc):
            continue
        raw = alloc.device[len("zero3:"):] if isinstance(alloc.device, str) and alloc.device.startswith("zero3:") else alloc.device
        if ops["is_unified"](raw, profile):
            continue
        comp_vram = device_caps.get(raw, 0)
        if comp_vram == 0:
            continue
        res_mb = float(getattr(alloc, "resident_weight_mb", 0.0) or 0.0)
        win_mb = float(ops["window_mb"](container, comp.name, res_mb))
        c3_res = int((res_mb + win_mb) * 1024 * 1024)
        if comp.name in plan.component_memory:
            c3_res = min(c3_res, int(plan.component_memory[comp.name].weight_bytes))
        budget = op_sizes.op_budget_bytes(comp_vram, c3_res)
        if comp.name in priced_cuts:
            include.add(comp.name)
            continue
        if comp.graph is not None:
            exec_comp = ops["graph_as_executed"](comp, container)
            profiler = ActivationProfiler(exec_comp.graph)
            dtype_bytes = ops["itemsize"](ops["run_dtype"](comp.name))
            if ops["conv3d_chunk_uids"](exec_comp, profiler, input_config, dtype_bytes, budget):
                include.add(comp.name)
    return frozenset(include)


def record_priced_op_split_cut(
    solver_state: Dict[str, Any], comp_name: str, has_cut: bool, uncut_bytes: int, tiled_bytes: int,
) -> None:
    """Record `comp_name`'s uncut activation peak when `_compute_memory` reduced its price via an op-split cut."""
    if has_cut and tiled_bytes < uncut_bytes:
        solver_state.setdefault("_priced_op_split_cuts", {})[comp_name] = int(uncut_bytes)


def detect_and_attach_operation_splits(
    plan, allocations, container, neural_components, profile, input_config,
    solver_state: Dict[str, Any], ops: Mapping[str, Callable],
) -> None:
    """Step 7b: detect operation splits (including discrete `zero3:` components whose price relied on a cut
    or whose 3-D conv exceeds `op_budget_bytes`) and attach any Echelon 2 zero3 operation_split plans."""
    z3_inc = zero3_op_split_components(plan, container, neural_components, profile, input_config, solver_state, ops)
    detect_allocs = {k: plan.components[k] if k in z3_inc and k in plan.components else v for k, v in allocations.items()}
    plan.operation_split = ops["detect"](
        container, neural_components, detect_allocs, profile, input_config,
        include_zero3_components=z3_inc, component_memory=plan.component_memory,
    )
    attach_zero3_op_split_plans(plan, solver_state)


def _collect_zero3_op_splits(
    ops: Mapping[str, Callable], solver_state: Mapping[str, Any],
    container, neural_components, input_config, profile, component_memory, largest, usable: float,
    force_retry: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Tuple[int, str]]]:
    """Scan components that cannot fit whole on `largest` and collect OperationSplitPlans that cut activations."""
    import dataclasses as _dc
    from neurobrix.core.memory.observed_demand import tiled_peak_at_observed
    from neurobrix.triton.prism.zero3_window import zero3_admission_mb

    split_mem = dict(component_memory)
    split_plans: Dict[str, Any] = {}
    split_priced: Dict[str, Tuple[int, str]] = {}
    for comp in neural_components:
        mem = component_memory.get(comp.name)
        if mem is None:
            continue
        mult = largest.get_cost_multiplier(ops["comp_dtype"](container, comp.name))
        held_w = mem.weight_mb * mult
        live_act = ops["live_act_mb"](mem, largest)
        if held_w + live_act <= usable:
            continue
        z3_adm = zero3_admission_mb(
            ops["window_mb"](container, comp.name, 0.0),
            ops["floor"](comp.name, held_w, mult),
            usable - live_act,
            held_w,
        )
        if not force_retry and live_act + z3_adm <= usable:
            continue
        hyp = {comp.name: (f"zero3:{largest.device_string}", {})}
        detected = ops["detect"](container, [comp], hyp, profile, input_config, frozenset({comp.name}), component_memory)
        op_plan = detected.get(comp.name)
        if op_plan is None or op_plan.is_empty():
            continue
        peak_b, at = tiled_peak_at_observed(
            solver_state.get("_oom_observed"), comp.name, mem,
            *ops["tiled_peak"](container, comp.name, op_plan, profile, input_config),
        )
        if peak_b < mem.activation_bytes:
            split_mem[comp.name] = _dc.replace(
                mem, activation_bytes=int(peak_b), peak_op_uid=str(at), activation_estimate_bytes=None,
            )
            split_plans[comp.name] = op_plan
            split_priced[comp.name] = (int(peak_b), str(at))
    return split_mem, split_plans, split_priced


def _snapshot_rung_state(solver_state: Dict[str, Any], rung_state_keys) -> Callable[[], None]:
    """Snapshot `_RUNG_STATE` + `_declined` and return a restore callback that also deletes absent keys."""
    import copy as _copy

    all_keys = (*rung_state_keys, "_declined")
    saved = {k: _copy.deepcopy(solver_state[k]) for k in all_keys if k in solver_state}
    absent = [k for k in all_keys if k not in solver_state]

    def _restore():
        solver_state.update(saved)
        for k in absent:
            solver_state.pop(k, None)
        return None

    return _restore


def try_zero3_with_operation_split(
    ops: Mapping[str, Callable], solver_state: Dict[str, Any], rung_state_keys,
    candidates, container, neural_components, input_config, profile,
    component_memory, devices, shard_sizes, strategies, *, force_retry: bool = False,
):
    """Echelon 2 (Order 504): combine OperationSplitter with zero3 weight streaming when no
    Echelon 0 or Echelon 1 all-accelerator plan fits. Never runs on unified memory (Metal),
    never touches plans or zero3 components that already fit without operation split."""
    import os as _os

    if (_os.environ.get("NBX_FORCE_STRATEGY")
            or not devices or not neural_components
            or any(getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or ()))
            or any(getattr(d.spec, "has_unified_memory", False) for d in devices)
            or all(str(getattr(d, "device_string", "")).startswith("cpu") for d in devices)):
        return None
    if not force_retry and any(ops["holds_on_accelerator"](c) for c in candidates):
        return None
    largest = max(devices, key=lambda d: d.capacity_mb)
    if ops["is_unified"](largest.device_string, profile):
        return None
    usable = ops["usable_mb"](largest)
    if usable <= 0:
        return None

    _restore = _snapshot_rung_state(solver_state, rung_state_keys)

    split_mem, split_plans, split_priced = _collect_zero3_op_splits(
        ops, solver_state, container, neural_components, input_config, profile,
        component_memory, largest, usable, force_retry,
    )
    rung2_strats = [(n, fn) for n, fn in strategies if n in ("lazy_sequential", "zero3")]
    if not split_plans or not rung2_strats:
        return _restore()
    solver_state["_zero3_op_split_plans"] = split_plans
    solver_state["_zero3_op_split_priced"] = split_priced
    split_sorted = sorted(split_mem.items(), key=lambda x: -x[1].total_bytes)
    new_cands = ops["evaluate"](rung2_strats, split_sorted, split_mem, ops["prepare_devices"](profile), shard_sizes, profile, container)
    accel = [c for c in new_cands if ops["holds_on_accelerator"](c)]
    if not accel:
        return _restore()
    host_cands = [c for c in candidates if not ops["holds_on_accelerator"](c)]
    return accel + host_cands


def settle_rung2_retry(
    ops: Mapping[str, Callable], solver_state: Dict[str, Any], rung_state_keys,
    container, neural_components, input_config, profile,
    component_memory, component_dtypes, devices, shard_sizes, strategies,
    order_candidates_fn: Callable, cc_with_its_own: Callable, make_policy_fn: Callable,
):
    """Post-settlement Echelon 2 retry when every Echelon 0/1 accelerator candidate was rejected
    by KV cache or settled host budget. Restores full `_RUNG_STATE` + `_declined` on failure."""
    _restore = _snapshot_rung_state(solver_state, rung_state_keys)

    r2_cands = ops["try_rung2"](
        [], container, neural_components, input_config, profile,
        component_memory, devices, shard_sizes, strategies, True,
    )
    if r2_cands is None:
        return _restore()
    r2_ranked = order_candidates_fn(r2_cands, {})
    for r2_score, r2_name, r2_allocs, r2_devs in cc_with_its_own(solver_state, r2_ranked):
        if ops["declined_why"](r2_name) is not None:
            continue
        r2_kv, r2_kv_left = None, None
        r2_mem = memory_for_zero3_candidate(component_memory, r2_allocs, solver_state.get("_zero3_op_split_priced"))
        if solver_state.get("_needs_kv_cache"):
            r2_kv, r2_no, r2_kv_left = ops["candidate_cache"](r2_name, r2_allocs, r2_devs, container, r2_mem, profile)
            if r2_no is not None:
                continue
        r2_plan, r2_cm, _why = settle_candidate_host_budget(
            ops["build_plan"], ops["settle_zero3"], ops["host_ledger"], solver_state,
            container, r2_name, r2_allocs, r2_devs, component_memory, component_dtypes,
            r2_kv, profile, solver_state.get("_operation_split_priced"),
        )
        if r2_plan is not None:
            if r2_kv is not None:
                solver_state["_state_policy"] = make_policy_fn(r2_kv.memory_bytes)
            reason = ops["explain_choice"](r2_name, r2_score, r2_ranked, profile)
            solver_state["_selection_reason"] = reason
            r2_plan.selection_reason = reason
            return r2_plan, r2_allocs, r2_name, r2_devs, r2_cm, r2_kv, r2_kv_left
    return _restore()
