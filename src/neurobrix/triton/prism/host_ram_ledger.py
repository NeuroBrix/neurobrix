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
from typing import Any, Callable, Dict, Mapping, Optional

from neurobrix.triton.prism.zero3_window import Zero3GrantRefused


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
    partitions: Optional[Mapping[str, Any]], allocations: Mapping[str, Any], devices, container, *,
    ops: Mapping[str, Callable], mode: str, exclude: Optional[str] = None,
) -> Dict[str, float]:
    """{`decoded_constants:<component>`: MB} of the graph constants a `layer_streaming` plan's pieces keep DECODED on
    the host between their loads (`host_held.decoded_constant`), every piece, held in host RAM or not, until the plan's
    host tier is given back: `layer_partition.piece_constant_bytes` on each streamed component's graph (`partitions`,
    the ones its rung cut), at the store of the device the component streams to (`stores_fp64`) and, under the Triton
    engine, at the dtype its decode keeps from the component's run dtype (`run_dtype`). The ledger's `extra_mb` entries
    for them: priced here only, counted once."""
    from neurobrix.triton.prism.layer_partition import piece_constant_bytes
    graphs = {c.name: getattr(c, "graph", None) for c in container.get_neural_components() or ()} if container else {}
    by_dev = {d.device_string: d for d in devices or ()}
    out: Dict[str, float] = {}
    for name, part in (partitions or {}).items():
        alloc = allocations.get(name)
        if name == exclude or alloc is None or not graphs.get(name):
            continue
        where = alloc[0] if isinstance(alloc, tuple) else str(getattr(alloc, "device", alloc))
        if where not in by_dev:
            raise RuntimeError(f"ZERO FALLBACK: streamed component {name!r} is placed on {where!r}, which is none of "
                               f"the plan's devices {sorted(by_dev)}; its decoded constants cannot be priced")
        fp64 = ops["stores_fp64"](by_dev[where])
        compute = ops["run_dtype"](name) if ops["engine_of"](mode) == "triton" else None
        nbytes = piece_constant_bytes(graphs[name], part, lambda g: ops["constant_bytes"](g, fp64), compute)
        if nbytes > 0:
            out[f"decoded_constants:{name}"] = nbytes / (1024 * 1024)
    return out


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
) -> HostRamLedger:
    """Compute the plan-wide host-RAM ledger for candidate allocations or a settled `ExecutionPlan`: a
    `layer_streaming` plan's streamed pieces held in host RAM (`layer_stream_host_held`) and the constants they keep
    decoded (`decoded_constants_mb` over `stream_partitions`) beside the components' holders."""
    per_comp = {
        name: discrete_entry_host_mb(
            allocations, comp_mem, devices, profile, container, strategy, name, alloc,
            ops=ops, topologies=topologies, mode=mode,
        )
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
        extra_mb=(decoded_constants_mb(stream_partitions, allocations, devices, container, ops=ops, mode=mode,
                                       exclude=exclude) if strategy == "layer_streaming" else None),
        exclude=exclude,
    )


def zero3_device_costs(
    plan, by_name: Mapping[str, Any], dev, profile, granted: Mapping[str, int],
    lm: Optional[str], kv_priced: int, kv_planned: int, *,
    is_unified: Callable, live_act_mb: Callable, graph_constants_mb: Callable, container,
    holding: Optional[str] = None, window_mb: Optional[Callable[[str], float]] = None,
) -> Dict[str, int]:
    """Per-component device byte costs while settling a zero3/expert_store component (`holding`): a zero3 component or
    an expert store its activations and overhead, its grant when it came first, an expert store on a unified device its
    graph constants; a zero3 component granted after `holding` the window of its own pass too (`window_mb`, at no
    residency: its widest) — granted first, a component took every MB beside the later one's activations and left it a
    room under its window, over the usable part while it ran; any other component its whole cost."""
    mib = 1024 * 1024
    costs: Dict[str, int] = {}
    for n, m in plan.component_memory.items():
        a = plan.components.get(n)
        if a is not None and a.strategy in ("zero3", "expert_store"):
            c = int(live_act_mb(m, by_name.get(a.device, dev)) * mib) + int(m.overhead_bytes) + granted.get(n, 0)
            if a.strategy == "expert_store" and is_unified(a.device, profile):
                c += int(graph_constants_mb(container, n, by_name.get(a.device) or dev) * mib)
            if a.strategy == "zero3" and window_mb is not None and n != holding and n not in granted:
                c += int(window_mb(n) * mib)
        else:
            c = int(m.total_bytes)
        if n == lm:
            c = max(c - kv_priced, 0) + kv_planned
        costs[n] = c
    return costs


def settle_candidate_host_budget(
    build_plan: Callable, settle_zero3: Callable, host_ledger: Callable, solver_state: Dict[str, Any],
    container, strat_name: str, strat_allocs, strat_devices,
    component_memory, component_dtypes, kv_cache_plan, profile, op_tiling_priced,
):
    """Build and settle `plan` for a candidate strategy, declining if settled host RAM exceeds `_host_budget_mb`."""
    import copy as _copy
    import dataclasses as _dc

    cand_mem = component_memory
    if strat_name == "op_level_tiling" and op_tiling_priced:
        cand_mem = {
            n: (_dc.replace(m, activation_bytes=op_tiling_priced[n][0], peak_op_uid=op_tiling_priced[n][1])
                if n in op_tiling_priced else m)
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
    except Zero3GrantRefused as exc:
        return _decline(str(exc))
    except RuntimeError as exc:
        if "needs" in str(exc) and "for its dense weights" in str(exc):
            return _decline(str(exc))
        raise
    ledger = host_ledger(
        plan.components, plan.component_memory, strat_devices, profile, container,
        strategy=plan.strategy,
        single_component_only=(plan.strategy == "cpu_streaming"),
        layer_stream_host_held=getattr(plan, "layer_stream_host_held", None),
    )
    if not ledger.fits:
        return _decline(f"settled host RAM {ledger.total_mb:.0f} MB exceeds host budget {ledger.budget_mb:.0f} MB")
    return plan, cand_mem, None
