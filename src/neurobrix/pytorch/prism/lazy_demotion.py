"""Phase-overflow MoE demotion helper for `PrismSolver._try_lazy_sequential`."""
from __future__ import annotations

import logging
from typing import Dict, Optional


def lazy_phase_costs(ops: Dict, container, allocations: Dict, mem_of: Dict, dev) -> Optional[Dict[str, int]]:
    """Per-component byte costs on `dev` for `_try_lazy_sequential`, or None if unjudged or fewer than 2.

    An allocation here is `(device string, shard map)`: `"cuda:0"` a component held on the card, `"zero3:cuda:0"`
    one whose blocks stream (it holds its activations); any other form (an expert store, shards) has its
    resident part settled only when the plan is built - the phases are then not judged here.
    """
    costs, judged = {}, True
    tiling_map, stream_map = ops["tiling"] or {}, ops["stream"] or {}
    for n, a in allocations.items():
        where = a[0] if isinstance(a, tuple) else str(a)
        if where == dev.device_string:
            tiling, stream = tiling_map.get(n), stream_map.get(n)
            if tiling is not None:
                held = ops["tiled_mb"](container, n, mem_of[n], dev, tiling)
            elif stream is not None:
                held = (mem_of[n].weight_mb * dev.get_cost_multiplier(ops["comp_dtype"](container, n))
                        + float(stream["activation_bytes"]) / (1024 * 1024))
            else:
                held = ops["whole_mb"](container, n, mem_of[n], dev)
            costs[n] = int(held * 1024 * 1024)
        elif where == f"zero3:{dev.device_string}":
            costs[n] = int(ops["live_act_mb"](mem_of[n]) * 1024 * 1024)
        elif dev.device_string in where:
            judged = False
    if not judged or len(costs) < 2:
        return None
    return costs


def resolve_lazy_phase_overflow(ops: Dict, container, allocations: Dict, mem_of: Dict, dev,
                                devices, shard_sizes, profile) -> bool:
    """Ensure `dev`'s dearest phase fits `room`, demoting overflowing routed-MoE components to `zero3:<dev>`."""
    costs = lazy_phase_costs(ops, container, allocations, mem_of, dev)
    if costs is None:
        return True
    peak_mb = ops["phase_peak"](container, costs)
    # the card's budget less the smallest drain the Triton hot loop keeps (`_deferred_drain_floor_mb`, 0 under
    # compiled): both facts. Measured 2026-10-27 on an idle V100-16GB (budget 15 845, floor 256 -> 15 589):
    # MiniCPM-o-4_5 decode phase 15 477 + 296 MB of tower outputs carried = 15 773 (the run needed ~15 859:
    # OOM) declines; Janus-Pro-7B's 15 034 (the run held 14 717) stays lazy. The single-component part
    # (`_usable_mb`, 12 670) declined Janus too and made it 3.7x slower under zero3.
    room = float(dev.budget_mb) - ops["drain_floor"](dev)
    tiling_map, stream_map = ops["tiling"] or {}, ops["stream"] or {}
    attempted = set()
    while peak_mb > room:
        whole_on_dev = [
            n for n, a in allocations.items()
            if n not in attempted
            and (a[0] if isinstance(a, tuple) else str(a)) == dev.device_string
            and tiling_map.get(n) is None
            and stream_map.get(n) is None
        ]
        if not whole_on_dev:
            break
        n_big = max(whole_on_dev, key=lambda n: costs[n])
        attempted.add(n_big)
        mult = dev.get_cost_multiplier(ops["comp_dtype"](container, n_big))
        floor = ops["expert_floor"](n_big, mem_of[n_big].weight_mb * mult, mult)
        if floor is None or floor[1] <= 0:
            break
        demoted = ops["place_comp"](container, n_big, mem_of[n_big], devices, shard_sizes, profile, allow_whole=False)
        if demoted is None or demoted[0] != f"zero3:{dev.device_string}":
            break
        allocations[n_big] = demoted
        costs = lazy_phase_costs(ops, container, allocations, mem_of, dev)
        peak_mb = ops["phase_peak"](container, costs)
    if peak_mb > room:
        logging.getLogger(__name__).debug(
            "Prism: lazy_sequential declined on %s \u2014 the flow's dearest phase holds %.0f MB (its components "
            "as placed, the outputs carried into it) over the card's %.0f MB less the drain floor",
            dev.device_string, peak_mb, room)
        return False
    return True
