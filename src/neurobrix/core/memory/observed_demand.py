"""A component's price never below what the card was seen to need where it ran out of device memory in this run.

`PrismSolver.solve_smart(observed=)` carries {component: MB}, the demand the executor recorded at an out-of-memory
(`RuntimeExecutor._observed_demand_mb`, each engine's from its own allocator). A re-plan priced from the estimate alone
derives again the plan the card refuted; priced here, the estimate is the floor and the observation wins where it is
higher. Plain arithmetic over the solver's records: both branches' Prism price with it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Tuple

MB = 1024 * 1024


def observed_activation_bytes(observed: Optional[Mapping[str, float]], name: str,
                              weight_bytes: int, overhead_bytes: int = 0) -> int:
    """The activation bytes `name` was seen to need: its observed demand less its weights and overhead; 0 where
    nothing was observed."""
    mb = (observed or {}).get(name)
    return max(0, int(mb * MB) - int(weight_bytes) - int(overhead_bytes)) if mb else 0


def priced_at_observed(observed: Optional[Mapping[str, float]], component_memory: Dict[str, Any]) -> Dict[str, Any]:
    """`component_memory` with every observed component raised to its observed activation bytes. Raised entries are
    new records: the memory cache keeps the estimate, so a later solve with nothing observed prices from it again.
    Applied to the solve's own request (`PrismSolver._solve_at_rung`); a token-axis slice (`_split_token_axis`) is
    another request, priced from its estimate, and a guidance split (`_split_guidance_batch`) another request for its
    loop's components alone (the PyTorch Prism keeps the others' observations there)."""
    if not observed:
        return component_memory
    priced = dict(component_memory)
    for name, m in component_memory.items():
        seen = observed_activation_bytes(observed, name, m.weight_bytes, m.overhead_bytes)
        if seen > m.activation_bytes:
            priced[name] = replace(m, activation_bytes=seen, activation_estimate_bytes=m.activation_bytes)
    return priced


def arena_activation_mb(memory: Any, factor: float, kv_mb: float) -> float:
    """A component's activation as the Triton arena holds it while it runs whole (`PrismSolver._live_activation_mb`):
    the estimate scaled by the device's arena factor, the KV cache apart; never below a demand observed at a device
    out-of-memory, which the allocator already counted in its own units and is not scaled again."""
    estimate = getattr(memory, "activation_estimate_bytes", None)
    est_mb = memory.activation_mb if estimate is None else estimate / MB
    live = (est_mb - kv_mb) * factor + kv_mb
    return live if estimate is None else max(live, memory.activation_mb)


def declared_activation(memory: Any, declared_bytes: int) -> None:
    """A vendor's declared tiles or chunks (`PrismSolver._declared_streams`) replace the component's estimate; a demand
    observed at a device out-of-memory, made under that same declared run, still floors it."""
    if getattr(memory, "activation_estimate_bytes", None) is None or declared_bytes >= memory.activation_bytes:
        memory.activation_bytes, memory.activation_estimate_bytes = int(declared_bytes), None
    else:
        memory.activation_estimate_bytes = int(declared_bytes)


def tiled_peak_at_observed(observed: Optional[Mapping[str, float]], name: str, memory: Any,
                           peak_bytes: int, at: str) -> Tuple[int, str]:
    """A tiled peak (`PrismSolver._tiled_peak_bytes`) never below the demand observed under the same tiling: the
    tiling the runtime ran is the detector's, so a demand observed there holds whatever the tiled price says."""
    seen = observed_activation_bytes(observed, name, memory.weight_bytes, memory.overhead_bytes)
    return (seen, "its observed out-of-memory") if seen > peak_bytes else (peak_bytes, at)
