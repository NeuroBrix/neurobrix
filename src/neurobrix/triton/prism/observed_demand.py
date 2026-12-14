"""A component's price never below what the card was seen to need where it ran out of device memory in this run.

`PrismSolver.solve_smart(observed=)` carries {component: MB}, the demand the executor recorded at an out-of-memory
(`RuntimeExecutor._observed_demand_mb`). A re-plan priced from the estimate alone derives again the plan the card
refuted; priced here, the estimate is the floor and the observation wins where it is higher.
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
    Applied to the solve's own request only (`PrismSolver._solve_at_rung`): a guidance branch or a token-axis slice
    (`_split_guidance_batch`, `_split_token_axis`) is another request, priced from its estimate."""
    if not observed:
        return component_memory
    priced = dict(component_memory)
    for name, m in component_memory.items():
        seen = observed_activation_bytes(observed, name, m.weight_bytes, m.overhead_bytes)
        if seen > m.activation_bytes:
            priced[name] = replace(m, activation_bytes=seen)
    return priced


def tiled_peak_at_observed(observed: Optional[Mapping[str, float]], name: str, memory: Any,
                           peak_bytes: int, at: str) -> Tuple[int, str]:
    """A tiled peak (`PrismSolver._tiled_peak_bytes`) never below the demand observed under the same tiling: the
    tiling the runtime ran is the detector's, so a demand observed there holds whatever the tiled price says."""
    seen = observed_activation_bytes(observed, name, memory.weight_bytes, memory.overhead_bytes)
    return (seen, "its observed out-of-memory") if seen > peak_bytes else (peak_bytes, at)
