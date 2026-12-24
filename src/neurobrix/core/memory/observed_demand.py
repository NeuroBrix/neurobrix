"""A component's price never below what the card was seen to need where it ran out of device memory.

`PrismSolver.solve_smart(observed=)` carries {component: MB or {"activation_mb": MB}}, the demand the executor
recorded at an out-of-memory (`RuntimeExecutor._observed_demand_mb`, each engine's from its own allocator). A re-plan
priced from the estimate alone derives again the plan the card refuted; priced here, the estimate is the floor and the
observation wins where it is higher.

When a component holds state between its calls (for example KV cache or Zero3 interceptors), `_replan_after_oom`
cannot rebuild it mid-run and exits so the next run plans with the record. `record_persisted` / `load_persisted`
persist the observed activation floor per (model, architecture, component) beside `runtime_growth.json`, in the part
of the store of the branch the engine runs (`calibration.store_dir`), so the
next process invocation genuinely receives the record and plans safely (including for `zero3` / `expert_store`
components whose on-card weights are only a subset of `m.weight_bytes`). Plain arithmetic and stdlib JSON: both
branches' Prism price with it.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

MB = 1024 * 1024

#: measuring method for persisted per-component OOM activation floors; only records of this method are read.
OBSERVED_METHOD = "oom-component-activation-floor-v1"


def path(model: str, engine: str) -> Path:
    """`model`'s record in the part of the store of the branch `engine` runs (`calibration.store_dir`)."""
    from neurobrix import branch_door
    from neurobrix.core.dtype.calibration import store_dir
    return store_dir(model, branch_door.side_of(engine)) / "observed_demand.json"


def load_persisted(model: Optional[str], engine: str, architecture: str) -> Dict[str, float]:
    """Persisted `{component: activation_mb}` floors for `(model, engine, architecture)`, or `{}` if none."""
    if not model or not engine or not architecture:
        return {}
    p = path(model, engine)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}
    per_comp = data.get(str(architecture)) or {}
    if not isinstance(per_comp, dict):
        return {}
    out: Dict[str, float] = {}
    for comp, entry in per_comp.items():
        if isinstance(entry, dict) and entry.get("method") == OBSERVED_METHOD:
            mb = float(entry.get("activation_mb", 0.0) or 0.0)
            if mb > 0.0:
                out[str(comp)] = mb
    return out


def record_persisted(model: Optional[str], engine: str, architecture: str,
                     component: str, activation_mb: float) -> Optional[float]:
    """Persist `max(prior, activation_mb)` for `(model, engine, architecture, component)`.
    Under the Triton census shadow nothing is written."""
    if not model or not engine or not architecture or not component:
        return None
    val = max(0.0, round(float(activation_mb), 1))
    if val <= 0.0:
        return None
    if engine == "triton":
        from neurobrix.kernels import census
        if census.active():
            return None
    p = path(model, engine)
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, ValueError):
        data = {}
    per_arch = data.setdefault(str(architecture), {})
    prior = per_arch.get(component)
    prior_mb = (
        float(prior["activation_mb"])
        if isinstance(prior, dict) and prior.get("method") == OBSERVED_METHOD
        else None
    )
    if prior_mb is None or val > prior_mb:
        per_arch[component] = {"activation_mb": val, "method": OBSERVED_METHOD}
        data["source"] = (
            "per-component activation floor observed at a device out-of-memory "
            "(core/memory/observed_demand.py)"
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
        return val
    return prior_mb


def merge_observed(persisted_act_mb: Optional[Mapping[str, float]],
                   runtime_observed: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Merge persisted `{comp: activation_mb}` floors with in-process `observed` entries."""
    merged: Dict[str, Any] = {}
    for comp, mb in (persisted_act_mb or {}).items():
        if mb and float(mb) > 0.0:
            merged[comp] = {"activation_mb": float(mb)}
    for comp, val in (runtime_observed or {}).items():
        prev = merged.get(comp)
        if prev is None:
            merged[comp] = val
        elif isinstance(val, Mapping):
            # Persisted floors come from batched runs (cfg_split=False); never mix a batched
            # persisted floor into a cfg_split=True in-process observation.
            if bool(val.get("cfg_split", False)) != bool(prev.get("cfg_split", False)):
                merged[comp] = dict(val)
            else:
                act = max(float(prev.get("activation_mb", 0.0)), float(val.get("activation_mb", 0.0)))
                out = dict(val)
                out["activation_mb"] = act
                merged[comp] = out
        else:
            merged[comp] = {"activation_mb": float(prev["activation_mb"]), "demand_mb": float(val)}
    return merged


def observed_activation_bytes(observed: Optional[Mapping[str, Any]], name: str,
                              weight_bytes: int, overhead_bytes: int = 0) -> int:
    """The activation bytes `name` was seen to need: either a direct activation floor (`{"activation_mb": MB}`,
    used for persisted records and `zero3`/`expert_store` where only part of `weight_bytes` sits on the card), or its
    total observed demand (`float` MB) less its weights and overhead; 0 where nothing was observed."""
    entry = (observed or {}).get(name)
    if not entry:
        return 0
    if isinstance(entry, Mapping):
        direct = max(0, int(float(entry.get("activation_mb", 0.0) or 0.0) * MB))
        dm = entry.get("demand_mb")
        from_total = max(0, int(float(dm) * MB) - int(weight_bytes) - int(overhead_bytes)) if dm else 0
        return max(direct, from_total)
    return max(0, int(float(entry) * MB) - int(weight_bytes) - int(overhead_bytes))


def priced_at_observed(observed: Optional[Mapping[str, Any]], component_memory: Dict[str, Any]) -> Dict[str, Any]:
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


def tiled_peak_at_observed(observed: Optional[Mapping[str, Any]], name: str, memory: Any,
                           peak_bytes: int, at: str) -> Tuple[int, str]:
    """A tiled peak (`PrismSolver._tiled_peak_bytes`) never below the demand observed under the same tiling: the
    tiling the runtime ran is the detector's, so a demand observed there holds whatever the tiled price says."""
    seen = observed_activation_bytes(observed, name, memory.weight_bytes, memory.overhead_bytes)
    return (seen, "its observed out-of-memory") if seen > peak_bytes else (peak_bytes, at)


def observed_for_guidance_split(observed: Optional[Mapping[str, Any]], loop, passes: int,
                                max_usable_mb: float) -> Dict[str, Any]:
    """Observed demands kept when Prism evaluates a 1-branch-per-pass guidance split:
    always keep components outside `loop`, and keep a loop component's observation when it
    was already taken under `cfg_split` or when its single-op allocation alone still exceeds
    `max_usable_mb` after splitting across `passes`."""
    out: Dict[str, Any] = {}
    for name, mb in (observed or {}).items():
        if name not in loop:
            out[name] = mb
        elif isinstance(mb, Mapping) and (
            mb.get("cfg_split")
            or (max_usable_mb > 0.0 and float(mb.get("tried_mb", 0.0) or 0.0) / max(1, int(passes)) > max_usable_mb)
        ):
            out[name] = mb
    return out


def oom_strategy_declined(strategy: str, declined, cfg_split) -> bool:
    """True when `strategy` already ran out of device memory in this run for the current
    guidance-split state (`cfg_split` non-empty checks `f'{strategy}:cfg_split'`)."""
    return (f"{strategy}:cfg_split" in declined) if cfg_split else (strategy in declined)


def single_op_exceeds_budget(observed: Optional[Mapping[str, Any]], usable_mb: float,
                             cfg_split=(), passes: int = 1) -> Optional[str]:
    """Return a refusal reason if any component recorded a single-op OOM allocation (`tried_mb`)
    exceeding `usable_mb` (streaming weights from disk or RAM cannot shrink a single op's ask).
    Under a `cfg_split` pass of `passes` branches, a batched-CFG `tried_mb` of a split component
    is divided by `passes` (matching `observed_for_guidance_split`)."""
    if usable_mb <= 0.0:
        return None
    split_set = set(cfg_split or ())
    div = max(1, int(passes or 1))
    for name, entry in (observed or {}).items():
        if isinstance(entry, Mapping):
            tried = float(entry.get("tried_mb", 0.0) or 0.0)
            if tried <= 0.0:
                continue
            if name in split_set and not entry.get("cfg_split"):
                tried = tried / div
            if tried > usable_mb:
                return f"{name} asked for {tried:,.0f} MB in a single allocation, over {usable_mb:,.0f} MB usable on the device"
    return None
