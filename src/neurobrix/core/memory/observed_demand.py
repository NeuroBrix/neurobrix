"""A component's price never below what the card was seen to need where it ran out of device memory.

`PrismSolver.solve_smart(observed=)` carries {component: MB or dict}, the demand the executor
recorded at an out-of-memory (`RuntimeExecutor._observed_demand_mb`, each engine's from its own allocator).
Two origins are kept strictly separate in memory and on disk (`observed_demand.json`, method v3):
  - full guidance batch: `activation_mb`, `demand_mb`, `tried_mb`
  - split guidance (1 branch per pass): `split_activation_mb`, `split_demand_mb`, `split_tried_mb`

`max(...)` is only ever taken between measurements of the SAME origin: a batched OOM never pollutes
a split-branch measurement and never erases or overwrites it. Outside `cfg_split`, a batch demands at
least what a single branch demands (`max(batch, split)`). Under `cfg_split`, only the split origin is
read (or a batched `tried_mb / passes` when no split measurement exists and a single allocation alone
still exceeds the card).

A piece of a streamed component that ran out of device memory is recorded on its own under `stretches`: its first and
last op, the slice it ran in (`symbol`, `unit`, `slice`; absent for a piece run whole), the request `sizes` it was
priced at, its origin (`split`), the activations it was seen to need and the budget the refused cut was made under
(`budget_mb`). The partitioner prices the same stretch with it (`LayerPartitioner._refuted_prices`), cuts it finer than
the slice that failed and never cuts under a larger budget: a component's one figure cannot say which piece failed.

Plain arithmetic and stdlib JSON: both branches' Prism price with it.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

MB = 1024 * 1024

#: measuring method for persisted per-component OOM activation floors; a record of an earlier
#: method (v1: no origin; v2: the experts other components hold on the card counted in) is ignored and measured again.
OBSERVED_METHOD = "oom-component-activation-floor-v3"


#: what names one measured stretch: two measures that differ in any of these are two stretches
_STRETCH_KEYS = ("first_op", "last_op", "symbol", "unit", "slice", "host_reads", "host_outputs", "sizes", "split",
                 "card_mb", "priced_bytes")


def merged_stretches(*lists: Any) -> List[Dict[str, Any]]:
    """The measured stretches of every list, one record per stretch, at the largest activation it was seen to need
    and the smallest budget a cut of it was refused under."""
    kept: Dict[str, Dict[str, Any]] = {}
    for one in (s for stretches in lists for s in stretches or ()):
        key = json.dumps([one.get(k) for k in _STRETCH_KEYS], sort_keys=True)
        prev = kept.get(key)
        if prev is None:
            kept[key] = dict(one)
            continue
        prev["activation_mb"] = max(float(prev["activation_mb"]), float(one["activation_mb"]))
        budgets = [float(m["budget_mb"]) for m in (prev, one) if m.get("budget_mb")]
        if budgets:
            prev["budget_mb"] = min(budgets)
    return [kept[k] for k in sorted(kept)]


def stretches_of(observed: Optional[Mapping[str, Any]], name: str, split: bool,
                 card_mb: Optional[float] = None) -> List[Dict[str, Any]]:
    """The measured stretches of `name` made under the same guidance state as the cut that asks (`split`). On a card
    of `card_mb`, those measured on a smaller one of the same chip are marked `smaller_card`: what they were seen to
    need holds there too, the slice and the budget that failed do not."""
    entry = (observed or {}).get(name)
    listed = entry.get("stretches") if isinstance(entry, Mapping) else None
    kept = [s for s in listed or () if bool(s.get("split")) == bool(split)]
    return [{**s, "smaller_card": True} if card_mb and s.get("card_mb") and float(s["card_mb"]) < float(card_mb) else s
            for s in kept]


def stretch_bounds(chunk: Optional[Mapping[str, Any]], dag: Mapping[str, Any]) -> Dict[str, Any]:
    """The stretch of its component's graph a piece runs, named as Prism names it: the first and last op of its
    `chunk` record and the slice it runs in, or of its own `dag` for a piece run whole."""
    if not chunk:
        order = dag.get("execution_order")
        return {"first_op": order[0], "last_op": order[-1]} if order else {}
    bounds = {"first_op": chunk["first_op"], "last_op": chunk["last_op"], "symbol": chunk["symbol"],
              "unit": int(chunk.get("unit", 1)), "slice": int(chunk["slice"]),
              "host_reads": bool(chunk.get("host_reads"))}
    if chunk.get("host_outputs"):
        bounds["host_outputs"] = True
    return bounds


def failed_piece(strategy: Any, name: str) -> Optional[Mapping[str, Any]]:
    """The piece of a component streamed in pieces its last run failed in (`LayerStreamingStrategy.failed_pieces`)."""
    return (getattr(strategy, "failed_pieces", None) or {}).get(name)


def failed_stretch(strategy: Any, plan: Any, name: str, split: bool, activation_mb: float,
                   observed: Mapping[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    """(`{"stretch": the measure}` of the piece `strategy` says failed, at the request sizes `plan` priced its cut at;
    whether `observed`, the run's measures so far, did not hold that stretch yet). `({}, False)` for a component that
    failed outside any piece, or in one whose graph names no order."""
    piece = failed_piece(strategy, name)
    sizes = (getattr(plan, "layer_stream_sizes", None) or {}).get(name)
    known = stretches_of(observed, name, split)
    if not (piece or {}).get("first_op") or sizes is None or activation_mb <= 0.0:
        return {}, False
    one = {**{k: v for k, v in piece.items() if k in _STRETCH_KEYS}, "sizes": dict(sizes), "split": bool(split),
           "activation_mb": float(activation_mb)}
    limits = (getattr(plan, "layer_stream_limits", None) or {}).get(name) or ()
    one.update((k, float(mb)) for k, mb in zip(("budget_mb", "card_mb"), limits) if mb)
    return {"stretch": one}, len(merged_stretches(known, [one])) > len(known)


def _overlap(one: Any, other: Any, order: Any) -> bool:
    """Whether two runs of ops share an op of `order`; where it does not name them, whether they start at the same one."""
    at = {uid: i for i, uid in enumerate(order)}
    ends = [at.get(run[end]) for run in (one, other) for end in ("first_op", "last_op")]
    if None in ends:
        return one["first_op"] == other["first_op"]
    return ends[0] <= ends[3] and ends[2] <= ends[1]


def _chain_not_finer(piece: Any, plan: Any, new_plan: Any, name: str) -> Optional[str]:
    """`not_finer` of a chain cut from host memory (`layer_stream_host_staged`): the chain of `new_plan` over the ops of
    the one that ran out, cut on the same axis in slices as long, named; None where the piece was no such chain."""
    old, new = (((getattr(p, "layer_stream_host_staged", None) or {}).get(name) or ()) for p in (plan, new_plan))
    order = piece.get("order") or ()
    ran = next((c for c in old if (c["first_op"], c["last_op"]) == (piece.get("first_op"), piece.get("last_op"))), None)
    for one in new if ran is not None else ():
        if _overlap(one, ran, order) and one["split_axis"] == ran["split_axis"] and one["slice_len"] >= ran["slice_len"]:
            return (f"the chain {one['first_op']!r}..{one['last_op']!r} cut from host memory in slices of {one['slice_len']}, "
                    f"no finer than the {ran['slice_len']} it ran out in")
    return None


def _unsliced_not_finer(piece: Any, plan: Any, new_plan: Any, name: str) -> Optional[str]:
    """`not_finer` for an unsliced `layer_streaming` segment (`symbol is None`, not a host-staged chain):
    refuse any overlapping unsliced chunk in `new_plan` whose weights are not strictly smaller."""
    if piece.get("symbol") is not None or not piece.get("first_op"):
        return None
    old_w = int(piece.get("segment_weight_bytes") or piece.get("weight_bytes", 0) or 0)
    if old_w <= 0:
        return None
    old_staged = (getattr(plan, "layer_stream_host_staged", None) or {}).get(name) or ()
    if any((c["first_op"], c["last_op"]) == (piece.get("first_op"), piece.get("last_op")) for c in old_staged):
        return None
    new_alloc = (getattr(new_plan, "components", None) or {}).get(name)
    new_strat = getattr(new_alloc, "strategy", None) or getattr(new_plan, "strategy", None)
    if new_strat != "layer_streaming":
        return None
    order = piece.get("order") or ()
    new_staged = (getattr(new_plan, "layer_stream_host_staged", None) or {}).get(name) or ()
    if any(_overlap(c, piece, order) for c in new_staged):
        return None
    new_chunks = (getattr(new_plan, "layer_stream_chunks", None) or {}).get(name) or ()
    for one in new_chunks:
        if one.get("symbol") is None and _overlap(one, piece, order):
            new_w = int(one.get("weight_bytes", 0) or 0)
            if new_w >= old_w:
                return (f"the unsliced segment {one['first_op']!r}..{one['last_op']!r} holding "
                        f"{new_w / MB:.0f} MB of weights, no lighter than the {old_w / MB:.0f} MB it ran out in")
    sliced = [c for c in new_chunks if c.get("symbol") is not None]
    segs = (getattr(new_plan, "layer_stream_plan", None) or {}).get(name) or ()
    seg_weights = (getattr(new_plan, "layer_stream_segment_weights", None) or {}).get(name) or ()
    for bounds, w in zip(segs, seg_weights):
        cand = {"first_op": bounds[0], "last_op": bounds[1]}
        if _overlap(cand, piece, order) and not any(_overlap(c, cand, order) for c in sliced) and int(w) >= old_w:
            return (f"the unsliced segment {bounds[0]!r}..{bounds[1]!r} holding "
                    f"{int(w) / MB:.0f} MB of weights, no lighter than the {old_w / MB:.0f} MB it ran out in")
    return None


def not_finer(strategy: Any, plan: Any, new_plan: Any, name: str) -> Optional[str]:
    """What `new_plan` asks again of the card that refused `name`'s piece (`failed_piece`), named; None where every
    stretch it runs over those ops takes fewer rows of the axis at once. Compared at the same request sizes and the
    same guidance state only: another request is another measure. The rows are those a slice really runs, its axis
    shared out as evenly as whole slices allow, not the slice asked. `order` of the piece: its component's ops, in the
    order they run, the one both plans cut (a plan carries of its graph the fingerprint alone)."""
    piece = failed_piece(strategy, name) or {}
    sizes = [dict((getattr(p, "layer_stream_sizes", None) or {}).get(name) or {}) for p in (plan, new_plan)]
    split = [name in (getattr(p, "cfg_split_components", None) or ()) for p in (plan, new_plan)]
    symbol = piece.get("symbol")
    if sizes[0] != sizes[1] or split[0] != split[1]:
        return None
    if piece.get("slice") is None or symbol not in sizes[0]:
        return _chain_not_finer(piece, plan, new_plan, name) or _unsliced_not_finer(piece, plan, new_plan, name)
    order = piece.get("order") or ()

    def rows(one) -> int:
        unit = int(one.get("unit", 1))
        total = int(sizes[0][symbol]) // unit
        return -(-total // -(-total // int(one["slice"]))) * unit

    for one in (getattr(new_plan, "layer_stream_chunks", None) or {}).get(name) or ():
        if one["symbol"] == symbol and _overlap(one, piece, order) and rows(one) >= rows(piece):
            return (f"the stretch {one['first_op']!r}..{one['last_op']!r} in slices of {rows(one)} {symbol}, no finer "
                    f"than the {rows(piece)} it ran out in")
    return None


def path(model: str, engine: str) -> Path:
    """`model`'s record in the part of the store of the branch `engine` runs (`calibration.store_dir`)."""
    from neurobrix import branch_door
    from neurobrix.core.dtype.calibration import store_dir
    return store_dir(model, branch_door.side_of(engine)) / "observed_demand.json"


def load_persisted(model: Optional[str], engine: str, architecture: str) -> Dict[str, Any]:
    """Persisted per-component floors for `(model, engine, architecture)`, or `{}` if none.
    Returns plain float MB when only a batched `activation_mb` is stored (preserving the legacy
    contract), or a dict carrying `activation_mb`, `split_activation_mb` and `stretches` when split data or a
    measured stretch exists."""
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
    out: Dict[str, Any] = {}
    for comp, entry in per_comp.items():
        if not (isinstance(entry, dict) and entry.get("method") == OBSERVED_METHOD):
            continue
        batch_mb = float(entry.get("activation_mb", 0.0) or 0.0)
        split_mb = float(entry.get("split_activation_mb", 0.0) or 0.0)
        stretches = merged_stretches(entry.get("stretches"))
        if split_mb > 0.0 or stretches:
            rec: Dict[str, Any] = {"split_activation_mb": split_mb} if split_mb > 0.0 else {}
            if batch_mb > 0.0:
                rec["activation_mb"] = batch_mb
            if stretches:
                rec["stretches"] = stretches
            out[str(comp)] = rec
        elif batch_mb > 0.0:
            out[str(comp)] = batch_mb
    return out


def record_persisted(model: Optional[str], engine: str, architecture: str,
                     component: str, activation_mb: float, split: bool = False,
                     stretch: Optional[Mapping[str, Any]] = None) -> Optional[float]:
    """Persist `max(prior, activation_mb)` for `(model, engine, architecture, component)` under its
    exact origin (`split=False` -> `activation_mb`, `split=True` -> `split_activation_mb`).
    `stretch`: the piece that failed (`stretches`, the module's docstring), kept beside the floor.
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
    key = "split_activation_mb" if split else "activation_mb"
    if isinstance(prior, dict) and prior.get("method") == OBSERVED_METHOD:
        entry = dict(prior)
        prior_mb = float(entry.get(key, 0.0) or 0.0) or None
    else:
        entry = {"method": OBSERVED_METHOD}
        prior_mb = None
    listed = entry.get("stretches") or []
    stretches = merged_stretches(listed, [stretch] if stretch else [])
    if prior_mb is None or val > prior_mb or stretches != listed:
        entry[key] = val = max(val, prior_mb or 0.0)
        if stretches:
            entry["stretches"] = stretches
        per_arch[component] = entry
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


def _as_entry(val: Any) -> Dict[str, Any]:
    """Normalise an observed value (float demand_mb or dict) into a clean dual-origin dict."""
    if isinstance(val, Mapping):
        out: Dict[str, Any] = {}
        for k in ("activation_mb", "demand_mb", "tried_mb",
                  "split_activation_mb", "split_demand_mb", "split_tried_mb"):
            v = float(val.get(k, 0.0) or 0.0)
            if v > 0.0:
                out[k] = v
        if val.get("stretches"):
            out["stretches"] = merged_stretches(val["stretches"])
        return out
    v = float(val or 0.0)
    return {"demand_mb": v} if v > 0.0 else {}


def merge_observed(persisted_act_mb: Optional[Mapping[str, Any]],
                   runtime_observed: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Merge persisted floors with in-process `observed` entries, taking `max` ONLY between
    figures of the same origin (batched with batched, split with split)."""
    merged: Dict[str, Any] = {}
    for comp, val in (persisted_act_mb or {}).items():
        if isinstance(val, Mapping):
            e = _as_entry(val)
            if e:
                merged[comp] = e
        elif val and float(val) > 0.0:
            merged[comp] = {"activation_mb": float(val)}
    for comp, val in (runtime_observed or {}).items():
        prev = merged.get(comp)
        if prev is None:
            merged[comp] = dict(val) if isinstance(val, Mapping) else val
            continue
        pe = _as_entry(prev)
        ve = _as_entry(val)
        out = dict(pe)
        for k, v in ve.items():
            out[k] = merged_stretches(out.get(k), v) if k == "stretches" else max(out.get(k, 0.0), v)
        merged[comp] = out
    return merged


def record_runtime_observed(observed: Dict[str, Any], comp_name: str, *,
                            obs_act_mb: float, demand_mb: float, is_streamed: bool,
                            in_cfg_split: bool, tried_mb: Optional[float] = None,
                            cap_mb: Optional[float] = None,
                            stretch: Optional[Mapping[str, Any]] = None) -> None:
    """Update `observed[comp_name]` in place with an OOM measurement, keeping batched and
    `cfg_split` origins strictly separate (max only within the same origin); `stretch`: the streamed piece that
    failed, listed beside the component's figures."""
    prev = observed.get(comp_name)
    pe = _as_entry(prev)
    t_key = "split_tried_mb" if in_cfg_split else "tried_mb"
    a_key = "split_activation_mb" if in_cfg_split else "activation_mb"
    d_key = "split_demand_mb" if in_cfg_split else "demand_mb"
    best_tried = max(float(tried_mb or 0.0), pe.get(t_key, 0.0))
    exceeds_card = bool(cap_mb and cap_mb > 0.0 and best_tried > cap_mb)
    has_structured = is_streamed or in_cfg_split or exceeds_card or any(k != "demand_mb" for k in pe)
    if has_structured and (obs_act_mb > 0.0 or best_tried > 0.0 or any(k != "demand_mb" for k in pe)):
        entry = dict(pe)
        act_floor = max(obs_act_mb, pe.get(a_key, 0.0), best_tried if exceeds_card else 0.0)
        if act_floor > 0.0:
            entry[a_key] = act_floor
        if not is_streamed and demand_mb > 0.0:
            entry[d_key] = max(demand_mb, pe.get(d_key, 0.0))
        if best_tried > 0.0:
            entry[t_key] = best_tried
        if stretch:
            entry["stretches"] = merged_stretches(pe.get("stretches"), [stretch])
        observed[comp_name] = entry
    else:
        observed[comp_name] = max(demand_mb, pe.get("demand_mb", 0.0))


def observed_activation_bytes(observed: Optional[Mapping[str, Any]], name: str,
                              weight_bytes: int, overhead_bytes: int = 0) -> int:
    """The activation bytes `name` was seen to need outside `cfg_split`: at least the larger
    of its batched and split observations (a full batch needs at least as much as one branch)."""
    entry = (observed or {}).get(name)
    if not entry:
        return 0
    if isinstance(entry, Mapping):
        direct_mb = max(float(entry.get("activation_mb", 0.0) or 0.0),
                        float(entry.get("split_activation_mb", 0.0) or 0.0))
        direct = max(0, int(direct_mb * MB))
        dm = max(float(entry.get("demand_mb", 0.0) or 0.0),
                 float(entry.get("split_demand_mb", 0.0) or 0.0))
        from_total = max(0, int(dm * MB) - int(weight_bytes) - int(overhead_bytes)) if dm > 0.0 else 0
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
    """Observed demands read when Prism evaluates a 1-branch-per-pass guidance split:
    - components outside `loop` keep their full observation,
    - components inside `loop` read ONLY their `split_*` origin (never the batched figures);
      if no split observation exists yet, a batched single-op `tried_mb` whose per-branch share
      still exceeds `max_usable_mb` is carried at `tried_mb / passes`."""
    out: Dict[str, Any] = {}
    div = max(1, int(passes or 1))
    for name, mb in (observed or {}).items():
        if name not in loop:
            out[name] = mb
            continue
        if not isinstance(mb, Mapping):
            continue
        split_entry: Dict[str, float] = {}
        if float(mb.get("split_activation_mb", 0.0) or 0.0) > 0.0:
            split_entry["activation_mb"] = float(mb["split_activation_mb"])
        if float(mb.get("split_demand_mb", 0.0) or 0.0) > 0.0:
            split_entry["demand_mb"] = float(mb["split_demand_mb"])
        if float(mb.get("split_tried_mb", 0.0) or 0.0) > 0.0:
            split_entry["tried_mb"] = float(mb["split_tried_mb"])
        if split_entry:
            out[name] = split_entry
        else:
            batch_tried = float(mb.get("tried_mb", 0.0) or 0.0)
            if max_usable_mb > 0.0 and batch_tried / div > max_usable_mb:
                share = batch_tried / div
                out[name] = {"activation_mb": share, "tried_mb": share}
    return out


def oom_strategy_declined(strategy: str, declined, cfg_split) -> bool:
    """True when `strategy` already ran out of device memory in this run for the current
    guidance-split state (`cfg_split` non-empty checks `f'{strategy}:cfg_split'`)."""
    return (f"{strategy}:cfg_split" in declined) if cfg_split else (strategy in declined)


def single_op_exceeds_budget(observed: Optional[Mapping[str, Any]], usable_mb: float,
                             cfg_split=(), passes: int = 1) -> Optional[str]:
    """Return a refusal reason if any component recorded a single-op OOM allocation exceeding
    `usable_mb` (streaming weights from disk or RAM cannot shrink a single op's ask).
    Under `cfg_split`, reads `split_tried_mb` if observed, else divides batched `tried_mb` by `passes`."""
    if usable_mb <= 0.0:
        return None
    split_set = set(cfg_split or ())
    div = max(1, int(passes or 1))
    for name, entry in (observed or {}).items():
        if not isinstance(entry, Mapping):
            continue
        batch_t = float(entry.get("tried_mb", 0.0) or 0.0)
        split_t = float(entry.get("split_tried_mb", 0.0) or 0.0)
        if name in split_set:
            tried = split_t if split_t > 0.0 else (batch_t / div)
        else:
            tried = max(batch_t, split_t)
        if tried > usable_mb:
            return f"{name} asked for {tried:,.0f} MB in a single allocation, over {usable_mb:,.0f} MB usable on the device"
    return None
