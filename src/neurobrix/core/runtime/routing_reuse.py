"""The routing reuse curve of a routed (MoE) component: the fraction of the experts a decode token routes to that a
least-recently-used cache of `s` slots per routed layer already holds, for every `s` of a ladder read from the model
(multiples of its top_k up to its expert count). Measured from the engine's own decode - an expert store notes each
decode call's routed set (`ExpertTrace`), and its release writes the curve once per model and component - and kept
in the engine store beside the calibration records, in the part of the branch whose expert store saw the decode
(`calibration.store_dir`: RED_LINES A.3, the other branch never reads it). Prism sizes an expert cache and prices its
misses from it; while a model has none, the plan says so (no default curve).

Qwen3-30B-A3B-Thinking, 256 decode tokens, 17 store layers (2026-10-28): 8 slots 0.30, 26 slots 0.67, 64 slots 0.93,
128 slots 0.96 - a cache of 60 slots over 14 layers missed almost every routed expert (tpot 381 -> 468 ms).

Pure Python, torch-free: both engines' stores import it (R33)."""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union


def slot_ladder(top_k: int, n_experts: int) -> List[int]:
    """The slot counts the curve is read at: every multiple of `top_k` up to `n_experts`."""
    if top_k < 1 or n_experts < top_k:
        raise ValueError(f"ZERO FALLBACK: a routing reuse curve needs 1 <= top_k <= n_experts (top_k={top_k}, "
                         f"n_experts={n_experts})")
    return list(range(top_k, n_experts + 1, top_k)) + ([n_experts] if n_experts % top_k else [])


def lru_hit_rate(calls: List[List[int]], slots: int) -> float:
    """The fraction of routed experts an LRU of `slots` holds, over `calls` (each a routed set) in order."""
    cache: "collections.OrderedDict[int, None]" = collections.OrderedDict()
    hits = total = 0
    for routed in calls:
        for e in routed:
            total += 1
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                cache[e] = None
                if len(cache) > slots:
                    cache.popitem(last=False)
    return hits / total if total else 0.0


def curve(traces: Dict[str, List[List[int]]], top_k: int, n_experts: int) -> Dict[int, float]:
    """{slots per layer: mean hit rate over the traced layers} for every slot count of the ladder."""
    layers = [calls for calls in traces.values() if calls]
    if not layers:
        raise ValueError("ZERO FALLBACK: no recorded decode call - a routing reuse curve needs the decode's routed sets")
    return {s: round(sum(lru_hit_rate(c, s) for c in layers) / len(layers), 4) for s in slot_ladder(top_k, n_experts)}


def path(model: str, component: str, branch: Optional[str] = None) -> Path:
    """`model`/`component`'s record in `branch`'s part of the store (None: the branch this process runs)."""
    from neurobrix.core.dtype.calibration import store_dir
    return store_dir(model, branch) / f"{component}.routing_reuse.json"


def load(model: str, component: str, branch: Optional[str] = None) -> Optional[Dict[str, object]]:
    """The recorded fact ({"curve": {slots: hit}, "tokens", "layers", "top_k", "n_experts", "source"}) `branch`
    measured (None: the branch this process runs, as `path`), or None."""
    p = path(model, component, branch)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    data["curve"] = {int(k): float(v) for k, v in (data.get("curve") or {}).items()}
    return data


def _validated_frequency(got: Mapping[str, object], recorded_n: Optional[int], component: str,
                         n_experts: Optional[Union[int, Mapping[str, int]]]) -> Dict[str, List[int]]:
    freq = {str(k): [int(c) for c in v] for k, v in got.items()}
    if recorded_n is not None and n_experts is not None:
        counts = set(n_experts.values()) if isinstance(n_experts, Mapping) else {int(n_experts)}
        if int(recorded_n) not in counts:
            raise ValueError(
                f"ZERO FALLBACK: routing record for {component!r} has n_experts={recorded_n}, "
                f"expected {sorted(counts)}")
    for layer, vec in freq.items():
        if isinstance(n_experts, Mapping):
            want = n_experts.get(layer)
        elif n_experts is not None:
            want = int(n_experts)
        else:
            want = int(recorded_n) if recorded_n is not None else None
        if want is not None and len(vec) != int(want):
            raise ValueError(
                f"ZERO FALLBACK: routing record for {component!r} layer {layer!r} counts "
                f"{len(vec)} experts, expected {int(want)}")
    return freq


def recorded_frequency(cache_path, component: str,
                       n_experts: Optional[Union[int, Mapping[str, int]]] = None,
                       branch: Optional[str] = None) -> Optional[Dict[str, List[int]]]:
    """{layer key: [calls per expert]} of a routed component, or None when nothing states it: the ARTIFACT's own
    section first (components/<component>/profile.json `routing_reuse.frequency`), else this engine store's record
    (`record`'s `frequency`) - the order an expert store fills its places in (`expert_residency.expert_fill_order`).
    `branch`: whose record (a branch twin names its own, as it reads its curve; None: the branch this process runs)."""
    if cache_path is None:
        return None
    f = Path(cache_path) / "components" / component / "profile.json"
    if f.exists():
        rr = (json.loads(f.read_text(encoding="utf-8")) or {}).get("routing_reuse") or {}
        got = rr.get("frequency")
        if got:
            return _validated_frequency(got, rr.get("n_experts"), component, n_experts)
    from neurobrix.core.runtime.precision_contract import registry_model_name
    data = load(str(registry_model_name(cache_path)), component, branch)
    got = (data or {}).get("frequency")
    return _validated_frequency(got, (data or {}).get("n_experts"), component, n_experts) if got else None


def frequency(sequence: Dict[str, List[List[int]]], n_experts: int) -> Dict[str, List[int]]:
    """{layer: [how many calls routed expert e, for e in 0..n_experts-1]} over every call of `sequence`."""
    counted = {str(layer): collections.Counter(int(e) for routed in calls for e in routed) for layer, calls in sequence.items()}
    return {layer: [c[e] for e in range(int(n_experts))] for layer, c in counted.items()}


def record(model: str, component: str, branch: str, traces: Dict[str, List[List[int]]], top_k: int, n_experts: int,
           source: str, sequence: Optional[Dict[str, List[List[int]]]] = None,
           lookahead: Optional[Mapping[str, object]] = None) -> Optional[Path]:
    """Write the curve of `traces` (the decode calls) for `model`/`component` in `branch`'s part of the store (the
    branch whose expert store saw them) unless one is recorded already, with,
    when `sequence` is given (every call of the run in order, a prompt's routed set included), each layer's routing
    `frequency` per expert and the `sequence` itself - what an expert cache's policy is chosen on (the maintainer
    2026-11-03 12:25: one record, no new mechanism); returns the path written. Under the census shadow nothing is
    written: its routing is read from values the shadow invents."""
    from neurobrix.kernels import census
    if census.active():
        return None
    p = path(model, component, branch)
    if p.is_file():
        return None
    tokens = max((len(c) for c in traces.values()), default=0)
    data = {"curve": {str(k): v for k, v in curve(traces, top_k, n_experts).items()}, "tokens": tokens,
            "layers": sum(1 for c in traces.values() if c), "top_k": top_k, "n_experts": n_experts, "source": source}
    if sequence:
        data["frequency"] = frequency(sequence, n_experts)
        data["sequence"] = {str(k): v for k, v in sequence.items()}
    if lookahead:
        data["lookahead"] = dict(lookahead)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    return p


_LIVE: List["ExpertTrace"] = []     # every trace of this process, so an end that skips the exit handlers writes them too


def write_pending() -> None:
    """Write every trace of this process not written yet: what the exit handler does, for a process that ends without
    running its exit handlers (a forked serving daemon ends through `os._exit`)."""
    for trace in list(_LIVE):
        trace.write("recorded by an expert store's decode (written at the process's end)")


class ExpertTrace:
    """Each call's routed set per layer, noted by an expert store (`acquire`) of `branch`, written when the store is
    released: the curve from the decode calls (a call routing more than `top_k` experts is a prefill, not a decode
    token), the frequency and the sequence from every call."""

    def __init__(self, model: str, component: str, branch: str, top_k: int, n_experts: int):
        self.model, self.component, self.top_k, self.n_experts = model, component, int(top_k), int(n_experts)
        self.branch = branch
        self.calls: Dict[str, List[List[int]]] = {}
        self.sequence: Dict[str, List[List[int]]] = {}     # every call, a prompt's included, in order
        self.written = False
        # a generation's store is not released before the process ends: the decode it saw is written then
        import atexit
        atexit.register(self.write, "recorded by an expert store's decode (written at the process's end)")
        _LIVE.append(self)

    def note(self, layer, routed) -> None:
        r = sorted(int(e) for e in routed)
        self.sequence.setdefault(str(layer), []).append(r)
        if len(routed) <= self.top_k:
            self.calls.setdefault(str(layer), []).append(r)

    def write(self, source: str, lookahead: Optional[Mapping[str, object]] = None) -> Optional[Path]:
        if self.written:
            return None
        if not any(self.calls.values()):
            if lookahead:
                self.written = True
                return record_lookahead(self.model, self.component, self.branch, lookahead, source)
            return None
        self.written = True
        written = record(self.model, self.component, self.branch, self.calls, self.top_k, self.n_experts, source,
                         self.sequence, lookahead=lookahead)
        if written is None and lookahead:
            return record_lookahead(self.model, self.component, self.branch, lookahead, source)
        return written



def record_lookahead(model: str, component: str, branch: str, lookahead: Mapping[str, object],
                     source: str) -> Optional[Path]:
    """Persist observed lookahead hit/waste rates (`lookahead_hit_rate`, `lookahead_waste_rate`, `by_layer`) in
    `branch`'s routing_reuse record so Prism Lot D reads real observed rates without ever inventing cold-start rates.
    Preserves any existing reuse curve/frequency; skipped when census is active."""
    from neurobrix.kernels import census
    if census.active() or not lookahead:
        return None
    p = path(model, component, branch)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = {"curve": {}, "source": source}
    entry = dict(lookahead)
    entry["source"] = source
    data["lookahead"] = entry
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    return p


def recorded_lookahead(model: str, component: str, branch: Optional[str] = None) -> Optional[Dict[str, object]]:
    """Return the recorded lookahead stats (`lookahead_hit_rate`, `lookahead_waste_rate`, `by_layer`) for
    `model`/`component` in `branch`'s store, or None if not yet observed (zero cold-start guessing)."""
    data = load(model, component, branch)
    got = (data or {}).get("lookahead")
    return dict(got) if isinstance(got, Mapping) else None
