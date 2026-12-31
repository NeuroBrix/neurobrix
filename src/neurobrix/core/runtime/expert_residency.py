"""Which routed experts an expert store keeps on the card - the policy, shared by both engines.

The `expert_store` component strategy (Prism, `_zero3_resident_budgets`) keeps a routed
component's dense weights resident and its experts on pinned host memory, with an expert cache
of `expert_cache_mb` on the card. This module is the part of that cache the two engines share:
WHICH expert sits in WHICH device slot. It moves no byte and imports no tensor library (R33):
the compiled store (`core/runtime/graph/expert_store.py`, torch) and the triton store
(`nbxtensor.memory.expert_slots`, under `triton/expert_store.py`) each own their slots and their copies.

The policy is one least-recently-used set over the whole component: a slot is keyed by
(layer, expert), never partitioned per layer, so a layer whose routing is concentrated lends its
room to one whose routing is spread. Every expert a call routes to is pinned for that call - the
call's own misses never evict one another, and a call that routes to more distinct experts than
there are slots is refused by name (`assign`), never served by a partial set.

Prior art: Eliseev & Mazur, "Fast Inference of Mixture-of-Experts Language Models with
Offloading" (arXiv:2312.17238) - an LRU expert cache per layer on the card, with a speculative
prefetch of the next layer's experts; MoE-Infinity (arXiv:2401.14361) - an activation-aware cache.
Ours is global multi-scale utility + LRU residency with lookahead router prefetch (L+1 and L+2)
filtered by a hardware-calibrated online profitability gate (`LookaheadGate`) and backed by a
dynamic host RAM tier (`HostRamPool`: SSD <-> pinned/pageable RAM <-> VRAM slots, zero double copy
on unified memory). Every prefetched expert is placed into slots the current call does not hold
(`protect`), never ahead of a synchronous demand read, and byte identity with demand-only execution
is preserved.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Tuple, Union

from neurobrix.core.runtime.op_arguments import stated_argument

#: The fused op the runtime's MoE recogniser emits (`moe_fusion.detect_and_fuse_moe`).
FUSED_OP = "custom::moe_fused"


def fused_op_transient_bytes(op: Dict[str, Any], shape_of, width: int, live_set) -> int:
    """What a fused MoE op (`custom::moe_fused`) holds beside its inputs and output while it runs, at the request, on
    the executor `live_set` describes: `live_set(tokens, top_k, experts, hidden, inter, width)` -> the bytes that
    executor holds at its peak with its experts at `width` bytes per element (each branch's Prism states its own: the
    PyTorch expert loop, the library's grouped passes). `shape_of(tid)`: a tensor's shape at the request. The tokens
    are the hidden state's rows, the intermediate size the up projection's rows (nn.Linear layout [F, H],
    `moe_fusion.expert_weight_lists`; a stacked layout's per-expert entries carry that shape too). A hidden state or
    an expert tensor with no shape at the request is refused by name: the op is never priced from a guess."""
    attrs = op.get("attributes") or {}
    shapes = []
    for role, tid in (("hidden state", attrs["hidden_states_tid"]),
                      ("first up projection", attrs["expert_up_weight_ids"][0])):
        shape = [int(d) for d in (shape_of(tid) or ())]
        if not shape:
            raise ValueError(f"ZERO FALLBACK: a fused MoE op ({FUSED_OP}) reads its {role} {tid!r}, which has no "
                             f"shape at this request; what the op holds is not priced without it")
        shapes.append(shape)
    (*rows, hidden), inter = shapes[0], shapes[1][0]
    tokens = 1
    for d in rows:
        tokens *= d
    return int(live_set(tokens, int(attrs["top_k"]), int(attrs["num_experts"]), hidden, inter, int(width)))


class ExpertResidency:
    """One LRU of `n_slots` device slots keyed by (layer, expert)."""

    def __init__(self, n_slots: int, gate: Optional["LookaheadGate"] = None):
        if int(n_slots) <= 0:
            raise RuntimeError(f"ZERO FALLBACK: an expert store needs at least one slot, got {n_slots}")
        self.n_slots = int(n_slots)
        self._lru: "OrderedDict[Tuple[Hashable, int], int]" = OrderedDict()   # key -> slot, oldest first
        self._free: List[int] = list(range(self.n_slots - 1, -1, -1))         # popped from the end: 0 first
        self.hits = 0
        self.misses = 0
        # step 3: the layer order as the calls arrive, the last routing per layer, the prefetch ledger
        self.order: List[Hashable] = []
        self.last_routed: Dict[Hashable, List[int]] = {}
        self._prefetched: set = set()
        self.prefetched = 0          # experts copied ahead
        self.prefetch_used = 0       # ... that the next call found resident
        self.prefetch_wasted = 0     # ... evicted or unrouted before any call used them
        self.prefetch_skipped: Dict[str, int] = {}
        # Multi-scale exponential decay utility (fast + slow timescales) and predicted L+1/L+2 demand boost.
        self._tick: int = 0
        self._fast: Dict[Tuple[Hashable, int], Tuple[float, int]] = {}
        self._slow: Dict[Tuple[Hashable, int], Tuple[float, int]] = {}
        self._predicted_demand: Dict[Tuple[Hashable, int], float] = {}
        self.gate: Optional["LookaheadGate"] = gate

    def __len__(self) -> int:
        return len(self._lru)

    def reset(self) -> None:
        """Every slot free again, the map empty: another residency (the card's, for decode tokens) filled the slots
        since this one's last call, so none of its entries says what a slot holds any more."""
        self._lru.clear()
        self._free = list(range(self.n_slots - 1, -1, -1))
        self._prefetched.clear()
        self._fast.clear()
        self._slow.clear()
        self._predicted_demand.clear()
        self._tick = 0
        self.last_routed = {}

    def resident(self) -> List[Tuple[Tuple[Hashable, int], int]]:
        """((layer, expert), slot) of every resident expert, least recently routed first - what a store reads to
        tell its card which expert each slot holds."""
        return list(self._lru.items())

    def slot_of(self, layer: Hashable, expert: int) -> Optional[int]:
        return self._lru.get((layer, int(expert)))

    def assign(self, layer: Hashable, routed: Iterable[int]) -> Tuple[Dict[int, int], List[int]]:
        """The slot of every expert `routed` names for this call, and the experts that MISSED (their
        slot holds something else until the caller copies them in). `routed` is read in ascending
        order - the order the engines compute the experts in - so the slot each miss receives is
        deterministic for a given history. Records the layer order and the call's routing (the
        prediction for the next token at this layer)."""
        experts = sorted({int(e) for e in routed})
        if len(experts) > self.n_slots:
            raise RuntimeError(
                f"ZERO FALLBACK: layer {layer!r} routes to {len(experts)} distinct experts in one call and "
                f"the expert store holds {self.n_slots} slots - the dispatchers acquire a wider call in "
                f"runs of at most n_slots experts")
        self.note(layer)
        self.last_routed[layer] = experts
        slots, missed = self._place(layer, experts, protect=())
        for e in experts:
            if (layer, e) in self._prefetched:
                self._prefetched.discard((layer, e))
                if e not in missed:
                    self.prefetch_used += 1
        self.hits += len(experts) - len(missed)
        self.misses += len(missed)
        self.clear_predicted_demand(layer)
        if self.gate is not None:
            self.gate.record_actual(layer, experts)
        return slots, missed

    def _touch(self, key: Tuple[Hashable, int]) -> None:
        self._tick += 1
        t = self._tick
        fv, ft = self._fast.get(key, (0.0, t))
        sv, st = self._slow.get(key, (0.0, t))
        self._fast[key] = (fv * (0.5 ** (t - ft)) + 1.0, t)
        self._slow[key] = (sv * (0.9 ** (t - st)) + 1.0, t)

    def utility_score(self, key: Tuple[Hashable, int]) -> float:
        """Unified multi-scale decay utility + active L+1/L+2 predicted demand boost for `key`."""
        t = self._tick
        fv, ft = self._fast.get(key, (0.0, t))
        sv, st = self._slow.get(key, (0.0, t))
        score = fv * (0.5 ** (t - ft)) + sv * (0.9 ** (t - st))
        return score + self._predicted_demand.get(key, 0.0)

    def set_predicted_demand(self, layer: Hashable, experts: Iterable[int]) -> None:
        """Mark `experts` at `layer` as predicted by L+1/L+2 lookahead so eviction protects them."""
        for e in experts:
            self._predicted_demand[(layer, int(e))] = 5.0

    def clear_predicted_demand(self, layer: Hashable) -> None:
        """Clear lookahead demand boosts for `layer` once its real routing arrives."""
        for k in [k for k in self._predicted_demand if k[0] == layer]:
            self._predicted_demand.pop(k, None)

    def _pick_victim(self, candidates: Iterable[Tuple[Hashable, int]], keep: set) -> Optional[Tuple[Hashable, int]]:
        best_key = None
        best_rank = None
        for idx, k in enumerate(candidates):
            if k in keep:
                continue
            rank = (self.utility_score(k), idx)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_key = k
        return best_key

    def _place(self, layer: Hashable, experts: List[int], protect) -> Tuple[Dict[int, int], List[int]]:
        """Slots for `experts` at `layer`: hits moved to the recent end, misses given a free slot or the
        lowest-utility slot outside this set and outside `protect` (keys another call still reads)."""
        call = {(layer, e) for e in experts}
        keep = call | set(protect)
        slots: Dict[int, int] = {}
        missed: List[int] = []
        for e in experts:
            key = (layer, e)
            slot = self._lru.get(key)
            if slot is not None:
                self._lru.move_to_end(key)
                self._touch(key)
                slots[e] = slot
        for e in experts:
            if e in slots:
                continue
            key = (layer, e)
            if self._free:
                slot = self._free.pop()
            else:
                victim = self._pick_victim(self._lru, keep)
                if victim is None:
                    raise RuntimeError(f"ZERO FALLBACK: expert store found no evictable slot for {layer!r}")
                if victim in self._prefetched:
                    self._prefetched.discard(victim)
                    self.prefetch_wasted += 1
                slot = self._lru.pop(victim)
            self._lru[key] = slot
            self._touch(key)
            slots[e] = slot
            missed.append(e)
        return slots, missed

    # ── step 3: the prefetch ─────────────────────────────────────────────────────────────────────────
    def note(self, layer: Hashable) -> None:
        """The layer order is the order the calls arrive in; a layer seen before adds nothing."""
        if layer not in self.last_routed and layer not in self.order:
            self.order.append(layer)

    def next_layer(self, layer: Hashable) -> Optional[Hashable]:
        """The layer the calls visit after `layer` (None at the last one, or before the order is known)."""
        try:
            i = self.order.index(layer)
        except ValueError:
            return None
        return self.order[i + 1] if i + 1 < len(self.order) else None

    def predicted(self, layer: Hashable) -> List[int]:
        """The experts the last call at `layer` routed to - the prediction for the next call there."""
        return list(self.last_routed.get(layer) or [])

    def plan_prefetch(self, layer: Hashable, protect: Iterable[Tuple[Hashable, int]]) -> List[int]:
        """The experts to copy ahead for `layer`: the predicted ones not resident, when the prediction
        and the protected call both fit in the slots; [] otherwise, the reason counted."""
        protect = set(protect)
        predicted = self.predicted(layer)
        if not predicted:
            self.prefetch_skipped["no prediction yet"] = self.prefetch_skipped.get("no prediction yet", 0) + 1
            return []
        if len(predicted) + len(protect) > self.n_slots:
            self.prefetch_skipped["slots"] = self.prefetch_skipped.get("slots", 0) + 1
            return []
        return [e for e in predicted if self._lru.get((layer, e)) is None]

    def plan_lookahead(self, layer: Hashable, predicted: Iterable[int],
                       protect: Iterable[Tuple[Hashable, int]]) -> List[int]:
        """Plan prefetch for explicitly predicted experts (from GPU lookahead router L+1/L+2) when
        they fit beside `protect`; returns non-resident expert indices, or [] with skip reason counted."""
        protect = set(protect)
        pred_list = sorted({int(e) for e in predicted})
        if not pred_list:
            self.prefetch_skipped["no prediction yet"] = self.prefetch_skipped.get("no prediction yet", 0) + 1
            return []
        if len(pred_list) + len(protect) > self.n_slots:
            self.prefetch_skipped["slots"] = self.prefetch_skipped.get("slots", 0) + 1
            return []
        self.set_predicted_demand(layer, pred_list)
        if self.gate is not None:
            self.gate.record_prediction(layer, pred_list)
        return [e for e in pred_list if self._lru.get((layer, e)) is None]

    def reserve(self, layer: Hashable, experts: Iterable[int], protect: Iterable[Tuple[Hashable, int]]
                ) -> Dict[int, int]:
        """Slots for a prefetch of `experts` at `layer` (all misses by construction of `plan_prefetch`),
        never evicting a `protect` key; counted as prefetched, not as misses."""
        experts = sorted({int(e) for e in experts})
        slots, missed = self._place(layer, experts, protect=set(protect))
        for e in missed:
            self._prefetched.add((layer, e))
        self.prefetched += len(missed)
        return {e: slots[e] for e in missed}

    def summary(self) -> str:
        skipped = ", ".join(f"{k} x{v}" for k, v in sorted(self.prefetch_skipped.items())) or "none"
        return (f"slots={self.n_slots} layers={len(self.order)} hits={self.hits} misses={self.misses} "
                f"prefetched={self.prefetched} used={self.prefetch_used} wasted={self.prefetch_wasted} "
                f"prefetch skipped: {skipped}")

    def clear(self) -> None:
        self._lru.clear()
        self._free = list(range(self.n_slots - 1, -1, -1))
        self._prefetched.clear()
        self._fast.clear()
        self._slow.clear()
        self._predicted_demand.clear()
        self._tick = 0


#: Where an expert not in a card slot is read from: a pinned host copy, or a view of the container's file.
PINNED, FILE = "pinned", "file"


def expert_fill_order(layers: Dict[Hashable, int],
                      frequency: Optional[Dict[str, List[int]]] = None) -> List[Tuple[Hashable, int]]:
    """Every (layer, expert) of `layers` ({layer key: its expert count}) in the order a store's places are filled:
    the most routed first when `frequency` ({str(layer key): [calls per expert]}, the routing record) counts every
    layer, else layer order (the layers as given, experts ascending). Ties keep layer order; mismatched expert
    counts in `frequency` are refused by name."""
    keys = [(layer, e) for layer, n in layers.items() for e in range(int(n))]
    if not frequency:
        return keys
    for layer, n in layers.items():
        counts = frequency.get(str(layer))
        if counts is not None and len(counts) != int(n):
            raise ValueError(
                f"ZERO FALLBACK: routing frequency for layer {layer!r} counts {len(counts)} experts, "
                f"expected {int(n)}")
    if any(str(layer) not in frequency for layer in layers):
        return keys
    return sorted(keys, key=lambda k: -frequency[str(k[0])][k[1]])


def expert_host_homes(layers: Dict[Hashable, int],
                      expert_bytes: Union[int, Mapping[Hashable, int], Mapping[Tuple[Hashable, int], int]],
                      pinned_bytes: Optional[int],
                      frequency: Optional[Dict[str, List[int]]] = None) -> Dict[Hashable, Dict[int, str]]:
    """{layer key: {expert: PINNED | FILE}} - where each routed expert lives on the host. `pinned_bytes` None: every
    expert pinned (a plan that pins them all). Otherwise the experts are pinned in `expert_fill_order` while one
    more of `expert_bytes` fits `pinned_bytes`; the rest are read from the container's files. The ONE rule Prism
    prices the host by and the loader binds by, so both name the same experts."""
    homes: Dict[Hashable, Dict[int, str]] = {layer: {} for layer in layers}
    left = None if pinned_bytes is None else int(pinned_bytes)
    is_mapping = isinstance(expert_bytes, Mapping)
    per_layer = is_mapping and bool(layers) and all(layer in expert_bytes for layer in layers)
    by_pair = is_mapping and not per_layer
    for layer, e in expert_fill_order(layers, frequency):
        need = int(expert_bytes[(layer, e)]) if by_pair else (int(expert_bytes[layer]) if per_layer else int(expert_bytes))
        if left is None or left >= need:
            homes[layer][e] = PINNED
            if left is not None:
                left -= need
        else:
            homes[layer][e] = FILE
    return homes


def weight_name(tid: str) -> str:
    """The name a graph's parameter is held under in the executor's weights: its tensor id without `param::`."""
    return tid.removeprefix("param::")


@dataclass(frozen=True)
class StackedSlabs:
    """One fused layer whose experts are slices of two stacked parameters (`moe_fusion.stacked_geometry`): the names of
    both slabs, their geometry, and the per-expert weight ids the fused op lists."""
    w_in: str
    w_out: str
    n_experts: int
    ffn: int
    gate_offset: int
    in_axis: int
    out_in_axis: int
    ids: Tuple[List[str], List[str], List[str]]

    @property
    def transposed(self) -> Tuple[str, ...]:
        """The slabs whose expert matrices are stored (in x out): one expert's rows are the slab's columns, so an expert
        is a contiguous host slice only once its slab is transposed."""
        return tuple(n for n, axis in ((self.w_in, self.in_axis), (self.w_out, self.out_in_axis)) if axis == 0)

    def expert_names(self, e: int) -> Tuple[str, str, str]:
        """The (gate, up, down) names expert `e`'s slices are held under."""
        g, u, d = self.ids
        return weight_name(g[e]), weight_name(u[e]), weight_name(d[e])

    def slices(self, hidden: int) -> Dict[str, Tuple[str, int, Tuple[int, int]]]:
        """{slice name: (its slab, its first element, its shape)} over the (out x in) layout, where w_in is
        [E, 2F, H] and w_out is [E, H, F]: every slice is one contiguous run of its slab."""
        f, out = self.ffn, {}
        for e in range(self.n_experts):
            gate, up, down = self.expert_names(e)
            out[gate] = (self.w_in, (e * 2 * f + self.gate_offset) * hidden, (f, hidden))
            out[up] = (self.w_in, (e * 2 * f + f - self.gate_offset) * hidden, (f, hidden))
            out[down] = (self.w_out, e * hidden * f, (hidden, f))
        return out


def _fused_ops(dag: Dict[str, Any]):
    ops = dag.get("ops") or {}
    for uid in (dag.get("execution_order") or list(ops)):
        op = ops.get(uid) or {}
        if op.get("op_type") == FUSED_OP:
            yield uid, op.get("attributes") or {}


def routed_layers(dag: Dict[str, Any]) -> Dict[str, Tuple[List[str], List[str], List[str]]]:
    """{layer key: (gate, up, down expert weight ids)} for every fused routed op of `dag` (the graph
    as executed, after the MoE fusion). The layer key is the first expert's gate weight id - the
    same string every engine's dispatch reads from the op's attributes, so the three dispatchers
    (compiled, triton, triton-sequential) name a layer identically without an op uid.

    A layer of stacked slabs lists the ids of its experts' slices (`stacked_layers`)."""
    out: Dict[str, Tuple[List[str], List[str], List[str]]] = {}
    for uid, a in _fused_ops(dag):
        ids = tuple(list(a.get(f) or []) for f in
                    ("expert_gate_weight_ids", "expert_up_weight_ids", "expert_down_weight_ids"))
        n = int(a["num_experts"])
        if any(len(x) != n for x in ids):
            raise RuntimeError(f"ZERO FALLBACK: fused MoE op {uid} lists {[len(x) for x in ids]} expert "
                               f"weights for {n} experts")
        out[ids[0][0]] = ids
    return out


def stacked_slabs(attrs: Dict[str, Any], ids: Tuple[List[str], List[str], List[str]] = ((), (), ())) -> StackedSlabs:
    """The two slabs of one fused op that stacks its experts, its per-expert weight ids being `ids`."""
    from neurobrix.core.runtime.graph.moe_fusion import stacked_geometry
    st = attrs["stacked_experts"]
    n, ffn, in_axis, gate_offset, out_in_axis = stacked_geometry(attrs)
    return StackedSlabs(weight_name(st["input_linear_tid"]), weight_name(st["output_linear_tid"]), n, ffn,
                        gate_offset, in_axis, out_in_axis, ids)


def stacked_layers(dag: Dict[str, Any]) -> Dict[str, StackedSlabs]:
    """{layer key: its slabs} for the routed layers of `dag` stored as stacked slabs, keyed as `routed_layers`."""
    layers = routed_layers(dag)
    out: Dict[str, StackedSlabs] = {}
    for uid, a in _fused_ops(dag):
        if not a.get("stacked_experts"):
            continue
        key = a["expert_gate_weight_ids"][0]
        slabs = stacked_slabs(a, layers[key])
        if out.setdefault(key, slabs) != slabs:
            raise RuntimeError(f"ZERO FALLBACK: fused MoE op {uid} reads the slabs of {key!r} in another layout than the "
                               "op before it: one expert name would hold two matrices")
    return out



class LookaheadGate:
    """Online profitability gate for L+1/L+2 MoE lookahead prefetch, calibrated from measured hardware bandwidths.

    Never invents bandwidths: `h2d_gbps` and `host_memory_gbps` (and `storage_read_gbps` when backing is SSD) must be
    measured/declared positive floats from the hardware profile (ZERO FALLBACK). Compares predicted experts against the
    real router's choices at each layer and only emits async prefetch copies when expected saved stall time exceeds the
    bandwidth cost of wasted copies.
    """

    def __init__(self, h2d_gbps: float, host_memory_gbps: float,
                 storage_read_gbps: Optional[float] = None, *, min_samples: int = 4):
        if h2d_gbps is None or float(h2d_gbps) <= 0:
            raise ValueError(f"ZERO FALLBACK: LookaheadGate requires positive h2d_gbps, got {h2d_gbps!r}")
        if host_memory_gbps is None or float(host_memory_gbps) <= 0:
            raise ValueError(
                f"ZERO FALLBACK: LookaheadGate requires positive host_memory_gbps, got {host_memory_gbps!r}")
        if storage_read_gbps is not None and float(storage_read_gbps) <= 0:
            raise ValueError(
                f"ZERO FALLBACK: LookaheadGate requires positive storage_read_gbps, got {storage_read_gbps!r}")
        self.h2d_gbps = float(h2d_gbps)
        self.host_memory_gbps = float(host_memory_gbps)
        self.storage_read_gbps = float(storage_read_gbps) if storage_read_gbps is not None else None
        self.min_samples = max(1, int(min_samples))
        self._pending: Dict[Hashable, List[int]] = {}
        self._hits_by_layer: Dict[Hashable, int] = {}
        self._wasted_by_layer: Dict[Hashable, int] = {}
        self.total_hits: int = 0
        self.total_wasted: int = 0

    def record_prediction(self, layer: Hashable, predicted: Iterable[int]) -> None:
        """Note the experts copied ahead for `layer`; what L+2 and then L+1 asked for is judged together."""
        self._pending[layer] = sorted({int(e) for e in predicted}.union(self._pending.get(layer) or ()))

    def record_actual(self, layer: Hashable, actual: Iterable[int]) -> Tuple[int, int]:
        pred = self._pending.pop(layer, None)
        if not pred:
            return 0, 0
        act = {int(e) for e in actual}
        used = sum(1 for e in pred if e in act)
        wasted = len(pred) - used
        self._hits_by_layer[layer] = self._hits_by_layer.get(layer, 0) + used
        self._wasted_by_layer[layer] = self._wasted_by_layer.get(layer, 0) + wasted
        self.total_hits += used
        self.total_wasted += wasted
        return used, wasted

    def should_prefetch(self, layer: Hashable, *, from_ssd: bool = False) -> bool:
        """True during the short online warmup window or while expected latency saved > bandwidth cost of waste."""
        hits = self._hits_by_layer.get(layer, 0)
        wasted = self._wasted_by_layer.get(layer, 0)
        total = hits + wasted
        if total < self.min_samples:
            return True
        if hits <= 0:
            return False
        hit_rate = hits / total
        waste_rate = wasted / total
        t_h2d = 1.0 / self.h2d_gbps
        t_host = 1.0 / self.host_memory_gbps
        if from_ssd:
            if self.storage_read_gbps is None:
                raise ValueError(
                    "ZERO FALLBACK: LookaheadGate needs storage_read_gbps from the hardware profile for SSD-backed "
                    "experts")
            t_ssd = 1.0 / self.storage_read_gbps
            t_save = t_ssd + t_h2d
            t_waste = t_ssd + t_host + t_h2d
        else:
            t_save = t_h2d
            t_waste = t_h2d + t_host
        return (hit_rate * t_save) > (waste_rate * t_waste)

    def stats(self) -> Optional[Dict[str, Any]]:
        """Observed lookahead hit/waste rates for routing_reuse persistence (None if no prediction was evaluated)."""
        total = self.total_hits + self.total_wasted
        if total <= 0:
            return None
        by_layer: Dict[str, Dict[str, Any]] = {}
        for layer in sorted({*self._hits_by_layer, *self._wasted_by_layer}, key=str):
            h = self._hits_by_layer.get(layer, 0)
            w = self._wasted_by_layer.get(layer, 0)
            t = h + w
            by_layer[str(layer)] = {
                "hits": h,
                "wasted": w,
                "hit_rate": round(h / t, 4) if t else 0.0,
                "waste_rate": round(w / t, 4) if t else 0.0,
            }
        return {
            "lookahead_hit_rate": round(self.total_hits / total, 4),
            "lookahead_waste_rate": round(self.total_wasted / total, 4),
            "lookahead_hits": self.total_hits,
            "lookahead_wasted": self.total_wasted,
            "by_layer": by_layer,
        }


class _HostSlot:
    """One of the host places Prism granted: its weights, the expert it was loaded with and the one it holds now.
    `filling` is the expert the reader thread is writing into it; `promised` keeps it for a copy to the card."""
    __slots__ = ("payload", "geometry", "home", "owner", "guards", "filling", "promised")

    def __init__(self, key: Tuple[Hashable, int], payload: Any, geometry: Hashable):
        self.payload, self.geometry = payload, geometry
        self.home = self.owner = key
        self.guards: List[Callable[[], bool]] = []
        self.filling: Optional[Tuple[Hashable, int]] = None
        self.promised = False


class HostRamPool:
    """The K page-locked host experts Prism granted (`expert_host_pinned_mb`), recycled in place.

    `slots` maps `(layer, expert)` to the host weights that expert was loaded into; `file_hosts` maps every routed
    expert of the component, those included, to its views in the container's files. An expert that no slot holds is
    read from its views into the unprotected slot of its own geometry class with the lowest utility: the pool never
    allocates a byte. With no slot to take, the expert is served from its views. With no `slots` the pool is inactive.

    `prefetch_to_ram` does the same read ahead of the call, on the pool's one reader thread (started by the first of
    them, ended by `close` and `restore`): the slot is chosen by the calling thread and nothing else moves it until the
    read is over, then it stays promised to the copy to the card that follows (`guard`), or until `let_go`. The lock
    covers the tables the reader thread writes when it publishes an expert; every other method is the engine thread's.
    `async_ssd_reads` counts the reads of the reader thread, `sync_ssd_reads` those the engine thread did itself.
    Every `get` is one of three: a `ram_hits`, a `sync_ssd_reads`, or a `waited_on_prefetch` when the engine thread had
    to wait for the read ahead of that very expert to end. `waited_on_slot` counts the waits of a `sync_ssd_reads` for a
    slot another expert was being read into. `overtaken` counts the reads the reader thread never began (`overtake`).

    The tensor work is the branch's, passed as callables (this module holds no tensor library):
    `geometry(payload)` is the class of a slot, `held_geometry(views)` the class the views are held in once converted,
    `fill(payload, views)` converts in place, `serve(views)` gives the weights of an expert that takes no slot,
    `release_pages(views)` returns the views' file pages, `address(payload)` names the bytes of a payload,
    `read_ahead(views)`, when given, tells the kernel the reader thread is about to read them,
    `reader_setup()`, when given, runs once on each reader thread, before its first read.
    """

    def __init__(self, slots: Optional[Dict[Tuple[Hashable, int], Any]] = None, *,
                 file_hosts: Optional[Dict[Tuple[Hashable, int], Any]] = None,
                 geometry: Optional[Callable[[Any], Hashable]] = None,
                 held_geometry: Optional[Callable[[Any], Hashable]] = None,
                 fill: Optional[Callable[[Any, Any], None]] = None,
                 serve: Optional[Callable[[Any], Any]] = None,
                 release_pages: Optional[Callable[[Any], None]] = None,
                 address: Optional[Callable[[Any], Iterable[Hashable]]] = None,
                 read_ahead: Optional[Callable[[Any], None]] = None,
                 reader_setup: Optional[Callable[[], None]] = None):
        self.file_hosts = dict(file_hosts or {})
        self._geometry, self._held_geometry, self._fill = geometry, held_geometry, fill
        self._serve, self._release_pages, self._address = serve, release_pages, address
        self._read_ahead, self._reader_setup = read_ahead, reader_setup
        self._reader_is_set = False
        self._slots: List[_HostSlot] = []
        self._classes: Dict[Hashable, List[int]] = {}
        self._owner: Dict[Tuple[Hashable, int], int] = {}
        self._by_address: Dict[Hashable, int] = {}
        self._from_file: List[Tuple[Any, Any, Callable[[], bool]]] = []   # (views, weights) a copy may still read
        self._served: Dict[Tuple[Hashable, int], Tuple[Any, Any]] = {}    # handed out, no copy recorded yet
        self._fills: Dict[Tuple[Hashable, int], Tuple[Future, int]] = {}  # read under way, or failed and not yet told
        self._overtaken: set = set()       # asked of the reader, and the call they were for has routed other experts
        self._reader: Optional[ThreadPoolExecutor] = None
        self._lock: Any = nullcontext()
        self.reset_counts()
        if not slots:
            return
        self._lock = threading.Lock()
        missing = [n for n, c in (("geometry", geometry), ("held_geometry", held_geometry), ("fill", fill),
                                  ("serve", serve), ("release_pages", release_pages), ("address", address))
                   if c is None]
        if missing:
            raise ValueError(f"ZERO FALLBACK: HostRamPool recycles host slots and needs {', '.join(missing)}")
        for key, payload in slots.items():
            if key not in self.file_hosts:
                raise ValueError(f"ZERO FALLBACK: expert {key[1]} of {key[0]!r} is a host slot with no view in the "
                                 f"container's files - its weights could not come back once the slot is reused")
            index = len(self._slots)
            slot = _HostSlot(key, payload, geometry(payload))
            self._slots.append(slot)
            self._classes.setdefault(slot.geometry, []).append(index)
            self._owner[key] = index
            for part in address(payload):
                self._by_address[part] = index

    @property
    def capacity(self) -> int:
        return len(self._slots)

    def reset_counts(self) -> None:
        """Start the counters over (no read ahead is under way)."""
        self.ram_hits = self.evictions = self.file_serves = 0
        self.async_ssd_reads = self.sync_ssd_reads = self.waited_on_prefetch = self.waited_on_slot = 0
        self.overtaken = 0

    def __len__(self) -> int:
        return len(self._owner)

    def holds(self, layer: Hashable, expert: int) -> bool:
        """True when a host slot holds this expert now."""
        return (layer, int(expert)) in self._owner

    def reap(self) -> None:
        """Drop the guards of the copies the host knows finished, and return the file pages those copies read."""
        for slot in self._slots:
            if slot.guards:
                slot.guards = [done for done in slot.guards if not done()]
        pending = []
        for views, payload, done in self._from_file:
            if done():
                self._release_pages(views)
            else:
                pending.append((views, payload, done))
        self._from_file = pending

    def get(self, layer: Hashable, expert: int, *, score_fn: Callable[[Tuple[Hashable, int]], float],
            protect: Iterable[Tuple[Hashable, int]] = ()) -> Any:
        """The host weights of `(layer, expert)`: its slot, or its files (into a slot when one can be taken)."""
        key = (layer, int(expert))
        with self._lock:
            fill = self._fills.get(key)
            self._overtaken.discard(key)        # a call waits for this read: the reader makes it
        waited = fill is not None and self._wait_for(key, fill[0])
        index = self._owner.get(key)
        if index is not None:
            self.ram_hits += not waited
            self._slots[index].promised = False
            return self._slots[index].payload
        views = self._views_of(key)
        self.reap()
        self.sync_ssd_reads += 1
        index = self._pick_for_a_call(self._held_geometry(views), score_fn, set(protect))
        if index is None:
            self.file_serves += 1
            payload = self._serve(views)
            self._served[key] = (views, payload)
            return payload
        slot = self._slots[index]
        self._vacate(slot)          # a conversion that fails leaves a free slot, never a half-written expert
        self._fill(slot.payload, views)
        self._release_pages(views)
        with self._lock:
            slot.owner = key
            self._owner[key] = index
        return slot.payload

    def prefetch_to_ram(self, layer: Hashable, expert: int, *, score_fn: Callable[[Tuple[Hashable, int]], float],
                        protect: Iterable[Tuple[Hashable, int]] = ()) -> bool:
        """Have the reader thread bring `(layer, expert)` from its files into a slot, without waiting: True when a slot
        holds it or is being filled with it, False when no slot can be taken (nothing is read then)."""
        if not self._slots:
            return False
        key = (layer, int(expert))
        with self._lock:
            if key in self._overtaken:      # still in the queue, and predicted again: the reader makes this read
                self._overtaken.discard(key)
                self._slots[self._fills[key][1]].promised = True
            if key in self._fills or key in self._owner:
                return True
        views = self._views_of(key)
        self.reap()
        index = self._pick(self._held_geometry(views), score_fn, set(protect))
        if index is None:
            return False
        slot = self._slots[index]
        self._vacate(slot)
        slot.filling, slot.promised = key, True
        if self._reader is None:
            self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nbx-expert-ssd")
            self._reader_is_set = self._reader_setup is None
        future: Future = Future()
        self._fills[key] = (future, index)      # before the reader can publish it
        self._reader.submit(self._read_into, key, index, views, future)
        return True

    def filling(self, layer: Hashable, expert: int) -> bool:
        """True while the reader thread has this expert to bring in (or failed to, until `get` or `restore` says so)."""
        return (layer, int(expert)) in self._fills

    def let_go(self, layer: Hashable, expert: int) -> None:
        """No copy to the card will follow the read ahead of this expert: its slot can be taken again."""
        key = (layer, int(expert))
        with self._lock:
            index = self._fills[key][1] if key in self._fills else self._owner.get(key)
            if index is not None and key in (self._slots[index].filling, self._slots[index].owner):
                self._slots[index].promised = False

    def overtake(self, layer: Hashable, expert: int) -> None:
        """The call this read ahead was for has routed other experts: a read the reader thread has not begun is not made
        and its slot is free. One under way goes on, and a `get` of the expert has the read made."""
        self.let_go(layer, expert)
        key = (layer, int(expert))
        with self._lock:
            if key in self._fills and self._slots[self._fills[key][1]].filling == key:      # else it failed, and is told
                self._overtaken.add(key)

    def _read_into(self, key: Tuple[Hashable, int], index: int, views: Any, future: Future) -> None:
        """The reader thread's work: the views' bytes converted into the slot, then the expert published."""
        slot = self._slots[index]
        with self._lock:
            overtaken = key in self._overtaken
            if overtaken:
                self._overtaken.discard(key)
                slot.filling = None
                del self._fills[key]
                self.overtaken += 1
        if overtaken:
            future.set_result(None)
            return
        try:
            if not self._reader_is_set:
                self._reader_setup()
                self._reader_is_set = True
            if self._read_ahead is not None:
                self._read_ahead(views)
            self._fill(slot.payload, views)
            self._release_pages(views)
        except BaseException as error:
            with self._lock:
                self._overtaken.discard(key)
                slot.filling, slot.promised = None, False
            future.set_exception(error)
            return
        with self._lock:
            self._overtaken.discard(key)
            slot.owner, slot.filling = key, None
            self._owner[key] = index
            self.async_ssd_reads += 1
            del self._fills[key]
        future.set_result(None)

    def _wait_for(self, key: Tuple[Hashable, int], future: Future) -> bool:
        """The read of `key` is over on return, True when it had to be waited for; a read that failed raises its own
        error here, once."""
        waited = not future.done()
        self.waited_on_prefetch += waited
        error = future.exception()
        if error is not None:
            self._fills.pop(key, None)
            raise error
        return waited

    def _views_of(self, key: Tuple[Hashable, int]) -> Any:
        views = self.file_hosts.get(key)
        if views is None:
            raise RuntimeError(f"ZERO FALLBACK: expert {key[1]} of {key[0]!r} is in no host slot and has no view in the "
                               f"container's files")
        return views

    def _vacate(self, slot: _HostSlot) -> None:
        with self._lock:
            if slot.owner is not None:
                del self._owner[slot.owner]
                self.evictions += 1
            slot.owner, slot.promised = None, False

    def _pick(self, geometry: Hashable, score_fn, protect, promised: bool = False) -> Optional[int]:
        with self._lock:
            free = [i for i in self._classes.get(geometry, ())
                    if not self._slots[i].guards and self._slots[i].filling is None
                    and self._slots[i].promised <= promised]
            for i in free:
                if self._slots[i].owner is None:
                    return i
            free = [i for i in free if self._slots[i].owner not in protect]
            return min(free, key=lambda i: (score_fn(self._slots[i].owner), i)) if free else None

    def _pick_for_a_call(self, geometry: Hashable, score_fn, protect) -> Optional[int]:
        """The slot of an expert a call reads now. A call goes before a prediction: with no other slot it takes one
        promised to a copy ahead, then one whose read ahead ends, before the expert is served outside the slots."""
        while True:
            index = self._pick(geometry, score_fn, protect)
            if index is None:
                index = self._pick(geometry, score_fn, protect, promised=True)
            if index is not None:
                return index
            with self._lock:
                ends = [f for key, (f, i) in self._fills.items() if key not in protect
                        and self._slots[i].filling == key and self._slots[i].geometry == geometry]
            if not ends:
                return None
            self.waited_on_slot += 1
            wait(ends[:1])

    def guard(self, layer: Hashable, expert: int, done: Callable[[], bool]) -> None:
        """A copy reads this expert's host weights until `done()`: its slot is not reused, its file pages stay."""
        key = (layer, int(expert))
        served = self._served.pop(key, None)
        if served is not None:
            if done():
                self._release_pages(served[0])
            else:
                self._from_file.append((*served, done))
            return
        index = self._owner.get(key)
        if index is not None and not done():
            self._slots[index].guards.append(done)

    def check(self, layer: Hashable, expert: int, payload: Any) -> None:
        """Refuse host weights read from a slot that holds another expert (a read that did not go through `get`)."""
        if not self._slots:
            return
        for part in self._address(payload):
            index = self._by_address.get(part)
            if index is not None and self._slots[index].owner != (layer, int(expert)):
                owner = self._slots[index].owner
                held = f"expert {owner[1]} of {owner[0]!r}" if owner else "no expert"
                raise RuntimeError(f"ZERO FALLBACK: expert {expert} of {layer!r} was read directly from a host slot "
                                   f"that now holds {held} - routed experts are read through HostRamPool.get")

    def wait_inflight(self) -> None:
        """Wait until the reader thread writes into no slot any more; nothing is raised (see `close`)."""
        with self._lock:
            under_way = [future for future, _index in self._fills.values()]
        wait(under_way)

    def close(self) -> None:
        """End the reader thread once its reads are over; the next `prefetch_to_ram` starts another. The error of a
        read that failed is kept for `get` or `restore`."""
        if self._reader is not None:
            self.wait_inflight()
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.shutdown(wait=True)
        for slot in self._slots:
            slot.promised = False

    def restore(self) -> None:
        """Give every slot back to the expert it was loaded with, so the executor's weights are true again. The caller
        has waited for the copies in flight; the reads ahead are waited for here."""
        self.close()
        errors = [future.exception() for future, _index in self._fills.values()]     # failed, and no call was told
        self._fills.clear()
        self.reap()
        if self._from_file or any(slot.guards for slot in self._slots):
            raise RuntimeError("HostRamPool.restore: a copy still reads a host slot - synchronize the copy stream first")
        for views, _payload in self._served.values():
            self._release_pages(views)
        self._served.clear()
        for slot in self._slots:
            if slot.owner == slot.home:
                continue
            if slot.owner is not None:
                del self._owner[slot.owner]
                slot.owner = None
        for index, slot in enumerate(self._slots):
            if slot.owner is None:          # every moved owner is gone from the table before one is written back
                views = self.file_hosts[slot.home]
                self._fill(slot.payload, views)
                self._release_pages(views)
                slot.owner = slot.home
                self._owner[slot.home] = index
        if errors:       # told once the slots are true again
            raise errors[0]


class HostToCardChain:
    """What both engines' expert stores do with an expert predicted ahead of its call when the pinned host experts are
    recycled (`HostRamPool`): one a host slot holds is copied to the card at once, one still in the files is read by the
    pool's reader thread and copied to the card by the first `drain_ahead` that finds it in RAM. The engine thread waits
    for neither. The branch gives `residency`, `ram_pool` and `_copy_now(layer, experts, protect)`, its copy ahead."""
    ram_pool: Optional[HostRamPool] = None
    _pending_h2d: Tuple[Tuple[Hashable, int], ...] = ()     # predicted, not on the card yet, in the order predicted

    @property
    def recycles_host(self) -> bool:
        """True when the pinned host experts are recycled places (`HostRamPool`): a weight name no longer says which
        expert its bytes are, so every host read goes through the pool."""
        return self.ram_pool is not None and self.ram_pool.capacity > 0

    def _copy_now(self, layer: Hashable, experts: List[int], protect) -> int:
        raise NotImplementedError

    def send_ahead(self, layer: Hashable, experts: Iterable[int], protect) -> int:
        """Bring the predicted `experts` of `layer` towards the card; the number of copies to it started now."""
        experts = [int(e) for e in experts]
        if not self.recycles_host:
            return self._copy_now(layer, experts, protect)
        in_ram = [e for e in experts if self.ram_pool.holds(layer, e)]
        copied = self._copy_now(layer, in_ram, protect) if in_ram else 0
        for e in experts:
            if e not in in_ram:
                self._read_ahead_of(layer, e, protect)
                if (layer, e) not in self._pending_h2d:
                    self._pending_h2d += ((layer, e),)
        return copied

    def _read_ahead_of(self, layer: Hashable, expert: int, protect) -> None:
        """Without a slot to take now, the expert stays pending and the next `drain_ahead` asks again."""
        self.ram_pool.prefetch_to_ram(layer, expert, score_fn=self.residency.utility_score, protect=protect)

    def drain_ahead(self, protect, reached: Optional[Hashable] = None) -> int:
        """Start the copy to the card of every pending expert whose read is over, never evicting `protect`; the experts
        of the layer `reached` are the call's own from now on: `protect` holds those it routed, and the read ahead of
        any other is not made if it has not begun. The number of copies started."""
        if not self._pending_h2d:
            return 0
        pool, protect = self.ram_pool, set(protect)
        waiting: List[Tuple[Hashable, int]] = []
        ready: Dict[Hashable, List[int]] = {}
        for key in self._pending_h2d:
            if key[0] == reached and key not in protect:
                pool.overtake(*key)
            elif key[0] == reached or self.residency.slot_of(*key) is not None:
                pool.let_go(*key)
            elif not pool.filling(*key) and pool.holds(*key):   # in this order: a read that ends goes from one to the other
                ready.setdefault(key[0], []).append(key[1])
            else:
                waiting.append(key)
        self._pending_h2d = tuple(waiting)
        copied = 0
        for layer, experts in ready.items():
            if len(experts) + len(protect) <= self.residency.n_slots:
                copied += self._copy_now(layer, experts, protect)
                protect |= {(layer, e) for e in experts}
            for e in experts:
                pool.let_go(layer, e)
        for layer, e in waiting:
            self._read_ahead_of(layer, e, protect)
        return copied

    def forget_ahead(self) -> None:
        """Drop the pending experts and end the pool's reader thread, its reads over."""
        self._pending_h2d = ()
        if self.recycles_host:
            self.ram_pool.close()


@dataclass(frozen=True)
class LookaheadTarget:
    """One L+1 or L+2 router lookahead target indexed once at load/compile time via NeuroTax `weight_residency_tier`."""
    source_layer: str
    target_layer: str
    offset: int
    router_tid: str
    bias_tid: Optional[str]
    norm_tid: Optional[str]
    top_k: int
    choice_routing: Optional[Dict[str, Any]]
    residual_tid: str
    residual_scale: float = 1.0     # the block's output is `residual + residual_scale * layer output`
    norm_eps: Optional[float] = None    # what the graph's own norm op states, with `norm_tid`


def _stack_prefix_of(canonical_key: str, block_idx: Optional[int]) -> str:
    """Prefix before `<block_idx>` in a canonical NeuroTax key so distinct stacks never collide on block_idx."""
    if block_idx is None:
        return ""
    toks = canonical_key.split(".")
    bstr = str(block_idx)
    for i in range(1, len(toks)):
        if toks[i] == bstr:
            return ".".join(toks[:i])
    return ""


def _index_block_roles(tensors: Dict[str, Any], weight_tier_fn):
    """Index NeuroTax `weight_residency_tier` once per parameter tensor into routers, norms, and tier cache."""
    routers_by_block: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    norms_by_block: Dict[Tuple[str, int], List[Tuple[str, Tuple[int, ...]]]] = {}
    tier_cache: Dict[str, Any] = {}
    for tid, meta in tensors.items():
        if not isinstance(tid, str) or not tid.startswith("param::"):
            continue
        key = weight_name(tid)
        try:
            info = weight_tier_fn(key)
        except ValueError:
            tier_cache[tid] = None
            continue
        tier_cache[tid] = info
        if info.block_idx is None or info.tier != 0:
            continue
        bkey = (_stack_prefix_of(key, info.block_idx), info.block_idx)
        if info.is_router:
            routers_by_block.setdefault(bkey, []).append((tid, key))
        elif info.is_norm:
            shape = tuple(int(d) for d in (meta.get("shape") or ()) if isinstance(d, (int, float)))
            norms_by_block.setdefault(bkey, []).append((tid, shape))
    return routers_by_block, norms_by_block, tier_cache


#: Ops that leave a fused layer's output its values, on its way to the block's residual sum.
_RESHAPES = frozenset({"aten::view", "aten::reshape", "aten::_unsafe_view", "aten::unsqueeze", "aten::squeeze",
                       "aten::_to_copy", "aten::contiguous"})
_ADDS = frozenset({"aten::add", "aten::add.Tensor", "aten::add_"})
#: The sum and the next norm in one op, (residual, branch, weight), as each engine's fusion names it.
_RESIDUAL_NORMS = frozenset({"custom::residual_rms_norm", "custom::residual_rms_norm_fused"})
_RMS_NORMS = _RESIDUAL_NORMS | {"custom::rms_norm"}


def _norm_epsilon(norm_tid: str, consumers: Dict[str, List[Dict[str, Any]]]) -> Optional[float]:
    """The epsilon stated by the RMS norm that reads the weight `norm_tid`; None when no RMS norm op reads it."""
    for op in consumers.get(norm_tid) or ():
        if op.get("op_type") in _RMS_NORMS:
            return float(stated_argument(op.get("attributes") or {}, "epsilon", op["op_type"]))
    return None


def _consumers_of(ops: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for op in ops.values():
        for tid in dict.fromkeys(t for t in op.get("input_tensor_ids") or () if isinstance(t, str)):
            out.setdefault(tid, []).append(op)
    return out


def _scalar_factor(op: Dict[str, Any]) -> Optional[float]:
    """The number an `aten::mul` multiplies its one tensor by; None when both factors are tensors."""
    values = [a.get("value") for a in (op.get("attributes") or {}).get("args") or () if isinstance(a, dict)
              and a.get("type") == "scalar"]
    return float(values[0]) if len(values) == 1 and isinstance(values[0], (int, float)) else None


def _residual_of(tid: str, consumers: Dict[str, List[Dict[str, Any]]]) -> Tuple[Optional[str], float]:
    """`(residual, scale)` of the sum a fused layer's output ends in, `residual + scale * output`, followed through its
    reshapes, its scalar multiplier and the sums before it (a shared expert's); (None, 1.0) when it reaches none."""
    residual, scale, found = None, 1.0, 1.0
    while len(consumers.get(tid) or ()) == 1:       # the block's sum has two readers: the next norm and the next sum
        op = consumers[tid][0]
        kind, inputs = op.get("op_type"), [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
        others = [t for t in inputs if t != tid and not t.startswith("param::")]
        if kind == "aten::mul" and not others and _scalar_factor(op) is not None:
            scale *= _scalar_factor(op)
        elif kind in _ADDS or kind in _RESIDUAL_NORMS:
            if len(others) != 1:
                break
            residual, found = others[0], scale
            if kind in _RESIDUAL_NORMS:
                break
        elif kind not in _RESHAPES:
            break
        outputs = op.get("output_tensor_ids") or ()
        if not outputs:
            break
        tid = outputs[0]
    return residual, found


def _collect_moe_blocks(ops: Dict[str, Any], tensors: Dict[str, Any], tier_cache: Dict[str, Any],
                        weight_tier_fn, consumers: Dict[str, List[Dict[str, Any]]]):
    moe_by_block: Dict[Tuple[str, int], Tuple[str, int, Optional[Dict[str, Any]], Optional[int]]] = {}
    entries: List[Tuple[str, Tuple[str, int], Tuple[Optional[str], float]]] = []
    for op in ops.values():
        if op.get("op_type") != FUSED_OP:
            continue
        attrs = op.get("attributes") or {}
        gates = attrs.get("expert_gate_weight_ids") or []
        slab = (attrs.get("stacked_experts") or {}).get("input_linear_tid")
        layer_key = gates[0] if gates else slab         # the key the store files the layer under
        weight = slab or layer_key                      # a stacked layer's keys name slices, not weights
        top_k = int(attrs.get("top_k", 0) or 0)
        if not layer_key or top_k < 1:
            continue
        info = tier_cache[weight] if weight in tier_cache else None
        if weight not in tier_cache:
            try:
                info = weight_tier_fn(weight_name(weight))
            except ValueError:
                info = None
        if info is None or info.block_idx is None:
            continue
        bkey = (_stack_prefix_of(weight_name(weight), info.block_idx), info.block_idx)
        outs = op.get("output_tensor_ids") or ()
        residual = _residual_of(outs[0], consumers) if outs else (None, 1.0)
        hs_shape = (tensors.get(attrs.get("hidden_states_tid") or "") or {}).get("shape")
        hidden_dim = int(hs_shape[-1]) if hs_shape and isinstance(hs_shape[-1], (int, float)) else None
        moe_by_block[bkey] = (layer_key, top_k, attrs.get("choice_routing"), hidden_dim)
        entries.append((layer_key, bkey, residual))
    return moe_by_block, entries


def _router_and_norm_for(tbkey: Tuple[str, int], hidden_dim: Optional[int],
                         routers_by_block: Dict[Tuple[str, int], List[Tuple[str, str]]],
                         norms_by_block: Dict[Tuple[str, int], List[Tuple[str, Tuple[int, ...]]]]):
    router_tid = bias_tid = norm_tid = None
    for rtid, rkey in routers_by_block.get(tbkey) or ():
        if "e_score_correction_bias" in rkey or rkey.endswith(".bias"):
            bias_tid = bias_tid or rtid
        elif rkey.endswith(".weight"):
            router_tid = router_tid or rtid
    for ntid, nshape in reversed(norms_by_block.get(tbkey) or ()):
        if len(nshape) == 1 and (hidden_dim is None or nshape[0] == hidden_dim):
            norm_tid = ntid
            break
    return router_tid, bias_tid, norm_tid


def index_lookahead_routers(dag: Dict[str, Any], weight_tier_fn) -> Dict[str, List[LookaheadTarget]]:
    """Index L+1 and L+2 lookahead router targets for every `custom::moe_fused` layer in `dag`, calling
    `weight_tier_fn` (NeuroTax `weight_residency_tier`) ONCE per weight key at load/compile time. A layer whose output
    reaches no residual sum, or a router whose norm is no RMS norm op, gives no target: its input is not computable."""
    if not dag:
        return {}
    tensors, ops = dag.get("tensors") or {}, dag.get("ops") or {}
    routers_by_block, norms_by_block, tier_cache = _index_block_roles(tensors, weight_tier_fn)
    consumers = _consumers_of(ops)
    moe_by_block, entries = _collect_moe_blocks(ops, tensors, tier_cache, weight_tier_fn, consumers)
    result: Dict[str, List[LookaheadTarget]] = {}
    for src_layer, (prefix, bidx), (res_tid, res_scale) in entries:
        targets: List[LookaheadTarget] = []
        for offset in (1, 2):
            tbkey = (prefix, bidx + offset)
            if res_tid is None or tbkey not in moe_by_block:
                continue
            tgt_layer, top_k, choice, hidden_dim = moe_by_block[tbkey]
            router_tid, bias_tid, norm_tid = _router_and_norm_for(tbkey, hidden_dim, routers_by_block, norms_by_block)
            eps = _norm_epsilon(norm_tid, consumers) if norm_tid else None
            if router_tid is None or (norm_tid and eps is None):
                continue
            targets.append(LookaheadTarget(
                src_layer, tgt_layer, offset, router_tid, bias_tid, norm_tid, top_k,
                dict(choice) if isinstance(choice, dict) else None, res_tid, res_scale, eps,
            ))
        if targets:
            result[src_layer] = targets
    return result


def is_ssd_backed(host_homes: Optional[Dict[Any, Dict[int, str]]], ram_pool: Optional[HostRamPool],
                  layer: Any, experts: Iterable[int]) -> bool:
    """True if any expert in `experts` would be read from the files now: the pool's owners when it is active, else the
    places Prism gave."""
    if ram_pool is not None and ram_pool.capacity:
        return any(not ram_pool.holds(layer, e) for e in experts)
    homes = (host_homes or {}).get(layer) or {}
    return any(homes.get(int(e)) == FILE for e in experts)


def experts_in_files(host_homes: Optional[Dict[Any, Dict[int, str]]]) -> bool:
    """True when at least one routed expert of the component is left in the container's files."""
    return any(h == FILE for homes in (host_homes or {}).values() for h in homes.values())


def file_expert_dtypes(layers: Dict[Any, Any], host_homes: Dict[Any, Dict[int, str]], views: List[Any],
                       name_of: Callable[[Any], str], file_hosts: Optional[Dict[Any, Any]] = None) -> List[str]:
    """The dtypes the experts read from the files are stored in. `views`: gate, up and down of every expert, in order.
    `file_hosts` {(layer, expert): file views}: beside pinned places, which are recycled, any expert may be read there."""
    homes = {h for of_layer in host_homes.values() for h in of_layer.values()}
    if file_hosts and {FILE, PINNED} <= homes:
        return sorted({name_of(t) for trip in file_hosts.values() for t in trip})
    homes = [host_homes[key][e] for key, (gates, _up, _down) in layers.items() for e in range(len(gates))]
    return sorted({name_of(t) for i, home in enumerate(homes) if home == FILE for t in views[3 * i:3 * i + 3]})
