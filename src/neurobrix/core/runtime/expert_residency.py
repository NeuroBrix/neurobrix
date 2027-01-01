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

from neurobrix.core.optim.passes.const_fold import PLAN_KEY as CONST_FOLD_PLAN_KEY
from neurobrix.core.runtime.op_arguments import op_argument, stated_argument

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
        emitted = [e for e in pred_list if self._lru.get((layer, e)) is None]
        if self.gate is not None and emitted:
            self.gate.record_prediction(layer, emitted)
        return emitted

    def note_lookahead_skip(self, reason: str) -> None:
        """Record a lookahead indexing or execution skip reason in `prefetch_skipped`."""
        self.prefetch_skipped[reason] = self.prefetch_skipped.get(reason, 0) + 1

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

    def reset_request(self) -> None:
        """Reopen the gate for a new request by clearing pending and per-layer online hit/waste counters."""
        self._pending.clear()
        self._hits_by_layer.clear()
        self._wasted_by_layer.clear()
        self.total_hits = 0
        self.total_wasted = 0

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


def reset_lookahead_gates(executors: Optional[Mapping[Any, Any]]) -> None:
    """Reopen every component executor's `LookaheadGate` at the start of a new request."""
    for ex in (executors or {}).values():
        gate = getattr(getattr(getattr(ex, "_expert_store", None), "residency", None), "gate", None)
        if gate is not None:
            gate.reset_request()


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
class PostStep:
    """One graph-typed op along the single-consumer chain from `custom::moe_fused` to block output `x_out`."""
    kind: str                               # "cast" | "scale_scalar" | "scale_param" | "rms_norm" | "add_ready"
    tensor_tid: Optional[str] = None        # resolved param tid ("scale_param", "rms_norm") or ready activation ("add_ready")
    scalar: Optional[float] = None          # float factor ("scale_scalar") or epsilon ("rms_norm")
    compute_dtype: Optional[str] = None     # graph dtype for variance/rsqrt in "rms_norm"
    out_dtype: Optional[str] = None         # graph dtype of this step's output tensor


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
    residual_scale: float = 1.0     # the block's output is `residual + residual_scale * layer output` (simple chain)
    norm_eps: Optional[float] = None    # what the graph's own norm op states (weighted or unweighted RMSNorm)
    post_steps: Tuple[PostStep, ...] = ()
    router_transposed: bool = False
    router_dtype: Optional[str] = None
    router_scale_tid: Optional[str] = None
    router_input_scalar: float = 1.0
    norm_compute_dtype: Optional[str] = None
    norm_out_dtype: Optional[str] = None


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
    """Index NeuroTax `weight_residency_tier` once per parameter tensor into routers and tier cache."""
    routers_by_block: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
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
    return routers_by_block, tier_cache


#: Ops that leave a tensor's values intact (or cast dtype), on its way to block output or router projection.
_RESHAPES = frozenset({"aten::view", "aten::reshape", "aten::_unsafe_view", "aten::unsqueeze", "aten::squeeze",
                       "aten::_to_copy", "aten::to.dtype", "aten::contiguous", "aten::clone"})
_CAST_OPS = frozenset({"aten::_to_copy", "aten::to.dtype"})
#: Closed list of pure unary value-preserving ops allowed through `const_fold` for lookahead parameters.
_CONST_FOLD_COPY_OPS = frozenset({"aten::_to_copy", "aten::to.dtype", "aten::contiguous", "aten::clone"})
_TRANSPOSE_2D_PAIRS = frozenset({(0, 1), (1, 0), (-2, -1), (-1, -2)})
_ROUTER_PROJ_OPS = frozenset({"aten::linear", "aten::mm", "aten::matmul"})
_ADDS = frozenset({"aten::add", "aten::add.Tensor", "aten::add.Scalar", "aten::add_"})
_MULS = frozenset({"aten::mul", "aten::mul.Tensor", "aten::mul.Scalar"})
_MEANS = frozenset({"aten::mean", "aten::mean.dim"})
_POWS = frozenset({"aten::pow", "aten::pow.Tensor_Scalar"})
#: The sum and the next norm in one op, (residual, branch, weight), as each engine's fusion names it.
_RESIDUAL_NORMS = frozenset({"custom::residual_rms_norm", "custom::residual_rms_norm_fused"})
_RMS_NORMS = _RESIDUAL_NORMS | {"custom::rms_norm"}


def _tensor_shape(tid: str, tensors: Dict[str, Any]) -> Tuple[int, ...]:
    raw = (tensors.get(tid) or {}).get("shape") or ()
    return tuple(int(d) for d in raw if isinstance(d, (int, float)))


def _tensor_dtype(tid: str, tensors: Dict[str, Any]) -> Optional[str]:
    dt = (tensors.get(tid) or {}).get("dtype")
    return str(dt) if dt is not None else None


def _is_2d_transpose_01(op: Dict[str, Any], tensors: Dict[str, Any]) -> bool:
    """True when `op` is a 2D transpose inverting axes (0, 1)."""
    op_type = str(op.get("op_type") or "")
    if op_type == "aten::t":
        return True
    if op_type not in ("aten::transpose", "aten::transpose.int"):
        return False
    inputs = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
    if len(inputs) != 1:
        return False
    shape = _tensor_shape(inputs[0], tensors)
    if shape and len(shape) != 2:
        return False
    attrs = op.get("attributes") or {}
    d0 = op_argument(attrs, "dim0", 1, op="aten::transpose", when_none=None)
    d1 = op_argument(attrs, "dim1", 2, op="aten::transpose", when_none=None)
    return isinstance(d0, int) and isinstance(d1, int) and (d0, d1) in _TRANSPOSE_2D_PAIRS


def _is_1d_scale_shape(tid: str, tensors: Dict[str, Any], hidden_dim: Optional[int]) -> bool:
    shape = _tensor_shape(tid, tensors)
    if not shape:
        return True
    if len(shape) == 1:
        return shape[0] == 1 or hidden_dim is None or shape[0] == hidden_dim
    return False


class _ConstFoldResolver:
    """Closed-list pure unary `const_fold` resolver for lookahead parameters."""

    def __init__(self, dag: Dict[str, Any], tensors: Dict[str, Any]):
        self.tensors = tensors
        plan = dag.get(CONST_FOLD_PLAN_KEY)
        self.folded_away: set = set()
        self.frontier_set: set = set()
        self.fold_consumers: Dict[str, List[Dict[str, Any]]] = {}
        self.fold_producers: Dict[str, Dict[str, Any]] = {}
        if isinstance(plan, dict) and isinstance(plan.get("ops"), dict):
            op_uids = list(plan.get("op_uids") or plan["ops"].keys())
            hot_uids = set(plan.get("hot_uids") or ())
            self.folded_away = set(op_uids) - hot_uids
            self.frontier_set = set(plan.get("frontier_tids") or ())
            for uid in op_uids:
                op = plan["ops"].get(uid)
                if not isinstance(op, dict):
                    continue
                for tid in dict.fromkeys(t for t in op.get("input_tensor_ids") or () if isinstance(t, str)):
                    self.fold_consumers.setdefault(tid, []).append(op)
                for out_tid in op.get("output_tensor_ids") or ():
                    if isinstance(out_tid, str):
                        self.fold_producers[out_tid] = op

    def is_param_like(self, tid: str) -> bool:
        if tid.startswith("param::") or bool((self.tensors.get(tid) or {}).get("is_parameter")):
            return True
        return tid in self.fold_producers

    def resolve_param(self, param_tid: str, role: str) -> Tuple[Optional[str], bool, Optional[str]]:
        """Follow `param_tid` forward through closed-list `const_fold` ops to its `frontier_tid`."""
        if param_tid not in self.fold_consumers:
            return param_tid, False, None
        cur = param_tid
        transposed = False
        seen = {cur}
        while cur not in self.frontier_set:
            fops = self.fold_consumers.get(cur) or ()
            if not fops:
                return None, False, f"{role}_folded_through:dead_end"
            chosen = None
            first_bad = None
            for fop in fops:
                op_type = str(fop.get("op_type") or "")
                t_in = [t for t in fop.get("input_tensor_ids") or () if isinstance(t, str)]
                if len(t_in) == 1 and (op_type in _CONST_FOLD_COPY_OPS or _is_2d_transpose_01(fop, self.tensors)):
                    chosen = fop
                    break
                if first_bad is None:
                    first_bad = op_type or "unknown"
            if chosen is None:
                return None, False, f"{role}_folded_through:{first_bad}"
            if _is_2d_transpose_01(chosen, self.tensors):
                transposed = not transposed
            outs = chosen.get("output_tensor_ids") or ()
            if not outs or outs[0] in seen:
                return None, False, f"{role}_folded_through:{chosen.get('op_type') or 'unknown'}"
            cur = outs[0]
            seen.add(cur)
        return cur, transposed, None

    def resolve_operand(self, tid: str, role: str) -> Tuple[Optional[str], bool, Optional[str]]:
        """Resolve an operand read by a hot op: forward if `param::`, or validate backward if a `const_fold` frontier."""
        if tid in self.fold_consumers and (tid.startswith("param::") or (self.tensors.get(tid) or {}).get("is_parameter")):
            return self.resolve_param(tid, role)
        if tid not in self.fold_producers:
            return tid, False, None
        cur = tid
        transposed = False
        seen = {cur}
        while cur in self.fold_producers:
            fop = self.fold_producers[cur]
            op_type = str(fop.get("op_type") or "")
            t_in = [t for t in fop.get("input_tensor_ids") or () if isinstance(t, str)]
            if len(t_in) != 1 or not (op_type in _CONST_FOLD_COPY_OPS or _is_2d_transpose_01(fop, self.tensors)):
                return None, False, f"{role}_folded_through:{op_type or 'unknown'}"
            if _is_2d_transpose_01(fop, self.tensors):
                transposed = not transposed
            nxt = t_in[0]
            if nxt in seen:
                return None, False, f"{role}_folded_through:{op_type or 'unknown'}"
            cur = nxt
            seen.add(cur)
        return tid, transposed, None


def _consumers_of(ops: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for op in ops.values():
        for tid in dict.fromkeys(t for t in op.get("input_tensor_ids") or () if isinstance(t, str)):
            out.setdefault(tid, []).append(op)
    return out


def _producers_of(ops: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    prod_op: Dict[str, Dict[str, Any]] = {}
    prod_uid: Dict[str, Any] = {}
    for uid, op in ops.items():
        for tid in op.get("output_tensor_ids") or ():
            if isinstance(tid, str):
                prod_op[tid] = op
                prod_uid[tid] = uid
    return prod_op, prod_uid


def _scalar_factor(op: Dict[str, Any]) -> Optional[float]:
    """The number an `aten::mul`/`aten::add`/`aten::pow` applies to its one tensor; None if not a single scalar."""
    attrs = op.get("attributes") or {}
    values = [a.get("value") for a in attrs.get("args") or () if isinstance(a, dict)
              and a.get("type") == "scalar"]
    if len(values) == 1 and isinstance(values[0], (int, float)) and not isinstance(values[0], bool):
        return float(values[0])
    for key in ("other", "exponent", "value", "scalar"):
        val = attrs.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _is_square_op(op: Dict[str, Any], x_tid: str) -> bool:
    kind = str(op.get("op_type") or "")
    inputs = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
    if kind in _POWS and inputs == [x_tid]:
        val = _scalar_factor(op)
        return val is not None and abs(val - 2.0) < 1e-6
    if kind in _MULS and inputs == [x_tid, x_tid]:
        return True
    return False


def _is_inv_sqrt_op(op: Dict[str, Any]) -> bool:
    kind = str(op.get("op_type") or "")
    if kind == "aten::rsqrt":
        return True
    if kind in _POWS:
        val = _scalar_factor(op)
        return val is not None and abs(val + 0.5) < 1e-6
    return False


def _single_consumer_out(tid: str, consumers: Dict[str, List[Dict[str, Any]]]) -> Optional[Tuple[Dict[str, Any], str]]:
    c_ops = consumers.get(tid) or ()
    if len(c_ops) != 1:
        return None
    outs = c_ops[0].get("output_tensor_ids") or ()
    return (c_ops[0], outs[0]) if outs else None


def _follow_downstream_inv_rms(
    sq_op: Dict[str, Any],
    consumers: Dict[str, List[Dict[str, Any]]],
) -> Optional[Tuple[str, float, str]]:
    """Follow `sq -> mean -> add(eps) -> rsqrt|pow(-0.5)` and return `(inv_tid, eps, mean_tid)`."""
    sq_outs = sq_op.get("output_tensor_ids") or ()
    if not sq_outs:
        return None
    m_pair = _single_consumer_out(sq_outs[0], consumers)
    if m_pair is None or str(m_pair[0].get("op_type") or "") not in _MEANS:
        return None
    a_pair = _single_consumer_out(m_pair[1], consumers)
    if a_pair is None or str(a_pair[0].get("op_type") or "") not in _ADDS:
        return None
    eps = _scalar_factor(a_pair[0])
    if eps is None:
        return None
    i_pair = _single_consumer_out(a_pair[1], consumers)
    if i_pair is None or not _is_inv_sqrt_op(i_pair[0]):
        return None
    return i_pair[1], float(eps), m_pair[1]


def _match_downstream_unfused_rms_norm(
    cur: str,
    consumers: Dict[str, List[Dict[str, Any]]],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Optional[Tuple[Optional[PostStep], Optional[str], Optional[str]]]:
    """Match unfused ATen RMSNorm starting at `cur`: `[cast ->] x_fp * (mean(x_fp^2) + eps)^(-0.5) [* weight]`."""
    x_fp = cur
    lead = _single_consumer_out(cur, consumers)
    if lead is not None and str(lead[0].get("op_type") or "") in _CAST_OPS:
        x_fp = lead[1]
    x_ops = consumers.get(x_fp) or ()
    if len(x_ops) != 2:
        return None
    sq_op = next((c for c in x_ops if _is_square_op(c, x_fp)), None)
    mul_op = next((c for c in x_ops if c is not sq_op and str(c.get("op_type") or "") in _MULS), None)
    if sq_op is None or mul_op is None:
        return None
    inv_info = _follow_downstream_inv_rms(sq_op, consumers)
    if inv_info is None:
        return None
    inv_tid, eps, mean_tid = inv_info
    mul_ins = [t for t in mul_op.get("input_tensor_ids") or () if isinstance(t, str)]
    mul_outs = mul_op.get("output_tensor_ids") or ()
    if len(mul_ins) != 2 or set(mul_ins) != {x_fp, inv_tid} or not mul_outs:
        return None
    next_tid, resolved_w = mul_outs[0], None
    w_pair = _single_consumer_out(next_tid, consumers)
    if w_pair is not None and str(w_pair[0].get("op_type") or "") in _MULS:
        w_ins = [t for t in w_pair[0].get("input_tensor_ids") or () if isinstance(t, str) and t != next_tid]
        if len(w_ins) == 1 and fold_resolver.is_param_like(w_ins[0]) and _is_1d_scale_shape(w_ins[0], tensors, hidden_dim):
            res_w, _, ref = fold_resolver.resolve_operand(w_ins[0], "post_norm")
            if ref is not None:
                return None, None, ref
            resolved_w, next_tid = res_w, w_pair[1]
    c_dt = _tensor_dtype(inv_tid, tensors) or _tensor_dtype(mean_tid, tensors) or _tensor_dtype(x_fp, tensors) or "float32"
    step = PostStep("rms_norm", tensor_tid=resolved_w, scalar=eps, compute_dtype=c_dt, out_dtype=_tensor_dtype(next_tid, tensors))
    return step, next_tid, None


def _match_unweighted_upstream_rms_norm(
    mul_op: Dict[str, Any],
    producers: Dict[str, Dict[str, Any]],
    tensors: Dict[str, Any],
) -> Optional[Tuple[float, str, Optional[str]]]:
    """Match bare `x_fp * (mean(x_fp^2) + eps)^(-0.5)` ending at `mul_op`."""
    if str(mul_op.get("op_type") or "") not in _MULS:
        return None
    mins = [t for t in mul_op.get("input_tensor_ids") or () if isinstance(t, str)]
    if len(mins) != 2:
        return None
    for idx in (0, 1):
        x_fp, inv_tid = mins[idx], mins[1 - idx]
        inv_op = producers.get(inv_tid)
        if inv_op is None or not _is_inv_sqrt_op(inv_op):
            continue
        inv_ins = [t for t in inv_op.get("input_tensor_ids") or () if isinstance(t, str)]
        add_op = producers.get(inv_ins[0]) if len(inv_ins) == 1 else None
        eps = _scalar_factor(add_op) if (add_op and str(add_op.get("op_type") or "") in _ADDS) else None
        add_ins = [t for t in (add_op or {}).get("input_tensor_ids") or () if isinstance(t, str)]
        mean_op = producers.get(add_ins[0]) if (eps is not None and len(add_ins) == 1) else None
        mean_ins = [t for t in (mean_op or {}).get("input_tensor_ids") or () if isinstance(t, str)]
        sq_op = producers.get(mean_ins[0]) if (mean_op and str(mean_op.get("op_type") or "") in _MEANS and len(mean_ins) == 1) else None
        if sq_op is not None and _is_square_op(sq_op, x_fp):
            c_dt = _tensor_dtype(inv_tid, tensors) or _tensor_dtype(add_ins[0], tensors) or _tensor_dtype(x_fp, tensors) or "float32"
            o_outs = mul_op.get("output_tensor_ids") or ()
            return float(eps), c_dt, (_tensor_dtype(o_outs[0], tensors) if o_outs else None)
    return None


def _match_upstream_unfused_rms_norm(
    op: Dict[str, Any],
    producers: Dict[str, Dict[str, Any]],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Optional[Tuple[Optional[str], Optional[float], Optional[str], Optional[str], Optional[str]]]:
    """Match unfused ATen RMSNorm ending at `op`: `x_fp * (mean(x_fp^2) + eps)^(-0.5) [* weight]`."""
    unw = _match_unweighted_upstream_rms_norm(op, producers, tensors)
    if unw is not None:
        return None, unw[0], unw[1], unw[2], None
    if str(op.get("op_type") or "") not in _MULS:
        return None
    inputs = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
    if len(inputs) != 2:
        return None
    for idx in (0, 1):
        w_tid, act_tid = inputs[idx], inputs[1 - idx]
        if not (fold_resolver.is_param_like(w_tid) and _is_1d_scale_shape(w_tid, tensors, hidden_dim)):
            continue
        act_op = producers.get(act_tid)
        unw = _match_unweighted_upstream_rms_norm(act_op, producers, tensors) if act_op is not None else None
        if unw is None:
            continue
        res_w, _, ref = fold_resolver.resolve_operand(w_tid, "norm")
        if ref is not None:
            return None, None, None, None, ref
        o_outs = op.get("output_tensor_ids") or ()
        return res_w, unw[0], unw[1], (_tensor_dtype(o_outs[0], tensors) if o_outs else None), None
    return None


def _step_post_op(
    cur: str,
    op: Dict[str, Any],
    moe_uid: Any,
    prod_uid: Dict[str, Any],
    op_rank: Dict[Any, int],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Tuple[Optional[PostStep], Optional[str], bool, Optional[str]]:
    """Classify one single-consumer op downstream of `custom::moe_fused`.
    Returns `(step_or_none, next_tid, stop_after, refusal)`."""
    kind = str(op.get("op_type") or "")
    inputs = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
    outs = op.get("output_tensor_ids") or ()
    if not outs:
        return None, None, True, f"no_residual:{kind or 'end'}"
    next_tid, cur_dt, out_dt = outs[0], _tensor_dtype(cur, tensors), _tensor_dtype(outs[0], tensors)
    if kind in _RESHAPES:
        step = PostStep("cast", out_dtype=out_dt) if (out_dt and cur_dt and out_dt != cur_dt) else None
        return step, next_tid, False, None
    if kind in _MULS:
        others = [t for t in inputs if t != cur]
        factor = _scalar_factor(op) if not others else None
        if not others and factor is not None:
            return PostStep("scale_scalar", scalar=factor, out_dtype=out_dt), next_tid, False, None
        if len(others) == 1 and fold_resolver.is_param_like(others[0]) and _is_1d_scale_shape(others[0], tensors, hidden_dim):
            res_p, _, ref = fold_resolver.resolve_operand(others[0], "post_scale")
            return (None, None, True, ref) if ref else (PostStep("scale_param", tensor_tid=res_p, out_dtype=out_dt), next_tid, False, None)
        return None, None, True, f"no_residual:{kind}"
    if kind == "custom::rms_norm":
        eps = float(stated_argument(op.get("attributes") or {}, "epsilon", kind))
        w_cands = [t for t in inputs if t != cur]
        res_w = None
        if w_cands:
            res_w, _, ref = fold_resolver.resolve_operand(w_cands[0], "post_norm")
            if ref:
                return None, None, True, ref
        return PostStep("rms_norm", tensor_tid=res_w, scalar=eps, compute_dtype="float32", out_dtype=out_dt), next_tid, False, None
    if kind in _ADDS or kind in _RESIDUAL_NORMS:
        others = [t for t in inputs if t != cur and not fold_resolver.is_param_like(t)]
        if len(others) != 1:
            return None, None, True, f"no_residual:{kind}"
        other_prod = prod_uid.get(others[0])
        if other_prod is not None and other_prod in op_rank and moe_uid in op_rank and op_rank[other_prod] >= op_rank[moe_uid]:
            return None, None, True, f"post_branch_after_moe:{kind}"
        sum_dt = _tensor_dtype(outs[1], tensors) if (kind in _RESIDUAL_NORMS and len(outs) > 1) else out_dt
        return PostStep("add_ready", tensor_tid=others[0], out_dtype=sum_dt), next_tid, (kind in _RESIDUAL_NORMS), None
    return None, None, True, f"no_residual:{kind or 'unknown'}"


def _post_steps_of(
    out_tid: str,
    moe_uid: Any,
    consumers: Dict[str, List[Dict[str, Any]]],
    prod_uid: Dict[str, Any],
    op_rank: Dict[Any, int],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Tuple[Tuple[PostStep, ...], Optional[str]]:
    """Build the graph-typed `post_steps` chain from `custom::moe_fused`'s output to block output `x_out`."""
    steps: List[PostStep] = []
    cur, seen = out_tid, {out_tid}
    while True:
        unfused = _match_downstream_unfused_rms_norm(cur, consumers, tensors, fold_resolver, hidden_dim)
        if unfused is not None:
            step, next_tid, ref = unfused
            if ref is not None:
                return (), ref
            assert step is not None and next_tid is not None
            steps.append(step)
            stop = False
        else:
            c_ops = consumers.get(cur) or ()
            if len(c_ops) != 1:
                break
            step, next_tid, stop, ref = _step_post_op(
                cur, c_ops[0], moe_uid, prod_uid, op_rank, tensors, fold_resolver, hidden_dim,
            )
            if ref is not None:
                return (), ref
            if step is not None:
                steps.append(step)
        if stop:
            break
        if next_tid is None or next_tid in seen:
            return (), "no_residual:cycle"
        cur = next_tid
        seen.add(cur)
    if not any(s.kind == "add_ready" for s in steps):
        return (), "no_residual:end"
    return tuple(steps), None


def _residual_of(tid: str, consumers: Dict[str, List[Dict[str, Any]]]) -> Tuple[Optional[str], float]:
    """`(residual, scale)` of the last sum a fused layer's output ends in (compat wrapper over `_post_steps_of`)."""
    steps, ref = _post_steps_of(tid, None, consumers, {}, {}, {}, _ConstFoldResolver({}, {}), None)
    if ref is not None or not steps:
        return None, 1.0
    residual, scale, found = None, 1.0, 1.0
    for st in steps:
        if st.kind == "scale_scalar" and st.scalar is not None:
            scale *= st.scalar
        elif st.kind == "add_ready":
            residual, found = st.tensor_tid, scale
    return residual, found


def _summarize_residual(steps: Tuple[PostStep, ...]) -> Tuple[str, float]:
    residual, scale, found = "", 1.0, 1.0
    for st in steps:
        if st.kind == "scale_scalar" and st.scalar is not None:
            scale *= st.scalar
        elif st.kind == "add_ready" and st.tensor_tid is not None:
            residual, found = st.tensor_tid, scale
    return residual, found


def _find_router_proj_op(
    resolved_router_tid: str,
    consumers: Dict[str, List[Dict[str, Any]]],
    tensors: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Find the hot `linear`/`mm`/`matmul` consuming `resolved_router_tid`, tracking hot 2D transpose parity."""
    w_cur, hot_w_transposed, seen_w = resolved_router_tid, False, {resolved_router_tid}
    while True:
        c_ops = consumers.get(w_cur) or ()
        for cand in c_ops:
            c_type = str(cand.get("op_type") or "")
            c_ins = [t for t in cand.get("input_tensor_ids") or () if isinstance(t, str)]
            if c_type in _ROUTER_PROJ_OPS and len(c_ins) >= 2 and c_ins[1] == w_cur:
                return cand, hot_w_transposed, None
        nxt_w = None
        for cand in c_ops:
            c_type = str(cand.get("op_type") or "")
            c_ins = [t for t in cand.get("input_tensor_ids") or () if isinstance(t, str)]
            if len(c_ins) == 1 and (c_type in _CONST_FOLD_COPY_OPS or _is_2d_transpose_01(cand, tensors)):
                if _is_2d_transpose_01(cand, tensors):
                    hot_w_transposed = not hot_w_transposed
                outs = cand.get("output_tensor_ids") or ()
                if outs and outs[0] not in seen_w:
                    nxt_w = outs[0]
                    seen_w.add(nxt_w)
                    break
        if nxt_w is None:
            return None, False, "router_input_unrecognized:no_proj_op"
        w_cur = nxt_w


def _walk_router_activation_upstream(
    act_tid: str,
    producers: Dict[str, Dict[str, Any]],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Walk upstream from router projection activation `act_tid` through reshapes, scales, and RMSNorm."""
    state: Dict[str, Any] = {
        "router_input_scalar": 1.0, "router_scale_tid": None,
        "norm_tid": None, "norm_eps": None, "norm_compute_dtype": None, "norm_out_dtype": None,
    }
    cur, pending_cast, seen = act_tid, None, {act_tid}
    while True:
        op = producers.get(cur)
        if op is None:
            return state, None
        kind = str(op.get("op_type") or "")
        unfused = _match_upstream_unfused_rms_norm(op, producers, tensors, fold_resolver, hidden_dim)
        if unfused is not None:
            if unfused[4] is not None:
                return None, unfused[4]
            state.update(norm_tid=unfused[0], norm_eps=unfused[1], norm_compute_dtype=unfused[2],
                         norm_out_dtype=pending_cast or unfused[3])
            return state, None
        if kind in _RMS_NORMS:
            state["norm_eps"] = float(stated_argument(op.get("attributes") or {}, "epsilon", kind))
            w_cands = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str) and fold_resolver.is_param_like(t)]
            if w_cands:
                res_n, _, ref = fold_resolver.resolve_operand(w_cands[-1], "norm")
                if ref is not None:
                    return None, ref
                state["norm_tid"] = res_n
            state.update(norm_compute_dtype="float32", norm_out_dtype=pending_cast or _tensor_dtype(cur, tensors))
            return state, None
        if kind in _ADDS:
            return state, None
        ins = [t for t in op.get("input_tensor_ids") or () if isinstance(t, str)]
        if kind in _RESHAPES and len(ins) == 1:
            if kind in _CAST_OPS:
                pending_cast = pending_cast or _tensor_dtype(cur, tensors)
            nxt = ins[0]
        elif kind in _MULS and len(ins) == 1 and _scalar_factor(op) is not None:
            state["router_input_scalar"] *= _scalar_factor(op)
            nxt = ins[0]
        elif kind in _MULS and len(ins) == 2:
            p_cands = [t for t in ins if fold_resolver.is_param_like(t) and _is_1d_scale_shape(t, tensors, hidden_dim)]
            a_cands = [t for t in ins if t not in p_cands]
            if len(p_cands) != 1 or len(a_cands) != 1 or state["router_scale_tid"] is not None:
                return None, f"router_input_unrecognized:{kind}"
            res_s, _, ref = fold_resolver.resolve_operand(p_cands[0], "scale")
            if ref is not None:
                return None, ref
            state["router_scale_tid"], pending_cast, nxt = res_s, None, a_cands[0]
        else:
            return None, f"router_input_unrecognized:{kind or 'unknown'}"
        if nxt in seen:
            return None, f"router_input_unrecognized:{kind or 'cycle'}"
        cur = nxt
        seen.add(cur)


def _trace_router_upstream(
    resolved_router_tid: str,
    consumers: Dict[str, List[Dict[str, Any]]],
    producers: Dict[str, Dict[str, Any]],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    hidden_dim: Optional[int],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Trace the hot projection op consuming `resolved_router_tid` and walk its activation input upstream."""
    proj_op, hot_w_transposed, ref = _find_router_proj_op(resolved_router_tid, consumers, tensors)
    if ref is not None or proj_op is None:
        return None, ref or "router_input_unrecognized:no_proj_op"
    proj_type = str(proj_op.get("op_type") or "")
    proj_ins = [t for t in proj_op.get("input_tensor_ids") or () if isinstance(t, str)]
    trace, walk_ref = _walk_router_activation_upstream(proj_ins[0], producers, tensors, fold_resolver, hidden_dim)
    if walk_ref is not None or trace is None:
        return None, walk_ref
    trace["router_transposed"] = bool((proj_type in ("aten::mm", "aten::matmul")) ^ hot_w_transposed)
    trace["router_dtype"] = _tensor_dtype(resolved_router_tid, tensors)
    trace["proj_bias_tid"] = proj_ins[2] if (proj_type == "aten::linear" and len(proj_ins) >= 3) else None
    return trace, None


def _collect_moe_blocks(
    ops: Dict[str, Any],
    tensors: Dict[str, Any],
    tier_cache: Dict[str, Any],
    weight_tier_fn,
    consumers: Dict[str, List[Dict[str, Any]]],
    prod_uid: Dict[str, Any],
    op_rank: Dict[Any, int],
    fold_resolver: _ConstFoldResolver,
):
    moe_by_block: Dict[Tuple[str, int], Tuple[str, int, Optional[Dict[str, Any]], Optional[int]]] = {}
    entries: List[Tuple[str, Tuple[str, int], Tuple[PostStep, ...], Optional[str]]] = []
    for uid, op in ops.items():
        if op.get("op_type") != FUSED_OP:
            continue
        attrs = op.get("attributes") or {}
        gates = attrs.get("expert_gate_weight_ids") or []
        slab = (attrs.get("stacked_experts") or {}).get("input_linear_tid")
        layer_key = gates[0] if gates else slab
        weight = slab or layer_key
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
        hs_shape = (tensors.get(attrs.get("hidden_states_tid") or "") or {}).get("shape")
        hidden_dim = int(hs_shape[-1]) if hs_shape and isinstance(hs_shape[-1], (int, float)) else None
        outs = op.get("output_tensor_ids") or ()
        post_steps, post_refusal = (
            _post_steps_of(outs[0], uid, consumers, prod_uid, op_rank, tensors, fold_resolver, hidden_dim)
            if outs else ((), "no_residual:end")
        )
        moe_by_block[bkey] = (layer_key, top_k, attrs.get("choice_routing"), hidden_dim)
        entries.append((layer_key, bkey, post_steps, post_refusal))
    return moe_by_block, entries


def _router_params_for(tbkey: Tuple[str, int], routers_by_block: Dict[Tuple[str, int], List[Tuple[str, str]]]):
    router_tid = bias_tid = None
    for rtid, rkey in routers_by_block.get(tbkey) or ():
        if "e_score_correction_bias" in rkey or rkey.endswith(".bias"):
            bias_tid = bias_tid or rtid
        elif rkey.endswith(".weight"):
            router_tid = router_tid or rtid
    return router_tid, bias_tid


def _resolve_target_router(
    tbkey: Tuple[str, int],
    hidden_dim: Optional[int],
    routers_by_block: Dict[Tuple[str, int], List[Tuple[str, str]]],
    consumers: Dict[str, List[Dict[str, Any]]],
    producers: Dict[str, Dict[str, Any]],
    tensors: Dict[str, Any],
    fold_resolver: _ConstFoldResolver,
    cache: Dict[Tuple[str, int], Tuple[Optional[Dict[str, Any]], Optional[str]]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if tbkey in cache:
        return cache[tbkey]
    raw_router_tid, raw_bias_tid = _router_params_for(tbkey, routers_by_block)
    if raw_router_tid is None:
        res: Tuple[Optional[Dict[str, Any]], Optional[str]] = (None, "router_missing")
    else:
        resolved_router_tid, _, ref = fold_resolver.resolve_param(raw_router_tid, "router")
        if ref is not None or resolved_router_tid is None:
            res = (None, ref or "router_missing")
        else:
            trace, trace_ref = _trace_router_upstream(
                resolved_router_tid, consumers, producers, tensors, fold_resolver, hidden_dim,
            )
            if trace_ref is not None or trace is None:
                res = (None, trace_ref or "router_input_unrecognized:unknown")
            else:
                bias_src = raw_bias_tid or trace.get("proj_bias_tid")
                resolved_bias_tid, _, bref = (
                    fold_resolver.resolve_operand(bias_src, "bias") if bias_src is not None else (None, False, None)
                )
                if bref is not None:
                    res = (None, bref)
                else:
                    trace["router_tid"], trace["bias_tid"] = resolved_router_tid, resolved_bias_tid
                    res = (trace, None)
    cache[tbkey] = res
    return res


def index_lookahead_routers(
    dag: Dict[str, Any],
    weight_tier_fn,
    skips: Optional[Dict[str, int]] = None,
) -> Dict[str, List[LookaheadTarget]]:
    """Index L+1 and L+2 lookahead router targets for every `custom::moe_fused` layer in `dag`, calling
    `weight_tier_fn` (NeuroTax `weight_residency_tier`) ONCE per weight key at load/compile time."""
    if not dag:
        return {}
    tensors, ops = dag.get("tensors") or {}, dag.get("ops") or {}
    fold_resolver = _ConstFoldResolver(dag, tensors)
    hot_ops = {u: op for u, op in ops.items() if u not in fold_resolver.folded_away}
    order = [u for u in (dag.get("execution_order") or ()) if u in hot_ops] or list(hot_ops.keys())
    op_rank = {u: i for i, u in enumerate(order)}
    routers_by_block, tier_cache = _index_block_roles(tensors, weight_tier_fn)
    consumers = _consumers_of(hot_ops)
    producers, prod_uid = _producers_of(hot_ops)
    moe_by_block, entries = _collect_moe_blocks(
        hot_ops, tensors, tier_cache, weight_tier_fn, consumers, prod_uid, op_rank, fold_resolver,
    )
    router_cache: Dict[Tuple[str, int], Tuple[Optional[Dict[str, Any]], Optional[str]]] = {}
    result: Dict[str, List[LookaheadTarget]] = {}
    for src_layer, (prefix, bidx), post_steps, post_refusal in entries:
        next_blocks = [(o, (prefix, bidx + o)) for o in (1, 2) if (prefix, bidx + o) in moe_by_block]
        if not next_blocks:
            continue
        if post_refusal is not None or not post_steps:
            if skips is not None:
                key = post_refusal or "no_residual:end"
                skips[key] = skips.get(key, 0) + 1
            continue
        res_tid, res_scale = _summarize_residual(post_steps)
        targets: List[LookaheadTarget] = []
        for offset, tbkey in next_blocks:
            tgt_layer, top_k, choice, hidden_dim = moe_by_block[tbkey]
            info, ref = _resolve_target_router(
                tbkey, hidden_dim, routers_by_block, consumers, producers, tensors, fold_resolver, router_cache,
            )
            if ref is not None or info is None:
                if skips is not None:
                    key = ref or "router_missing"
                    skips[key] = skips.get(key, 0) + 1
                continue
            targets.append(LookaheadTarget(
                src_layer, tgt_layer, offset, info["router_tid"], info["bias_tid"], info["norm_tid"], top_k,
                dict(choice) if isinstance(choice, dict) else None, res_tid, res_scale, info["norm_eps"],
                post_steps, info["router_transposed"], info["router_dtype"], info["router_scale_tid"],
                info["router_input_scalar"], info["norm_compute_dtype"], info["norm_out_dtype"],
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
