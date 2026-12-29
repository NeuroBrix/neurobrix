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
Ours is global LRU, demand-fetched, plus the PREFETCH of step 3 (2026-10-18): while layer L's
experts compute, the experts the PREVIOUS token routed to at layer L+1 are copied ahead (temporal
locality of MoE routing: the prediction is the last routing seen at that layer, nothing learned
elsewhere), into slots the current call does not hold (`protect`); the real call at L+1 finds them
resident and waits only for their copies' events. The layer order is the order the calls arrive in
(`note`), never a name; a prefetch is planned only when the next layer's predicted set and the
current call both fit in the slots (`plan_prefetch`), else none, the reason kept for the summary.
`NBX_EXPERT_PREFETCH=0` keeps the demand-fetched path - the oracle a prefetching run is judged
against (byte identity: the same bytes land in the slots, the experts compute in the same order).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Tuple, Union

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

    def __init__(self, n_slots: int):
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

    def __len__(self) -> int:
        return len(self._lru)

    def reset(self) -> None:
        """Every slot free again, the map empty: another residency (the card's, for decode tokens) filled the slots
        since this one's last call, so none of its entries says what a slot holds any more."""
        self._lru.clear()
        self._free = list(range(self.n_slots - 1, -1, -1))
        self._prefetched.clear()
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
        return slots, missed

    def _place(self, layer: Hashable, experts: List[int], protect) -> Tuple[Dict[int, int], List[int]]:
        """Slots for `experts` at `layer`: hits moved to the recent end, misses given a free slot or the
        least recent slot outside this set and outside `protect` (keys another call still reads)."""
        call = {(layer, e) for e in experts}
        keep = call | set(protect)
        slots: Dict[int, int] = {}
        missed: List[int] = []
        for e in experts:
            slot = self._lru.get((layer, e))
            if slot is not None:
                self._lru.move_to_end((layer, e))
                slots[e] = slot
        for e in experts:
            if e in slots:
                continue
            if self._free:
                slot = self._free.pop()
            else:
                victim = next((k for k in self._lru if k not in keep), None)
                if victim is None:
                    raise RuntimeError(f"ZERO FALLBACK: expert store found no evictable slot for {layer!r}")
                if victim in self._prefetched:
                    self._prefetched.discard(victim)
                    self.prefetch_wasted += 1
                slot = self._lru.pop(victim)
            self._lru[(layer, e)] = slot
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
