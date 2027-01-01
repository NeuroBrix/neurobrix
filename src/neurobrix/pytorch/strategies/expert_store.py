"""The `expert_store` component strategy: zero3's ratchet with the dense part resident and the routed
experts served from an expert cache on the card.

Prism selects it (`_zero3_resident_budgets`) for a routed component when its dense part plus one
layer's full expert set fit the room zero3 would have streamed through, but not every weight. The
plan carries two figures: `resident_weight_mb` (the dense part) and `expert_cache_mb` (the cache).

The runtime half is a different ratchet STATE, not a different class. `Zero3Strategy` builds it
when the component's allocation names `expert_store`, so every path that reaches zero3 reaches
it: plan-level zero3, and the lazy_sequential brick in both engines. The state holds:
* one resident pseudo-block -1 with every weight the ratchet would have streamed that is not a
  routed expert. It is bound before the priming sweep and re-bound at each pass's first op, like
  zero3's non-block weights, and no block streams;
* the expert weights, which stay on the host, their arena slots bound to the host tensors: pinned, or -
  past the host budget Prism pins them to (`expert_host_pinned_mb`) - views of the container's files
  (`core/runtime/expert_files.py`); `store.host_homes` says which, per layer and expert;
* the PyTorch engine's expert store (`core/runtime/graph/expert_store.py`, torch) sized
  `expert_cache_mb // one expert's bytes` slots. It is published as `_expert_store` on the
  sequence (the compiled MoE closures) and on the executor, which call it with the experts each
  fused op routes to.

On a unified device the plan marks the store `expert_files` (Prism Strategy 2.5): the dense part is
loaded to the device and the expert weights are views of the container's shards
(`core/runtime/expert_files.py`), never pinned - on Metal pinned host memory counts against the same
working set - and the torch store copies on the device's one queue (no CUDA stream).

The PyTorch branch's (RED_LINES.md lines 16-22): the Triton engine's store is its twin's
(`neurobrix.triton.strategies.expert_store`); a caller that says it is the Triton engine is refused by name.
"""
from __future__ import annotations

from typing import Optional, Any, Dict, Iterable, Set

from neurobrix.core.runtime.expert_residency import (
    HostRamPool, file_expert_dtypes,
    LookaheadGate,
    FILE, FUSED_OP, PINNED, ExpertResidency, routed_layers, stacked_layers)
from neurobrix.core.workspace import expert_host_compute_max_tokens
import logging
_log = logging.getLogger(__name__)

#: The component strategy name, as Prism writes it into the plan.
EXPERT_STORE = "expert_store"

_MIB = 1024 * 1024


def expert_cache_mb(allocations: Dict[str, Any], component_name: str) -> float:
    alloc = allocations.get(component_name)
    return float(alloc.get('expert_cache_mb', 0.0)) if isinstance(alloc, dict) else 0.0


def holds_expert_files(allocations: Dict[str, Any], component_name: str) -> bool:
    """True when the plan holds `component_name` as a unified expert store whose experts are views of
    the container's files: nothing of it is pinned, and its torch path runs without CUDA streams."""
    alloc = allocations.get(component_name)
    return (isinstance(alloc, dict) and alloc.get('strategy') == EXPERT_STORE
            and bool(alloc.get('expert_files')))


def card_residency_applies(is_triton: bool, store: Any, like) -> bool:
    """Whether a decode token's residency is kept ON THE CARD: never on the PyTorch engine (the Triton engine's
    `NBXExpertStore.enable_device_decode`, `neurobrix.triton.strategies.expert_store`). It decides; it builds nothing;
    the Triton engine asking here is refused by name."""
    if is_triton:
        raise RuntimeError("ZERO FALLBACK: expert store: the Triton branch's strategies are neurobrix.triton.strategies")
    return False


def pin_with_stacked_experts(executor: Any, pin) -> None:
    """Run `pin()` (the strategy's page-locking of the executor's host weights) with the executor's stacked slabs laid
    out (out x in) before it and cut after it: every expert is then held under its own name as a view of its slab's
    pinned memory (`expert_residency.StackedSlabs.slices`), read by the store as any expert. A slab stored (in x out) is
    laid out one at a time, the stored one dropped with it: the host holds the weights once, plus the slab in hand
    (`expert_topology.transposition_mb` prices it). The views are put aside while `pin` gathers the weights, which
    copies each entry it is given: a slab is never pinned twice. An expert left in the files, or pinned on its own
    from them, is not touched."""
    weights = executor._weights
    cut = executor.__dict__.setdefault("_stacked_views", {})      # {expert weight name: its slab}, of the last cut
    # a slab whose experts are still held was laid out by the last cut; one the loader read again is as stored
    laid_out = {slab for name, slab in cut.items() if weights.pop(name, None) is not None}
    todo = {}
    for layer, slabs in stacked_layers(getattr(executor, "_dag", None) or {}).items():
        wanted = [n for e in range(slabs.n_experts) for n in slabs.expert_names(e) if n not in weights]
        if not wanted:
            continue
        todo[layer] = (slabs, wanted)
        for name in slabs.transposed:
            if name not in laid_out:
                weights[name] = weights[name].transpose(1, 2).contiguous()
    pin()
    cut.clear()
    for layer, (slabs, wanted) in todo.items():
        w_in, w_out = weights[slabs.w_in], weights[slabs.w_out]
        hidden = w_in.shape[2]
        if (tuple(w_in.shape), tuple(w_out.shape)) != ((slabs.n_experts, 2 * slabs.ffn, hidden),
                                                       (slabs.n_experts, hidden, slabs.ffn)):
            raise RuntimeError(f"ZERO FALLBACK: the stacked slabs of {layer!r} hold {tuple(w_in.shape)} and "
                               f"{tuple(w_out.shape)} (out x in), and the graph reads {slabs.n_experts} experts of "
                               f"ffn {slabs.ffn} in them")
        slices = slabs.slices(hidden)
        for name in wanted:
            slab, first, shape = slices[name]
            weights[name] = weights[slab].view(-1)[first:first + shape[0] * shape[1]].view(shape)
            cut[name] = slab


def held_host_copy(view, compute_dtype):
    """A host copy of the mapped expert `view`, in the dtype this engine holds it in under `compute_dtype`."""
    return view.to(dtype=held_torch_dtype(view.dtype, compute_dtype), copy=True)


def held_torch_dtype(stored, compute):
    """The torch dtype this engine holds a weight stored as `stored` in (`core/dtype/config.compiled_weight_dtype`)."""
    import torch
    from neurobrix.core.runtime.expert_files import held_dtype
    return getattr(torch, held_dtype(stored, compute, expert_dtype_reader()))


def _host_homes_of(executor: Any, layers: Dict[str, Any]) -> Dict[str, Dict[int, str]]:
    """{layer: {expert: "pinned" | "file"}} as the plan placed them (`expert_host_homes`); all pinned without files."""
    return (getattr(executor, "_expert_homes", None)
            or getattr(executor, "expert_host_homes", None)
            or {key: {e: PINNED for e in range(len(g))} for key, (g, _u, _d) in layers.items()})


def _setup_host_and_cache(snap_fn, allocations: Dict[str, Any], component_name: str, executor: Any,
                          store: Any, layers: Dict[str, Any], n_slots: int, release_fn,
                          skip_layers: Iterable[str] = ()) -> int:
    store.host_homes = _host_homes_of(executor, layers)
    pool = getattr(store, "ram_pool", None)
    recycled = pool is not None and pool.capacity > 0
    n_file = sum(1 for homes in store.host_homes.values() for h in homes.values() if h == FILE)
    skipped = set(skip_layers)
    home_layers = {k: len(g) for k, (g, _u, _d) in layers.items() if k not in skipped}
    if holds_expert_files(allocations, component_name) or n_slots <= 0 or not home_layers:
        return n_file
    from neurobrix.core.runtime.expert_residency import expert_fill_order
    if hasattr(executor, "expert_frequency"):
        freq = executor.expert_frequency
    else:
        from neurobrix.core.runtime.routing_reuse import recorded_frequency
        freq = recorded_frequency(getattr(executor, "_cache_path", None), component_name,
                                  n_experts={k: len(g) for k, (g, _u, _d) in layers.items()}, branch="pytorch")
    for key, e in reversed(expert_fill_order(home_layers, freq)[:n_slots]):
        g, u, d = layers[key]
        t = snap_fn(executor, {0: {"weight_tensor_ids": [g[e], u[e], d[e]]}})
        trip = (t[g[e]], t[u[e]], t[d[e]])
        _, events = store.acquire(key, [e], lambda _e, _t=trip: _t)
        for ev in events.values():
            ev.wait()
        if release_fn is not None and not recycled and events and store.host_homes[key][e] == FILE:
            for _t in trip:
                release_fn(_t)
    store.residency.hits = store.residency.misses = 0
    store.residency.order.clear()
    store.residency.last_routed.clear()
    store.bytes_in = 0
    if recycled:
        pool.reset_counts()
    return n_file



def _attach_routing_record(component_name: str, executor: Any, store: Any, layers: Dict[str, Any], top_k: int) -> None:
    from neurobrix.core.runtime import routing_reuse as _rr
    _model = executor._registry_model_name() if hasattr(executor, "_registry_model_name") else None
    if _model:
        store.lookahead_record = (_model, component_name)
        _existing = _rr.load(_model, component_name, "pytorch")
        if _existing is None or not _existing.get("curve"):      # this branch's own curve
            _n_exp = max(len(ids[0]) for ids in layers.values())
            store.trace = _rr.ExpertTrace(_model, component_name, "pytorch", top_k, _n_exp)


def _build_lookahead_gate(dev_idx: int, file_dtypes: Iterable[str] = ()) -> Optional[LookaheadGate]:
    """Calibrate `LookaheadGate` from the active hardware profile's measured bandwidths (propagates MissingFact).
    `file_dtypes`: what the experts a copy reads from the files are stored in. Their rate is the profile's storage
    rate, or, on a profile that states none, this engine's measured cold load to the host: the same read and convert."""
    from neurobrix.pytorch.prism import autodetect as _auto
    from neurobrix.pytorch.prism import loader as _loader
    from neurobrix.pytorch.prism import time_estimate as _te
    hw_id = _auto.ACTIVE_HARDWARE_ID
    if not hw_id:
        raise _te.MissingFact("no active hardware profile: LookaheadGate has no measured bandwidth to price a copy on")
    profile = _loader.load_profile(hw_id)
    dev = next((d for d in profile.devices if d.index == int(dev_idx)), None)
    if dev is None:
        raise _te.MissingFact(f"cuda:{dev_idx}: the profile {hw_id!r} declares no device of that index "
                              f"(it declares {[d.index for d in profile.devices]})")
    df = _te.device_facts(
        getattr(dev, "measured", None), f"cuda:{dev_idx}",
        declared_memory_gbps=getattr(dev, "memory_bandwidth_gbps", None),
    )
    hf = _te.host_facts(
        getattr(profile, "host_measured", None),
        declared_memory_gbps=getattr(profile, "host_memory_bandwidth_gbps", None),
    )
    if not df.h2d_bps:
        raise _te.MissingFact(f"cuda:{dev_idx}: missing h2d_gbps for LookaheadGate")
    if not hf.memory_bps:
        raise _te.MissingFact("host: missing host_memory_gbps for LookaheadGate")
    storage_gbps = None if hf.storage_bps is None else hf.storage_bps / 1e9      # a stated 0 is refused by the gate
    if storage_gbps is None and file_dtypes:
        storage_gbps = min(_te.loader_bps(df, "compiled", d, "host", "cold", f"cuda:{dev_idx}") for d in file_dtypes) / 1e9
    return LookaheadGate(df.h2d_bps / 1e9, hf.memory_bps / 1e9, storage_gbps)


def _gated_residency(n_slots: int, dev_idx: int, executor: Any, layers: Dict[str, Any], views,
                     unified: bool, copies_ahead: bool) -> ExpertResidency:
    """The store's residency, its lookahead gate priced on the dtypes the plan's file experts are stored in. A store
    that never copies ahead (`copies_ahead` False) has no copy to price and no gate."""
    if not copies_ahead:
        return ExpertResidency(n_slots)
    in_files = [] if unified else file_expert_dtypes(layers, _host_homes_of(executor, layers), views,
                                                     lambda t: str(t.dtype).removeprefix("torch."),
                                                     getattr(executor, "_expert_file_hosts", None))
    return ExpertResidency(n_slots, gate=_build_lookahead_gate(dev_idx, in_files))


def _build_host_ram_pool(snap_fn, executor: Any, layers: Dict[str, Any], host_homes: Dict[str, Dict[int, str]],
                         compute, unified: bool, file_hosts: Optional[Dict[Any, Any]]) -> HostRamPool:
    """The recycled host experts: the weights of the experts the plan pinned, in the memory they were loaded into, so
    the pool stays within Prism's `expert_host_pinned_mb` to the byte. Inactive when the plan leaves no expert in the
    files, pins none, or the card reads the files itself (`unified`). `file_hosts` {(layer, expert): (gate, up, down)
    file views} are the executor's (`GraphExecutor._expert_file_views`)."""
    homes = {h for of_layer in host_homes.values() for h in of_layer.values()}
    if unified or not {FILE, PINNED} <= homes:
        return HostRamPool()
    if not file_hosts:
        raise RuntimeError("ZERO FALLBACK: the plan pins some experts and leaves others in the files, and the executor "
                           "has no `_expert_file_hosts` views to refill the pinned places from")
    slots = {}
    for key, (g, u, d) in layers.items():
        for e in range(len(g)):
            if host_homes[key][e] == PINNED:
                t = snap_fn(executor, {0: {"weight_tensor_ids": [g[e], u[e], d[e]]}})
                slots[(key, e)] = (t[g[e]], t[u[e]], t[d[e]])

    import torch
    from neurobrix.pytorch.core.dtype.converter import safe_dtype_convert
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import address
    from neurobrix.pytorch.prism.cpu_config import compute_beside_the_engine

    def held(stored):
        return held_torch_dtype(stored, compute)

    def fill(slot, views):
        with torch.inference_mode():    # a mode of each thread, and the only one that may write the loader's weights
            for dst, src in zip(slot, views):
                safe_dtype_convert(src, dst.dtype, out=dst)

    def serve(views):
        """The views themselves where the store copies them as stored (bf16 converts in its fp16 slot), else a copy in
        the held dtype that lasts as long as the read."""
        as_stored = {(torch.bfloat16, torch.float16)}
        return tuple(t if held(t.dtype) == t.dtype or (t.dtype, held(t.dtype)) in as_stored
                     else held_host_copy(t, compute) for t in views)
    return HostRamPool(
        slots, file_hosts=file_hosts,
        geometry=lambda trip: tuple((tuple(t.shape), t.dtype) for t in trip),
        held_geometry=lambda trip: tuple((tuple(t.shape), held(t.dtype)) for t in trip),
        fill=fill, serve=serve,
        release_pages=lambda trip: [executor.release_mapped_expert_pages(t) for t in trip],
        address=lambda trip: [address(t) for t in trip],
        read_ahead=lambda trip: [executor.read_ahead_expert_pages(t) for t in trip],
        # The engine thread computes the experts that are not on the card on these same cores (`run_host_expert`).
        reader_setup=compute_beside_the_engine)


def _expert_geometry(snap, executor: Any, layers: Dict[str, Any], held_dtype_of):
    """`(geometry, views)`: the `(shape, dtype)` of one expert's gate, up and down in the dtype they are held in
    (`held_dtype_of(weight)`), which sets the store's slots and which every expert must share, and the host weights of
    every expert, in order."""
    layer0 = next(iter(layers))
    geometry, views = None, []
    for key, (g, u, d) in layers.items():
        for e in range(len(g)):
            trip = snap(executor, {0: {'weight_tensor_ids': [g[e], u[e], d[e]]}})
            if len(trip) != 3:
                raise RuntimeError(
                    f"ZERO FALLBACK: expert {e} of {key!r} has {len(trip)} of its 3 weights in the "
                    f"executor's weights - the store copies host experts")
            views.extend(trip[t] for t in (g[e], u[e], d[e]))
            geo = tuple((tuple(t.shape), held_dtype_of(t)) for t in views[-3:])
            geometry = geometry or geo
            if geo != geometry:
                raise RuntimeError(
                    f"ZERO FALLBACK: expert {e} of {key!r} is {geo}, expert 0 of {layer0!r} is {geometry} "
                    f"- the store's slots hold one expert geometry per component")
    return geometry, views


def _equip_store(z3: Any, component_name: str, executor: Any, seq: Any, is_triton: bool, store: Any, holders: list,
                 layers: Dict[str, Any], snap: Any, compute: Any, unified: bool, n_slots: int, top_k: int, like: Any,
                 widest: int, rel: Any) -> int:
    """Give the store its host pool, its hosts, its first experts and its routing record, and publish it on the sequence
    and the executor; a step that fails releases what the earlier ones took. Returns the experts read from the files."""
    try:
        store.ram_pool = _build_host_ram_pool(snap, executor, layers, _host_homes_of(executor, layers), compute,
                                              unified, getattr(executor, "_expert_file_hosts", None))
        n_file = _setup_host_and_cache(snap, z3.context.allocations, component_name, executor, store, layers,
                                       n_slots, rel, getattr(seq, '_expert_cards', None) or ())
        seq._expert_store = executor._expert_store = store
        _attach_routing_record(component_name, executor, store, layers, top_k)
        # A decode token's residency on the card: the Triton engine's alone (`card_residency_applies`).
        if card_residency_applies(is_triton, store, like):
            store.enable_device_decode({k: i for i, k in enumerate(layers)}, widest)
        return n_file
    except BaseException:       # the pinned places name their own experts again, and nobody keeps a half-built store
        release_expert_store({'seq': seq, 'executor': executor, 'expert_store': store, 'held_experts': holders})
        raise


def build_expert_store_state(z3: Any, component_name: str, executor: Any, seq: Any, is_triton: bool,
                             blocks: Dict[int, Dict[str, Any]], dev_idx: int, transfer_stream: int,
                             transfer_stream_torch: Any) -> Dict[str, Any]:
    """The ratchet state of an `expert_store` component (see the module docstring). `z3` is the
    Zero3Strategy whose helpers (snapshot, byte count, prefetch, install) the state reuses."""
    dag = getattr(executor, '_dag', None) or {}
    layers = routed_layers(dag)
    if not layers:
        raise RuntimeError(
            f"ZERO FALLBACK: {component_name} is planned `expert_store` but its executed graph holds "
            f"no fused routed layer (custom::moe_fused) - the plan and the graph disagree")
    expert_tids: Set[str] = {t for ids in layers.values() for x in ids for t in x}
    expert_tids |= {f"param::{w}" for s in stacked_layers(dag).values() for w in (s.w_in, s.w_out)}
    dense = [t for t in dict.fromkeys(t for e in blocks.values() for t in e.get('weight_tensor_ids', []))
             if t not in expert_tids]
    dense_entry = {'first_op': 0, 'last_op': -1, 'weight_tensor_ids': dense}
    snap = z3._snapshot_cpu_originals
    cpu_originals = snap(executor, {-1: dense_entry})
    dense_bytes = z3._host_bytes(dense_entry, cpu_originals)
    resident_mb = z3._resident_budget_mb(component_name)
    if dense_bytes > resident_mb * _MIB:
        raise RuntimeError(
            f"ZERO FALLBACK: {component_name}'s dense part is {dense_bytes / _MIB:.1f} MB on the host and "
            f"the plan keeps {resident_mb:.0f} MB resident - Prism priced a different dense part")

    import torch
    compute = executor._placement_torch_dtype()
    geometry, _views = _expert_geometry(snap, executor, layers, lambda t: held_torch_dtype(t.dtype, compute))
    like = tuple(torch.empty(s, dtype=d, device="meta") for s, d in geometry)
    slot_bytes = sum(t.numel() * t.element_size() for t in like)
    cache_mb = expert_cache_mb(z3.context.allocations, component_name)
    n_slots = int(cache_mb * _MIB // slot_bytes) if slot_bytes else 0
    widest = max(len(ids[0]) for ids in layers.values())
    ops = dag.get('ops') or {}
    top_k = max(int((op.get('attributes') or {}).get('top_k', 0)) for op in ops.values()
                if op.get('op_type') == FUSED_OP)
    if n_slots < top_k:
        raise RuntimeError(
            f"ZERO FALLBACK: {component_name}'s expert cache is {cache_mb:.0f} MB = {n_slots} slots of "
            f"{slot_bytes / _MIB:.2f} MB, below the top_k={top_k} experts one token reads - Prism "
            f"selects expert_store only when the routed working set fits")

    unified = holds_expert_files(z3.context.allocations, component_name)
    residency = _gated_residency(n_slots, dev_idx, executor, layers, _views, unified,
                                 copies_ahead=torch.device(z3.exec_device).type == "cuda")
    if is_triton:
        raise RuntimeError(f"ZERO FALLBACK: {component_name}: the Triton branch's strategies are "
                           f"neurobrix.triton.strategies (this is the PyTorch engine's expert store)")
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
    rel = (executor._release_expert_pages if unified
           else (getattr(executor, "release_mapped_expert_pages", None)
                 if getattr(executor, "_expert_file_keys", None) else None))
    store = TorchExpertStore(residency, torch.device(z3.exec_device), like, release=rel, host_compute_max_tokens=0 if unified else expert_host_compute_max_tokens(), decode_on_host=False if unified else bool((z3.context.allocations.get(component_name) or {}).get("expert_decode_on_host", False)))
    holders = _hold_experts_on_cards(z3, component_name, executor, seq, is_triton, layers)
    _n_file = _equip_store(z3, component_name, executor, seq, is_triton, store, holders, layers, snap, compute, unified,
                           n_slots, top_k, like, widest, rel)

    state: Dict[str, Any] = {
        'seq': seq,
        'is_triton': is_triton,
        'exec_dev_idx': dev_idx,
        'blocks': {-1: dense_entry},
        'op_to_block': {},
        'cpu_originals': cpu_originals,
        'gpu_cache': {},
        'block_events': {},
        'current_block': -1,
        'transfer_stream': transfer_stream,
        'transfer_stream_torch': transfer_stream_torch,
        'primed': False,
        'executor': executor,
        'resident': {-1},
        'streamed': [],
        'fresh_pass': False,
        'expert_store': store,
        'held_experts': holders,
    }
    z3._ratchet[component_name] = state
    z3._prefetch_block(state, -1, is_triton)
    z3._wait_for_block(state, -1, is_triton)
    z3._install_block_on_arena(state, -1)
    _log.debug(f"[ExpertStore] {component_name}: dense {dense_bytes / _MIB:.0f} MB resident (plan "
        f"{resident_mb:.0f} MB), {len(layers)} routed layers x {widest} experts on the host ({_n_file} of them read from the files, the rest pinned), cache "
        f"{n_slots} slots x {slot_bytes / _MIB:.2f} MB = {n_slots * slot_bytes / _MIB:.0f} MB (plan "
        f"{cache_mb:.0f} MB), path=native")
    return state


def _hold_experts_on_cards(z3: Any, component_name: str, executor: Any, seq: Any, is_triton: bool,
                           layers: Dict[str, Any]) -> list:
    """The routed experts of the blocks Prism holds WHOLE on other cards (`ComponentAllocation.expert_cards`, S3),
    copied once onto those cards and published as `_expert_cards` {layer key: (card, (gate, up, down))} on the
    sequence and the executor: their fused op runs on that card (the compiled MoE closure). Each layer's block is read as Prism reads it (`expert_topology._block_of`, the first gate
    weight); a block Prism holds on a card with no routed layer of this graph is refused by name. Returns the holders."""
    cards = (z3.context.allocations.get(component_name) or {}).get('expert_cards') or {}
    seq._expert_cards = executor._expert_cards = None
    if not cards:
        return []
    from neurobrix.pytorch.prism.expert_topology import _block_of
    tensors = (getattr(executor, '_dag', None) or {}).get('tensors') or {}
    owner: Dict[int, str] = {}
    for card, spec in cards.items():
        first, last = (int(b) for b in spec['blocks'])
        for b in range(first, last + 1):
            owner[b] = card
    per_card: Dict[str, Dict[str, list]] = {}
    covered = set()
    for key, (g, u, d) in layers.items():
        b = _block_of(key, tensors)
        card = owner.get(b)
        if card is None:
            continue
        covered.add(b)
        trips = []
        for e in range(len(g)):
            t = z3._snapshot_cpu_originals(executor, {0: {'weight_tensor_ids': [g[e], u[e], d[e]]}})
            trips.append((t[g[e]], t[u[e]], t[d[e]]))
        per_card.setdefault(card, {})[key] = trips
    missing = sorted(set(owner) - covered)
    if missing:
        raise RuntimeError(
            f"ZERO FALLBACK: the plan holds blocks {missing} of {component_name} on "
            f"{sorted({owner[b] for b in missing})} and its executed graph routes no layer of them - the plan and "
            f"the graph disagree")
    held: Dict[str, Any] = {}
    holders = []
    compute = executor._placement_torch_dtype()
    for card, lay in sorted(per_card.items()):
        from neurobrix.pytorch.core.runtime.graph.expert_store import TorchHeldExperts
        holder = TorchHeldExperts(card, lay, lambda stored: held_torch_dtype(stored, compute))
        holders.append(holder)
        for key in lay:
            held[key] = (card, holder.layers[key])
        _log.debug(f"[ExpertStore] {component_name}: blocks {cards[card]['blocks']} - {len(lay)} routed layers, every "
                   f"expert - held on {card}: {holder.bytes / _MIB:.0f} MB (plan {cards[card]['cache_mb']:.0f} MB)")
    seq._expert_cards = executor._expert_cards = held
    return holders


def release_expert_store(state: Dict[str, Any]) -> None:
    for holder in state.get('held_experts') or ():
        holder.release()
    for holder in (state.get('seq'), state.get('executor')):
        if holder is not None and getattr(holder, '_expert_cards', None):
            holder._expert_cards = None
    store = state.get('expert_store')
    if store is None:
        return
    store.release()
    for holder in (state.get('seq'), state.get('executor')):
        if holder is not None and getattr(holder, '_expert_store', None) is store:
            holder._expert_store = None


def expert_dtype_reader():
    """Return the PyTorch branch's `DtypeReader` for `expert_files`."""
    from neurobrix.core.dtype.config import compiled_weight_dtype
    from neurobrix.core.runtime.expert_files import DtypeReader
    from neurobrix.pytorch.torch_dtypes import itemsize, parse_dtype
    return DtypeReader(parse=parse_dtype, held=compiled_weight_dtype, itemsize=itemsize)


def expert_file_view_builder(compute_dtype):
    """Return `(view_builder, note_pages)` for PyTorch mapped expert file views."""
    import mmap
    from neurobrix.pytorch.mapped_pages import ShardMaps, can_drop_pages

    def _builder():
        if not can_drop_pages():
            raise RuntimeError(
                "ZERO FALLBACK: mapped expert files require mmap.madvise(MADV_DONTNEED) to release pages after copying")
        import torch
        from neurobrix.core.dtype.config import compiled_weight_dtype
        sf_of = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64"}
        torch_of = {v: k for k, v in sf_of.items()}
        name_of = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32", torch.float64: "float64"}
        sf_by_name = {name_of[t]: sf for t, sf in sf_of.items()}
        comp_name = name_of.get(compute_dtype, str(compute_dtype))

        def held_as(sf):
            return sf_by_name[compiled_weight_dtype(name_of[torch_of[sf]], comp_name)] if sf in torch_of else sf

        def build(m, span, key):
            dt = torch_of[span.dtype]
            n = span.nbytes // torch.empty((), dtype=dt).element_size()
            return torch.frombuffer(m, dtype=dt, count=n, offset=span.offset).view(span.shape)

        return held_as, build, mmap.ACCESS_COPY, ShardMaps

    return _builder, True
