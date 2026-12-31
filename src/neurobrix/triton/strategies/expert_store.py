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
* the Triton engine's expert store (`triton/expert_store.py`, NBXTensor) sized `expert_cache_mb // one expert's bytes` slots. It is published
  as `_expert_store` on the sequence (the triton MoE closures) and on the executor
  (triton-sequential dispatch), which call it with the experts each fused op routes to.

On a unified device the plan marks the store `expert_files` (Prism Strategy 2.5): the dense part is
loaded to the device and the expert weights are views of the container's shards
(`core/runtime/expert_files.py`), never pinned - on Metal pinned host memory counts against the same
working set. They are read in place where each one's weights are a system page or wider (`binds_in_place`), else copied.

The Triton branch's twin of `pytorch/strategies/expert_store.py`, Torch-free (RED_LINES.md lines 16-19): the store
and the held experts are the library's and the Triton engine's; a caller that says it is not the Triton engine
(`is_triton` False) is refused by name.
"""
from __future__ import annotations

import os
from typing import Optional, Any, Dict, Iterable, Set

from neurobrix.core.runtime.expert_residency import (
    HostRamPool, file_expert_dtypes,
    LookaheadGate,
    FILE, FUSED_OP, PINNED, ExpertResidency, routed_layers, stacked_layers)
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
    the container's files: nothing of it is pinned."""
    alloc = allocations.get(component_name)
    return (isinstance(alloc, dict) and alloc.get('strategy') == EXPERT_STORE
            and bool(alloc.get('expert_files')))


def binds_in_place(views, compute) -> bool:
    """Whether a unified store reads its experts where the files' pages hold them. The device registers a binding by
    the system page it starts on (`DeviceAllocator.bind_mapped`): two weights narrower than a page - slices of a
    stacked slab - may start on one, would be one binding, and the first expert unbound would take the other's away;
    and a view in another dtype than `compute` is converted by the copy into a slot. Either is copied into the slots."""
    page = os.sysconf("SC_PAGESIZE")
    return all(t.nbx_dtype == compute and t.numel() * t.element_size() >= page for t in views)


def card_residency_applies(is_triton: bool, store: Any, like) -> bool:
    """Whether a decode token's residency is kept ON THE CARD (`NBXExpertStore.enable_device_decode`): the Triton
    engine, half-precision experts COPIED into slots (not bound in place) with every host expert pinned (never
    file-backed: `_host_tables_for` requires page-locked tensors), the routing's reuse curve already recorded
    (the trace reads the routing back) - and a backend whose kernels read a tensor's `data_ptr()` as their address,
    which the residency's launches stand on (`nbxtensor.device.backend_kernels_read_data_ptr`; armed
    on "Triton, not in place" alone until 2026-11-11, whatever the backend). It decides; it builds nothing."""
    from nbxtensor.device import backend_kernels_read_data_ptr
    from nbxtensor import DType as _D
    has_file_experts = any(
        h == FILE
        for homes in (getattr(store, "host_homes", None) or {}).values()
        for h in homes.values()
    )
    return bool(is_triton and not store.in_place and not has_file_experts and store.trace is None
                and like[0].nbx_dtype in (_D.float16, _D.bfloat16)
                and backend_kernels_read_data_ptr())


def pin_with_stacked_experts(executor: Any, pin) -> None:
    """Run `pin()` (the strategy's page-locking of the executor's host weights) with the executor's stacked slabs laid
    out (out x in) before it and cut after it: every expert is then held under its own name as a view of its slab's
    memory (`expert_residency.StackedSlabs.slices`), read by the store as any expert. The loader holds a slab in its one
    pinned block, so a slab stored (in x out) is laid out where it stands (`_laid_out_in_place`). An expert left in the
    files, or pinned on its own from them, is not touched."""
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
                weights[name] = _laid_out_in_place(weights[name])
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
            weights[name] = weights[slab].view(-1).narrow(0, first, shape[0] * shape[1]).view(shape)
            cut[name] = slab


def _laid_out_in_place(slab):
    """The host slab [E, A, B] as [E, B, A] in its own memory: each expert's matrix is transposed through one copy of
    itself, one matrix per processor at a time (`expert_topology.transposition_mb` prices them)."""
    from concurrent.futures import ThreadPoolExecutor
    from neurobrix.core.workspace import processors
    n, a, b = slab.shape
    stored = slab.bits().host_view()
    laid = stored.reshape(n, b, a)

    def turn(e):
        laid[e] = stored[e].T.copy()
    with ThreadPoolExecutor(min(n, processors())) as pool:
        list(pool.map(turn, range(n)))
    return slab.view(n, b, a)


def in_held_dtype(expert, compute_dtype):
    """The host expert `expert` itself when it is in the dtype this engine holds it in, its converted copy otherwise."""
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    same = stored_dtype_in_compute(expert.nbx_dtype, compute_dtype) == expert.nbx_dtype
    return expert if same else held_host_copy(expert, compute_dtype)


def held_host_copy(view, compute_dtype):
    """A host copy of the mapped expert `view`, in the dtype this engine holds it in under `compute_dtype`."""
    from nbxtensor import Tensor
    from nbxtensor.dtype import parse_dtype
    from nbxtensor.io import convert_into
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    out = Tensor.empty_host(tuple(view.shape), stored_dtype_in_compute(view.nbx_dtype, parse_dtype(compute_dtype)))
    convert_into(_host_bytes_of(view), view.nbx_dtype, out.nbx_dtype, _host_bytes_of(out))
    return out


def _host_bytes_of(t):
    """The bytes of the contiguous host tensor `t`, as a uint8 array over its own memory."""
    import numpy as np
    return t.bits().host_view().reshape(-1).view(np.uint8)


def _host_homes_of(executor: Any, layers: Dict[str, Any]) -> Dict[str, Dict[int, str]]:
    """{layer: {expert: "pinned" | "file"}} as the plan placed them (`expert_host_homes`); all pinned without files."""
    return (getattr(executor, "_expert_homes", None)
            or getattr(executor, "expert_host_homes", None)
            or {key: {e: PINNED for e in range(len(g))} for key, (g, _u, _d) in layers.items()})


def _setup_host_and_cache(snap_fn, allocations: Dict[str, Any], component_name: str, executor: Any,
                          store: Any, layers: Dict[str, Any], n_slots: int,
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
                                  n_experts={k: len(g) for k, (g, _u, _d) in layers.items()}, branch="triton")
    for key, e in reversed(expert_fill_order(home_layers, freq)[:n_slots]):
        g, u, d = layers[key]
        t = snap_fn(executor, {0: {"weight_tensor_ids": [g[e], u[e], d[e]]}})
        trip = (t[g[e]], t[u[e]], t[d[e]])
        store.acquire(key, [e], len(g), lambda _e, _t=trip: _t)
        if recycled:
            store.settle()      # no routing is read back between two of these copies to prove them finished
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
        _existing = _rr.load(_model, component_name, "triton")
        if _existing is None or not _existing.get("curve"):      # this branch's own curve
            _n_exp = max(len(ids[0]) for ids in layers.values())
            store.trace = _rr.ExpertTrace(_model, component_name, "triton", top_k, _n_exp)


def _build_lookahead_gate(dev_idx: int, file_dtypes: Iterable[str] = ()) -> Optional[LookaheadGate]:
    """Calibrate `LookaheadGate` from the active hardware profile's measured bandwidths (propagates MissingFact).
    `file_dtypes`: what the experts a copy reads from the files are stored in. Their rate is the profile's storage
    rate, or, on a profile that states none, this engine's measured cold load to the host: the same read and convert."""
    from neurobrix.triton.prism import autodetect as _auto
    from neurobrix.triton.prism import loader as _loader
    from neurobrix.triton.prism import time_estimate as _te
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
        storage_gbps = min(_te.loader_bps(df, "triton", d, "host", "cold", f"cuda:{dev_idx}") for d in file_dtypes) / 1e9
    return LookaheadGate(df.h2d_bps / 1e9, hf.memory_bps / 1e9, storage_gbps)


def _gated_residency(n_slots: int, dev_idx: int, executor: Any, layers: Dict[str, Any], views,
                     unified: bool, copies_ahead: bool) -> ExpertResidency:
    """The store's residency, its lookahead gate priced on the dtypes the plan's file experts are stored in. A store
    that never copies ahead (`copies_ahead` False) has no copy to price and no gate."""
    if not copies_ahead:
        return ExpertResidency(n_slots)
    in_files = [] if unified else file_expert_dtypes(layers, _host_homes_of(executor, layers), views,
                                                     lambda t: t.nbx_dtype.name,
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

    from nbxtensor.io import convert_into
    from neurobrix.triton.weight_loader import stored_dtype_in_compute

    def held(stored):
        return stored_dtype_in_compute(stored, compute)

    def fill(slot, views):
        for dst, src in zip(slot, views):
            convert_into(_host_bytes_of(src), src.nbx_dtype, dst.nbx_dtype, _host_bytes_of(dst))

    def serve(views):
        return tuple(in_held_dtype(t, compute) for t in views)
    return HostRamPool(
        slots, file_hosts=file_hosts,
        geometry=lambda trip: tuple((tuple(t.shape), t.nbx_dtype) for t in trip),
        held_geometry=lambda trip: tuple((tuple(t.shape), held(t.nbx_dtype)) for t in trip),
        fill=fill, serve=serve,
        release_pages=lambda trip: [executor.release_mapped_expert_pages(t) for t in trip],
        address=lambda trip: [id(t) for t in trip],     # `_weights` and the arena hold the very tensors of the slots
        read_ahead=lambda trip: [executor.read_ahead_expert_pages(t) for t in trip])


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
                 widest: int) -> int:
    """Give the store its host pool, its hosts, its first experts and its routing record, and publish it on the sequence
    and the executor; a step that fails releases what the earlier ones took. Returns the experts read from the files."""
    try:
        store.ram_pool = _build_host_ram_pool(snap, executor, layers, _host_homes_of(executor, layers), compute,
                                              unified, getattr(executor, "_expert_file_hosts", None))
        n_file = _setup_host_and_cache(snap, z3.context.allocations, component_name, executor, store, layers,
                                       n_slots, getattr(seq, '_expert_cards', None) or ())
        seq._expert_store = executor._expert_store = store
        _attach_routing_record(component_name, executor, store, layers, top_k)
        # A decode token's residency on the card (`NBXExpertStore.enable_device_decode`): half-precision experts copied
        # into slots (not bound in place), once the routing's reuse curve is recorded (the trace reads the routing back).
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

    from nbxtensor import Tensor
    from nbxtensor.dtype import dtype_size, parse_dtype
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    compute = parse_dtype(executor.dtype)
    geometry, views = _expert_geometry(snap, executor, layers, lambda t: stored_dtype_in_compute(t.nbx_dtype, compute))
    slot_bytes = sum(rows * cols * dtype_size(d) for (rows, cols), d in geometry)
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
    in_place = unified and binds_in_place(views, compute)
    residency = _gated_residency(n_slots, dev_idx, executor, layers, views, unified, copies_ahead=not in_place)
    if not is_triton:
        raise RuntimeError(f"ZERO FALLBACK: {component_name}: the Triton expert store is built for the Triton engine "
                           f"only (the PyTorch engine's is pytorch/strategies/expert_store.py)")
    from neurobrix.triton.expert_store import NBXExpertStore
    like = tuple(Tensor.empty_host(shape, d) for shape, d in geometry)      # the slots' geometry, read by nobody else
    store = NBXExpertStore(residency, dev_idx, like, in_place=in_place)
    holders = _hold_experts_on_cards(z3, component_name, executor, seq, is_triton, layers)
    _n_file = _equip_store(z3, component_name, executor, seq, is_triton, store, holders, layers, snap, compute, unified,
                           n_slots, top_k, like, widest)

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
        f"{cache_mb:.0f} MB), path=triton")
    return state


def _hold_experts_on_cards(z3: Any, component_name: str, executor: Any, seq: Any, is_triton: bool,
                           layers: Dict[str, Any]) -> list:
    """The routed experts of the blocks Prism holds WHOLE on other cards (`ComponentAllocation.expert_cards`, S3),
    copied once onto those cards and published as `_expert_cards` {layer key: (card, (gate, up, down))} on the
    sequence and the executor: their fused op runs on that card (`moe_fused_dispatch`, triton-sequential). Each layer's block is read as Prism reads it (`expert_topology._block_of`, the first gate
    weight); a block Prism holds on a card with no routed layer of this graph is refused by name. Returns the holders."""
    cards = (z3.context.allocations.get(component_name) or {}).get('expert_cards') or {}
    seq._expert_cards = executor._expert_cards = None
    if not cards:
        return []
    from neurobrix.triton.prism.expert_topology import _block_of
    from neurobrix.core.device_utils import _parse_device
    from nbxtensor.dtype import parse_dtype
    tensors = (getattr(executor, '_dag', None) or {}).get('tensors') or {}
    owner: Dict[int, str] = {}
    for card, spec in cards.items():
        first, last = (int(b) for b in spec['blocks'])
        for b in range(first, last + 1):
            owner[b] = card
    held_dtype = parse_dtype(executor.dtype)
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
            trips.append(tuple(in_held_dtype(t[w[e]], held_dtype) for w in (g, u, d)))
        per_card.setdefault(card, {})[key] = trips
    missing = sorted(set(owner) - covered)
    if missing:
        raise RuntimeError(
            f"ZERO FALLBACK: the plan holds blocks {missing} of {component_name} on "
            f"{sorted({owner[b] for b in missing})} and its executed graph routes no layer of them - the plan and "
            f"the graph disagree")
    held: Dict[str, Any] = {}
    holders = []
    for card, lay in sorted(per_card.items()):
        from nbxtensor.memory import HeldExperts
        holder = HeldExperts(_parse_device(card)[1], lay)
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
    """Return the Triton branch's `DtypeReader` for `expert_files` (zero torch)."""
    from nbxtensor.dtype import dtype_size, parse_dtype
    from nbxtensor.io import SF_DTYPE_INFO as _SF_DTYPE_INFO
    from neurobrix.core.runtime.expert_files import DtypeReader
    from neurobrix.triton.weight_loader import stored_dtype_in_compute

    def _parse(d):
        if isinstance(d, str) and d in _SF_DTYPE_INFO:
            return _SF_DTYPE_INFO[d][1]
        return parse_dtype(d)

    return DtypeReader(
        parse=_parse,
        held=stored_dtype_in_compute,
        itemsize=lambda d: int(dtype_size(d)),
        name=lambda d: d.name,
    )


def expert_file_view_builder(compute_dtype):
    """Return `(view_builder, note_pages)` for Triton mapped expert file views (zero torch): the pages of a view are
    noted where the system takes them back (`GraphExecutor.release_mapped_expert_pages`)."""
    import mmap

    from nbxtensor.io import can_drop_pages

    def _builder():
        from nbxtensor.dtype import parse_dtype
        from nbxtensor.io import SF_DTYPE_INFO as _SF_DTYPE_INFO, ShardMaps, mapped_view
        from neurobrix.triton.weight_loader import stored_dtype_in_compute
        by_nbx = {info[1]: sf for sf, info in _SF_DTYPE_INFO.items()}
        comp = parse_dtype(compute_dtype)

        def held_as(sf):
            return by_nbx[stored_dtype_in_compute(_SF_DTYPE_INFO[sf][1], comp)]

        def build(m, span, key):
            return mapped_view(m, span.offset, span.shape, span.dtype)

        return held_as, build, mmap.ACCESS_READ, ShardMaps

    return _builder, can_drop_pages()
