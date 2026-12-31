"""Routed experts read from the container's files, never loaded whole - the unified expert store's host side.

On a unified device (Apple silicon: one pool for host and device) Prism holds a routed component as an
expert store whose routed experts stay in the container's safetensors shards (`_place_component`
Strategy 2.5; the plan's `ComponentAllocation.expert_files`). zero3's form - every expert loaded into
pinned host memory - is not available there: on Metal "pinned" host memory is a shared MTLBuffer
counted against the same working set as the device (`metal_device.py` `malloc_host`), so the 55 GB
of Qwen3-30B-A3B's experts would be loaded into the 24 GB the machine has.

The same views serve a DISCRETE card's expert store whose host budget does not pin every expert
(Prism's `ComponentAllocation.expert_host_pinned_mb`): the experts the plan pins are loaded into pinned
host memory, the others bound to views of the files (`file_held_keys`), never pinned.

So the loader loads the DENSE part to the device as usual, and binds each routed expert weight to a
VIEW of its bytes in its shard, mapped privately (copy-on-write, never written): nothing is read at
load, a miss reads the expert's file pages when the store copies it into a device slot, and those
pages are the page cache's - clean and reclaimable, not the process's anonymous memory.

A view is the STORED bytes. When the stored dtype is the dtype the engine holds that weight in
(`stored_dtype_in_compute` on the triton engine; the plan's dtype for a floating weight on the compiled
one) the store copies them as they are. A BF16 expert the engine holds in FP16 is converted at that copy, as
the loaders convert it at the load: the plan holds a component in FP16 only when its weights are within FP16's
range (`dtype/creator.py`, `served_dtype`). Any other pair is refused by name (`is_served_from_files`).

An expert stored in a stacked slab (one [E, ...] parameter per projection) is a contiguous run of its slab when the
slab is laid out (out x in): its view is that run (`expert_residency.StackedSlabs.slices`), the slab itself is never
loaded, and the experts of it the plan pins are read out of the same map. A slab stored (in x out) holds no expert in
one run: it is refused by name here, and Prism keeps it in host memory, transposed. Only the fused MoE op reads these
weights, through the store (`expert_store.py`); a view reaching any kernel is a defect the engines refuse (an mmap
address is no device buffer).

Torch-free here; each engine builds its own view from `ExpertFileSpan` over its branch's shard maps
(`pytorch/mapped_pages.py` on compiled, `nbxtensor.io.mapped_shards` on triton: each shard mapped once, the pages given back after a copy).
`held_dtype` is the one rule both engines' views and Prism's plan read, parameterized by a branch-supplied
`DtypeReader` so this shared module holds no dtype table and imports neither `torch` nor `nbxtensor`.
"""
from __future__ import annotations

import math
import mmap
import os
import weakref
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple
from neurobrix.core.runtime.expert_residency import (
    FILE, PINNED, expert_host_homes, routed_layers, stacked_layers, weight_name)
from neurobrix.nbx.weight_presence import AbsentWeightError, read_safetensors_header, read_weights_index


@dataclass(frozen=True)
class ExpertFileSpan:
    """Where one stored weight's bytes lie: its shard, the absolute offset and length, its stored
    safetensors dtype (`BF16`, `F16`, ...) and shape."""
    shard: str
    offset: int
    nbytes: int
    dtype: str
    shape: Tuple[int, ...]


def expert_graph_names(dag: dict) -> Set[str]:
    """The graph names (`param::` stripped, the reconcile's names) of every routed expert weight the
    fused MoE ops of `dag` read: an expert of a stacked slab is named by its slice."""
    return {weight_name(tid) for ids in routed_layers(dag or {}).values() for proj in ids for tid in proj}


def _slab_keys(dag: dict, binding: Optional[Dict[str, str]]) -> Dict[str, Tuple[str, str]]:
    """{layer key: the loader keys of its two stacked slabs}; a slab stored (in x out) is refused by name."""
    out = {}
    for layer, slabs in stacked_layers(dag or {}).items():
        if slabs.transposed:
            raise RuntimeError(
                f"ZERO FALLBACK: the experts of {slabs.transposed} are stored (in x out): one expert is no contiguous "
                f"run of the slab's file, and the store reads an expert from its file as one run - such a "
                f"component keeps its experts in host memory, where the slab is transposed")
        out[layer] = (_key_of(slabs.w_in, binding), _key_of(slabs.w_out, binding))
    return out


def experts_brought_into_ram(dag: dict, homes: Dict[str, Dict[int, str]]) -> Set[str]:
    """The slices of the experts the plan pins in a slab it leaves in the files (one of its experts is `FILE`): the
    slab is never loaded, so the loader copies these out of its map."""
    return {name for layer, slabs in stacked_layers(dag or {}).items() if FILE in homes[layer].values()
            for e, home in homes[layer].items() if home == PINNED for name in slabs.expert_names(e)}


def pooled_expert_keys(dag: dict, binding: Optional[Dict[str, str]],
                       homes: Optional[Dict[str, Dict[int, str]]]) -> Dict[Tuple[str, int], Tuple[str, str, str]]:
    """{(layer key, expert): the loader keys of its gate, up and down} for every routed expert of a plan that pins some
    experts and leaves others in the files: the pinned places are recycled (`expert_residency.HostRamPool`), so each
    expert, the pinned ones included, can be read from the files. Empty when the plan does not mix the two."""
    if not {FILE, PINNED} <= {h for of_layer in (homes or {}).values() for h in of_layer.values()}:
        return {}
    return {(layer, e): tuple(_key_of(ids[e], binding) for ids in ids3)
            for layer, ids3 in routed_layers(dag or {}).items() for e in range(len(ids3[0]))}


def locate_experts(dag: dict, binding: Optional[Dict[str, str]], nbx_path, component: str,
                   keys: Iterable[str]) -> Dict[str, ExpertFileSpan]:
    """`locate`, for keys that may name an expert's slice of a stacked slab: its span is its run of the slab's."""
    keys = set(keys)
    slabs = {layer: s for layer, s in stacked_layers(dag or {}).items()
             if any(n in keys for e in range(s.n_experts) for n in s.expert_names(e))}
    if not slabs:
        return locate(nbx_path, component, keys)
    of = {layer: pair for layer, pair in _slab_keys(dag, binding).items() if layer in slabs}
    slices = {n for s in slabs.values() for e in range(s.n_experts) for n in s.expert_names(e)}
    out = locate(nbx_path, component, (keys - slices) | {k for pair in of.values() for k in pair})
    for layer, s in slabs.items():
        w_in, w_out = (out[k] for k in of[layer])
        hidden = w_in.shape[-1]
        if w_in.shape != (s.n_experts, 2 * s.ffn, hidden) or w_out.shape != (s.n_experts, hidden, s.ffn):
            raise RuntimeError(f"ZERO FALLBACK: the stacked slabs of {layer!r} are stored {w_in.shape} and "
                               f"{w_out.shape}, and the graph reads {s.n_experts} experts of ffn {s.ffn} in them")
        for name, (slab, first, shape) in s.slices(hidden).items():
            src = w_in if slab == s.w_in else w_out
            width = src.nbytes // math.prod(src.shape)
            out[name] = ExpertFileSpan(src.shard, src.offset + first * width, math.prod(shape) * width, src.dtype, shape)
    return {k: out[k] for k in keys}


def expert_loader_keys(dag: dict, binding: Optional[Dict[str, str]], loader_keys: Iterable[str]) -> Set[str]:
    """The loader keys (the weights index's) of the routed experts, among `loader_keys`. `binding` is
    the load's graph name → loader key map (`binding_of_the_loaded`); a name it does not bind is its
    own key. A routed expert the load set does not hold is refused: the store would meet None."""
    keys = set(loader_keys)
    names = expert_graph_names(dag)
    if not names:
        raise RuntimeError("ZERO FALLBACK: the plan maps this component's routed experts from its files, "
                           "and its graph holds no fused routed layer (custom::moe_fused)")
    out = {(binding or {}).get(n, n) for n in names}
    slabs = stacked_layers(dag)
    sliced = {n for s in slabs.values() for e in range(s.n_experts) for n in s.expert_names(e)}
    stored = {_key_of(n, binding) for s in slabs.values() for n in (s.w_in, s.w_out)}
    missing = sorted(((out - sliced) | stored) - keys)
    if missing:
        raise AbsentWeightError(f"{len(missing)} routed expert weight(s) the store maps from the files are "
                                f"not in the load set: {missing[:3]}")
    return out


def _key_of(tid: str, binding: Optional[Dict[str, str]]) -> str:
    name = weight_name(tid)
    return (binding or {}).get(name, name)


def resolved_cache_path(nbx_path, cached: Optional[str] = None):
    """Return the extracted cache directory for `nbx_path`, verifying archive identity and freshness before reuse."""
    if nbx_path is None:
        return None
    from pathlib import Path as _P
    p = _P(nbx_path)
    if p.is_dir():
        return str(nbx_path)
    if p.is_file():
        from neurobrix.nbx.cache import cache_matches_archive, ensure_extracted
        if cached and _P(cached).is_dir() and cache_matches_archive(_P(cached), p):
            return str(cached)
        return str(ensure_extracted(p))
    raise FileNotFoundError(f"ZERO FALLBACK: container path does not exist: {nbx_path}")


@dataclass(frozen=True)
class DtypeReader:
    """Branch-supplied dtype parser, held-dtype rule, byte-width reader, and name formatter."""
    parse: Callable[[object], object]
    held: Callable[[object, object], object]
    itemsize: Callable[[object], int]
    name: Callable[[object], str] = str


def _span_held_bytes(sp: Optional[ExpertFileSpan], layer: str, expert: int,
                     compute_dtype, dtype_reader: DtypeReader) -> int:
    """Held byte count for one routed expert projection span under `dtype_reader`."""
    if sp is None or not sp.shape:
        raise RuntimeError(
            f"ZERO FALLBACK: routed expert {expert} of {layer!r} has no valid span dtype/shape to price held bytes")
    try:
        hd = held_dtype(sp.dtype, compute_dtype, dtype_reader)
    except (KeyError, ValueError) as exc:
        raise RuntimeError(
            f"ZERO FALLBACK: routed expert {expert} of {layer!r} has no valid span dtype/shape to price held bytes") from exc
    return int(math.prod(sp.shape)) * int(dtype_reader.itemsize(hd))


def _expert_held_bytes(spans: Dict[str, ExpertFileSpan], layers, binding: Optional[Dict[str, str]],
                       compute_dtype, dtype_reader: Optional[DtypeReader]) -> Dict[Tuple[str, int], int]:
    """Per-(layer, expert) host bytes when held in `compute_dtype` under `dtype_reader`."""
    if compute_dtype is None or dtype_reader is None:
        raise RuntimeError(
            "ZERO FALLBACK: discrete expert file placement requires compute_dtype and dtype_reader "
            "to establish each expert's held size safely")
    return {
        (layer, e): sum(
            _span_held_bytes(spans.get(_key_of(proj[e], binding)), layer, e, compute_dtype, dtype_reader)
            for proj in (g, u, d)
        )
        for layer, (g, u, d) in layers.items()
        for e in range(len(g))
    }


def file_held_keys(dag: dict, binding: Optional[Dict[str, str]], loader_keys: Iterable[str], nbx_path, component: str,
                   pinned_bytes: Optional[int], frequency: Optional[Dict[str, List[int]]] = None,
                   compute_dtype=None, dtype_reader: Optional[DtypeReader] = None
                   ) -> Tuple[Set[str], Dict[str, Dict[int, str]]]:
    """(the loader keys read from the files, {layer key: {expert: "pinned" | "file"}}) of a component's routed experts.
    `pinned_bytes` None: a unified store, every expert read from the files. Otherwise a discrete store whose plan pins
    that many bytes of experts: each expert is priced at its held size in `compute_dtype` via `dtype_reader` and chosen by
    `expert_residency.expert_host_homes` (the most routed first per `frequency`, else layer order)."""
    keys = expert_loader_keys(dag, binding, loader_keys)            # every routed expert is in the load set
    layers = routed_layers(dag or {})

    if pinned_bytes is None:
        homes = {layer: {e: FILE for e in range(len(g))} for layer, (g, _u, _d) in layers.items()}
        return _mapped_from_homes(dag, binding, component, homes), homes
    spans = locate_experts(dag, binding, nbx_path, component, keys)
    held_sizes = _expert_held_bytes(spans, layers, binding, compute_dtype, dtype_reader)
    homes = expert_host_homes({layer: len(g) for layer, (g, _u, _d) in layers.items()},
                              held_sizes, pinned_bytes, frequency)
    return _mapped_from_homes(dag, binding, component, homes), homes


def _mapped_from_homes(dag: dict, binding: Optional[Dict[str, str]], component: str,
                       homes: Dict[str, Dict[int, str]]) -> Set[str]:
    """The loader keys left in the files: the experts whose home is `FILE`, and the slabs any of them is stored in."""
    layers = routed_layers(dag or {})
    if set(homes) != set(layers) or any(len(homes[layer]) != len(g) for layer, (g, _u, _d) in layers.items()):
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' plan expert homes disagree with the executed graph's routed layers")
    mapped = {_key_of(ids[e], binding) for layer, ids3 in layers.items() for ids in ids3
              for e, home in homes[layer].items() if home == FILE}
    if mapped and stacked_layers(dag):
        mapped.update(k for layer, pair in _slab_keys(dag, binding).items() if FILE in homes[layer].values() for k in pair)
    return mapped


def split_expert_files(dag: dict, binding: Optional[Dict[str, str]], load_set: Optional[Iterable[str]], nbx_path,
                       component: str, expert_files: bool, pinned_mb: Optional[float],
                       homes: Optional[Dict[str, Dict[int, str]]] = None,
                       compute_dtype=None, dtype_reader: Optional[DtypeReader] = None):
    """Split `load_set` into `(to_load, to_map, homes)` for `GraphExecutor._split_expert_files`."""
    if not (expert_files or pinned_mb is not None or homes is not None):
        return load_set, set(), None
    if load_set is None:
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' maps its routed experts from its files and its load has no key "
            f"set (no weights index to join the graph to): the experts cannot be told from the dense part")
    if homes is not None and not expert_files:
        mapped = _mapped_from_homes(dag, binding, component, homes)
        return set(load_set) - mapped, mapped, homes
    from neurobrix.core.runtime.routing_reuse import recorded_frequency
    layers = routed_layers(dag or {})
    expected = {layer: len(g) for layer, (g, _u, _d) in layers.items()}
    pinned = None if expert_files else int(pinned_mb * 1024 * 1024)
    freq = None if expert_files else recorded_frequency(nbx_path, component, n_experts=expected)
    mapped, homes = file_held_keys(dag, binding, load_set, nbx_path, component, pinned, freq,
                                   compute_dtype=compute_dtype, dtype_reader=dtype_reader)
    return set(load_set) - mapped, mapped, homes


def locate(nbx_path, component: str, keys: Iterable[str]) -> Dict[str, ExpertFileSpan]:
    """{key: its span} for `keys`, read from the component's weights index and each shard's header -
    the same two reads the loaders make, nothing else."""
    comp_dir = os.path.join(str(nbx_path), "components", component)
    index = read_weights_index(component, comp_dir) or {}
    headers: Dict[str, Tuple[dict, int]] = {}
    out: Dict[str, ExpertFileSpan] = {}
    for key in sorted(set(keys)):
        entry = index.get(key)
        if not isinstance(entry, dict) or not entry.get("shard"):
            raise AbsentWeightError(f"component '{component}': {key!r} has no shard in its weights index")
        shard = os.path.join(comp_dir, "weights", entry["shard"])
        if shard not in headers:
            headers[shard] = read_safetensors_header(shard)
        header, data_start = headers[shard]
        info = header.get(key)
        if info is None:
            raise AbsentWeightError(f"component '{component}': {key!r} is absent from {shard}, where its "
                                    f"index places it")
        start, end = info["data_offsets"]
        out[key] = ExpertFileSpan(shard, data_start + int(start), int(end) - int(start), str(info["dtype"]),
                                  tuple(int(d) for d in info["shape"]))
    return out


def held_dtype(stored, compute, dtype_reader: DtypeReader):
    """The dtype `dtype_reader` holds a weight stored as `stored` in, under compute dtype `compute`."""
    return dtype_reader.held(dtype_reader.parse(stored), dtype_reader.parse(compute))


def is_stored_in_held_dtype(stored, compute, dtype_reader: DtypeReader) -> bool:
    """True when `stored` requires no conversion under `compute` (a file-held view is the held weight, byte for byte)."""
    s = dtype_reader.parse(stored)
    return dtype_reader.held(s, dtype_reader.parse(compute)) == s


def is_served_from_files(stored, compute, dtype_reader: DtypeReader) -> bool:
    """True when an expert store serves a weight stored as `stored` from its file under `compute`: held as stored, or
    stored BF16 and held FP16 (converted at the copy, the loaders' own rule)."""
    return is_stored_in_held_dtype(stored, compute, dtype_reader) or (
        dtype_reader.parse(stored) == dtype_reader.parse("BF16")
        and held_dtype(stored, compute, dtype_reader) == dtype_reader.parse("F16"))


def _close_all(descriptors: Dict[str, int]) -> None:
    while descriptors:
        os.close(descriptors.popitem()[1])


def read_ahead_of(span_of: Dict[int, ExpertFileSpan], maps) -> Callable[[object], None]:
    """The call that asks the kernel to bring the stored bytes of one file view into its page cache, given the span of
    each view by `id`; a view with no span is a KeyError. Each shard is opened here, once, and closed with `maps` (the
    shard maps the views are built over). Nothing is opened nor asked where the platform has no `posix_fadvise` (the
    read itself brings the bytes). Called by the thread that reads them next: the request may wait."""
    descriptors: Dict[str, int] = {}
    weakref.finalize(maps, _close_all, descriptors)
    if hasattr(os, "posix_fadvise"):
        for shard in {span.shard for span in span_of.values()}:
            descriptors[shard] = os.open(shard, os.O_RDONLY)

    def ask(view) -> None:
        span = span_of[id(view)]
        if descriptors:
            os.posix_fadvise(descriptors[span.shard], span.offset, span.nbytes, os.POSIX_FADV_WILLNEED)
    return ask


def bind_views(spans: Dict[str, ExpertFileSpan], held_as: Callable[[str], str],
               build: Callable[[mmap.mmap, ExpertFileSpan, str], object],
               shard_maps_cls,
               access: int = mmap.ACCESS_COPY, converted: Iterable[str] = ()) -> Tuple[Dict[str, object], object]:
    """{key: view} over `spans`, mapped once via `shard_maps_cls` and checked against `held_as`. The keys of `converted`
    are only read through a conversion into host memory, so any stored dtype is mapped."""
    maps = shard_maps_cls(access)
    views: Dict[str, object] = {}
    converted = set(converted)
    for key, span in spans.items():
        want = held_as(span.dtype)
        if key not in converted and want != span.dtype and (span.dtype, want) != ("BF16", "F16"):
            raise RuntimeError(
                f"ZERO FALLBACK: routed expert {key!r} is stored {span.dtype} and this engine computes it "
                f"as {want}; the expert store copies a file-backed expert as it is stored, or from BF16 to F16")
        views[key] = build(maps.map(span.shard), span, key)
    return views, maps


def build_expert_file_views(nbx_path, cached: Optional[str], component: str,
                            keys: Iterable[str], view_builder, note_pages: bool = False,
                            dag: Optional[dict] = None, binding: Optional[Dict[str, str]] = None,
                            converted: Iterable[str] = ()):
    """Resolve `nbx_path`, locate `keys` (`dag` tells the slices of a stacked slab from the stored weights), and bind
    views using the branch-supplied `view_builder` callback."""
    spans = locate_experts(dag, binding, resolved_cache_path(nbx_path, cached), component, keys)
    held_as, build, access, shard_maps_cls = view_builder()
    views, maps = bind_views(spans, held_as, build, shard_maps_cls, access, converted)
    view_ids = set()
    if note_pages:
        view_ids = {id(v) for v in views.values()}
        for key, view in views.items():
            maps.note(view, spans[key].shard, spans[key].offset, spans[key].nbytes)
    return views, maps, spans, view_ids


def refuse_unheld_expert_files(names: Iterable[str], container, component: str, device: str,
                               alloc_dtype: str, engine: str, dtype_reader: DtypeReader) -> None:
    """Refuse at plan time a unified expert store whose routed experts cannot be served from the files or released."""
    from pathlib import Path as _P
    from neurobrix.nbx.weight_presence import read_weights_index

    names = sorted(set(names))
    if not names:
        raise RuntimeError(f"ZERO FALLBACK: '{component}' is planned as an expert store on {device} and "
                           f"its topology names no routed expert weight")
    base = getattr(container, "cache_path", None)
    index = read_weights_index(component, _P(base) / "components" / component) if base is not None else None
    if index is None:
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' is planned as an expert store on {device}, whose routed experts "
            f"are mapped from the container's files, and its weights index cannot be read "
            f"(cache path {base}): the experts' stored dtype cannot be checked against the compute dtype")
    compute = dtype_reader.parse(alloc_dtype)
    unheld: Dict[Tuple[str, str], List[str]] = {}
    for n in names:
        entry = index.get(n)
        if not isinstance(entry, dict) or not entry.get("dtype"):
            raise RuntimeError(
                f"ZERO FALLBACK: '{component}' is planned as an expert store on {device} and its routed "
                f"expert {n!r} has no stored dtype in its weights index")
        stored = dtype_reader.parse(entry["dtype"])
        held = dtype_reader.held(stored, compute)
        if not is_served_from_files(entry["dtype"], alloc_dtype, dtype_reader):
            unheld.setdefault((dtype_reader.name(stored), dtype_reader.name(held)), []).append(n)
    if unheld:
        pairs = "; ".join(f"{len(ns)} stored {s_} held as {h_} (e.g. {ns[0]!r})"
                          for (s_, h_), ns in sorted(unheld.items()))
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' is planned as an expert store on {device} under the {engine} "
            f"engine at the plan's dtype {dtype_reader.name(compute)}, and its routed experts are not stored in the "
            f"dtype that engine computes them in: {pairs}. The store reads a file-backed expert as it is stored, "
            f"or from BF16 to FP16 (core/runtime/expert_files.py) - the load would refuse it")
