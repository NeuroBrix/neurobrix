"""Routed experts read from the container's files, never loaded whole — the unified expert store's host side.

On a unified device (Apple silicon: one pool for host and device) Prism holds a routed component as an
expert store whose routed experts stay in the container's safetensors shards (`_place_component`
Strategy 2.5; the plan's `ComponentAllocation.expert_files`). zero3's form — every expert loaded into
pinned host memory — is not available there: on Metal "pinned" host memory is a shared MTLBuffer
counted against the same working set as the device (`metal_device.py` `malloc_host`), so the 55 GB
of Qwen3-30B-A3B's experts would be loaded into the 24 GB the machine has.

The same views serve a DISCRETE card's expert store whose host budget does not pin every expert
(Prism's `ComponentAllocation.expert_host_pinned_mb`): the experts the plan pins are loaded into pinned
host memory, the others bound to views of the files (`file_held_keys`), never pinned.

So the loader loads the DENSE part to the device as usual, and binds each routed expert weight to a
VIEW of its bytes in its shard, mapped privately (copy-on-write, never written): nothing is read at
load, a miss reads the expert's file pages when the store copies it into a device slot, and those
pages are the page cache's — clean and reclaimable, not the process's anonymous memory.

A view is the STORED bytes, so it is the weight the engine computes with only when the stored dtype
is the dtype the engine holds that weight in (`stored_dtype_in_compute` on the triton engine; the
plan's dtype for a floating weight on the compiled one). Any other pair would need a conversion per
miss, which the store's byte-copy contract does not make: it is refused by name, never converted
silently. Only the fused MoE op reads these weights, through the store (`expert_store.py`); a view
reaching any kernel is a defect the engines refuse (an mmap address is no device buffer).

Torch-free here; each engine builds its own view from `ExpertFileSpan`, over engine-neutral stdlib-`mmap`
shard maps (`ShardMaps`: each shard mapped once, the views' spans, the pages given back after a copy).
`held_dtype` is the one rule both engines' views and Prism's plan read: the compiled engine reads
`core/dtype/config.compiled_weight_dtype` with zero `nbxtensor` import, and the triton engine lazily
imports `nbxtensor.dtype.nbx_dtype.parse_dtype` and `triton.weight_loader.stored_dtype_in_compute`.
"""
from __future__ import annotations

import math
import mmap
import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple
from neurobrix.core.runtime.expert_residency import FILE, expert_host_homes, routed_layers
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
    fused MoE ops of `dag` read — `routed_layers` refuses a stacked slab by name."""
    out: Set[str] = set()
    for ids in routed_layers(dag or {}).values():
        for proj in ids:
            for tid in proj:
                out.add(tid[7:] if tid.startswith("param::") else tid)
    return out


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
    missing = sorted(out - keys)
    if missing:
        raise AbsentWeightError(f"{len(missing)} routed expert weight(s) the store maps from the files are "
                                f"not in the load set: {missing[:3]}")
    return out


def _key_of(tid: str, binding: Optional[Dict[str, str]]) -> str:
    name = tid[7:] if tid.startswith("param::") else tid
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


_COMPILED_ITEMSIZE: Dict[str, int] = {
    "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
    "float8_e4m3fn": 1, "float8_e5m2": 1,
    "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8,
    "bool": 1, "complex64": 8, "complex128": 16,
}


def _span_held_bytes(sp: Optional[ExpertFileSpan], layer: str, expert: int,
                     compute_dtype, engine: str) -> int:
    """Held byte count for one routed expert projection span under `engine`."""
    if engine == "compiled":
        if sp is None or not sp.shape or sp.dtype not in _COMPILED_DTYPE_BY_NAME:
            raise RuntimeError(
                f"ZERO FALLBACK: routed expert {expert} of {layer!r} has no valid span dtype/shape to price held bytes")
        hd = held_dtype(_parse_compiled_dtype(sp.dtype), compute_dtype, engine)
        return int(math.prod(sp.shape)) * _COMPILED_ITEMSIZE[hd.value]
    from nbxtensor.dtype.nbx_dtype import dtype_size
    from nbxtensor.io.safetensors import SF_DTYPE_INFO as _SF_DTYPE_INFO
    from nbxtensor.shape import numel
    if sp is None or not sp.shape or sp.dtype not in _SF_DTYPE_INFO:
        raise RuntimeError(
            f"ZERO FALLBACK: routed expert {expert} of {layer!r} has no valid span dtype/shape to price held bytes")
    hd = held_dtype(_SF_DTYPE_INFO[sp.dtype][1], compute_dtype, engine)
    return int(numel(sp.shape)) * int(dtype_size(hd))


def _expert_held_bytes(spans: Dict[str, ExpertFileSpan], layers, binding: Optional[Dict[str, str]],
                       compute_dtype, engine: Optional[str]) -> Dict[Tuple[str, int], int]:
    """Per-(layer, expert) host bytes when held in `compute_dtype` under `engine`."""
    if compute_dtype is None or engine is None:
        raise RuntimeError(
            "ZERO FALLBACK: discrete expert file placement requires compute_dtype and engine "
            "to establish each expert's held size safely")
    return {
        (layer, e): sum(
            _span_held_bytes(spans.get(_key_of(proj[e], binding)), layer, e, compute_dtype, engine)
            for proj in (g, u, d)
        )
        for layer, (g, u, d) in layers.items()
        for e in range(len(g))
    }


def file_held_keys(dag: dict, binding: Optional[Dict[str, str]], loader_keys: Iterable[str], nbx_path, component: str,
                   pinned_bytes: Optional[int], frequency: Optional[Dict[str, List[int]]] = None,
                   compute_dtype=None, engine: Optional[str] = None
                   ) -> Tuple[Set[str], Dict[str, Dict[int, str]]]:
    """(the loader keys read from the files, {layer key: {expert: "pinned" | "file"}}) of a component's routed experts.
    `pinned_bytes` None: a unified store, every expert read from the files. Otherwise a discrete store whose plan pins
    that many bytes of experts: each expert is priced at its held size in `compute_dtype` on `engine` and chosen by
    `expert_residency.expert_host_homes` (the most routed first per `frequency`, else layer order)."""
    keys = expert_loader_keys(dag, binding, loader_keys)            # every routed expert is in the load set
    layers = routed_layers(dag or {})

    if pinned_bytes is None:
        return keys, {layer: {e: FILE for e in range(len(g))} for layer, (g, _u, _d) in layers.items()}
    spans = locate(nbx_path, component, keys)
    held_sizes = _expert_held_bytes(spans, layers, binding, compute_dtype, engine)
    homes = expert_host_homes({layer: len(g) for layer, (g, _u, _d) in layers.items()},
                              held_sizes, pinned_bytes, frequency)
    mapped = {_key_of(ids[e], binding) for layer, ids3 in layers.items() for ids in ids3
              for e, home in homes[layer].items() if home == FILE}
    return mapped, homes



def _mapped_from_homes(dag: dict, binding: Optional[Dict[str, str]], component: str,
                       homes: Dict[str, Dict[int, str]]) -> Set[str]:
    layers = routed_layers(dag or {})
    if set(homes) != set(layers) or any(len(homes[layer]) != len(g) for layer, (g, _u, _d) in layers.items()):
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' plan expert homes disagree with the executed graph's routed layers")
    return {_key_of(ids[e], binding) for layer, ids3 in layers.items() for ids in ids3
            for e, home in homes[layer].items() if home == FILE}


def split_expert_files(dag: dict, binding: Optional[Dict[str, str]], load_set: Optional[Iterable[str]], nbx_path,
                       component: str, expert_files: bool, pinned_mb: Optional[float],
                       homes: Optional[Dict[str, Dict[int, str]]] = None,
                       compute_dtype=None, engine: Optional[str] = None):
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
                                   compute_dtype=compute_dtype, engine=engine)
    return set(load_set) - mapped, mapped, homes

def locate(nbx_path, component: str, keys: Iterable[str]) -> Dict[str, ExpertFileSpan]:
    """{key: its span} for `keys`, read from the component's weights index and each shard's header —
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


def can_drop_pages() -> bool:
    """Whether this OS and Python mmap module can advise the kernel to reclaim mapped file pages."""
    return hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED")


def drop_pages(m: mmap.mmap, offset: int, nbytes: int) -> Tuple[int, int]:
    """Reclaim the page-aligned range around `nbytes` at `offset` in `m`; returns `(start, length)`."""
    if not can_drop_pages():
        raise RuntimeError(
            "ZERO FALLBACK: this platform's mmap carries no madvise/MADV_DONTNEED — a mapped weight's "
            "pages cannot be given back after a copy"
        )
    page_size = mmap.PAGESIZE
    aligned_start = (offset // page_size) * page_size
    span_len = offset + nbytes - aligned_start
    m.madvise(mmap.MADV_DONTNEED, aligned_start, span_len)
    return aligned_start, span_len


def _view_key(view) -> int:
    """Address key identifying `view` without requiring `nbxtensor`."""
    if "torch" in sys.modules:
        import torch
        if isinstance(view, torch.Tensor):
            return int(torch.Tensor.data_ptr(view))
    if hasattr(view, "storage_address"):
        return int(view.storage_address())
    return id(view)


class ShardMaps:
    """Each shard mapped once for the views' lifetime, and the spans its views were built over."""

    def __init__(self, access: int = mmap.ACCESS_COPY):
        self._access = access
        self._maps: Dict[str, mmap.mmap] = {}
        self._spans: Dict[int, Tuple[mmap.mmap, int, int]] = {}

    def map(self, shard: str) -> mmap.mmap:
        """Return the shared `mmap.mmap` for `shard`, opening it once."""
        existing = self._maps.get(shard)
        if existing is not None:
            return existing
        with open(shard, "rb") as handle:
            mapping = mmap.mmap(handle.fileno(), 0, access=self._access)
        self._maps[shard] = mapping
        return mapping

    def __len__(self) -> int:
        return len(self._maps)

    def note(self, view, shard: str, offset: int, nbytes: int) -> None:
        """Record that `view` covers `nbytes` at `offset` in `shard` so its pages can be reclaimed."""
        self._spans[_view_key(view)] = (self.map(shard), int(offset), int(nbytes))

    def give_back(self, view) -> Tuple[int, int]:
        """Reclaim the pages of the span noted for `view` via `drop_pages`."""
        span = self._spans.get(_view_key(view))
        if span is None:
            raise RuntimeError(
                "ZERO FALLBACK: a copied host tensor is no view of a mapped weight file — nothing to "
                "give back, and nothing should have been copied from it"
            )
        return drop_pages(*span)


class CompiledDtype(Enum):
    """Engine-neutral dtype token for compiled `held_dtype` results (no `nbxtensor` or `torch` import)."""

    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"
    float64 = "float64"
    float8_e4m3fn = "float8_e4m3fn"
    float8_e5m2 = "float8_e5m2"
    int8 = "int8"
    int16 = "int16"
    int32 = "int32"
    int64 = "int64"
    uint8 = "uint8"
    uint16 = "uint16"
    uint32 = "uint32"
    uint64 = "uint64"
    bool_ = "bool"
    complex64 = "complex64"
    complex128 = "complex128"

    def __eq__(self, other):
        if isinstance(other, CompiledDtype):
            return self is other
        if isinstance(other, Enum) and type(other).__name__ == "NBXDtype":
            return self.name == other.name
        return NotImplemented

    def __hash__(self):
        return hash(self.name)

    def __str__(self):
        return self.value


_COMPILED_DTYPE_BY_NAME: Dict[str, CompiledDtype] = {
    "float16": CompiledDtype.float16,
    "fp16": CompiledDtype.float16,
    "half": CompiledDtype.float16,
    "F16": CompiledDtype.float16,
    "bfloat16": CompiledDtype.bfloat16,
    "bf16": CompiledDtype.bfloat16,
    "BF16": CompiledDtype.bfloat16,
    "float32": CompiledDtype.float32,
    "fp32": CompiledDtype.float32,
    "float": CompiledDtype.float32,
    "F32": CompiledDtype.float32,
    "float64": CompiledDtype.float64,
    "fp64": CompiledDtype.float64,
    "double": CompiledDtype.float64,
    "F64": CompiledDtype.float64,
    "float8_e4m3fn": CompiledDtype.float8_e4m3fn,
    "F8_E4M3": CompiledDtype.float8_e4m3fn,
    "float8_e5m2": CompiledDtype.float8_e5m2,
    "F8_E5M2": CompiledDtype.float8_e5m2,
    "int8": CompiledDtype.int8,
    "I8": CompiledDtype.int8,
    "int16": CompiledDtype.int16,
    "I16": CompiledDtype.int16,
    "int32": CompiledDtype.int32,
    "int": CompiledDtype.int32,
    "I32": CompiledDtype.int32,
    "int64": CompiledDtype.int64,
    "long": CompiledDtype.int64,
    "I64": CompiledDtype.int64,
    "uint8": CompiledDtype.uint8,
    "byte": CompiledDtype.uint8,
    "U8": CompiledDtype.uint8,
    "uint16": CompiledDtype.uint16,
    "uint32": CompiledDtype.uint32,
    "uint64": CompiledDtype.uint64,
    "bool": CompiledDtype.bool_,
    "bool_": CompiledDtype.bool_,
    "int1": CompiledDtype.bool_,
    "BOOL": CompiledDtype.bool_,
    "complex64": CompiledDtype.complex64,
    "complex128": CompiledDtype.complex128,
}


def _parse_compiled_dtype(d) -> CompiledDtype:
    """Parse a dtype name, `torch.dtype`, or `Enum` into `CompiledDtype` without importing `nbxtensor`."""
    if isinstance(d, CompiledDtype):
        return d
    if isinstance(d, Enum):
        return _COMPILED_DTYPE_BY_NAME[d.name]
    s = d if isinstance(d, str) else str(d)
    if s.startswith("torch."):
        s = s[6:]
    return _COMPILED_DTYPE_BY_NAME[s]


def held_dtype(stored, compute, engine: str):
    """The dtype `engine` holds a weight stored as `stored` in, under compute dtype `compute`.

    Triton: returns an `NBXDtype` via `stored_dtype_in_compute`.
    Compiled: returns a `CompiledDtype` via `core/dtype/config.compiled_weight_dtype` with zero `nbxtensor` import.
    """
    if engine == "triton":
        from nbxtensor.dtype.nbx_dtype import parse_dtype
        from neurobrix.triton.weight_loader import stored_dtype_in_compute
        return stored_dtype_in_compute(parse_dtype(stored), parse_dtype(compute))
    if engine == "compiled":
        from neurobrix.core.dtype.config import compiled_weight_dtype, graph_dtype_name
        s = _parse_compiled_dtype(stored)
        c = _parse_compiled_dtype(compute)
        return _parse_compiled_dtype(compiled_weight_dtype(graph_dtype_name(s.value), graph_dtype_name(c.value)))
    raise RuntimeError(f"ZERO FALLBACK: no engine named {engine!r} (triton, compiled)")


def is_stored_in_held_dtype(stored, compute, engine: str) -> bool:
    """True when `stored` requires no conversion under `compute` on `engine` (file-held views stay byte-exact)."""
    if engine == "compiled":
        s = _parse_compiled_dtype(stored)
        return held_dtype(s, compute, engine) == s
    if engine == "triton":
        from nbxtensor.dtype.nbx_dtype import parse_dtype
        s = parse_dtype(stored)
        return held_dtype(s, compute, engine) == s
    raise RuntimeError(f"ZERO FALLBACK: no engine named {engine!r} (triton, compiled)")


def bind_views(spans: Dict[str, ExpertFileSpan], held_as: Callable[[str], str],
               build: Callable[[mmap.mmap, ExpertFileSpan, str], object],
               access: int = mmap.ACCESS_COPY) -> Tuple[Dict[str, object], ShardMaps]:
    """{key: view} over `spans`, mapped once via `ShardMaps` and checked against `held_as(stored dtype)`."""
    maps = ShardMaps(access)
    views: Dict[str, object] = {}
    for key, span in spans.items():
        want = held_as(span.dtype)
        if want != span.dtype:
            raise RuntimeError(
                f"ZERO FALLBACK: routed expert {key!r} is stored {span.dtype} and this engine computes it "
                f"as {want}; the expert store copies stored bytes into its slots and converts none — "
                f"a file-backed expert must be stored in its compute dtype")
        views[key] = build(maps.map(span.shard), span, key)
    return views, maps


def build_expert_file_views(nbx_path, cached: Optional[str], component: str,
                            keys: Iterable[str], view_builder, note_pages: bool = False):
    """Resolve `nbx_path`, locate `keys`, and bind views using the branch-supplied `view_builder` callback."""
    spans = locate(resolved_cache_path(nbx_path, cached), component, keys)
    held_as, build, access = view_builder()
    views, maps = bind_views(spans, held_as, build, access)
    view_ids = set()
    if note_pages:
        view_ids = {id(v) for v in views.values()}
        for key, view in views.items():
            maps.note(view, spans[key].shard, spans[key].offset, spans[key].nbytes)
    return views, maps, spans, view_ids


def compiled_view_builder(compute_dtype):
    """Return `(held_as, build, access)` for compiled-mode mapped expert file views (lazy torch import)."""
    import torch
    from neurobrix.core.dtype.config import compiled_weight_dtype, graph_dtype_name

    sf_of = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64"}
    torch_of = {v: k for k, v in sf_of.items()}
    compute_name = graph_dtype_name(_parse_compiled_dtype(compute_dtype).value)

    def held_as(sf):
        if sf not in torch_of:
            return sf
        held_name = compiled_weight_dtype(graph_dtype_name(torch_of[sf]), compute_name)
        return sf_of[getattr(torch, _parse_compiled_dtype(held_name).value)]


def refuse_unheld_expert_files(names: Iterable[str], container, component: str, device: str,
                               alloc_dtype: str, engine: str) -> None:
    """Refuse at plan time a unified expert store whose routed experts cannot be mapped unconverted or released."""
    from pathlib import Path as _P
    from neurobrix.nbx.weight_presence import read_weights_index

    if engine == "compiled":
        parse_dt = _parse_compiled_dtype
        dt_name = lambda d: d.value
    else:
        from nbxtensor.dtype.nbx_dtype import parse_dtype as parse_dt
        dt_name = lambda d: d.name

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
    compute = parse_dt(alloc_dtype)
    unheld: Dict[Tuple[str, str], List[str]] = {}
    for n in names:
        entry = index.get(n)
        if not isinstance(entry, dict) or not entry.get("dtype"):
            raise RuntimeError(
                f"ZERO FALLBACK: '{component}' is planned as an expert store on {device} and its routed "
                f"expert {n!r} has no stored dtype in its weights index")
        stored = parse_dt(entry["dtype"])
        held = held_dtype(stored, compute, engine)
        if held != stored:
            unheld.setdefault((dt_name(stored), dt_name(held)), []).append(n)
    if unheld:
        pairs = "; ".join(f"{len(ns)} stored {s_} held as {h_} (e.g. {ns[0]!r})"
                          for (s_, h_), ns in sorted(unheld.items()))
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' is planned as an expert store on {device} under the {engine} "
            f"engine at the plan's dtype {dt_name(compute)}, and its routed experts are not stored in the "
            f"dtype that engine computes them in: {pairs}. The store maps stored bytes and converts "
            f"none (core/runtime/expert_files.py) — the load would refuse it; a file-backed expert "
            f"must be stored in its compute dtype")
