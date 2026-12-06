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

Torch-free here; each engine builds its own view from `ExpertFileSpan`, over the library's shard maps
(`nbxtensor.io.mapped_shards`: each shard mapped once, the views' spans, the pages given back after a copy). `held_dtype` is the one rule
both engines' views and Prism's plan read (it imports the triton loader's torch-free
`stored_dtype_in_compute` for the triton engine only).
"""
from __future__ import annotations

import mmap
import os
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from nbxtensor.io.mapped_shards import ShardMaps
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


def file_held_keys(dag: dict, binding: Optional[Dict[str, str]], loader_keys: Iterable[str], nbx_path, component: str,
                   pinned_bytes: Optional[int], frequency: Optional[Dict[str, List[int]]] = None
                   ) -> Tuple[Set[str], Dict[str, Dict[int, str]]]:
    """(the loader keys read from the files, {layer key: {expert: "pinned" | "file"}}) of a component's routed experts.
    `pinned_bytes` None: a unified store, every expert read from the files. Otherwise a discrete store whose plan pins
    that many bytes of experts: they are chosen by `expert_residency.expert_host_homes` (the rule Prism priced the host
    by: the most routed first per `frequency`, else layer order), one expert's bytes read from its spans; the others
    are read from the files. The layer key is `routed_layers`'s (the first gate weight id)."""
    keys = expert_loader_keys(dag, binding, loader_keys)            # every routed expert is in the load set
    layers = routed_layers(dag or {})

    if pinned_bytes is None:
        return keys, {layer: {e: FILE for e in range(len(g))} for layer, (g, _u, _d) in layers.items()}
    g0, u0, d0 = next(iter(layers.values()))
    spans = locate(nbx_path, component, [_key_of(g0[0], binding), _key_of(u0[0], binding), _key_of(d0[0], binding)])
    homes = expert_host_homes({layer: len(g) for layer, (g, _u, _d) in layers.items()},
                              sum(s.nbytes for s in spans.values()), pinned_bytes, frequency)
    mapped = {_key_of(ids[e], binding) for layer, ids3 in layers.items() for ids in ids3
              for e, home in homes[layer].items() if home == FILE}
    return mapped, homes



def _mapped_from_homes(dag: dict, binding: Optional[Dict[str, str]], component: str,
                       homes: Dict[str, Dict[int, str]]) -> Set[str]:
    layers = routed_layers(dag or {})
    if set(homes) != set(layers) or any(len(homes[l]) != len(g) for l, (g, _u, _d) in layers.items()):
        raise RuntimeError(
            f"ZERO FALLBACK: '{component}' plan expert homes disagree with the executed graph's routed layers")
    return {_key_of(ids[e], binding) for layer, ids3 in layers.items() for ids in ids3
            for e, home in homes[layer].items() if home == FILE}


def split_expert_files(dag: dict, binding: Optional[Dict[str, str]], load_set: Optional[Iterable[str]], nbx_path,
                       component: str, expert_files: bool, pinned_mb: Optional[float],
                       homes: Optional[Dict[str, Dict[int, str]]] = None):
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
    mapped, homes = file_held_keys(dag, binding, load_set, nbx_path, component, pinned, freq)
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


def held_dtype(stored, compute, engine: str):
    """The dtype (an NBXDtype) `engine` holds a weight stored as `stored` in, under the compute dtype
    `compute` (each anything `parse_dtype` reads: a name, an NBXDtype, a torch dtype) — THE rule a
    file-backed expert is held to, read by both engines' views (`bind_views`'s `held_as`) and by
    Prism when it plans a unified expert store (`_refuse_unheld_expert_files`), so the plan refuses
    exactly what the load would. Triton: `stored_dtype_in_compute`, its loader's one rule. Compiled:
    `core/dtype/config.compiled_weight_dtype`, the ATen loader's one rule (every floating weight at the
    placement dtype, the rest as stored)."""
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    s, c = parse_dtype(stored), parse_dtype(compute)
    if engine == "triton":
        from neurobrix.triton.weight_loader import stored_dtype_in_compute
        return stored_dtype_in_compute(s, c)
    if engine == "compiled":
        from neurobrix.core.dtype.config import compiled_weight_dtype
        return parse_dtype(compiled_weight_dtype(s.name, c.name))
    raise RuntimeError(f"ZERO FALLBACK: no engine named {engine!r} (triton, compiled)")


def is_stored_in_held_dtype(stored, compute, engine: str) -> bool:
    """True when `stored` requires no conversion under `compute` on `engine` (file-held views stay byte-exact)."""
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    s = parse_dtype(stored)
    return held_dtype(s, compute, engine) == s


def bind_views(spans: Dict[str, ExpertFileSpan], held_as: Callable[[str], str],
               build: Callable[[mmap.mmap, ExpertFileSpan, str], object],
               access: int = mmap.ACCESS_COPY) -> Tuple[Dict[str, object], ShardMaps]:
    """{key: view} over `spans`. `held_as(stored dtype)` names the dtype the engine would hold the
    weight in; a view is built only where the two are the same (module docstring), else refused by
    name. `build(map, span, key)` is the engine's view constructor."""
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


def compiled_view_builder(compute_dtype):
    """Return `(held_as, build, access)` for compiled-mode mapped expert file views (lazy torch import)."""
    import torch
    from neurobrix.kernels.torch_interop import nbx_dtype_to_torch
    sf_of = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64"}
    torch_of = {v: k for k, v in sf_of.items()}

    def held_as(sf):
        return (sf_of[nbx_dtype_to_torch(held_dtype(torch_of[sf], compute_dtype, "compiled"))]
                if sf in torch_of else sf)

    def build(m, span, key):
        dt = torch_of[span.dtype]
        n = span.nbytes // torch.empty((), dtype=dt).element_size()
        return torch.frombuffer(m, dtype=dt, count=n, offset=span.offset).view(span.shape)

    return held_as, build, mmap.ACCESS_COPY
