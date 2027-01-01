"""The expert topology of a routed (mixture-of-experts) component, and the working set it implies.

A routed component is not a dense one that happens to be large. Per token, each routed layer reads
its router, then `top_k` of its `n_experts` expert FFNs; the rest of its weights sit idle. A plan
that prices the component as one dense block (every expert, every token) streams the idle experts
too: a 30B-parameter model with 3B active on a 32 GB card was priced at ~57 GB and streamed whole per token, although
8 of 128 experts per layer run.

This module READS the topology; it decides nothing. Sparsity is a dimension of the plan, not a
strategy: the figure is stated beside the plan's other figures. Placement reads the topology itself
(the solver's `_expert_store_floor`: an expert store's dense part and its widest top_k experts), never
this stated working set, which is priced on the profile's standard rung.

Where the topology comes from - the container, nothing else:

* the graph, as the runtime executes it: the declared-MoE fusion (`moe_fusion.detect_and_fuse_moe`,
  the recogniser both engines run) turns each router -> topk -> indexed-experts pattern into one
  `custom::moe_fused` op whose attributes carry `num_experts`, `top_k`, `norm_topk_prob` and the
  expert weights (per-expert matrices, or a stacked slab). One recogniser, so the plan reads the
  experts the engines will read;
* the bytes: each expert weight's size from `weights_index.json` (else its graph shape and dtype),
  scaled by the component's dtype factor, the same reading `_consumed_weight_bytes` sizes the
  component with - the routed bytes are a part of the figure the plan already states;
* the shared experts: the parameters of the same block whose NeuroTax key carries the shared-expert
  token. Their count is the package's declaration (`lm_config.num_shared_experts`) when the package
  declares this component; their bytes are always read from the graph;
* the cross-check: for the component the package's `lm_config` declares, the graph's `num_experts`
  and `top_k` must equal `lm_config.num_experts` / `num_experts_per_tok`. A disagreement is refused
  by name - one of the two is a defect, and a plan does not pick one silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from neurobrix.pytorch.mapped_pages import can_drop_pages
from neurobrix.pytorch.neurotax import SynonymRegistry as _NeuroTax
from neurobrix.pytorch.prism.zero3_window import expert_store_takes
from neurobrix.core.dtype.creator import held_weight_factor
from neurobrix.core.runtime.expert_residency import stacked_slabs, weight_name
from neurobrix.pytorch import dtype_rules as _dtypes

MB = 1024 * 1024

#: The fused op the runtime's MoE recogniser emits - the topology is read from it.
FUSED_OP = "custom::moe_fused"

# The key tokens, as the one NeuroTax parser names them.
_LAYERS = _NeuroTax.resolve("layers")
_SHARED = _NeuroTax.resolve("shared_experts")
_BLOCK_OF = re.compile(rf"^(?:param::)?{re.escape(_LAYERS)}\.(\d+)\.")


@dataclass
class RoutedLayer:
    """One routed layer, as its fused op reads it."""
    op_uid: str
    block: Optional[int]
    n_experts: int
    top_k: int
    norm_topk_prob: Optional[bool]
    expert_bytes: int          # one routed expert's weights, at the component's runtime dtype
    shared_bytes: int          # the layer's shared-expert weights (0 when it has none)
    stacked: bool = False      # the experts are one [E, ...] slab per projection, not per-expert matrices
    #: the routed experts' weight names (the graph's `weight_name`, the weights index's keys) - what an
    #: expert store reads from the container's files per miss; empty for a stacked slab (`slab_weight_names`)
    expert_weight_names: Tuple[str, ...] = ()
    #: the layer's key as every engine's dispatch names it (`expert_residency.routed_layers`: the first expert's gate
    #: weight id) - what the routing record counts per layer
    key: str = ""
    #: the weight names of a stacked layer's slabs, (gate and up, down); empty for per-expert matrices
    slab_weight_names: Tuple[str, ...] = ()
    #: {slab weight name: its bytes, at the component's runtime dtype} of the slabs stored (in x out): the store lays
    #: each out (out x in) in host memory before it cuts its experts, so none is ever read from the container's files
    transposed_slabs: Dict[str, int] = field(default_factory=dict)

    @property
    def stored_names(self) -> Tuple[str, ...]:
        """The weights index's keys that hold this layer's routed experts."""
        return self.slab_weight_names or self.expert_weight_names

    @property
    def stacked_row_major(self) -> bool:
        """Whether every expert is one contiguous run of the container's files, as the store reads it."""
        return not self.transposed_slabs


@dataclass
class ExpertTopology:
    """A routed component's experts: what a token reads, what sits idle."""
    component: str
    layers: List[RoutedLayer] = field(default_factory=list)
    shared_experts: Optional[int] = None    # declared count; None when the package does not declare it

    @property
    def n_experts(self) -> List[int]:
        return sorted({l.n_experts for l in self.layers})

    @property
    def top_k(self) -> List[int]:
        return sorted({l.top_k for l in self.layers})

    @property
    def routed_bytes(self) -> int:
        """Every routed expert of every layer - what a dense plan streams per token."""
        return sum(l.n_experts * l.expert_bytes for l in self.layers)

    @property
    def active_bytes(self) -> int:
        """The `top_k` experts per layer a token reads."""
        return sum(l.top_k * l.expert_bytes for l in self.layers)

    @property
    def shared_bytes(self) -> int:
        return sum(l.shared_bytes for l in self.layers)

    def record(self) -> Dict[str, Any]:
        def one(values):
            return values[0] if len(values) == 1 else values
        experts_mb = sorted({round(l.expert_bytes / MB, 3) for l in self.layers})
        shared_mb = sorted({round(l.shared_bytes / MB, 3) for l in self.layers})
        norm = sorted({l.norm_topk_prob for l in self.layers}, key=str)
        return {"component": self.component, "routed_layers": len(self.layers),
                "n_experts": one(self.n_experts), "top_k": one(self.top_k),
                "norm_topk_prob": one(norm), "shared_experts": self.shared_experts,
                "expert_mb": one(experts_mb), "shared_expert_mb_per_layer": one(shared_mb),
                "routed_mb": round(self.routed_bytes / MB, 1),
                "active_mb": round(self.active_bytes / MB, 1)}


def _tensor_bytes(tid: str, tensors: Dict[str, Any], sizes: Optional[Dict[str, Any]]) -> int:
    t = tensors.get(tid)
    if t is None:
        raise RuntimeError(f"ZERO FALLBACK: the fused MoE op reads {tid!r}, which the graph does not hold")
    name = t.get("weight_name") or tid
    if sizes is not None and name in sizes:
        return int((sizes[name] or {}).get("size_bytes", 0))
    n = 1
    for d in t.get("shape") or []:
        if not isinstance(d, int) or d < 0:
            raise RuntimeError(f"ZERO FALLBACK: expert weight {tid!r} has a symbolic shape {t.get('shape')} "
                               "and no weights_index entry - its bytes cannot be read")
        n *= d
    try:
        width = _dtypes().itemsize(t.get("dtype"))
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"ZERO FALLBACK: expert weight {tid!r} has dtype {t.get('dtype')!r}, of unknown "
                           f"width ({e})") from e
    return n * width


def _block_of(tid: str, tensors: Dict[str, Any]) -> Optional[int]:
    t = tensors.get(tid) or {}
    m = _BLOCK_OF.match(t.get("weight_name") or tid)
    return int(m.group(1)) if m else None


def _slab_bytes(component: str, attrs: Dict[str, Any], tensors: Dict[str, Any], sizes: Optional[Dict[str, Any]],
                dtype_mult: float, served: Optional[str]) -> Tuple[int, Dict[str, int], Dict[str, int]]:
    """Of a fused op that stacks its experts: their stored bytes, {slab weight name: bytes at the plan's dtype}, and
    those of them stored (in x out). A slab is weighed by its own stored dtype (`held_weight_factor`): the component's
    factor `dtype_mult` averages every weight, and answers only where no index or no dtype is given."""
    st, geometry = attrs["stacked_experts"], stacked_slabs(attrs)
    stored, slabs, transposed = 0, {}, {}
    for tid in (st["input_linear_tid"], st["output_linear_tid"]):
        name = weight_name((tensors.get(tid) or {}).get("weight_name") or tid)
        nbytes = _tensor_bytes(tid, tensors, sizes)
        known = served is not None and name in (sizes or {})
        slabs[name] = int(nbytes * (held_weight_factor({"tensors": {name: sizes[name]}}, served, component)
                                    if known else dtype_mult))
        stored += nbytes
        if weight_name(tid) in geometry.transposed:
            transposed[name] = slabs[name]
    return stored, slabs, transposed


def read_expert_topology(component: str, graph: Dict[str, Any], weights_index: Optional[Dict[str, Any]],
                         dtype_mult: float, lm_config: Optional[Dict[str, Any]] = None,
                         declared_component: Optional[str] = None,
                         served: Optional[str] = None) -> Optional[ExpertTopology]:
    """The topology of `graph` (the graph AS EXECUTED, i.e. after the declared-MoE fusion), or None
    when it holds no fused routed layer. `lm_config` is cross-checked only for the component it
    declares (`declared_component`). `served` is the dtype the component computes in, `dtype_mult` what one of its
    stored bytes weighs there on average."""
    ops = graph.get("ops") or {}
    tensors = graph.get("tensors") or {}
    order = graph.get("execution_order") or list(ops)
    sizes = None
    if isinstance(weights_index, dict) and isinstance(weights_index.get("tensors"), dict):
        sizes = weights_index["tensors"]
    fused = [u for u in order if (ops.get(u) or {}).get("op_type") == FUSED_OP]
    if not fused:
        return None

    # The shared-expert parameters, by block: the NeuroTax token, one segment of the key.
    shared_by_block: Dict[int, int] = {}
    for tid, t in tensors.items():
        if not t.get("is_parameter"):
            continue
        name = t.get("weight_name") or tid
        if _SHARED not in name.split("."):
            continue
        b = _block_of(tid, tensors)
        if b is not None:
            shared_by_block[b] = shared_by_block.get(b, 0) + _tensor_bytes(tid, tensors, sizes)

    topo = ExpertTopology(component=component)
    for uid in fused:
        a = ops[uid].get("attributes") or {}
        for attr in ("num_experts", "top_k"):
            if a.get(attr) is None:
                raise RuntimeError(f"ZERO FALLBACK: fused MoE op {uid} carries no {attr!r}")
        e, k = int(a["num_experts"]), int(a["top_k"])
        st, names, slabs, transposed = a.get("stacked_experts"), (), {}, {}
        if st:
            slab, slabs, transposed = _slab_bytes(component, a, tensors, sizes, dtype_mult, served)
            first, key = st["input_linear_tid"], a["expert_gate_weight_ids"][0]
        else:
            ids = [list(a.get(f) or []) for f in
                   ("expert_gate_weight_ids", "expert_up_weight_ids", "expert_down_weight_ids")]
            if any(len(x) != e for x in ids):
                raise RuntimeError(f"ZERO FALLBACK: fused MoE op {uid} lists {[len(x) for x in ids]} expert "
                                   f"weights for {e} experts")
            slab = sum(_tensor_bytes(t, tensors, sizes) for x in ids for t in x)
            first = key = ids[0][0]
            names = tuple((tensors.get(t) or {}).get("weight_name") or t for x in ids for t in x)
        if slab % e:
            raise RuntimeError(f"fused MoE op {uid}: {slab} expert bytes do not divide into {e} equal experts")
        block = _block_of(first, tensors)
        topo.layers.append(RoutedLayer(
            op_uid=uid, block=block, n_experts=e, top_k=k,
            norm_topk_prob=(None if a.get("norm_topk_prob") is None else bool(a["norm_topk_prob"])),
            expert_bytes=sum(slabs.values()) // e if st else int(slab // e * dtype_mult),
            shared_bytes=int(shared_by_block.get(block, 0) * dtype_mult) if block is not None else 0,
            stacked=bool(st), expert_weight_names=names, key=key, slab_weight_names=tuple(slabs),
            transposed_slabs=transposed))

    if lm_config is not None and declared_component == component:
        want_e, want_k = lm_config.get("num_experts"), lm_config.get("num_experts_per_tok")
        if want_e is not None and topo.n_experts != [int(want_e)]:
            raise RuntimeError(f"{component}: the graph routes over {topo.n_experts} experts, "
                               f"lm_config declares num_experts={want_e}")
        if want_k is not None and topo.top_k != [int(want_k)]:
            raise RuntimeError(f"{component}: the graph selects top_k={topo.top_k}, "
                               f"lm_config declares num_experts_per_tok={want_k}")
        if lm_config.get("num_shared_experts") is not None:
            topo.shared_experts = int(lm_config["num_shared_experts"])
    if topo.shared_experts is None and not any(l.shared_bytes for l in topo.layers):
        topo.shared_experts = 0
    return topo


def price_working_set(topologies: Dict[str, ExpertTopology], weight_bytes: Dict[str, int],
                      rung_mb: int, reserved_bytes: int, rung_source: str) -> Optional[Dict[str, Any]]:
    """The routed working set, stated - never used to place (yet).

    * dense: every weight of the plan's components less the routed experts (attention, norms,
      embeddings, routers, shared experts, every dense component);
    * minimum: dense + the `top_k` experts each routed layer reads for one token;
    * expert cache: what the profile's standard rung leaves after the minimum and the plan's
      non-weight reservations (`reserved_bytes`: activations and the KV cache), capped at the idle
      experts - the room an expert store would hold recently routed experts in;
    * working set: minimum + expert cache.
    """
    if not topologies:
        return None
    total = sum(int(b) for b in weight_bytes.values())
    routed = sum(t.routed_bytes for t in topologies.values())
    active = sum(t.active_bytes for t in topologies.values())
    dense = total - routed
    minimum = dense + active
    room = rung_mb * MB - minimum - int(reserved_bytes)
    cache = max(0, min(room, routed - active))
    per_layer_expert = sum(l.expert_bytes for t in topologies.values() for l in t.layers)
    extra = int(cache // per_layer_expert) if per_layer_expert else 0
    extra = min(extra, min(l.n_experts - l.top_k for t in topologies.values() for l in t.layers))
    return {
        "basis": "weights at the plan's dtype; stated, not used to place",
        "dense_equivalent_mb": round(total / MB, 1),
        "dense_mb": round(dense / MB, 1),
        "routed_mb": round(routed / MB, 1),
        "active_experts_mb": round(active / MB, 1),
        "minimum_mb": round(minimum / MB, 1),
        "rung_mb": int(rung_mb), "rung_source": rung_source,
        "reserved_mb": round(int(reserved_bytes) / MB, 1),
        "expert_cache_mb": round(cache / MB, 1),
        "cached_experts_per_layer": extra,
        "working_set_mb": round((minimum + cache) / MB, 1),
        "components": [t.record() for t in topologies.values()],
    }


def routing_reuse(cache_path, component: str) -> Optional[List[Tuple[float, float]]]:
    """The routing's reuse curve of a routed component - {slots per layer: hit rate}, the share of a store layer's routed
    experts an LRU cache of that many slots per layer finds, recorded from a decode (the reference GPU host, Qwen3-30B-A3B,
    2026-10-28: 8 -> 0.30, 16 -> 0.53, 32 -> 0.74, 64 -> 0.93, 96 -> 0.96). Read as the calibration record is
    (`precision_contract.load_calibration`): the ARTIFACT's own section first (components/<component>/profile.json
    `routing_reuse.hit_by_slots_per_layer`, embedded by the container builder), else the ENGINE STORE beside the calibration records
    (`core/runtime/routing_reuse.load`: the pytorch branch's record `curve`, whatever branch the process runs, written
    by its expert store at the end of a decode). [(slots, hit)] ascending, or None when neither states one (the price
    then refuses by name). Card-less tests pin the store empty (`_pinned_machine.pin_no_calibration`)."""
    import json
    from pathlib import Path
    if cache_path is None:
        return None
    curve = None
    f = Path(cache_path) / "components" / component / "profile.json"
    if f.exists():
        curve = ((json.loads(f.read_text(encoding="utf-8")) or {}).get("routing_reuse") or {}).get("hit_by_slots_per_layer")
        src = f
    if not curve:
        from neurobrix.core.runtime import routing_reuse as _rr
        from neurobrix.core.runtime.precision_contract import registry_model_name
        model = str(registry_model_name(cache_path))
        src = _rr.path(model, component, "pytorch")
        curve = (_rr.load(model, component, "pytorch") or {}).get("curve")
    if not curve:
        return None
    pts = sorted((float(k), float(v)) for k, v in curve.items())
    if any(not 0.0 <= h <= 1.0 for _, h in pts):
        raise ValueError(f"ZERO FALLBACK: {src}: routing_reuse hit rates outside [0, 1]: {pts}")
    return pts


def hit_rate(curve: List[Tuple[float, float]], slots_per_layer: float) -> float:
    """The curve read at `slots_per_layer`: linear between its points, 0 hits with no slot, its last rate beyond it
    (a cache larger than the measured range hits at least as often)."""
    if slots_per_layer <= 0:
        return 0.0
    prev = (0.0, 0.0)
    for s, h in curve:
        if slots_per_layer <= s:
            return prev[1] + (h - prev[1]) * (slots_per_layer - prev[0]) / (s - prev[0])
        prev = (s, h)
    return curve[-1][1]


def host_held_weight_mb(floor, weight_mb: float, alloc=None) -> float:
    """MB of a component's weights held in host memory under a host-held placement (zero3 or discrete store).

    Returns full `weight_mb` whenever `alloc` is None or `alloc.strategy != "expert_store"` (B1);
    the dense-only + pinned figure applies only once an allocation is settled as `expert_store`."""
    if floor is None or alloc is None or alloc.strategy != "expert_store":
        return float(weight_mb)
    dense_mb, _floor_mb, routed_mb = floor
    pinned = getattr(alloc, "expert_host_pinned_mb", None)
    return dense_mb + (routed_mb if pinned is None else float(pinned))


def can_read_discrete_expert_files(topo: Optional[ExpertTopology], container, compute_dtype: str) -> bool:
    """True when `topo`'s routed experts can be read from the container's files (m3).

    Returns False when `container` has no on-disk cache or when the compiled engine cannot release mapped pages
    (e.g. Windows); otherwise verifies `weights_index.json` exists and every routed expert is one run of a
    shard, stored in a dtype the store reads on the compiled engine (`expert_files.is_served_from_files`)."""
    if topo is None or not topo.layers or not all(l.stacked_row_major for l in topo.layers):
        return False
    if not can_drop_pages():
        return False
    from neurobrix.core.runtime.expert_files import is_served_from_files
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    dtype_reader = expert_dtype_reader()
    base = getattr(container, "cache_path", None) if container is not None else None
    if base is None:
        return False
    from pathlib import Path as _P
    if not _P(base).exists():
        return False
    from neurobrix.pytorch.prism.plan_cache import plan_memo_bucket
    comp_dir = _P(base) / "components" / topo.component
    bucket = plan_memo_bucket("weights_index")
    key = (str(comp_dir), str(topo.component))
    if bucket is not None and key in bucket:
        index = bucket[key]
    else:
        from neurobrix.nbx.weight_presence import read_weights_index
        index = read_weights_index(topo.component, comp_dir)
        if bucket is not None:
            bucket[key] = index
    if index is None:
        return False
    for l in topo.layers:
        for n in l.stored_names:
            entry = index.get(n)
            if not isinstance(entry, dict) or not entry.get("dtype"):
                return False
            if not is_served_from_files(entry["dtype"], compute_dtype, dtype_reader):
                return False
    return True


def transposition_mb(topo: Optional[ExpertTopology]) -> float:
    """Host MB the store holds beside its weights while it lays `topo`'s (in x out) slabs out: the largest of them,
    whole, one slab at a time (`strategies.expert_store.pin_with_stacked_experts`)."""
    slabs = [n for l in (topo.layers if topo else []) for n in l.transposed_slabs.values()]
    return max(slabs, default=0) / MB


def transposition_bytes(topologies: Optional[Dict[str, ExpertTopology]], plan) -> Dict[str, int]:
    """{component: `transposition_mb`, in bytes} of the plan's expert stores: a peak of their mounting, never held."""
    out = {name: int(transposition_mb(topo) * MB) for name, topo in (topologies or {}).items()
           if name in plan.components and plan.components[name].strategy == "expert_store"}
    return {name: n for name, n in out.items() if n}


def expert_host_terms(topologies: Optional[Dict[str, ExpertTopology]], plan, profile, is_unified_fn,
                      container) -> Dict[str, Dict[str, int]]:
    """What the plan's expert stores change in its host bytes, by parameter of `host_footprint`."""
    return {"transposition_bytes": transposition_bytes(topologies, plan),
            "file_held_bytes": file_held_expert_bytes(topologies, plan, profile, is_unified_fn, container)}


def experts_are_file_runs(topologies: Optional[Mapping[str, ExpertTopology]], name: str) -> bool:
    """Whether a unified store can map every routed expert of `name` from its files: no slab is stored (in x out)."""
    topo = (topologies or {}).get(name)
    return topo is None or all(l.stacked_row_major for l in topo.layers)


def host_lays_slabs_out(topologies: Optional[Mapping[str, ExpertTopology]], floor_fn, held_fn, budget_fn, plan,
                        name: str, profile) -> bool:
    """Whether the host budget holds the store of `name` and the peak of laying its (in x out) slabs out
    (`transposition_mb`); where it does not, the component streams under zero3, which lays none out. `held_fn(plan,
    name)` is the host MB the plan holds beside the component."""
    peak_mb = transposition_mb((topologies or {}).get(name))
    cpu = getattr(profile, "cpu", None)
    if not peak_mb or not (cpu and cpu.ram_mb > 0):
        return True
    dense_mb, _floor_mb, routed_mb = floor_fn(name, plan.component_memory[name].weight_mb, 1.0)
    return held_fn(plan, name) + dense_mb + routed_mb + peak_mb <= budget_fn(profile)


def _plan_routing_frequency(topo: Optional[ExpertTopology], container, name: str):
    """Read routing frequency once in Prism, validating layer expert counts (m1, m2)."""
    if topo is None or not topo.layers:
        return None
    from neurobrix.core.runtime.routing_reuse import recorded_frequency
    expected = {l.key: l.n_experts for l in topo.layers if l.key}
    return recorded_frequency(getattr(container, "cache_path", None), name, n_experts=expected or None,
                              branch="pytorch")


def pin_experts_to_host_budget(floor_fn, host_mb_fn, is_unified_fn, refuse_fn, container, plan,
                               name: str, alloc, profile, *,
                               topo: Optional[ExpertTopology] = None,
                               others_mb_fn=None, can_read_files: bool = True) -> None:
    """Pin routed experts up to the remaining host budget; the rest stay read from the container files.

    Slabs stored (in x out) are pinned whole or refused: their peak (`transposition_mb`) is part of what must fit.
    Reads the routing frequency once, computes `expert_host_homes` once, and hands both on `alloc` (m2).
    Never raises `ZERO FALLBACK` via `_refuse_unheld_expert_files` (m3), and refuses if `room_mb < 0` (m4)."""
    freq = _plan_routing_frequency(topo, container, name)
    if freq is not None:
        alloc.expert_frequency = freq
    cpu = getattr(profile, "cpu", None)
    if not (cpu and cpu.ram_mb > 0):
        return
    mem = plan.component_memory[name]
    dense_mb, _floor_mb, routed_mb = floor_fn(name, mem.weight_mb, 1.0)
    if others_mb_fn is not None:
        others_mb = float(others_mb_fn(plan, name))
    else:
        from .host_ram_ledger import host_held_pieces_mb
        others_mb = sum(
            host_held_weight_mb(floor_fn(n, m.weight_mb, 1.0), m.weight_mb, plan.components[n])
            for n, m in plan.component_memory.items()
            if n != name and n in plan.components and plan.components[n].strategy in ("zero3", "expert_store")
            and not is_unified_fn(plan.components[n].device, profile)
        ) + sum(host_held_pieces_mb(getattr(plan, "layer_stream_host_held", None), exclude=name).values())
    from .host_ram_ledger import HostDenseBudgetError
    room_mb = host_mb_fn(profile) - others_mb - dense_mb
    if room_mb < 0:
        raise HostDenseBudgetError(name, dense_mb, room_mb, others_mb)
    laid_out_mb = transposition_mb(topo)
    if room_mb >= routed_mb + laid_out_mb:
        alloc.expert_host_pinned_mb = None
        alloc.expert_host_homes = None
        return
    if laid_out_mb:                 # a slab stored (in x out) is pinned whole or not served: no file holds its experts
        need_mb = routed_mb + laid_out_mb
        raise HostDenseBudgetError(name, dense_mb + need_mb, room_mb - need_mb, others_mb)
    if not can_drop_pages():
        from .host_ram_ledger import HostPageReleaseUnsupportedError
        raise HostPageReleaseUnsupportedError(name)
    if not can_read_files:
        raise HostDenseBudgetError(name, dense_mb + routed_mb, room_mb - routed_mb, others_mb)
    alloc.expert_host_pinned_mb = float(int(room_mb))
    if topo is not None and topo.layers:
        from neurobrix.core.runtime.expert_residency import expert_host_homes
        alloc.expert_host_homes = expert_host_homes(
            {l.key: l.n_experts for l in topo.layers},
            {l.key: l.expert_bytes for l in topo.layers},
            int(alloc.expert_host_pinned_mb * 1024 * 1024),
            freq,
        )


def file_backed_experts(topologies: Dict[str, ExpertTopology], plan, profile, is_unified_fn,
                        container=None) -> Dict[str, set]:
    """{component: routed expert weight names} read from the container files (unified store or discrete past host budget)."""
    out: Dict[str, set] = {}
    for name, alloc in plan.components.items():
        if alloc.strategy != "expert_store":
            continue
        if not is_unified_fn(alloc.device, profile):
            held = file_held_experts(topologies.get(name), container, alloc)
            if held:
                out[name] = held
            continue
        topo = topologies.get(name)
        names = {n for l in (topo.layers if topo else []) for n in l.stored_names}
        if not names:
            raise RuntimeError(f"ZERO FALLBACK: '{name}' is an expert store on {alloc.device} and its "
                               f"topology names no routed expert weight")
        out[name] = names
    return out


def _discrete_host_homes(topo: Optional[ExpertTopology], container, alloc) -> Dict[str, Dict[int, str]]:
    """{layer key: {expert: PINNED | FILE}} of a discrete store whose plan does not pin every routed expert
    (`expert_host_pinned_mb`); {} for any other placement."""
    from neurobrix.core.runtime.expert_residency import expert_host_homes
    pinned_mb = getattr(alloc, "expert_host_pinned_mb", None)
    if pinned_mb is None or topo is None or not topo.layers:
        return {}
    homes = getattr(alloc, "expert_host_homes", None)
    if homes is None:
        freq = _plan_routing_frequency(topo, container, topo.component)
        homes = expert_host_homes(
            {l.key: l.n_experts for l in topo.layers},
            {l.key: l.expert_bytes for l in topo.layers},
            int(pinned_mb * 1024 * 1024),
            freq,
        )
    return homes


def file_held_expert_bytes(topologies: Optional[Dict[str, ExpertTopology]], plan, profile, is_unified_fn,
                           container=None) -> Dict[str, int]:
    """{component: bytes, at the plan's dtype} of the routed experts a discrete store leaves in the container's files:
    a part of the component's weights that is never in host memory (`host_footprint`'s steady term)."""
    from neurobrix.core.runtime.expert_residency import FILE
    out: Dict[str, int] = {}
    for name, topo in (topologies or {}).items():
        alloc = plan.components.get(name)
        if alloc is None or alloc.strategy != "expert_store" or is_unified_fn(alloc.device, profile):
            continue
        homes = _discrete_host_homes(topo, container, alloc)
        held = sum(l.expert_bytes * sum(h == FILE for h in homes[l.key].values()) for l in topo.layers) if homes else 0
        if held:
            out[name] = int(held)
    return out


def file_held_experts(topo: Optional[ExpertTopology], container, alloc) -> set:
    """Weight names a discrete store's loads never read, its plan pinning not every expert (`expert_host_pinned_mb`):
    the experts left in the files, and both slabs of a stacked layer that leaves one there (the store reads the
    layer's pinned experts on their own, `expert_files.experts_brought_into_ram`)."""
    from neurobrix.core.runtime.expert_residency import FILE
    homes = _discrete_host_homes(topo, container, alloc)
    if not homes:
        return set()
    out = set()
    for l in topo.layers:
        n = l.n_experts
        for e, home in homes[l.key].items():
            if home == FILE:
                out.update(l.slab_weight_names or (l.expert_weight_names[p * n + e] for p in range(3)))
    return out


def _read_decode_roofline_facts(alloc, profile, compute_dtype: str, need_storage: bool):
    """Read fixed host and device measured facts for short-decode roofline; returns (rates_dict, missing_names)."""
    from neurobrix.pytorch.prism import time_estimate as _te
    missing: List[str] = []
    host_m = getattr(profile, "host_measured", None) if profile is not None else None
    try:
        host = _te.host_facts(host_m, declared_memory_gbps=getattr(profile, "host_memory_bandwidth_gbps", None) if profile is not None else None)
    except _te.MissingFact:
        host = None
    h_flops = host.matmul_flops if host is not None else None
    h_mem = host.memory_bps if host is not None else None
    h_sto = host.storage_bps if host is not None else None
    if not h_flops or h_flops <= 0:
        missing.append("host_measured.host_matmul_gflops")
    if not h_mem or h_mem <= 0:
        missing.append("host_measured.host_memory_gbps")
    if need_storage and (not h_sto or h_sto <= 0):
        missing.append("host_measured.storage_read_gbps")
    dev_spec = next((d for d in (getattr(profile, "devices", None) or ())
                     if (d.get_device_string() if callable(getattr(d, "get_device_string", None)) else getattr(d, "device_string", None)) == alloc.device), None)
    dev_m = getattr(dev_spec, "measured", None) if dev_spec is not None else None
    df = None
    if dev_spec is not None:
        try:
            df = _te.device_facts(dev_m, alloc.device, declared_memory_gbps=getattr(dev_spec, "memory_bandwidth_gbps", None))
        except _te.MissingFact:
            df = None
    h2d = df.h2d_bps if df is not None else (float(dev_m["h2d_gbps"]) * 1e9 if isinstance(dev_m, Mapping) and dev_m.get("h2d_gbps") is not None else None)
    if not h2d or h2d <= 0:
        missing.append("measured.h2d_gbps")
    mt = dev_m.get("matmul_tflops") if isinstance(dev_m, Mapping) else None
    c_flops = (float(df.matmul_flops[compute_dtype]) if (df is not None and compute_dtype in df.matmul_flops)
               else (float(mt[compute_dtype]) * 1e12 if isinstance(mt, Mapping) and mt.get(compute_dtype) is not None else None))
    if not c_flops or c_flops <= 0:
        missing.append(f"measured.matmul_tflops.{compute_dtype}")
    gr = df.gemv_rates if df is not None else (dev_m.get("gemv_gbps") if isinstance(dev_m, Mapping) else None)
    cr = gr.get("compiled") if isinstance(gr, Mapping) else None
    c_gemv = float(cr[compute_dtype]) * 1e9 if isinstance(cr, Mapping) and cr.get(compute_dtype) is not None else None
    if not c_gemv or c_gemv <= 0:
        missing.append(f"measured.gemv_gbps.compiled.{compute_dtype}")
    return (h_flops, h_mem, h_sto, h2d, c_flops, c_gemv), missing


def decide_expert_decode_on_host(
    topo: Optional[ExpertTopology], alloc, profile, mult: float = 1.0,
) -> Tuple[bool, str]:
    """Deterministically decide all-host vs all-card short decode from fixed facts only (never `routing_reuse`)."""
    def _set(decision: bool, reason: str) -> Tuple[bool, str]:
        alloc.expert_decode_on_host, alloc.expert_decode_on_host_reason = bool(decision), reason
        return bool(decision), reason

    if getattr(alloc, "expert_files", False):
        return _set(False, "off (unified memory maps experts in place on device)")
    from neurobrix.core.workspace import expert_host_compute_max_tokens
    if expert_host_compute_max_tokens() <= 0:
        return _set(False, "off (experts.host_compute_max_tokens is 0)")
    held_blocks = {b for spec in (getattr(alloc, "expert_cards", None) or {}).values()
                   if isinstance(spec, Mapping) and len(spec.get("blocks") or ()) == 2
                   for b in range(int(spec["blocks"][0]), int(spec["blocks"][1]) + 1)}
    home_layers = [l for l in (topo.layers if topo is not None else []) if l.block is None or l.block not in held_blocks]
    if not home_layers:
        return _set(False, "off (every routed block is held whole in expert_cards)")
    compute_dtype = str(getattr(alloc, "dtype", None) or "").replace("torch.", "")
    active_bytes = sum(l.top_k * l.expert_bytes * mult for l in home_layers)
    total_routed = sum(l.n_experts * l.expert_bytes * mult for l in home_layers)
    pinned_mb = getattr(alloc, "expert_host_pinned_mb", None)
    unpinned_frac = (max(0.0, min(1.0, (total_routed - max(0.0, float(pinned_mb) * MB)) / total_routed))
                     if pinned_mb is not None and total_routed > 0 else 0.0)
    unpinned_active, pinned_active = active_bytes * unpinned_frac, active_bytes * (1.0 - unpinned_frac)
    (h_flops, h_mem, h_sto, h2d, c_flops, c_gemv), missing = _read_decode_roofline_facts(
        alloc, profile, compute_dtype, unpinned_frac > 0)
    if missing:
        label = "missing measured fact" if len(missing) == 1 else "missing measured facts"
        return _set(False, f"off ({label}: {', '.join(missing)})")
    flops_1tok = 2.0 * (active_bytes / (4 if compute_dtype == "float32" else 2))
    max_slot = max(l.expert_bytes * mult for l in home_layers)
    n_slots = int(alloc.expert_cache_mb * MB // max_slot) if max_slot > 0 else 0
    uniform_hit = min(1.0, n_slots / max(1, sum(l.n_experts for l in home_layers)))
    t_host = max(flops_1tok / h_flops, pinned_active / h_mem) + (unpinned_active / h_sto if unpinned_active > 0 else 0.0)
    t_card = (1.0 - uniform_hit) * active_bytes / h2d + max(flops_1tok / c_flops, active_bytes / c_gemv)
    decision = bool(t_host < t_card)
    return _set(decision, f"{'on' if decision else 'off'} (host {t_host * 1e3:.3f} ms/tok vs card {t_card * 1e3:.3f} ms/tok)")

def expert_store_record(alloc) -> dict:
    """Plan record sub-dict for an `expert_store` component."""
    return {"resident_weight_mb": float(alloc.resident_weight_mb),
            "expert_cache_mb": float(alloc.expert_cache_mb),
            "expert_files": bool(getattr(alloc, "expert_files", False)),
            "expert_host_pinned_mb": getattr(alloc, "expert_host_pinned_mb", None),
            "expert_decode_on_host": bool(getattr(alloc, "expert_decode_on_host", False)),
            "expert_decode_on_host_reason": str(getattr(alloc, "expert_decode_on_host_reason", ""))}


def explain_expert_store(alloc) -> List[str]:
    """Human-readable plan lines for an `expert_store` component (card cache and host pinning order)."""
    lines = [
        f"  {'':<20}    expert store: the dense {alloc.resident_weight_mb:.0f} MB resident on "
        f"{alloc.device}, routed experts on the host through a {alloc.expert_cache_mb:.0f} MB "
        f"expert cache (filled the most routed first where the routing is recorded, else in layer order)"
    ]
    if getattr(alloc, "expert_host_pinned_mb", None) is not None:
        lines.append(
            f"  {'':<20}    host side: {alloc.expert_host_pinned_mb:.0f} MB of experts pinned, the most "
            f"routed first where the routing is recorded, else in layer order; the rest read from "
            f"the container's files")
    reason = str(getattr(alloc, "expert_decode_on_host_reason", ""))
    if reason:
        lines.append(
            f"  {'':<20}    decode: {'host compute' if getattr(alloc, 'expert_decode_on_host', False) else 'device cache'} ({reason})")
    return lines


def expert_store_floor(topologies: Mapping[str, ExpertTopology], name: str, weight_mb: float,
                       mult: float) -> Optional[Tuple[float, float, float]]:
    """(dense MB, floor MB, routed MB) of `name` served as an expert store at multiplier `mult`."""
    import math
    topo = (topologies or {}).get(name)
    if topo is None or not topo.layers:
        return None
    routed_mb = topo.routed_bytes / MB * mult
    dense_mb = float(math.ceil(weight_mb - routed_mb))
    floor_mb = max(l.top_k * l.expert_bytes for l in topo.layers) / MB * mult
    return dense_mb, floor_mb, routed_mb


def expert_store_budget(topologies: Mapping[str, ExpertTopology], name: str, weight_mb: float,
                        room_mb: float, mult: float) -> Optional[Tuple[float, float]]:
    """(resident dense MB, expert cache MB) when `name` runs as an expert store in `room_mb`, else None."""
    floor = expert_store_floor(topologies, name, weight_mb, mult)
    if floor is None:
        return None
    dense_mb, floor_mb, routed_mb = floor
    if not expert_store_takes(floor, room_mb, weight_mb):
        return None
    cache_mb = float(min(room_mb - dense_mb, routed_mb))
    if cache_mb < floor_mb:
        return None
    return dense_mb, cache_mb


def spread_home_experts(
    name: str,
    topo: ExpertTopology,
    layers: List[RoutedLayer],
    cards: Dict[str, Dict[str, Any]],
    alloc,
    mult: float,
    container=None,
) -> Optional[float]:
    """Select home-card blocks via `routing_reuse` and return validated remaining home cache MB, or None."""
    import math
    curve = routing_reuse(getattr(container, "cache_path", None), name) if container is not None else None
    floor_mb = max(l.top_k * l.expert_bytes for l in topo.layers) / MB * mult
    mb, k_best = 0.0, 0
    if curve and layers:
        def missed(k: int) -> float:
            left = layers[:len(layers) - k]
            block_mb = sum(l.n_experts * l.expert_bytes for l in layers[len(layers) - k:]) / MB * mult
            cache = alloc.expert_cache_mb - block_mb
            if cache < floor_mb:
                return float("inf")
            if not left:
                return 0.0
            left_k_mb = sum(l.n_experts * l.expert_bytes for l in left) / MB * mult
            if left_k_mb < floor_mb:
                return float("inf")
            slots = cache / (left[0].expert_bytes / MB * mult) / len(left)
            return sum(l.top_k * l.expert_bytes * (1.0 - hit_rate(curve, slots)) for l in left)
        k_best = min(range(len(layers) + 1), key=lambda k: (missed(k), k))
    if k_best:
        home = layers[len(layers) - k_best:]
        del layers[len(layers) - k_best:]
        mb = sum(l.n_experts * l.expert_bytes for l in home) / MB * mult
        cards[alloc.device] = {"blocks": [home[0].block, home[-1].block], "cache_mb": float(math.ceil(mb)),
                               "experts": sum(l.n_experts for l in home)}
    if not cards:
        return None
    left_mb = sum(l.n_experts * l.expert_bytes for l in layers) / MB * mult
    remaining_cache_mb = float(min(alloc.expert_cache_mb - mb, left_mb if layers else floor_mb))
    if remaining_cache_mb < floor_mb:
        raise RuntimeError(
            f"ZERO FALLBACK: '{name}' remaining expert cache {remaining_cache_mb:.2f} MB after spreading "
            f"is below the floor {floor_mb:.2f} MB required for top_k experts"
        )
    return remaining_cache_mb


def refuse_unheld_expert_files(topo: Optional[ExpertTopology], container, name: str, alloc) -> None:
    """Refuse at plan time a unified expert store whose routed experts cannot be read from its files or released."""
    if not can_drop_pages():
        from .host_ram_ledger import HostPageReleaseUnsupportedError
        raise HostPageReleaseUnsupportedError(name)
    from neurobrix.core.runtime.expert_files import refuse_unheld_expert_files as _refuse
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    names = {n for l in (topo.layers if topo else []) for n in l.stored_names}
    _refuse(names, container, name, alloc.device, alloc.dtype, "compiled", expert_dtype_reader())
