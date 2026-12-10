"""The work one run of a component does at a request: its arithmetic and the bytes it moves (docs/design/
prism-time-score.md §2), read from its graph with the request's shapes — the same symbolic resolution the peak uses
(`ActivationProfiler`), never a run.

  flops            the multiply-adds of the ops that carry them, two flops each: products (mm, addmm, bmm, baddbmm,
                   matmul, linear), convolutions, attention (QK^T and PV) and the fused MoE's experts; every other op
                   counts one per output element
  weight_bytes     the parameters and buffers the run reads, once each, at their built width
  activation_bytes every op's inputs read and outputs written that are not parameters, at their built width; a view
                   (`_VIEWS`) moves nothing

The figures are the inputs of a roofline (`max(flops / throughput, bytes / bandwidth)`); the widths a component is
EXECUTED at (`pytorch.prism.runtime_widths`) replace the built ones where the caller has them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Mapping, Optional

_FLOAT_ITEMSIZE = {"float16": 2, "fp16": 2, "half": 2, "bfloat16": 2, "bf16": 2,
                   "float32": 4, "fp32": 4, "float": 4, "float64": 8, "fp64": 8, "double": 8,
                   "float8_e4m3fn": 1, "float8_e5m2": 1, "fp8": 1}
_PRODUCTS = frozenset({"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul", "aten::linear"})
_CONVS = frozenset({"aten::convolution", "aten::_convolution", "aten::conv1d", "aten::conv2d", "aten::conv3d"})
#: ops that move no bytes: a view of their input, read by whoever consumes it
_VIEWS = frozenset({"aten::view", "aten::_unsafe_view", "aten::reshape", "aten::permute", "aten::transpose", "aten::t",
                    "aten::expand", "aten::unsqueeze", "aten::squeeze", "aten::slice", "aten::select", "aten::as_strided",
                    "aten::alias", "aten::detach", "aten::flatten", "aten::unflatten", "aten::split",
                    "aten::split_with_sizes", "aten::chunk", "aten::narrow", "aten::unbind", "aten::view_as_real",
                    "aten::view_as_complex", "aten::lift_fresh"})
_ATTENTION = frozenset({"aten::scaled_dot_product_attention", "aten::_scaled_dot_product_attention",
                        "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_flash_attention",
                        "aten::_scaled_dot_product_flash_attention_for_cpu"})


@dataclass
class Work:
    flops: int = 0
    weight_bytes: int = 0
    activation_bytes: int = 0
    #: the bytes of the graph's output tensors at the request: what crosses a device boundary when the component's
    #: result (or, inside a transformer, its residual stream of the same width) is consumed on another device
    output_bytes: int = 0
    #: the routed experts one use of the component READS when its experts live off the card (an expert store):
    #: `top_k` experts per routed layer for a token, every expert the prompt's tokens touch for the prompt pass —
    #: set by the solver from the component's expert topology; 0 for a dense component or a resident one
    expert_bytes_per_use: int = 0

    def __add__(self, other: "Work") -> "Work":
        return Work(self.flops + other.flops, self.weight_bytes + other.weight_bytes,
                    self.activation_bytes + other.activation_bytes, self.output_bytes + other.output_bytes,
                    self.expert_bytes_per_use + other.expert_bytes_per_use)

    def times(self, n: int) -> "Work":
        return Work(self.flops * n, self.weight_bytes * n, self.activation_bytes * n, self.output_bytes * n,
                    self.expert_bytes_per_use * n)



def op_flops(kind: str, ins: List[List[int]], outs: List[List[int]], attrs: Mapping[str, Any]) -> int:
    """Two flops per multiply-add of the op, from its resolved operand and output shapes."""
    out = math.prod(int(d) for d in outs[0]) if outs and outs[0] else 0
    if kind in _PRODUCTS and ins and ins[0]:
        # the contraction is the first operand's last dim (addmm / baddbmm: the second operand, the first is the bias)
        a = ins[1] if kind in ("aten::addmm", "aten::baddbmm") and len(ins) > 1 else ins[0]
        return 2 * out * int(a[-1]) if a else out
    if kind in _CONVS and len(ins) > 1 and ins[1]:
        return 2 * out * math.prod(int(d) for d in ins[1][1:])  # each output element: Cin/groups x kernel taps
    if kind in _ATTENTION and len(ins) >= 3 and ins[0] and ins[1]:
        q, k = ins[0], ins[1]
        lq, lk, d = int(q[-2]), int(k[-2]), int(q[-1])
        rows = math.prod(int(d) for d in q[:-2])
        return 4 * rows * lq * lk * d                         # QK^T and PV
    if kind == "custom::moe_fused":
        h = ins[0] if ins else []
        tokens = math.prod(int(d) for d in h[:-1]) if h else 0
        top_k = int(attrs.get("top_k") or 0)
        per_expert = int(attrs.get("_expert_params") or 0)
        return 2 * tokens * top_k * per_expert
    if kind == "custom::gated_delta_rule" and len(ins) >= 3 and ins[0] and ins[2]:
        q, v = ins[0], ins[2]
        if len(q) == 4 and len(v) == 4:
            b, l, dk = int(q[0]), int(q[1]), int(q[3])
            hv, dv = int(v[2]), int(v[3])
            norms = 2 * (3 * dk + 1) if attrs.get("qk_l2norm", True) else 0
            return b * l * hv * (7 * dk * dv + 2 * dv + dk + norms)
    return out


def component_work(profiler, symbol_map: Dict[str, int], widths: Optional[Mapping[str, int]] = None,
                   ops: Optional[Collection[str]] = None, weight_dtype: Optional[str] = None) -> Work:
    """The work of one run of the profiler's graph at `symbol_map`. `widths`: {tensor id: bytes per element} as the
    engine executes it, where the caller has it. `ops`: only these op uids (a stretch of the graph), else every op."""
    tensors = profiler.tensors
    shapes: Dict[str, List[int]] = {}

    def shape(tid: str) -> List[int]:
        if tid not in shapes:
            shapes[tid] = profiler._resolve_shape(tensors[tid], symbol_map) if tid in tensors else []
        return shapes[tid]

    def is_weight(tid: str) -> bool:
        meta = tensors.get(tid) or {}
        return bool(meta.get("is_parameter") or meta.get("is_buffer") or meta.get("constant"))

    def size(tid: str) -> int:
        if tid not in tensors:
            return 0
        if widths and tid in widths:
            return math.prod(int(d) for d in shape(tid)) * int(widths[tid])
        if weight_dtype is not None and is_weight(tid):
            built = str((tensors[tid] or {}).get("dtype") or "").lower()
            if "float" in built or "bfloat" in built:
                _b = _FLOAT_ITEMSIZE.get(str(weight_dtype).lower())
                if _b is not None:
                    return math.prod(int(d) for d in shape(tid)) * _b
        return profiler._compute_size(shape(tid), tensors[tid])

    w = Work()
    weights_seen = set()
    aliases = set()                                          # views of a weight: the weight, read once already
    for uid in profiler.execution_order:
        if ops is not None and uid not in ops:
            continue
        op = profiler.ops.get(uid) or {}
        ins = [t for t in (op.get("input_tensor_ids") or []) if t in tensors]
        outs = [t for t in (op.get("output_tensor_ids") or []) if t in tensors]
        attrs = dict(op.get("attributes") or {})
        if op.get("op_type") == "custom::moe_fused":
            ids = attrs.get("expert_gate_weight_ids") or []
            per = sum(math.prod(int(d) for d in shape(t)) for key in ("expert_gate_weight_ids", "expert_up_weight_ids",
                                                   "expert_down_weight_ids") for t in (attrs.get(key) or [])[:1])
            attrs["_expert_params"] = per if ids else 0
        w.flops += op_flops(op.get("op_type", ""), [shape(t) for t in ins], [shape(t) for t in outs], attrs)
        view = op.get("op_type") in _VIEWS
        if view and any(is_weight(t) or t in aliases for t in ins):
            aliases.update(outs)
        for t in ins:
            if t in aliases:
                continue
            if is_weight(t):
                if t not in weights_seen:              # a weight is read once, whichever op (a view's transpose) meets it
                    weights_seen.add(t)
                    w.weight_bytes += size(t)
            elif not view:
                w.activation_bytes += size(t)
        if not view:
            for t in outs:
                w.activation_bytes += size(t)
    graph_outs = list((getattr(profiler, "dag", None) or {}).get("output_tensor_ids") or [])
    w.output_bytes = sum(size(t) for t in graph_outs if t in tensors)
    return w


def build_estimate_works(solver, container, input_config, dtype: str, uses: Mapping[str, Any],
                         held_blocks: Optional[Mapping[str, set]], store_cache_mb: Optional[Mapping[str, float]],
                         ranked: list, unloaded: Collection[str], profiler_cls, component_dtypes):
    """Build per-component Work, run counts, and prompt Work for PrismSolver._estimate_times."""
    import copy
    works, runs, prompt = {}, {}, {}
    # a component the request never loads (`_unloaded_by_request`) does no work in it
    for comp in (c for c in getattr(solver, "_neural_components", []) or [] if c.name not in unloaded):
        prof = profiler_cls(comp.graph)
        kind, n = uses.get(comp.name, ("once", 1))
        comp_dtype = component_dtypes.get(comp.name, dtype)
        w = component_work(prof, prof.build_symbol_map(input_config), weight_dtype=comp_dtype)
        if kind == "token":                               # the prompt pass once, then one token per run
            one = copy.copy(input_config)
            one.seq_len = 1
            prompt[comp.name], w = w, component_work(prof, prof.build_symbol_map(one), weight_dtype=comp_dtype)
        # a routed component served off the card reads its experts over the host link at every use
        topo = (getattr(solver, "_expert_topology", None) or {}).get(comp.name)
        if topo is not None and getattr(topo, "layers", None):
            held = (held_blocks or {}).get(comp.name) or set()
            left = [l for l in topo.layers if l.block not in held]
            per_token = sum(int(l.top_k) * int(l.expert_bytes) for l in left)
            if comp.name in (store_cache_mb or {}) and left:
                # the home cache's misses, at the routing's measured reuse (`expert_topology.routing_reuse`): the
                # experts a token routes cross the host link only when the cache does not hold them
                from neurobrix.pytorch.prism.expert_topology import hit_rate, routing_reuse
                curve = routing_reuse(getattr(container, "cache_path", None), comp.name)
                if not curve:
                    msg = f"not estimated: {comp.name}'s expert cache misses need the routing's reuse curve (components/{comp.name}/profile.json routing_reuse), which the artifact does not state"
                    return works, runs, prompt, {name: msg for _s, name, _a, _d in ranked}
                slot_mb = left[0].expert_bytes / 2 ** 20 * getattr(solver, "_expert_mult", {}).get(comp.name, 1.0)
                per_token = int(per_token * (1.0 - hit_rate(curve, float(store_cache_mb[comp.name]) / slot_mb / len(left))))
            w.expert_bytes_per_use = per_token
            if comp.name in prompt:
                plen = int(getattr(input_config, "seq_len", 0) or 0)
                prompt[comp.name].expert_bytes_per_use = min(int(topo.routed_bytes), plen * per_token) if plen else int(topo.routed_bytes)
        works[comp.name], runs[comp.name] = w, n
    return works, runs, prompt, None
