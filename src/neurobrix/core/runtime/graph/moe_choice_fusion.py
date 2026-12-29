"""Choice-score MoE routing parser and grouped_mm stacked-expert fusion pass.

Extracted from ``moe_fusion.py`` to keep choice-score routing (sigmoid/softmax, optional
choice bias, optional group mask, gather, renorm, scale) and ``aten::_grouped_mm`` stacked
expert fusion cohesive and modular.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, NamedTuple, Optional, Set

from ..op_arguments import adds_unscaled, op_argument, optional_argument

_log = logging.getLogger(__name__)

_SCORE_VIEW = frozenset({"aten::view", "aten::reshape", "aten::_unsafe_view", "aten::clone", "aten::_to_copy"})
RESHAPE_OPS = frozenset({"aten::view", "aten::reshape", "aten::_unsafe_view", "aten::contiguous", "aten::clone"})
_VIEW_LIKE = RESHAPE_OPS | frozenset({"aten::unsqueeze", "aten::squeeze", "aten::expand", "aten::slice", "aten::select"})
_GROUP_STOP = frozenset({"aten::mm", "aten::addmm", "aten::bmm", "aten::_grouped_mm", "aten::linear", "aten::embedding"})
SUPPORTED_MOE_ACTIVATIONS = frozenset({"silu", "gelu", "gelu_tanh"})
SUPPORTED_MOE_ACT_OPS = frozenset({"aten::silu", "aten::gelu"})


def read_moe_activation(attrs: Dict[str, Any], op_uid: str = "") -> str:
    """Read and validate the required `activation` attribute of a `custom::moe_fused` op (no silent default)."""
    if "activation" not in attrs or not attrs["activation"]:
        raise ValueError(f"ZERO FALLBACK: custom::moe_fused {op_uid} is missing required attribute 'activation'")
    act = attrs["activation"]
    if act not in SUPPORTED_MOE_ACTIVATIONS:
        raise ValueError(f"ZERO FALLBACK: unsupported MoE activation {act!r}")
    return act


def parse_moe_activation_op(op: Dict[str, Any], declined_cls):
    """Map an expert gate activation op (`aten::silu` or `aten::gelu`) to its canonical name or `declined_cls`."""
    ot = op.get("op_type")
    if ot == "aten::silu":
        return "silu"
    if ot == "aten::gelu":
        approx = optional_argument(op.get("attributes") or {}, "approximate", 1)
        if approx in (None, "none"):
            return "gelu"
        if approx == "tanh":
            return "gelu_tanh"
        return declined_cls(f"unsupported aten::gelu approximate={approx!r}")
    return declined_cls(f"unsupported MoE gate activation op {ot!r}")


def layer_activation_from_ops(ops: Dict[str, Any], moe_op_uids: Set[str], topk_uid: str, declined_cls) -> str:
    """Read the unique expert activation (`silu`/`gelu`/`gelu_tanh`) from a per-expert MoE subgraph."""
    acts = set()
    for uid in moe_op_uids:
        op = ops.get(uid) or {}
        if op.get("op_type") in SUPPORTED_MOE_ACT_OPS:
            act = parse_moe_activation_op(op, declined_cls)
            if isinstance(act, declined_cls):
                raise ValueError(f"ZERO FALLBACK: [MoE Fusion] {topk_uid}: {act.reason}")
            acts.add(act)
    if len(acts) != 1:
        raise ValueError(f"ZERO FALLBACK: [MoE Fusion] {topk_uid}: expected 1 MoE activation, found {sorted(acts)}")
    return next(iter(acts))


class ChoiceRoutingPlan(NamedTuple):
    """Parsed choice-score routing cluster read from the graph (zero hardcode)."""
    logits_tid: str
    score_func: str
    choice_bias_tid: Optional[str]
    n_group: int
    topk_group: int
    group_topk_k: int
    mask_fill_value: float
    top_k: int
    num_experts: int
    norm_topk_prob: bool
    norm_eps: float
    routed_scaling_factor: float
    indices_tid: str
    weights_tid: str
    routing_ops: Set[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score_func": self.score_func,
            "choice_bias_tid": self.choice_bias_tid,
            "n_group": self.n_group,
            "topk_group": self.topk_group,
            "group_topk_k": self.group_topk_k,
            "mask_fill_value": self.mask_fill_value,
            "norm_eps": self.norm_eps,
            "routed_scaling_factor": self.routed_scaling_factor,
        }


def tensor_shape(tensors: Dict[str, Any], tid: Optional[str]) -> Optional[List[int]]:
    """Return tensor shape list or None."""
    if not tid:
        return None
    sh = (tensors.get(tid) or {}).get("shape")
    return list(sh) if sh is not None else None


def same_shape(tensors: Dict[str, Any], a: Optional[str], b: Optional[str]) -> bool:
    """Return True if tensors ``a`` and ``b`` have identical non-empty shapes."""
    sa, sb = tensor_shape(tensors, a), tensor_shape(tensors, b)
    return bool(sa and sb and sa == sb)


def op_input_tids(op: Dict[str, Any]) -> List[str]:
    """Collect all input tensor IDs from ``op`` attributes.args (including tensor_tuple) and input_tensor_ids."""
    out: List[str] = []
    raw = (op.get("attributes") or {}).get("args")
    if isinstance(raw, list):
        items = [sub for a in raw for sub in (a if isinstance(a, list) else (a,))]
        for x in items:
            if not isinstance(x, dict):
                continue
            kind = x.get("type")
            if kind in ("tensor", "tensor_ref") and x.get("tensor_id"):
                out.append(x["tensor_id"])
            elif kind == "tensor_tuple":
                out.extend(t for t in (x.get("tensor_ids") or []) if t)
    for tid in op.get("input_tensor_ids") or []:
        if tid and tid not in out:
            out.append(tid)
    return out


def first_input_tid(op: Dict[str, Any]) -> Optional[str]:
    """Return first input tensor ID of ``op``."""
    ins = op_input_tids(op)
    return ins[0] if ins else None


def _sargs(op: Dict[str, Any]) -> List[Any]:
    """Return scalar (non-tensor) positional arguments of ``op``."""
    out: List[Any] = []
    for a in (op.get("attributes") or {}).get("args", []):
        if isinstance(a, dict) and a.get("type") in ("tensor", "tensor_ref"):
            continue
        if isinstance(a, dict) and "value" in a:
            out.append(a["value"])
        elif not isinstance(a, dict):
            out.append(a)
    return out


def topk_k(op: Dict[str, Any]) -> Optional[int]:
    """Extract integer k from an ``aten::topk`` op."""
    k = op_argument(op.get("attributes") or {}, "k", 1, op="aten::topk", when_none=None)
    return k if isinstance(k, int) else None


def _topk_largest(op: Dict[str, Any]) -> bool:
    """Return True unless ``aten::topk`` explicitly specifies ``largest=False``."""
    return bool(op_argument(op.get("attributes") or {}, "largest", 3, op="aten::topk", when_none=True))


def _is_param_tid(tensors: Dict[str, Any], tid: Optional[str]) -> bool:
    """Return True if ``tid`` refers to a graph parameter tensor."""
    if not tid:
        return False
    meta = tensors.get(tid) or {}
    return bool(tid.startswith("param::") or meta.get("is_parameter"))


def _walk_choice_score_chain(ops, tensors, producer_map, topk_in: str, E: int, routing_ops: Set[str], declined_cls):
    """Walk backward from ``topk_in`` through views, optional masked_fill, optional choice_bias add, and score op."""
    chain: Set[str] = {topk_in}
    bias_tid: Optional[str] = None
    mask_tid: Optional[str] = None
    mask_fill_uid: Optional[str] = None
    mask_fill_value: float = 0.0
    tid = topk_in
    while True:
        pu = producer_map.get(tid)
        p = ops.get(pu) or {}
        t, ins = p.get("op_type"), op_input_tids(p)
        if t in _SCORE_VIEW and ins:
            routing_ops.add(pu)
            tid = ins[0]
        elif t in ("aten::masked_fill", "aten::masked_fill_") and len(ins) >= 2 and mask_tid is None:
            sa = _sargs(p)
            if not sa or not isinstance(sa[0], (int, float)):
                return declined_cls(f"masked_fill {pu} has no scalar fill value")
            mask_fill_value, mask_fill_uid, mask_tid, tid = float(sa[0]), pu, ins[1], ins[0]
            routing_ops.add(pu)
        elif t == "aten::add" and len(ins) == 2 and bias_tid is None and any(tensor_shape(tensors, b) == [E] for b in ins):
            if not adds_unscaled(p):
                return declined_cls(f"the choice bias add {pu} scales its second operand")
            bias_tid = next(b for b in ins if tensor_shape(tensors, b) == [E])
            tid = next((a for a in ins if a != bias_tid), ins[0])
            routing_ops.add(pu)
        else:
            break
        chain.add(tid)

    score_uid = producer_map.get(tid)
    score_op = ops.get(score_uid) or {}
    st = score_op.get("op_type")
    if st == "aten::sigmoid":
        score_func = "sigmoid"
    elif st == "aten::_softmax":
        sm_args = _sargs(score_op)
        if not sm_args or sm_args[0] not in (-1, 1):
            return declined_cls(f"the choice softmax is not over the expert axis ({sm_args})")
        score_func = "softmax"
    else:
        return declined_cls(f"unsupported choice score function {st!r}")
    logits_tid = first_input_tid(score_op)
    if logits_tid is None or not same_shape(tensors, logits_tid, tid):
        return declined_cls("the choice score op input does not match the [tokens, experts] shape")
    routing_ops.add(score_uid)
    return (logits_tid, tid, score_func, bias_tid, mask_tid, mask_fill_uid, mask_fill_value, chain)


def _collect_group_mask_ops(ops, producer_map, mask_tid: str, chain: Set[str], declined_cls):
    """Collect the group-mask subgraph feeding ``mask_tid`` up to ``chain``."""
    group_ops: Set[str] = set()
    seen_t: Set[str] = set(chain)
    todo = [mask_tid]
    while todo:
        m = todo.pop()
        if m in seen_t:
            continue
        seen_t.add(m)
        gu = producer_map.get(m)
        g = ops.get(gu) or {}
        if not g:
            return declined_cls(f"group mask tensor {m} has no producer op")
        if g.get("op_type") in _GROUP_STOP:
            return declined_cls(f"group mask walks past {g.get('op_type')!r} at {gu}")
        group_ops.add(gu)
        todo.extend(op_input_tids(g))
    return group_ops


def _parse_group_mask_subgraph(ops, tensors, consumer_map, producer_map, mask_tid: str, mask_fill_uid: str, chain: Set[str], E: int, declined_cls):
    """Validate optional group-mask subgraph and return ``(n_group, topk_group, group_topk_k, group_ops)``."""
    group_ops = _collect_group_mask_ops(ops, producer_map, mask_tid, chain, declined_cls)
    if isinstance(group_ops, declined_cls):
        return group_ops
    if not any(ops[u].get("op_type") in ("aten::bitwise_not", "aten::logical_not") for u in group_ops):
        return declined_cls("group mask has no bitwise_not/logical_not inversion before masked_fill")

    per_group_topk, select_group_topk = None, None
    for u in (u for u in group_ops if ops[u].get("op_type") == "aten::topk"):
        gsh = tensor_shape(tensors, first_input_tid(ops[u]))
        if gsh and len(gsh) == 3:
            per_group_topk = u
        elif gsh and len(gsh) == 2:
            select_group_topk = u
        else:
            return declined_cls(f"unexpected group top-k shape {gsh} at {u}")

    if select_group_topk is None or not _topk_largest(ops[select_group_topk]):
        return declined_cls("group mask has no valid 2D group-selection top-k")
    n_group = int(tensor_shape(tensors, first_input_tid(ops[select_group_topk]))[1])
    topk_group = topk_k(ops[select_group_topk])
    if topk_group is None or topk_group < 1 or topk_group > n_group or n_group < 1 or E % n_group != 0:
        return declined_cls(f"invalid group parameters n_group={n_group}, topk_group={topk_group}, E={E}")

    group_topk_k = _parse_per_group_reducer(ops, tensors, group_ops, per_group_topk, n_group, E, declined_cls)
    if isinstance(group_topk_k, declined_cls):
        return group_topk_k

    allowed = group_ops | {mask_fill_uid}
    for u in group_ops:
        for ot in ops[u].get("output_tensor_ids", []):
            esc = [c for c in consumer_map.get(ot, []) if c not in allowed]
            if esc:
                return declined_cls(f"group mask tensor {ot} escapes to {esc[0]}")
    return n_group, topk_group, group_topk_k, group_ops


def _parse_per_group_reducer(ops, tensors, group_ops: Set[str], per_group_topk: Optional[str], n_group: int, E: int, declined_cls):
    """Extract ``group_topk_k`` from either a 3D per-group top-k or an amax/max reducer."""
    if per_group_topk is not None:
        if not _topk_largest(ops[per_group_topk]):
            return declined_cls("per-group top-k has largest=False")
        pg_sh = tensor_shape(tensors, first_input_tid(ops[per_group_topk]))
        if int(pg_sh[1]) != n_group or int(pg_sh[2]) != E // n_group:
            return declined_cls(f"per-group top-k shape {pg_sh} disagrees with n_group={n_group}, E={E}")
        gtk = topk_k(ops[per_group_topk])
        if gtk is None or gtk < 1 or gtk > E // n_group:
            return declined_cls(f"invalid group_topk_k={gtk}")
        return gtk
    amax_ops = [u for u in group_ops if ops[u].get("op_type") in ("aten::amax", "aten::max")]
    if len(amax_ops) != 1:
        return declined_cls("group mask has neither a 3D per-group top-k nor an amax/max")
    ash = tensor_shape(tensors, first_input_tid(ops[amax_ops[0]]))
    if not ash or len(ash) != 3 or int(ash[1]) != n_group or int(ash[2]) != E // n_group:
        return declined_cls(f"group amax shape {ash} disagrees with n_group={n_group}, E={E}")
    return 1


def _parse_gather_and_post_weights(
    ops, tensors, consumer_map, scores_tid: str, indices_tid: str, routing_ops: Set[str], declined_cls
):
    """Parse ``gather(scores, 1, indices) -> [renorm] -> [scale] -> [cast]`` and return ``(w_tid, renorm, norm_eps, scale)``."""
    gathers = [u for u in consumer_map.get(scores_tid, []) if ops.get(u, {}).get("op_type") == "aten::gather"]
    if len(gathers) != 1:
        return declined_cls(f"expected 1 aten::gather on unbiased scores {scores_tid}, found {len(gathers)}")
    gu = gathers[0]
    g_ins, g_sa = op_input_tids(ops[gu]), _sargs(ops[gu])
    g_dim = ops[gu].get("attributes", {}).get("dim", g_sa[0] if g_sa else None)
    if len(g_ins) < 2 or g_ins[0] != scores_tid or g_ins[1] != indices_tid or g_dim not in (1, -1):
        return declined_cls(f"gather {gu} does not gather unbiased scores at topk indices along dim=1")
    routing_ops.add(gu)
    w_tid = ops[gu]["output_tensor_ids"][0]

    renorm, norm_eps = False, 0.0
    wcs = consumer_map.get(w_tid, [])
    if sorted(ops.get(u, {}).get("op_type", "") for u in wcs) == ["aten::div", "aten::sum"]:
        res = _parse_renorm_pair(ops, consumer_map, w_tid, wcs, routing_ops, declined_cls, tensors)
        if isinstance(res, declined_cls):
            return res
        w_tid, norm_eps = res
        renorm = True

    scale = 1.0
    wcs = consumer_map.get(w_tid, [])
    if len(wcs) == 1 and ops.get(wcs[0], {}).get("op_type") == "aten::mul":
        mu = wcs[0]
        m_sa = _sargs(ops[mu])
        if op_input_tids(ops[mu]) == [w_tid] and len(m_sa) == 1 and isinstance(m_sa[0], (int, float)):
            scale = float(m_sa[0])
            routing_ops.add(mu)
            w_tid = ops[mu]["output_tensor_ids"][0]

    wcs = consumer_map.get(w_tid, [])
    if len(wcs) == 1 and ops.get(wcs[0], {}).get("op_type") == "aten::_to_copy":
        routing_ops.add(wcs[0])
        w_tid = ops[wcs[0]]["output_tensor_ids"][0]
    return w_tid, renorm, norm_eps, scale


def _is_expert_axis(dim: Any, w_sh: Optional[List[int]]) -> bool:
    """Whether ``dim`` names the last axis (the experts) of router weights of shape ``w_sh``.

    A weight tensor below rank 2 has no expert axis; one of unknown shape is read as ``[tokens, experts]``."""
    if w_sh is not None and len(w_sh) < 2:
        return False
    last = len(w_sh) - 1 if w_sh is not None else 1
    return isinstance(dim, int) and not isinstance(dim, bool) and dim in (-1, last)


def _parse_renorm_pair(
    ops, consumer_map, w_tid: str, wcs: List[str], routing_ops: Set[str], declined_cls, tensors=None
):
    """Parse ``w / (sum(w, dim=-1, keepdim=True) [+ eps])`` and return ``(new_w_tid, norm_eps)``.

    The sum must run over the expert axis of ``w``, read from its shape in ``tensors``."""
    sum_uid = next(u for u in wcs if ops[u]["op_type"] == "aten::sum")
    div_uid = next(u for u in wcs if ops[u]["op_type"] == "aten::div")
    sattrs = ops[sum_uid].get("attributes", {})
    dims = optional_argument(sattrs, "dim", 1)
    keep = bool(optional_argument(sattrs, "keepdim", 2))
    dim = dims[0] if isinstance(dims, list) and len(dims) == 1 else dims
    w_sh = tensor_shape(tensors or {}, w_tid)
    if not _is_expert_axis(dim, w_sh) or keep is not True:
        return declined_cls(f"gathered weights summed over {dims} keepdim={keep} (shape={w_sh}), not renormalised")
    sum_out = ops[sum_uid]["output_tensor_ids"][0]
    sum_cs = consumer_map.get(sum_out, [])
    norm_eps = 0.0
    if sum_cs == [div_uid]:
        denom_tid = sum_out
        routing_ops |= {sum_uid, div_uid}
    elif len(sum_cs) == 1 and ops.get(sum_cs[0], {}).get("op_type") == "aten::add":
        eps_uid = sum_cs[0]
        eps_sa = _sargs(ops[eps_uid])
        if op_input_tids(ops[eps_uid]) != [sum_out] or not eps_sa or not isinstance(eps_sa[0], (int, float)) or not adds_unscaled(ops[eps_uid]):
            return declined_cls(f"renorm denominator add {eps_uid} is not sum + scalar_eps")
        denom_tid = ops[eps_uid]["output_tensor_ids"][0]
        if consumer_map.get(denom_tid, []) != [div_uid]:
            return declined_cls(f"renorm denominator {denom_tid} does not feed only {div_uid}")
        norm_eps = float(eps_sa[0])
        routing_ops |= {sum_uid, eps_uid, div_uid}
    else:
        return declined_cls(f"renorm sum {sum_out} feeds unexpected ops {sum_cs}")
    if op_input_tids(ops[div_uid])[:2] != [w_tid, denom_tid]:
        return declined_cls(f"renorm div {div_uid} inputs do not match (weights, denom)")
    return ops[div_uid]["output_tensor_ids"][0], norm_eps


def parse_choice_routing(ops, tensors, consumer_map, producer_map, topk_uid: str, declined_cls):
    """Parse a choice-score routing cluster around ``topk_uid`` into a ``ChoiceRoutingPlan`` or ``declined_cls``."""
    topk = ops[topk_uid]
    k = topk_k(topk)
    if k is None or k <= 1:
        return declined_cls("the choice top-k selects at most one expert")
    topk_in = first_input_tid(topk)
    tsh = tensor_shape(tensors, topk_in)
    if not tsh or len(tsh) != 2:
        return declined_cls(f"the choice top-k input is not a rank-2 [tokens, experts] tensor ({tsh})")
    E = int(tsh[1])
    tk_args = _sargs(topk)
    if (len(tk_args) > 1 and tk_args[1] not in (-1, 1)) or not _topk_largest(topk):
        return declined_cls("the choice top-k does not select largest scores over the expert axis")
    outs = topk.get("output_tensor_ids", [])
    if len(outs) < 2 or consumer_map.get(outs[0]):
        return declined_cls("the choice top-k has invalid (values, indices) outputs")
    indices_tid = outs[1]

    routing_ops: Set[str] = {topk_uid}
    sc = _walk_choice_score_chain(ops, tensors, producer_map, topk_in, E, routing_ops, declined_cls)
    if isinstance(sc, declined_cls):
        return sc
    logits_tid, scores_tid, score_func, bias_tid, mask_tid, mask_fill_uid, mask_fill_value, chain = sc

    n_group, topk_group, group_topk_k = 1, 1, 1
    if mask_tid is not None:
        gm = _parse_group_mask_subgraph(ops, tensors, consumer_map, producer_map, mask_tid, mask_fill_uid, chain, E, declined_cls)
        if isinstance(gm, declined_cls):
            return gm
        n_group, topk_group, group_topk_k, group_ops = gm
        routing_ops.update(group_ops)

    gw = _parse_gather_and_post_weights(ops, tensors, consumer_map, scores_tid, indices_tid, routing_ops, declined_cls)
    if isinstance(gw, declined_cls):
        return gw
    w_tid, renorm, norm_eps, scale = gw

    for u in routing_ops:
        for ot in ops[u].get("output_tensor_ids", []):
            if ot not in (indices_tid, w_tid):
                esc = [c for c in consumer_map.get(ot, []) if c not in routing_ops]
                if esc:
                    return declined_cls(f"choice routing tensor {ot} escapes to {esc[0]}")

    return ChoiceRoutingPlan(
        logits_tid=logits_tid, score_func=score_func, choice_bias_tid=bias_tid,
        n_group=n_group, topk_group=topk_group, group_topk_k=group_topk_k,
        mask_fill_value=mask_fill_value, top_k=k, num_experts=E,
        norm_topk_prob=renorm, norm_eps=norm_eps, routed_scaling_factor=scale,
        indices_tid=indices_tid, weights_tid=w_tid, routing_ops=routing_ops,
    )


def only_consumer_uid(consumer_map, tid: str) -> Optional[str]:
    cs = consumer_map.get(tid, [])
    return cs[0] if len(cs) == 1 else None


def _parse_inv_perm(ops, consumer_map, producer_map, perm_tid: str, interior: Set[str], declined_cls):
    """Resolve inverse permutation from either ``aten::sort(perm)`` or ``empty_like(perm) + arange + index_put``."""
    s1 = [c for c in consumer_map.get(perm_tid, []) if ops.get(c, {}).get("op_type") == "aten::sort"]
    if len(s1) == 1 and len(ops[s1[0]].get("output_tensor_ids", [])) >= 2:
        interior.add(s1[0])
        return ops[s1[0]]["output_tensor_ids"][1]
    ips = [c for c in consumer_map.get(perm_tid, []) if ops.get(c, {}).get("op_type") == "aten::index_put"]
    if len(ips) != 1:
        return declined_cls(f"expected inverse aten::sort or empty_like+arange+index_put on perm {perm_tid}")
    ip_uid = ips[0]
    ip_op = ops[ip_uid]
    ip_attrs = ip_op.get("attributes") or {}
    acc = (ip_attrs.get("kwargs") or {}).get("accumulate", ip_attrs.get("accumulate"))
    if acc:
        return declined_cls(f"inverse permutation index_put {ip_uid} uses accumulate=True")
    ip_ins = op_input_tids(ip_op)
    if len(ip_ins) < 3 or ip_ins[1] != perm_tid:
        return declined_cls(f"inverse permutation index_put {ip_uid} does not index empty_like by perm {perm_tid}")
    buf_tid, vals_tid = ip_ins[0], ip_ins[2]
    buf_uid = producer_map.get(buf_tid)
    if (
        ops.get(buf_uid, {}).get("op_type") != "aten::empty_like"
        or first_input_tid(ops[buf_uid]) != perm_tid
        or consumer_map.get(buf_tid, []) != [ip_uid]
    ):
        return declined_cls(f"inverse permutation buffer {buf_tid} is not empty_like(perm)")
    v_uid = producer_map.get(vals_tid)
    extra_v: Set[str] = set()
    if ops.get(v_uid, {}).get("op_type") == "aten::_to_copy" and consumer_map.get(vals_tid, []) == [ip_uid]:
        extra_v.add(v_uid)
        vals_tid = first_input_tid(ops[v_uid])
        v_uid = producer_map.get(vals_tid)
    if ops.get(v_uid, {}).get("op_type") != "aten::arange":
        return declined_cls(f"inverse permutation values {vals_tid} are not produced by aten::arange")
    v_cs = consumer_map.get(vals_tid, [])
    if v_cs != ([next(iter(extra_v))] if extra_v else [ip_uid]):
        return declined_cls(f"inverse permutation arange {vals_tid} escapes to unexpected consumers {v_cs}")
    interior |= {buf_uid, v_uid, ip_uid} | extra_v
    return ip_op["output_tensor_ids"][0]


def _verify_indices_bounded_by_topk(ops, tensors, producer_map, indices_tid: str, E: int, declined_cls):
    """Verify ``indices_tid`` is the indices output of an ``aten::topk`` over expert axis of size ``E``."""
    tk_uid = producer_map.get(indices_tid)
    tk_op = ops.get(tk_uid) or {}
    outs = tk_op.get("output_tensor_ids", [])
    if tk_op.get("op_type") != "aten::topk" or len(outs) < 2 or outs[1] != indices_tid:
        return declined_cls(
            f"sentinel mask on expert_ids >= {E} cannot be removed: {indices_tid} is not aten::topk indices"
        )
    score_tid = first_input_tid(tk_op)
    sh = tensor_shape(tensors, score_tid)
    tk_sa = _sargs(tk_op)
    dim = optional_argument(tk_op.get("attributes") or {}, "dim", 2)
    if dim is None and len(tk_sa) > 1:
        dim = tk_sa[1]
    if not sh or len(sh) < 2 or int(sh[-1]) != E or (dim is not None and dim not in (-1, len(sh) - 1)):
        return declined_cls(
            f"sentinel mask on expert_ids >= {E} cannot be removed: topk score shape {sh} (dim={dim}) does not bound ids to [0, {E})"
        )
    return None


def _parse_sorted_id_consumers(ops, tensors, consumer_map, producer_map, cur: str, indices_tid: str, E: int, interior: Set[str], declined_cls):
    """Classify consumers of sorted expert ids into the histogram path and optional EP sentinel guards."""
    hist_cs: List[str] = []
    sentinel_mask_tid: Optional[str] = None
    for cu in consumer_map.get(cur, []):
        ot = ops.get(cu, {}).get("op_type")
        if ot in ("aten::_to_copy", "aten::histc", "aten::bincount"):
            hist_cs.append(cu)
        elif ot == "aten::ge":
            ge_sa = _sargs(ops[cu])
            ge_val = (ops[cu].get("attributes") or {}).get("other", ge_sa[0] if ge_sa else None)
            if ge_val != E or sentinel_mask_tid is not None:
                return declined_cls(f"unexpected aten::ge consumer {cu} (other={ge_val}, E={E}) on sorted expert ids")
            unsq_uid = only_consumer_uid(consumer_map, ops[cu]["output_tensor_ids"][0])
            if unsq_uid is None or ops.get(unsq_uid, {}).get("op_type") != "aten::unsqueeze":
                return declined_cls(f"sentinel mask aten::ge {cu} does not feed a single aten::unsqueeze")
            u_sa = _sargs(ops[unsq_uid])
            u_dim = (ops[unsq_uid].get("attributes") or {}).get("dim", u_sa[0] if u_sa else None)
            if u_dim not in (-1, 1):
                return declined_cls(f"sentinel mask aten::unsqueeze {unsq_uid} has dim={u_dim}, expected -1")
            interior |= {cu, unsq_uid}
            sentinel_mask_tid = ops[unsq_uid]["output_tensor_ids"][0]
        elif ot == "aten::clamp":
            c_attrs = ops[cu].get("attributes") or {}
            c_sa = _sargs(ops[cu])
            c_max = (c_attrs.get("kwargs") or {}).get("max", c_attrs.get("max", c_sa[-1] if c_sa else None))
            if c_max != E - 1:
                return declined_cls(f"unexpected aten::clamp {cu} max={c_max} (expected {E - 1}) on sorted expert ids")
            c_out = ops[cu]["output_tensor_ids"][0]
            if any(cc not in interior for cc in consumer_map.get(c_out, [])):
                return declined_cls(f"sentinel aten::clamp output {c_out} escapes grouped_mm interior")
            interior.add(cu)
        else:
            return declined_cls(f"unexpected consumer {ot!r} ({cu}) of sorted expert ids {cur}")
    if sentinel_mask_tid is not None:
        sec_err = _verify_indices_bounded_by_topk(ops, tensors, producer_map, indices_tid, E, declined_cls)
        if sec_err is not None:
            return sec_err
    if len(hist_cs) != 1:
        return declined_cls(f"expected 1 histogram path on sorted expert ids {cur}, found {hist_cs}")
    return hist_cs[0], sentinel_mask_tid


def _parse_sorted_offsets(ops, tensors, consumer_map, producer_map, indices_tid: str, E: int, interior: Set[str], declined_cls):
    """Walk ``indices_tid -> view -> sort -> inv_perm``, optional EP sentinel guard, and ``histc/bincount -> cumsum``."""
    idx_cs = [c for c in consumer_map.get(indices_tid, []) if c not in interior and ops.get(c, {}).get("op_type") in RESHAPE_OPS]
    if len(idx_cs) != 1:
        return declined_cls(f"top-k indices {indices_tid} do not feed a single reshape into sorted dispatch")
    interior.add(idx_cs[0])
    flat_idx_tid = ops[idx_cs[0]]["output_tensor_ids"][0]

    s0 = [c for c in consumer_map.get(flat_idx_tid, []) if ops.get(c, {}).get("op_type") == "aten::sort"]
    if len(s0) != 1 or len(ops[s0[0]].get("output_tensor_ids", [])) < 2:
        return declined_cls(f"expected 1 aten::sort on flattened indices {flat_idx_tid}")
    interior.add(s0[0])
    sort0_outs = ops[s0[0]]["output_tensor_ids"]
    perm_tid = sort0_outs[1]

    inv_perm_tid = _parse_inv_perm(ops, consumer_map, producer_map, perm_tid, interior, declined_cls)
    if isinstance(inv_perm_tid, declined_cls):
        return inv_perm_tid

    offs_f = [c for c in consumer_map.get(perm_tid, []) if ops.get(c, {}).get("op_type") == "aten::index" and flat_idx_tid in op_input_tids(ops[c])]
    if len(offs_f) == 1:
        interior.add(offs_f[0])
        cur = ops[offs_f[0]]["output_tensor_ids"][0]
    elif consumer_map.get(sort0_outs[0]):
        cur = sort0_outs[0]
    else:
        return declined_cls("sorted expert ids do not feed histogram/bincount")

    parsed_cs = _parse_sorted_id_consumers(ops, tensors, consumer_map, producer_map, cur, indices_tid, E, interior, declined_cls)
    if isinstance(parsed_cs, declined_cls):
        return parsed_cs
    cu, sentinel_mask_tid = parsed_cs
    if ops.get(cu, {}).get("op_type") == "aten::_to_copy":
        interior.add(cu)
        cur = ops[cu]["output_tensor_ids"][0]
        cu = only_consumer_uid(consumer_map, cur)
    if cu is None or ops.get(cu, {}).get("op_type") not in ("aten::histc", "aten::bincount"):
        return declined_cls("expected aten::histc or aten::bincount for expert counts")
    interior.add(cu)
    cu = only_consumer_uid(consumer_map, ops[cu]["output_tensor_ids"][0])
    if cu is None or ops.get(cu, {}).get("op_type") != "aten::cumsum":
        return declined_cls("expected aten::cumsum for grouped_mm offsets")
    interior.add(cu)
    return perm_tid, inv_perm_tid, ops[cu]["output_tensor_ids"][0], sentinel_mask_tid


def _resolve_gmm_slabs(ops, tensors, producer_map, gmm0_uid: str, gmm1_uid: str, E: int, interior: Set[str], declined_cls):
    """Resolve stacked 3D parameter slabs and dimensions ``(H, F, in_axis, out_in_axis)`` for ``gmm0`` and ``gmm1``."""
    g0_ins, g1_ins = op_input_tids(ops[gmm0_uid]), op_input_tids(ops[gmm1_uid])
    if len(g0_ins) < 3 or len(g1_ins) < 3:
        return declined_cls("aten::_grouped_mm lacks (input, weight, offsets) inputs")
    w_in, w_in_t = _resolve_one_slab(ops, tensors, producer_map, g0_ins[1], E, interior)
    w_out, w_out_t = _resolve_one_slab(ops, tensors, producer_map, g1_ins[1], E, interior)
    if w_in is None or w_out is None or w_in == w_out:
        return declined_cls("grouped_mm weights do not resolve to two distinct 3D [E, ., .] parameter slabs")
    if not tensors.get(w_in, {}).get("dtype"):
        return declined_cls(f"input slab {w_in} carries no dtype in the graph")
    in_sh, out_sh = tensor_shape(tensors, w_in), tensor_shape(tensors, w_out)
    in_axis, out_in_axis = (1 if w_in_t else 0), (1 if w_out_t else 0)
    H, two_F = int(in_sh[2] if w_in_t else in_sh[1]), int(in_sh[1] if w_in_t else in_sh[2])
    F, H_out = int(out_sh[2] if w_out_t else out_sh[1]), int(out_sh[1] if w_out_t else out_sh[2])
    if two_F != 2 * F or H_out != H:
        return declined_cls(f"stacked slab shapes {in_sh} (t={w_in_t}) and {out_sh} (t={w_out_t}) do not match H={H}, 2F={2 * F}")
    return g0_ins[0], g1_ins[0], w_in, w_out, H, F, in_axis, out_in_axis


def _resolve_one_slab(ops, tensors, producer_map, w_arg_tid: str, E: int, interior: Set[str]):
    """Resolve an optional ``transpose(-2, -1)`` around a 3D ``[E, ., .]`` parameter tensor."""
    pu = producer_map.get(w_arg_tid)
    p = ops.get(pu) or {}
    transposed, w_tid = False, w_arg_tid
    if p.get("op_type") == "aten::transpose":
        sa = _sargs(p)
        d0 = p.get("attributes", {}).get("dim0", sa[0] if len(sa) > 0 else None)
        d1 = p.get("attributes", {}).get("dim1", sa[1] if len(sa) > 1 else None)
        if {d0, d1} not in ({-2, -1}, {1, 2}):
            return None, None
        interior.add(pu)
        w_tid, transposed = first_input_tid(p), True
    wsh = tensor_shape(tensors, w_tid) if _is_param_tid(tensors, w_tid) else None
    if not wsh or len(wsh) != 3 or int(wsh[0]) != E:
        return None, None
    return w_tid, transposed


def _is_zero_masked_fill(op: Dict[str, Any], mask_tid: str) -> bool:
    """Return True if ``op`` is ``aten::masked_fill(x, mask_tid, 0.0)``."""
    if op.get("op_type") != "aten::masked_fill":
        return False
    ins = op_input_tids(op)
    if len(ins) < 2 or ins[1] != mask_tid:
        return False
    attrs = op.get("attributes") or {}
    kw = attrs.get("kwargs") or {}
    sa = _sargs(op)
    val = kw.get("value", attrs.get("value", sa[0] if sa else None))
    return isinstance(val, (int, float)) and float(val) == 0.0


def _walk_sorted_hidden_to_2d(
    ops, producer_map, sorted_hidden_tid: str, perm_tid: str, k: int,
    sentinel_mask_tid: Optional[str], interior: Set[str], declined_cls,
):
    """Walk ``sorted_hidden_tid`` backward through optional masked_fill and perm index (double or ``perm // k``) to ``hidden_2d_tid``."""
    cur = sorted_hidden_tid
    pu = producer_map.get(cur)
    if sentinel_mask_tid is not None and pu is not None and _is_zero_masked_fill(ops.get(pu) or {}, sentinel_mask_tid):
        interior.add(pu)
        cur = first_input_tid(ops[pu])

    sh_uid = producer_map.get(cur)
    if ops.get(sh_uid, {}).get("op_type") != "aten::index":
        return declined_cls(f"gmm0 input {cur} is not produced by aten::index")
    sh_ins = op_input_tids(ops[sh_uid])
    if len(sh_ins) < 2:
        return declined_cls(f"gmm0 input index {sh_uid} lacks (hidden, index)")

    if sh_ins[1] != perm_tid:
        # transformers 5.8.1 single-index form: hidden_2d[perm // k]
        div_uid = producer_map.get(sh_ins[1])
        div_op = ops.get(div_uid) or {}
        dt = div_op.get("op_type")
        div_sa = _sargs(div_op)
        div_attrs = div_op.get("attributes") or {}
        div_kw = div_attrs.get("kwargs") or {}
        rm = div_kw.get("rounding_mode", div_attrs.get("rounding_mode"))
        is_floor = (dt == "aten::floor_divide") or (dt == "aten::div" and rm == "floor")
        if not is_floor or op_input_tids(div_op) != [perm_tid] or not div_sa or div_sa[0] != k:
            return declined_cls(
                f"gmm0 input index {sh_uid} is neither permuted by perm {perm_tid} nor indexed by floor_divide(perm, k={k})"
            )
        interior |= {sh_uid, div_uid}
        return sh_ins[0]

    interior.add(sh_uid)
    exp_hid_uid = producer_map.get(sh_ins[0])
    if ops.get(exp_hid_uid, {}).get("op_type") != "aten::index":
        return declined_cls(f"expanded hidden {sh_ins[0]} is not produced by aten::index")
    eh_ins = op_input_tids(ops[exp_hid_uid])
    if len(eh_ins) < 2:
        return declined_cls(f"expanded hidden index {exp_hid_uid} lacks (hidden, token_ids)")
    interior.add(exp_hid_uid)
    tok_ops = _VIEW_LIKE | {"aten::arange", "aten::clone", "aten::_to_copy", "aten::repeat_interleave", "aten::repeat"}
    todo, seen = [eh_ins[1]], set()
    while todo:
        t_cur = todo.pop()
        if t_cur in seen:
            continue
        seen.add(t_cur)
        pu = producer_map.get(t_cur)
        if pu is None or pu in interior:
            continue
        p = ops.get(pu) or {}
        if p.get("op_type") not in tok_ops:
            return declined_cls(f"unexpected op {p.get('op_type')!r} ({pu}) on token_ids chain")
        interior.add(pu)
        todo.extend(op_input_tids(p))
    return eh_ins[0]


def _walk_gmm_combine_exit(
    ops, tensors, consumer_map, producer_map, weights_tid: str, perm_tid: str, inv_perm_tid: str,
    gmm1_out: str, hidden_2d_tid: str, k: int, H: int, sentinel_mask_tid: Optional[str],
    interior: Set[str], declined_cls,
):
    """Walk weighted combine, optional weight unsqueeze and sentinel masked_fill, unsort, reshape, sum, and match ``hidden_tid``."""
    w_view_uid = only_consumer_uid(consumer_map, weights_tid)
    if w_view_uid is None or ops.get(w_view_uid, {}).get("op_type") not in RESHAPE_OPS:
        return declined_cls(f"routing weights {weights_tid} do not feed a single reshape into grouped_mm dispatch")
    interior.add(w_view_uid)
    w_flat_tid = ops[w_view_uid]["output_tensor_ids"][0]
    w_perm_uid = only_consumer_uid(consumer_map, w_flat_tid)
    if w_perm_uid is None or ops.get(w_perm_uid, {}).get("op_type") != "aten::index" or op_input_tids(ops[w_perm_uid])[:2] != [w_flat_tid, perm_tid]:
        return declined_cls(f"flattened weights {w_flat_tid} are not permuted by perm {perm_tid}")
    interior.add(w_perm_uid)
    sorted_w_tid = ops[w_perm_uid]["output_tensor_ids"][0]

    w_unsq_uid = only_consumer_uid(consumer_map, sorted_w_tid)
    if w_unsq_uid is not None:
        w_unsq_op = ops.get(w_unsq_uid) or {}
        if w_unsq_op.get("op_type") == "aten::unsqueeze":
            u_sa = _sargs(w_unsq_op)
            u_dim = (w_unsq_op.get("attributes") or {}).get("dim", u_sa[0] if u_sa else None)
            if u_dim in (-1, 1):
                interior.add(w_unsq_uid)
                sorted_w_tid = w_unsq_op["output_tensor_ids"][0]
        elif w_unsq_op.get("op_type") in RESHAPE_OPS:
            cand = w_unsq_op["output_tensor_ids"][0]
            csh = tensor_shape(tensors, cand)
            if csh and len(csh) == 2 and int(csh[1]) == 1:
                interior.add(w_unsq_uid)
                sorted_w_tid = cand

    mul_uid = only_consumer_uid(consumer_map, gmm1_out)
    if mul_uid is None or ops.get(mul_uid, {}).get("op_type") != "aten::mul" or set(op_input_tids(ops[mul_uid])) != {gmm1_out, sorted_w_tid}:
        return declined_cls(f"gmm1 output {gmm1_out} is not weighted by sorted routing weights {sorted_w_tid}")
    interior.add(mul_uid)
    cur = ops[mul_uid]["output_tensor_ids"][0]

    mf_uid = only_consumer_uid(consumer_map, cur)
    if sentinel_mask_tid is not None and mf_uid is not None and _is_zero_masked_fill(ops.get(mf_uid) or {}, sentinel_mask_tid):
        interior.add(mf_uid)
        cur = ops[mf_uid]["output_tensor_ids"][0]

    unsort_uid = only_consumer_uid(consumer_map, cur)
    if unsort_uid is None or ops.get(unsort_uid, {}).get("op_type") != "aten::index" or op_input_tids(ops[unsort_uid])[:2] != [cur, inv_perm_tid]:
        return declined_cls(f"weighted expert output {cur} is not unpermuted by inv_perm {inv_perm_tid}")
    interior.add(unsort_uid)
    cur = ops[unsort_uid]["output_tensor_ids"][0]

    unflat_uid = only_consumer_uid(consumer_map, cur)
    if unflat_uid is None or ops.get(unflat_uid, {}).get("op_type") not in RESHAPE_OPS:
        return declined_cls(f"unpermuted expert output {cur} is not reshaped to [T, K, H]")
    ush = tensor_shape(tensors, ops[unflat_uid]["output_tensor_ids"][0])
    if not ush or len(ush) != 3 or int(ush[1]) != k or int(ush[2]) != H:
        return declined_cls(f"unpermuted reshape shape {ush} does not match [T, K={k}, H={H}]")
    interior.add(unflat_uid)
    sum_uid = only_consumer_uid(consumer_map, ops[unflat_uid]["output_tensor_ids"][0])
    if sum_uid is None or ops.get(sum_uid, {}).get("op_type") != "aten::sum":
        return declined_cls("reshaped expert output is not summed over top_k")
    if optional_argument(ops[sum_uid].get("attributes", {}), "dim", 1) not in ([1], 1):
        return declined_cls("expert combine sum is not over dim=1")
    interior.add(sum_uid)
    exit_tid = ops[sum_uid]["output_tensor_ids"][0]
    return _match_exit_and_hidden_shape(ops, tensors, consumer_map, producer_map, exit_tid, hidden_2d_tid, H, interior, declined_cls)


def _match_exit_and_hidden_shape(ops, tensors, consumer_map, producer_map, exit_tid: str, hidden_2d_tid: str, H: int, interior: Set[str], declined_cls):
    """Absorb optional trailing cast/reshape on ``exit_tid`` and walk ``hidden_2d_tid`` upward to match its shape."""
    cu = only_consumer_uid(consumer_map, exit_tid)
    if cu is not None and ops.get(cu, {}).get("op_type") == "aten::_to_copy":
        interior.add(cu)
        exit_tid = ops[cu]["output_tensor_ids"][0]
        cu = only_consumer_uid(consumer_map, exit_tid)
    if cu is not None and ops.get(cu, {}).get("op_type") in RESHAPE_OPS:
        cand = ops[cu]["output_tensor_ids"][0]
        csh = tensor_shape(tensors, cand) or []
        if same_shape(tensors, cand, hidden_2d_tid) or (len(csh) == 3 and csh[-1] == H):
            interior.add(cu)
            exit_tid = cand

    t, hidden_tid = hidden_2d_tid, None
    while True:
        if same_shape(tensors, t, exit_tid):
            hidden_tid = t
            break
        pu = producer_map.get(t)
        if ops.get(pu, {}).get("op_type") not in RESHAPE_OPS or len(consumer_map.get(t, [])) != 1:
            break
        interior.add(pu)
        t = first_input_tid(ops[pu])
    if hidden_tid is None:
        return declined_cls(f"no tensor on the hidden-state chain matches block exit shape {tensor_shape(tensors, exit_tid)}")
    return hidden_tid, exit_tid


def verify_moe_closure(dag, ops, consumer_map, producer_map, interior: Set[str], allowed_in: Set[str], exit_tid: str, declined_cls):
    """Verify no unexpected tensor enters or escapes ``interior``, to another op or to the graph's own outputs."""
    graph_outputs = set(dag.get("output_tensor_ids") or ())
    for uid in interior:
        for tid in op_input_tids(ops[uid]):
            if producer_map.get(tid) not in interior and tid not in allowed_in:
                return declined_cls(f"{tid} enters the grouped_mm block at {uid} from outside it")
        for ot in ops[uid].get("output_tensor_ids", []):
            if ot != exit_tid:
                esc = [c for c in consumer_map.get(ot, []) if c not in interior]
                if esc:
                    return declined_cls(f"{ot} escapes the grouped_mm block to {esc[0]}")
                if ot in graph_outputs:
                    return declined_cls(f"{ot} escapes the grouped_mm block to the graph's outputs")
    return None


def _feeds_gmm_weight_perm(ops, consumer_map, w_tid: str, perm_tid: str) -> bool:
    """Return True if ``w_tid`` feeds a single reshape followed by ``aten::index(..., perm_tid)``."""
    w_view_uid = only_consumer_uid(consumer_map, w_tid)
    if w_view_uid is None or ops.get(w_view_uid, {}).get("op_type") not in RESHAPE_OPS:
        return False
    w_flat_tid = ops[w_view_uid]["output_tensor_ids"][0]
    w_perm_uid = only_consumer_uid(consumer_map, w_flat_tid)
    return (
        w_perm_uid is not None
        and ops.get(w_perm_uid, {}).get("op_type") == "aten::index"
        and op_input_tids(ops[w_perm_uid])[:2] == [w_flat_tid, perm_tid]
    )


def _check_plain_router_softmax_dim(op, op_uid: str, w_op_type: str, tensors, w_cur: str, declined_cls):
    """Return a declined reason if a plain-router softmax is not over the expert axis, else None."""
    sm_dim = optional_argument(op.get("attributes") or {}, "dim", 1)
    w_sh = tensor_shape(tensors, w_cur)
    if not _is_expert_axis(sm_dim, w_sh):
        return declined_cls(
            f"plain router {w_op_type} {op_uid} dim={sm_dim!r} is not over the expert axis (shape={w_sh})"
        )
    return None


def walk_plain_router_weights(ops, tensors, consumer_map, topk_weights_tid: str, perm_tid: Optional[str], declined_cls, stop_tid: Optional[str] = None):
    """Walk forward from ``topk`` values through in-graph router postprocessing; return ``(weights_tid, renorm)``.

    The walk ends on ``stop_tid`` when the combine names the weights it reads, else where ``perm_tid`` sorts them."""
    w_cur, renorm = topk_weights_tid, False
    for _ in range(8):
        if w_cur == stop_tid or (perm_tid is not None and _feeds_gmm_weight_perm(ops, consumer_map, w_cur, perm_tid)):
            return w_cur, renorm
        wcs = consumer_map.get(w_cur, [])
        if sorted(ops.get(u, {}).get("op_type", "") for u in wcs) == ["aten::div", "aten::sum"]:
            res = _parse_renorm_pair(ops, consumer_map, w_cur, wcs, set(), declined_cls, tensors)
            if isinstance(res, declined_cls):
                return res
            w_cur, renorm = res[0], True
            continue
        if len(wcs) != 1:
            break
        w_op_type = ops.get(wcs[0], {}).get("op_type")
        if w_op_type not in ("aten::mul", "aten::_to_copy", "aten::softmax", "aten::_softmax"):
            break
        if w_op_type in ("aten::softmax", "aten::_softmax"):
            bad = _check_plain_router_softmax_dim(ops[wcs[0]], wcs[0], w_op_type, tensors, w_cur, declined_cls)
            if bad is not None:
                return bad
            renorm = True
        w_cur = ops[wcs[0]]["output_tensor_ids"][0]
    return declined_cls(
        f"plain router top-k weights {topk_weights_tid} do not reach "
        + (f"grouped_mm weight permutation {perm_tid}" if stop_tid is None else f"the combine's weights {stop_tid}")
    )


def resolve_moe_router_seeds(ops, tensors, topk_uid: str, choice_plan: Optional[ChoiceRoutingPlan], declined_cls):
    """Return ``(E, k, indices_tid, interior)`` for either a choice_score or in-graph plain router."""
    if choice_plan is not None:
        return choice_plan.num_experts, choice_plan.top_k, choice_plan.indices_tid, set(choice_plan.routing_ops)
    topk = ops[topk_uid]
    k = topk_k(topk)
    if k is None or k <= 1:
        return declined_cls("top-k selects at most one expert")
    tsh = tensor_shape(tensors, first_input_tid(topk))
    if not tsh or len(tsh) < 2 or not _topk_largest(topk):
        return declined_cls(f"top-k {topk_uid} does not select largest scores over an expert axis ({tsh})")
    outs = topk.get("output_tensor_ids", [])
    if len(outs) < 2:
        return declined_cls(f"top-k {topk_uid} lacks (values, indices) outputs")
    return int(tsh[-1]), k, outs[1], set()


def fuse_grouped_mm_stacked_layer(
    dag, ops, execution_order, tensors, consumer_map, producer_map, topk_uid,
    *, choice_plan: Optional[ChoiceRoutingPlan], declared_norm=None, tok,
    declined_cls, split_halves_fn, stacked_fused_op_fn,
):
    """Match and fuse a stacked-expert MoE block dispatched via ``aten::_grouped_mm`` (choice_score or in-graph plain router)."""
    order_pos = {u: i for i, u in enumerate(execution_order)}
    seeds = resolve_moe_router_seeds(ops, tensors, topk_uid, choice_plan, declined_cls)
    if isinstance(seeds, declined_cls):
        return seeds
    E, k, indices_tid, interior = seeds

    so = _parse_sorted_offsets(ops, tensors, consumer_map, producer_map, indices_tid, E, interior, declined_cls)
    if isinstance(so, declined_cls):
        return so
    perm_tid, inv_perm_tid, offs_tid, sentinel_mask_tid = so

    w_info = (choice_plan.weights_tid, choice_plan.norm_topk_prob) if choice_plan is not None else walk_plain_router_weights(ops, tensors, consumer_map, ops[topk_uid]["output_tensor_ids"][0], perm_tid, declined_cls)
    if isinstance(w_info, declined_cls):
        return w_info
    weights_tid, graph_norm = w_info

    gmm_uids = [c for c in consumer_map.get(offs_tid, []) if ops.get(c, {}).get("op_type") == "aten::_grouped_mm"]
    if len(gmm_uids) != 2 or len(consumer_map.get(offs_tid, [])) != 2:
        return declined_cls(f"expected exactly 2 aten::_grouped_mm consumers of offsets {offs_tid}, got {gmm_uids}")
    gmm0_uid, gmm1_uid = sorted(gmm_uids, key=lambda u: order_pos.get(u, 0))
    interior |= {gmm0_uid, gmm1_uid}

    slabs = _resolve_gmm_slabs(ops, tensors, producer_map, gmm0_uid, gmm1_uid, E, interior, declined_cls)
    if isinstance(slabs, declined_cls):
        return slabs
    sorted_hidden_tid, swiglu_in_tid, w_in, w_out, H, F, in_axis, out_in_axis = slabs

    split_uid = only_consumer_uid(consumer_map, ops[gmm0_uid]["output_tensor_ids"][0])
    if split_uid is None or ops.get(split_uid, {}).get("op_type") != "aten::split":
        return declined_cls("gmm0 output does not feed a single aten::split")
    halves = split_halves_fn(ops, consumer_map, split_uid, tensors, F)
    if isinstance(halves, declined_cls):
        return halves
    gate_offset, act_uid, swiglu_mul_uid, activation = halves
    if ops[swiglu_mul_uid]["output_tensor_ids"][0] != swiglu_in_tid:
        return declined_cls("gated activation output does not feed gmm1")
    interior |= {split_uid, act_uid, swiglu_mul_uid}

    hidden_2d_tid = _walk_sorted_hidden_to_2d(ops, producer_map, sorted_hidden_tid, perm_tid, k, sentinel_mask_tid, interior, declined_cls)
    if isinstance(hidden_2d_tid, declined_cls):
        return hidden_2d_tid
    ex = _walk_gmm_combine_exit(ops, tensors, consumer_map, producer_map, weights_tid, perm_tid, inv_perm_tid, ops[gmm1_uid]["output_tensor_ids"][0], hidden_2d_tid, k, H, sentinel_mask_tid, interior, declined_cls)
    if isinstance(ex, declined_cls):
        return ex
    hidden_tid, exit_tid = ex

    allowed_in = ({hidden_tid, choice_plan.logits_tid, w_in, w_out} | ({choice_plan.choice_bias_tid} if choice_plan.choice_bias_tid is not None else set())) if choice_plan is not None else {hidden_tid, indices_tid, weights_tid, w_in, w_out}
    err = verify_moe_closure(dag, ops, consumer_map, producer_map, interior, allowed_in, exit_tid, declined_cls)
    if err is not None:
        return err
    return emit_and_place_moe_op(ops, execution_order, tensors, consumer_map, producer_map, topk_uid, choice_plan, declared_norm, tok, interior, hidden_tid, exit_tid, w_in, w_out, E, k, H, F, in_axis, gate_offset, out_in_axis, activation, indices_tid, weights_tid, graph_norm, stacked_fused_op_fn, declined_cls)


def emit_and_place_moe_op(
    ops, execution_order, tensors, consumer_map, producer_map, topk_uid,
    choice_plan: Optional[ChoiceRoutingPlan], declared_norm, tok, interior: Set[str],
    hidden_tid: str, exit_tid: str, w_in: str, w_out: str,
    E: int, k: int, H: int, F: int, in_axis: int, gate_offset: int, out_in_axis: int,
    activation: str, indices_tid: str, weights_tid: str, graph_norm: bool,
    stacked_fused_op_fn, declined_cls,
):
    """Validate norm_topk_prob, build the stacked fused MoE op, and place it in ``execution_order``."""
    if declared_norm is not None and bool(declared_norm) != graph_norm:
        raise RuntimeError(
            f"ZERO FALLBACK: [MoE Fusion] {topk_uid}: the registry declares "
            f"norm_topk_prob={bool(declared_norm)} but the container's graph computes "
            f"norm_topk_prob={graph_norm} - fix the data at its source.")
    parent = ops[topk_uid].get("parent_module", "") or ""
    bm = re.match(rf"({re.escape(tok['layers'])}\.\d+)", parent)
    fused_uid = f"moe_fused::{bm.group(1) if bm else topk_uid}"
    if fused_uid in ops:
        fused_uid = f"moe_fused::{topk_uid}"
    if choice_plan is not None:
        fused_op = stacked_fused_op_fn(
            tensors, fused_uid, top_k=k, num_experts=E, F=F, H=H,
            hidden_tid=hidden_tid, gate_scores_tid=choice_plan.logits_tid, in_tid=w_in, out_tid=w_out, exit_tid=exit_tid,
            in_axis=in_axis, gate_offset=gate_offset, out_in_axis=out_in_axis,
            norm_topk_prob=choice_plan.norm_topk_prob, activation=activation,
            choice_bias_tid=choice_plan.choice_bias_tid,
            extra_attrs={"routing_from_graph": "choice_score", "choice_routing": choice_plan.to_dict()},
        )
        dep_tids = [hidden_tid, choice_plan.logits_tid] + (
            [choice_plan.choice_bias_tid] if choice_plan.choice_bias_tid is not None else []
        )
    else:
        fused_op = stacked_fused_op_fn(
            tensors, fused_uid, top_k=k, num_experts=E, F=F, H=H,
            hidden_tid=hidden_tid, gate_scores_tid=None, in_tid=w_in, out_tid=w_out, exit_tid=exit_tid,
            in_axis=in_axis, gate_offset=gate_offset, out_in_axis=out_in_axis,
            norm_topk_prob=graph_norm, activation=activation,
            topk_indices_tid=indices_tid, topk_weights_tid=weights_tid,
            extra_attrs={"routing_from_graph": "in_graph_topk"},
        )
        dep_tids = [hidden_tid, indices_tid, weights_tid]
    new_order = [u for u in execution_order if u not in interior]
    pos = {u: i for i, u in enumerate(new_order)}
    latest = max((pos[p] for p in (producer_map.get(t) for t in dep_tids) if p in pos), default=-1)
    earliest = min((pos[c] for c in consumer_map.get(exit_tid, []) if c in pos), default=len(new_order))
    if latest + 1 > earliest:
        return declined_cls("an input of the grouped_mm block is produced after its output is read")
    new_order.insert(latest + 1, fused_uid)
    ops[fused_uid] = fused_op
    for u in interior:
        ops.pop(u, None)
    execution_order[:] = new_order
    return (len(interior), fused_uid, fused_op, 0)


def fuse_choice_router_layer(
    dag, ops, execution_order, tensors, consumer_map, producer_map, topk_uid: str,
    *, choice_refusal, norm_topk_prob: bool, declared: bool, swept_whole: bool, tok,
    declined, refusals, declined_cls, fuse_gmm_fn, fuse_one_fn,
):
    """Parse and fuse a choice-score MoE router via grouped_mm or per-expert matcher."""
    plan = parse_choice_routing(ops, tensors, consumer_map, producer_map, topk_uid, declined_cls)
    if isinstance(plan, declined_cls):
        reason = f"{choice_refusal.reason} ({plan.reason})"
        declined[topk_uid] = reason
        if refusals is not None:
            refusals[topk_uid] = reason
        return None, swept_whole
    result = fuse_gmm_fn(
        dag, ops, execution_order, tensors, consumer_map, producer_map, topk_uid,
        choice_plan=plan, declared_norm=norm_topk_prob if declared else None, tok=tok,
    )
    if isinstance(result, declined_cls):
        gmm_reason = result.reason
        result = fuse_one_fn(
            dag, ops, execution_order, tensors, consumer_map, producer_map, topk_uid,
            norm_topk_prob=norm_topk_prob, choice_plan=plan,
            declared_norm=norm_topk_prob if declared else None,
            whole_sweep=not swept_whole, tok=tok,
        )
        swept_whole = swept_whole or result is not None
        if result is None:
            reason = f"{choice_refusal.reason}; it could not bind this one: {gmm_reason}"
            declined[topk_uid] = reason
            if refusals is not None:
                refusals[topk_uid] = reason
            if os.environ.get("NBX_DEBUG") or os.environ.get("NBX_MOE_FUSION_LOG"):
                _log.debug(f"[MoE Fusion] {topk_uid}: not fused - {gmm_reason}")
    return result, swept_whole


def resolve_one_layer_routing_tids(blend, choice_plan: Optional[ChoiceRoutingPlan], declared_norm, topk_uid: str, gate_scores_tid: Optional[str]) -> List[str]:
    """Validate optional choice_plan norm_topk_prob and return routing input tensor IDs for ``_fuse_one_moe_layer``."""
    if choice_plan is not None and declared_norm is not None and bool(declared_norm) != choice_plan.norm_topk_prob:
        raise RuntimeError(
            f"ZERO FALLBACK: [MoE Fusion] {topk_uid}: the registry declares "
            f"norm_topk_prob={bool(declared_norm)} but the container's graph computes "
            f"norm_topk_prob={choice_plan.norm_topk_prob} - fix the data at its source.")
    if blend is not None:
        return [blend.indices_tid, blend.weights_tid]
    if choice_plan is not None:
        return [gate_scores_tid, choice_plan.choice_bias_tid] if choice_plan.choice_bias_tid is not None else [gate_scores_tid]
    return [gate_scores_tid]


def stamp_one_layer_routing_attrs(fused_op: Dict[str, Any], blend, choice_plan: Optional[ChoiceRoutingPlan]) -> None:
    """Attach blend or choice-score routing metadata to a fused per-expert MoE op."""
    if blend is not None:
        fused_op["attributes"]["topk_indices_tid"] = blend.indices_tid
        fused_op["attributes"]["topk_weights_tid"] = blend.weights_tid
        fused_op["attributes"]["gate_group"] = list(blend.members)
    elif choice_plan is not None:
        fused_op["attributes"]["norm_topk_prob"] = choice_plan.norm_topk_prob
        fused_op["attributes"]["routing_from_graph"] = "choice_score"
        fused_op["attributes"]["choice_routing"] = choice_plan.to_dict()


def select_one_layer_routing_seeds(blend, choice_plan, topk_uid: str, topk_data: Dict[str, Any], moe_op_uids: Set[str]):
    """Return ``(gate_scores_tid, seed_weights_tid, seed_indices_tid)`` and update ``moe_op_uids``."""
    if blend is not None:
        return None, blend.weights_tid, blend.indices_tid
    if choice_plan is not None:
        moe_op_uids.update(choice_plan.routing_ops)
        return choice_plan.logits_tid, choice_plan.weights_tid, choice_plan.indices_tid
    gate_scores_tid = first_input_tid(topk_data)
    if gate_scores_tid is None:
        raise RuntimeError(f"[MoE Fusion] Cannot find gate_scores input for {topk_uid}")
    moe_op_uids.add(topk_uid)
    return gate_scores_tid, topk_data["output_tensor_ids"][0], topk_data["output_tensor_ids"][1]
def split_halves_from_graph(ops, consumer_map, split_uid, tensors, F: int, declined_cls):
    """Read the gate|up halves and activation (`silu`/`gelu`/`gelu_tanh`) off an ``aten::split`` op."""
    sp = ops.get(split_uid) or {}
    if sp.get("op_type") != "aten::split":
        return declined_cls(f"the gate|up projection is not split by one aten::split (found {sp.get('op_type')!r})")
    outs = sp.get("output_tensor_ids", [])
    ish = tensor_shape(tensors, first_input_tid(sp))
    vals = [a.get("value") for a in sp.get("attributes", {}).get("args", []) if a.get("type") == "scalar"]
    size = vals[0] if vals else sp.get("attributes", {}).get("split_size")
    dim = vals[1] if len(vals) > 1 else sp.get("attributes", {}).get("dim", 0)
    if not ish or len(outs) != 2 or size != F or dim not in (-1, len(ish) - 1) or ish[-1] != 2 * F:
        return declined_cls(f"the gate|up split is not two halves of F={F} on the last dim (outs={len(outs)}, size={size}, dim={dim}, input={ish})")
    acts = [(i, cu) for i, t in enumerate(outs) for cu in consumer_map.get(t, []) if ops.get(cu, {}).get("op_type") in SUPPORTED_MOE_ACT_OPS]
    if len(acts) != 1:
        other = [ops.get(cu, {}).get("op_type") for t in outs for cu in consumer_map.get(t, []) if ops.get(cu, {}).get("op_type") != "aten::mul"]
        return declined_cls(f"the gate|up halves feed {len(acts)} supported activation(s) (found {other}; expected one aten::silu or aten::gelu)")
    g_idx, act_uid = acts[0]
    activation = parse_moe_activation_op(ops[act_uid], declined_cls)
    if isinstance(activation, declined_cls):
        return activation
    up_tid, act_out = outs[1 - g_idx], ops[act_uid]["output_tensor_ids"][0]
    muls = [cu for cu in consumer_map.get(act_out, []) if ops.get(cu, {}).get("op_type") == "aten::mul" and set(op_input_tids(ops[cu])) == {act_out, up_tid}]
    if len(muls) != 1 or len(consumer_map.get(act_out, [])) != 1 or consumer_map.get(up_tid, []) != muls:
        return declined_cls(f"{activation}(gate) and the up half do not meet in exactly one aten::mul (not a gated MLP)")
    return g_idx * F, act_uid, muls[0], activation
