"""AdaLnMatch: find the adaLN modulation chains of a graph, for either branch's fusion store.

One responsibility: from a graph's tensors, ops and execution order, return every chain
`norm_out * (scale + 1) + shift` (the modulation of a diffusion transformer block) as
`AdaLnChain` records. It rewrites nothing and imports the standard library and the argument reader alone: the
Triton and the PyTorch fusion stores each lower a chain to their own fused op.

Contract. Inputs: `tensors` (id -> metadata with `shape`, `dtype`), `ops_metadata` (uid -> op),
`execution_order`, `blocked` (op uids a dtype doctrine keeps out of fusion), `protected` (tensor ids the graph
hands out). Output: a list of
`AdaLnChain`. A chain is matched only when it is exactly three single-consumer ops in order:
`aten::add(scale, 1)` -> `aten::mul(x, that)` -> `aten::add(that, shift)`, with one dtype
throughout, scale and shift of one shape `[B, 1.., C]` (or `[C]`) beside `x` `[B, ..., C]`,
and no in-place op between the first and the last. Anything else is left alone (no refusal:
absence of the pattern is the normal case of a graph without adaLN).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from neurobrix.core.runtime.graph.op_arguments import graph_argument


@dataclass(frozen=True)
class AdaLnChain:
    """One matched modulation: the three op uids, the fused op's inputs and output."""
    scale_add_uid: str          # aten::add(scale, 1): dropped
    mul_uid: str                # aten::mul(x, scale + 1): dropped
    shift_add_uid: str          # aten::add(product, shift): replaced by the fused op
    x_tid: str
    scale_tid: str
    shift_tid: str
    out_tid: str


def _scalar_one_add(op: Dict[str, Any]) -> Optional[str]:
    """The tensor `t` of `aten::add(t, 1)` (plain scalar one, alpha one), else None."""
    if op.get("op_type") != "aten::add":
        return None
    ins, outs = op.get("input_tensor_ids") or [], op.get("output_tensor_ids") or []
    attrs = op.get("attributes") or {}
    args = attrs.get("args") or []
    if len(ins) != 1 or len(outs) != 1 or len(args) < 2 or graph_argument(attrs, "alpha", 2, 1) != 1:
        return None
    one = args[1]
    if not (isinstance(one, dict) and one.get("type") == "scalar" and not isinstance(one.get("value"), bool)
            and one.get("value") == 1):
        return None
    return ins[0]


def _shape(tensors: Dict[str, Any], tid: str) -> Optional[Tuple[int, ...]]:
    meta = tensors.get(tid) or {}
    shape = meta.get("shape")
    if not isinstance(shape, (list, tuple)) or not all(isinstance(d, int) and not isinstance(d, bool) for d in shape):
        return None
    return tuple(shape)


def _fits(tensors: Dict[str, Any], x: str, scale: str, shift: str) -> bool:
    """One dtype for x, scale and shift; scale and shift one shape that is one row per batch (or one row)."""
    dts = {(tensors.get(t) or {}).get("dtype") for t in (x, scale, shift)}
    xs, ss, hs = _shape(tensors, x), _shape(tensors, scale), _shape(tensors, shift)
    if len(dts) != 1 or None in dts or xs is None or ss is None or ss != hs or len(xs) < 2:
        return False
    if len(ss) > len(xs) or ss[-1] != xs[-1] or any(d != 1 for d in ss[1:-1]):
        return False
    return len(ss) == 1 or ss[0] in (1, xs[0])


def _mutates_between(ops_metadata: Dict[str, Any], execution_order: List[str], lo: int, hi: int) -> bool:
    for pos in range(lo + 1, hi):
        base = ((ops_metadata.get(execution_order[pos]) or {}).get("op_type", "")).split("::", 1)[-1].split(".", 1)[0]
        if base.endswith("_"):
            return True
    return False


def find_adaln_chains(tensors: Dict[str, Any], ops_metadata: Dict[str, Any], execution_order: List[str],
                      blocked: Set[str] = frozenset(), protected: Set[str] = frozenset()) -> List[AdaLnChain]:
    """Every `x * (scale + 1) + shift` chain of the graph, in execution order. `protected` names tensors the graph
    hands out (they cannot vanish into a fused op): a chain whose inner tensors are among them is left alone."""
    pos = {uid: i for i, uid in enumerate(execution_order)}
    consumers: Dict[str, List[str]] = {}
    for uid in execution_order:
        for tid in (ops_metadata.get(uid) or {}).get("input_tensor_ids") or []:
            consumers.setdefault(tid, []).append(uid)
    chains: List[AdaLnChain] = []
    taken: Set[str] = set()
    for add1_uid in execution_order:
        add1 = ops_metadata.get(add1_uid) or {}
        scale_tid = _scalar_one_add(add1)
        if scale_tid is None or add1_uid in blocked:
            continue
        gain_tid = add1["output_tensor_ids"][0]
        mul_uid = (consumers.get(gain_tid) or [None])[0]
        mul = ops_metadata.get(mul_uid or "") or {}
        if {gain_tid} & protected or len(consumers.get(gain_tid, [])) != 1 or mul.get("op_type") != "aten::mul" or mul_uid in blocked:
            continue
        mins = mul.get("input_tensor_ids") or []
        if len(mins) != 2 or len(mul.get("output_tensor_ids") or []) != 1 or mins.count(gain_tid) != 1:
            continue
        x_tid = mins[0] if mins[1] == gain_tid else mins[1]
        prod_tid = mul["output_tensor_ids"][0]
        add2_uid = (consumers.get(prod_tid) or [None])[0]
        add2 = ops_metadata.get(add2_uid or "") or {}
        if {prod_tid} & protected or len(consumers.get(prod_tid, [])) != 1 or add2.get("op_type") != "aten::add" or add2_uid in blocked:
            continue
        ains = add2.get("input_tensor_ids") or []
        if len(ains) != 2 or len(add2.get("output_tensor_ids") or []) != 1 or ains.count(prod_tid) != 1 \
                or graph_argument(add2.get("attributes") or {}, "alpha", 2, 1) != 1:
            continue
        shift_tid = ains[0] if ains[1] == prod_tid else ains[1]
        if not (pos[add1_uid] < pos[mul_uid] < pos[add2_uid]) or {add1_uid, mul_uid, add2_uid} & taken:
            continue
        if not _fits(tensors, x_tid, scale_tid, shift_tid) or _mutates_between(
                ops_metadata, execution_order, pos[add1_uid], pos[add2_uid]):
            continue
        out_tid = add2["output_tensor_ids"][0]
        x_dtype = (tensors.get(x_tid) or {}).get("dtype")      # every step rounds to ONE dtype, as the kernel does
        if any((tensors.get(t) or {}).get("dtype") != x_dtype for t in (gain_tid, prod_tid, out_tid)) \
                or _shape(tensors, out_tid) != _shape(tensors, x_tid):
            continue
        taken |= {add1_uid, mul_uid, add2_uid}
        chains.append(AdaLnChain(add1_uid, mul_uid, add2_uid, x_tid, scale_tid, shift_tid, out_tid))
    return chains
