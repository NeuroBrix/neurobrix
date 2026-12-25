"""rope_fusion - the rotate_half RoPE chains on a layer's queries and keys become one `custom::rope_fused` op.

Pattern per branch (applied separately to Q and K):

    X       = raw tensor                                  # [B, H, S, D]
    x_left  = slice(X, dim=-1, 0, D/2)
    x_right = slice(X, dim=-1, D/2, D)
    x_rot   = cat([neg(x_right), x_left], -1)
    y       = add(mul(X, cos), mul(x_rot, sin))

The Q and K branches of one layer read the same cos and sin tensors: two branches sharing the
(cos, sin) pair are fused into ONE op reading (q_raw, k_raw, cos, sin) and producing the two adds'
outputs (q_out, k_out), so every consumer reads the tensors it read before. 14 ops leave the
sequence per layer (4 slice, 2 neg, 2 cat, 4 mul, 2 add). Both compiled sequences apply the pass
after their fusion stores, and both plan-time normalizers apply it for those modes only, so Prism
partitions the graph the sequence runs.

Safety:
- only the canonical rotate_half topology matches (interleaved or complex rotations never do; a
  partial rotation matches on the slice it rotates, X being that slice): each slice cuts the last
  dim of X exactly at D/2 with step 1, the cat joins on the last dim, the add has alpha 1;
- every chain op's output is consumed only inside the pair's two chains (the two adds' outputs
  excepted): a shared intermediate leaves the pair unfused;
- a (cos, sin) pair read by other than exactly two branches is left unfused;
- only the 4D [B, H, S, D] layout is fused; a packed 3D [S, H, D] rope keeps its chain;
- the fused op is scheduled after its four inputs and before the first consumer of either output;
  a pair with no such window keeps its chain;
- a pair touching an op the caller names in `blocked` keeps its chain.

Pure over the graph: it reads `tensors` and rewrites `(ops, execution_order)` and nothing else.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import AbstractSet, Any, Dict, List, Optional, Tuple

from neurobrix.core.optim.passes.dead_causal_mask import producers_and_consumers
from neurobrix.core.runtime.op_arguments import op_argument

_log = logging.getLogger(__name__)

FUSED_OP = "custom::rope_fused"
#: the layout the fused op computes: [B, H, S, D]
_RANK = 4


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _arg(od: Dict[str, Any], pos: int, name: str, default: Any) -> Any:
    """The op's argument `name` via `op_arguments.op_argument` (absent refused; explicit None takes `default`)."""
    return op_argument(od.get("attributes") or {}, name, pos, op=od.get("op_type") or "op", when_none=default)


def _is_last_dim(dim: Any, rank: int) -> bool:
    return isinstance(dim, int) and not isinstance(dim, bool) and dim in (-1, rank - 1)


def _halves_of(x_shape: List[Any], left: Dict[str, Any], right: Dict[str, Any], cat: Dict[str, Any]) -> bool:
    """The two slices cut X's last dim at its middle (left [0, D/2), right [D/2, D), step 1) and the cat joins
    on the last dim: the rotation the fused op computes."""
    if not x_shape or not isinstance(x_shape[-1], int) or x_shape[-1] % 2:
        return False
    rank, half = len(x_shape), x_shape[-1] // 2
    for od, start, ends in ((left, 0, (half,)), (right, half, None)):
        end, s_val, step_val = _arg(od, 3, "end", None), _arg(od, 2, "start", 0), _arg(od, 4, "step", 1)
        if not (_is_last_dim(_arg(od, 1, "dim", 0), rank) and _is_int(s_val) and s_val == start
                and _is_int(step_val) and step_val == 1 and _is_int(end)
                and (end in ends if ends else end >= x_shape[-1])):
            return False
    return _is_last_dim(_arg(cat, 1, "dim", 0), rank)


def _rotation(rot_mul_op: Dict[str, Any], ops: Dict[str, Any],
              producer: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """The rotate_half side of a branch, mul(cat([neg(slice(X)), slice(X)]), sin): its X and sin tensors and the
    uids of its cat, neg and two slices, or None."""
    rot_ins = rot_mul_op.get("input_tensor_ids", [])
    if len(rot_ins) != 2:
        return None
    cat_side, sin_side = None, None
    for tid in rot_ins:
        if ops.get(producer.get(tid, "")) and ops[producer[tid]].get("op_type") == "aten::cat":
            cat_side = tid
        else:
            sin_side = tid
    if cat_side is None or sin_side is None:
        return None
    cat_uid = producer[cat_side]
    cat_ins = ops[cat_uid].get("input_tensor_ids", [])
    if len(cat_ins) != 2:
        return None
    # The cat reads neg(right slice), then the left slice.
    neg_op = ops.get(producer.get(cat_ins[0], ""))
    left_slice_op = ops.get(producer.get(cat_ins[1], ""))
    if not (neg_op and left_slice_op):
        return None
    if neg_op.get("op_type") != "aten::neg" or left_slice_op.get("op_type") != "aten::slice":
        return None
    neg_in = (neg_op.get("input_tensor_ids") or [None])[0]
    right_slice_op = ops.get(producer.get(neg_in, ""))
    if right_slice_op is None or right_slice_op.get("op_type") != "aten::slice":
        return None
    # Both slices cut the same X.
    x_from_right = (right_slice_op.get("input_tensor_ids") or [None])[0]
    x_from_left = (left_slice_op.get("input_tensor_ids") or [None])[0]
    if x_from_right is None or x_from_right != x_from_left:
        return None
    return {"x_tid": x_from_right, "sin_tid": sin_side, "cat_uid": cat_uid, "neg_uid": producer[cat_ins[0]],
            "left_uid": producer[cat_ins[1]], "right_uid": producer[neg_in]}


def _detect_branch(add_uid: str, ops: Dict[str, Any], producer: Dict[str, str],
                   tensors: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rotate_half chain ending at add `add_uid`: its X, cos and sin tensors and its ops, or None."""
    add_op = ops.get(add_uid)
    if add_op is None or add_op.get("op_type") != "aten::add" or _arg(add_op, 2, "alpha", 1) != 1:
        return None
    add_ins = add_op.get("input_tensor_ids", [])
    if len(add_ins) != 2:
        return None
    mul_a_op = ops.get(producer.get(add_ins[0], ""))
    mul_b_op = ops.get(producer.get(add_ins[1], ""))
    if not (mul_a_op and mul_b_op):
        return None
    if mul_a_op.get("op_type") != "aten::mul" or mul_b_op.get("op_type") != "aten::mul":
        return None
    # Which side is X*cos and which x_rot*sin: the one reading the cat is x_rot*sin.
    for x_mul_op, rot_mul_op in ((mul_a_op, mul_b_op), (mul_b_op, mul_a_op)):
        rot = _rotation(rot_mul_op, ops, producer)
        if rot is None:
            continue
        # The other mul reads (X, cos).
        x_mul_ins = x_mul_op.get("input_tensor_ids", [])
        if len(x_mul_ins) != 2:
            continue
        x_tid, cos_tid = None, None
        for tid in x_mul_ins:
            if tid == rot["x_tid"]:
                x_tid = tid
            else:
                cos_tid = tid
        if x_tid is None or cos_tid is None:
            continue
        if not _halves_of(tensors.get(x_tid, {}).get("shape") or [], ops[rot["left_uid"]], ops[rot["right_uid"]],
                          ops[rot["cat_uid"]]):
            continue
        return {
            "add_uid": add_uid,
            "x_tid": x_tid,
            "cos_tid": cos_tid,
            "sin_tid": rot["sin_tid"],
            "chain_uids": {add_uid, producer[add_ins[0]], producer[add_ins[1]],     # the add and its two muls
                           rot["cat_uid"], rot["right_uid"], rot["neg_uid"], rot["left_uid"]},
            "add_out_tid": add_op.get("output_tensor_ids", [None])[0],
        }
    return None


def _chain_is_private(chain_all: set, exempt: set, ops: Dict[str, Any], consumers: Dict[str, List[str]]) -> bool:
    """Every output of the pair's chain ops, the two adds' outputs excepted, is consumed inside the chains only."""
    for cu in chain_all:
        for t in (ops.get(cu) or {}).get("output_tensor_ids", []):
            if t not in exempt and any(c not in chain_all for c in consumers.get(t, [])):
                return False
    return True


def _fused_op(uid: str, b_q: Dict[str, Any], b_k: Dict[str, Any], cos_tid: str, sin_tid: str,
              tensors: Dict[str, Any], ops: Dict[str, Any]) -> Dict[str, Any]:
    """The `custom::rope_fused` op reading (q_raw, k_raw, cos, sin) and writing the two adds' outputs."""
    ins = [b_q["x_tid"], b_k["x_tid"], cos_tid, sin_tid]
    outs = [b_q["add_out_tid"], b_k["add_out_tid"]]
    return {
        "op_uid": uid,
        "op_type": FUSED_OP,
        "input_tensor_ids": ins,
        "output_tensor_ids": outs,
        "input_shapes": [tensors.get(t, {}).get("shape", []) for t in ins],
        "output_shapes": [tensors.get(t, {}).get("shape", []) for t in outs],
        "input_dtypes": [tensors.get(t, {}).get("dtype") for t in ins],
        "output_dtypes": [tensors.get(t, {}).get("dtype") for t in outs],
        "device": ops[b_q["add_uid"]].get("device"),
        "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins], "kwargs": {}},
    }


def _has_bhsd_layout(
    q_tid: str,
    k_tid: str,
    cos_tid: str,
    sin_tid: str,
    tensors: Dict[str, Any],
) -> bool:
    """Verify Q/K are 4D [B, H, S, D] and cos/sin broadcast over heads as [1|B, S, D] or [1|B, 1, S, D].

    Rejects [B, S, H, D] layouts (cos/sin [1, S, 1, D]) and traces where S=1 concretely while carrying a
    symbolic dimension on axis 1 of cos/sin rather than axis 2.
    """
    q_meta = tensors.get(q_tid) or {}
    k_meta = tensors.get(k_tid) or {}
    cos_meta = tensors.get(cos_tid) or {}
    sin_meta = tensors.get(sin_tid) or {}
    q_shape = q_meta.get("shape") or []
    k_shape = k_meta.get("shape") or []
    cos_shape = cos_meta.get("shape") or []
    sin_shape = sin_meta.get("shape") or []
    if len(q_shape) != _RANK or len(k_shape) != _RANK:
        return False
    if not cos_shape or cos_shape != sin_shape:
        return False
    if q_shape[0] != k_shape[0] or q_shape[2] != k_shape[2] or q_shape[3] != k_shape[3]:
        return False
    if cos_shape[-1] != q_shape[3]:
        return False
    if len(cos_shape) == 3:
        return cos_shape[0] in (1, q_shape[0]) and cos_shape[1] == q_shape[2]
    if len(cos_shape) == 4:
        if not (cos_shape[0] in (1, q_shape[0]) and cos_shape[1] == 1 and cos_shape[2] == q_shape[2]):
            return False
        cos_sym = (cos_meta.get("symbolic_shape") or {}).get("dims")
        q_sym = (q_meta.get("symbolic_shape") or {}).get("dims")
        if isinstance(cos_sym, list) and len(cos_sym) == _RANK and isinstance(q_sym, list) and len(q_sym) == _RANK:
            if cos_sym[1] != 1 or not (q_sym[2] == 1 or cos_sym[2] == q_sym[2]):
                return False
        return True
    return False


def fuse_rope_ops(tensors: Dict[str, Any], ops: Dict[str, Any], order: List[str],
                  blocked: AbstractSet[str] = frozenset()) -> int:
    """Fuse every Q/K rotate_half pair into one `custom::rope_fused` op, in place in `ops` and `order`; `blocked`
    names ops the caller runs otherwise than the chain (a pair touching one keeps its chain). Returns the number
    of pairs fused."""
    producer, consumers = producers_and_consumers(ops, order)
    branches = [b for b in (_detect_branch(uid, ops, producer, tensors) for uid in order) if b is not None]
    if not branches:
        return 0

    # Two branches reading the same (cos, sin) pair: the Q and K of one layer.
    pair_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for b in branches:
        pair_map[(b["cos_tid"], b["sin_tid"])].append(b)

    fuse_idx = 0
    to_drop: set = set()
    # Each op's position in the order as given: the fused op is scheduled after its inputs and before the
    # consumers of its outputs.
    pos = {uid: i for i, uid in enumerate(order)}
    insert_before: Dict[str, List[str]] = defaultdict(list)
    new_ops: Dict[str, Dict[str, Any]] = {}

    for (cos_tid, sin_tid), group in pair_map.items():
        if len(group) != 2:
            continue                    # a single branch, or more than two reading the same cos/sin
        b_q, b_k = group
        chain_all = b_q["chain_uids"] | b_k["chain_uids"]
        if chain_all & blocked:
            continue
        if not _chain_is_private(chain_all, {b_q["add_out_tid"], b_k["add_out_tid"]}, ops, consumers):
            continue
        q_shape = tensors.get(b_q["x_tid"], {}).get("shape", [])
        k_shape = tensors.get(b_k["x_tid"], {}).get("shape", [])
        if len(q_shape) != _RANK or len(k_shape) != _RANK:
            continue                    # a packed 3D [S, H, D] rope keeps its chain
        # Q is the side with more heads (GQA): the fused op reads Q first.
        if isinstance(q_shape[1], int) and isinstance(k_shape[1], int) and q_shape[1] < k_shape[1]:
            b_q, b_k = b_k, b_q
        if not _has_bhsd_layout(b_q["x_tid"], b_k["x_tid"], cos_tid, sin_tid, tensors):
            continue                    # [B, S, H, D] or mismatched cos/sin keeps its chain

        # The one fused op replaces BOTH chains, so it runs after all four inputs are produced and before
        # any consumer of either output. Q and K are not always rotated adjacently (a joint-attention cat can
        # read one rotated output before the other branch's add), so the window [last input, first consumer)
        # is computed from the real positions; a pair without one keeps its chain.
        in_prod = [producer.get(t) for t in (b_q["x_tid"], b_k["x_tid"], cos_tid, sin_tid)]
        max_in = max((pos[p] for p in in_prod if p in pos), default=-1)
        out_cons = [c for c in consumers.get(b_q["add_out_tid"], []) + consumers.get(b_k["add_out_tid"], [])
                    if c in pos and c not in chain_all]
        min_con = min((pos[c] for c in out_cons), default=len(order))
        if max_in >= min_con or min_con >= len(order):
            _log.debug(f"[ROPE_SCHED] UNFUSABLE cos={cos_tid[:24]} max_in={max_in} min_con={min_con} - left unfused")
            continue
        while f"custom.rope_fused::{fuse_idx}" in ops:
            fuse_idx += 1               # a graph fused before (a streamed piece) keeps its ops' names
        new_uid = f"custom.rope_fused::{fuse_idx}"
        fuse_idx += 1
        to_drop.update(chain_all)
        insert_before[order[min_con]].append(new_uid)
        new_ops[new_uid] = _fused_op(new_uid, b_q, b_k, cos_tid, sin_tid, tensors, ops)

    if not new_ops:
        return 0
    ops.update(new_ops)
    new_order: List[str] = []
    for uid in order:
        new_order.extend(insert_before.get(uid, ()))
        if uid not in to_drop:
            new_order.append(uid)
    order[:] = new_order
    return len(new_ops)
