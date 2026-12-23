"""dead_causal_mask - a causal mask spelled out in the graph becomes the attention's causal flag.

Pattern (per attention layer):

    ones([N, N]) -> tril -> logical_not -> where(cond, scalar_tensor(-inf), scalar_tensor(0.0))
        -> scaled_dot_product_attention as attn_mask

The chain is the lower-triangular (causal) additive mask. Each matching attention is rewritten to
`is_causal=True` with no mask argument, the chain leaves the execution order, and the attention is
stamped `CAUSAL_FROM_MASK`. Where the query and key lengths differ the flag reads the queries as the
last of the keys (bottom-right): the Triton kernels' causal bias does so for every causal flag, and
the PyTorch engine, whose torch `is_causal` aligns top-left, reads the stamp to do the same. Both
compiled sequences apply the pass at the same phase (before their fusions) and both plan-time
normalizers apply it for those modes only, so Prism partitions the graph the sequence runs.

Safety:
- fires only when the attention is the ONLY consumer of the where's output, the mask is its last
  positional argument, the where's fill values are exactly -inf (True branch) and 0.0 (False branch),
  the ones is square (its two dims the same integer or the same symbol) and the tril keeps the main
  diagonal (diagonal 0);
- scalar_tensor / ones / tril / logical_not ops are dropped only when ALL their consumers are dropped
  too: a shared consumer keeps the op alive.
Non-causal masks (cross-attention, padding, arbitrary where ops) never match: the fill check and the
tril -> logical_not -> where topology are both required.

Pure over the graph: it reads and rewrites `(ops, execution_order)` and nothing else.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from neurobrix.core.runtime.op_arguments import graph_argument

#: the attribute stamped on each attention this pass rewrote: its causal flag stands for the removed mask
CAUSAL_FROM_MASK = "nbx_causal_from_mask"

_SDPA = "aten::scaled_dot_product_attention"
_MASK_AT = 3                      # q, k, v, attn_mask: the mask's position among the attention's inputs and arguments
_CAUSAL_AT = 5                    # ..., dropout_p, is_causal


def producers_and_consumers(ops: Dict[str, Any], order: List[str]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """(producer of each tensor, consumers of each tensor) over the ops in `order`."""
    producer: Dict[str, str] = {}
    consumers: Dict[str, List[str]] = {}
    for uid in order:
        od = ops.get(uid)
        if od is None:
            continue
        for t in od.get("output_tensor_ids", []):
            producer[t] = uid
        for t in od.get("input_tensor_ids", []):
            consumers.setdefault(t, []).append(uid)
    return producer, consumers


def _scalar_fill(ops: Dict[str, Any], uid: Optional[str]):
    """The value an `aten::scalar_tensor` op fills with, or None for any other producer."""
    od = ops.get(uid) or {}
    if od.get("op_type") != "aten::scalar_tensor":
        return None
    return next((a.get("value") for a in od.get("attributes", {}).get("args", [])
                 if isinstance(a, dict) and a.get("type") == "scalar"), None)


def _triangular_diagonal(op: Dict[str, Any]) -> Any:
    """The diagonal argument of a tril/triu op (defaults to 0 when omitted)."""
    attrs = op.get("attributes") or {}
    args = attrs.get("args") or []
    given = args[1] if len(args) > 1 else (attrs.get("kwargs") or {}).get("diagonal", 0)
    return given.get("value") if isinstance(given, dict) else given


def _keeps_main_diagonal(tril: Dict[str, Any]) -> bool:
    """The tril's diagonal is 0 (absent, or stated 0 by position or by name)."""
    return _triangular_diagonal(tril) == 0


def _square_dim(d: Any) -> Any:
    """One dim of a size list as a comparable value: an integer, or a symbol (its id and offset); None for any other
    expression."""
    if isinstance(d, dict) and d.get("type") in ("scalar", "const"):
        d = d.get("value")
    if isinstance(d, int) and not isinstance(d, bool):
        return d
    if isinstance(d, str):
        return (d, 0)
    if isinstance(d, dict) and d.get("type") == "symbol":
        return (d.get("id", d.get("symbol_id")), d.get("offset", 0))
    return None


def _is_square(ones: Dict[str, Any]) -> bool:
    """The `ones` is [N, N]: its two dims are the same integer or the same symbol."""
    attrs = ones.get("attributes") or {}
    args = attrs.get("args") or []
    size = args[0] if args else (attrs.get("kwargs") or {}).get("size")
    dims = size.get("value") if isinstance(size, dict) and size.get("type") == "list" else size
    if not isinstance(dims, (list, tuple)) or len(dims) != 2:
        return False
    first, second = _square_dim(dims[0]), _square_dim(dims[1])
    return first is not None and first == second


def _upstream(ops: Dict[str, Any], producer: Dict[str, str], tid: Optional[str], op_type: str) -> Optional[str]:
    """The producer of `tid` when it is an op of `op_type`, else None."""
    uid = producer.get(tid) if tid else None
    return uid if uid is not None and (ops.get(uid) or {}).get("op_type") == op_type else None


def _match_triangular_cond(
    cond_tid: Optional[str],
    ops: Dict[str, Any],
    producer: Dict[str, str],
    *,
    selects_upper_strict: bool,
) -> Optional[List[str]]:
    """Match a boolean condition tensor selecting either the strict upper triangle (`selects_upper_strict=True`,
    i.e. `logical_not(tril(ones([N, N]), 0))` or `triu(ones([N, N]), 1)`) or the lower triangle including the
    main diagonal (`selects_upper_strict=False`, i.e. `tril(ones([N, N]), 0)` or
    `logical_not(triu(ones([N, N]), 1))`). Returns the matched upstream op uids, or None."""
    lnot = _upstream(ops, producer, cond_tid, "aten::logical_not")
    tri_tid = (ops[lnot].get("input_tensor_ids") or [None])[0] if lnot else cond_tid
    want_tril = selects_upper_strict if lnot else (not selects_upper_strict)
    tri_op = "aten::tril" if want_tril else "aten::triu"
    want_diag = 0 if want_tril else 1
    tri = _upstream(ops, producer, tri_tid, tri_op)
    if not tri or _triangular_diagonal(ops[tri]) != want_diag:
        return None
    ones = _upstream(ops, producer, (ops[tri].get("input_tensor_ids") or [None])[0], "aten::ones")
    if not ones or not _is_square(ops[ones]):
        return None
    return ([lnot] if lnot else []) + [tri, ones]


def _mask_chain(uid: str, ops: Dict[str, Any], producer: Dict[str, str],
                consumers: Dict[str, List[str]]) -> Optional[List[str]]:
    """The causal-mask chain feeding attention `uid` (where, its two fills, optional logical_not, tril/triu, ones),
    or None. Recognizes all algebraically equivalent lower-triangular causal spellings:
      1) where(logical_not(tril(ones([N, N]), 0)), -inf, 0.0)
      2) where(tril(ones([N, N]), 0), 0.0, -inf)
      3) where(triu(ones([N, N]), 1), -inf, 0.0)
      4) where(logical_not(triu(ones([N, N]), 1)), 0.0, -inf)
    """
    od = ops[uid]
    inputs = od.get("input_tensor_ids", [])
    if len(inputs) <= _MASK_AT or graph_argument(od.get("attributes") or {}, "is_causal", _CAUSAL_AT, False):
        return None
    mask_tid = inputs[_MASK_AT]
    where_uid = _upstream(ops, producer, mask_tid, "aten::where")
    if where_uid is None or consumers.get(mask_tid, []) != [uid]:
        return None
    w_in = ops[where_uid].get("input_tensor_ids", [])
    if len(w_in) < 3:
        return None
    true_v, false_v = _scalar_fill(ops, producer.get(w_in[1])), _scalar_fill(ops, producer.get(w_in[2]))
    if true_v is None or false_v is None:
        return None
    tf, ff = float(true_v), float(false_v)
    if tf == float("-inf") and ff == 0.0:
        selects_upper_strict = True
    elif tf == 0.0 and ff == float("-inf"):
        selects_upper_strict = False
    else:
        return None
    cond_ops = _match_triangular_cond(w_in[0], ops, producer, selects_upper_strict=selects_upper_strict)
    if cond_ops is None:
        return None
    return [where_uid, producer[w_in[1]], producer[w_in[2]], *cond_ops]


def _rewrite_attention(od: Dict[str, Any]) -> None:
    """The attention reads q, k, v and the causal flag; its mask argument is gone."""
    inputs = od.get("input_tensor_ids", [])
    mask_tid = inputs[_MASK_AT]
    od["input_tensor_ids"] = list(inputs[:_MASK_AT])
    attrs = od.setdefault("attributes", {})
    no_mask, causal = {"type": "scalar", "value": None}, {"type": "scalar", "value": True}
    args = [no_mask if isinstance(a, dict) and a.get("type") == "tensor" and a.get("tensor_id") == mask_tid else a
            for a in attrs.get("args") or []]
    if len(args) > _CAUSAL_AT:
        args[_CAUSAL_AT] = causal
    else:
        attrs.setdefault("kwargs", {})["is_causal"] = True
    attrs["args"] = args
    attrs[CAUSAL_FROM_MASK] = True


def _dead(candidates: Set[str], ops: Dict[str, Any], order: List[str]) -> Set[str]:
    """The candidates whose every consumer is itself dropped, to a fixed point (dropping one may free its inputs)."""
    _, consumers = producers_and_consumers(ops, order)
    dead: Set[str] = set()
    changed = True
    while changed:
        changed = False
        for uid in candidates - dead:
            outs = (ops.get(uid) or {}).get("output_tensor_ids", [])
            if all(c in dead for t in outs for c in consumers.get(t, [])):
                dead.add(uid)
                changed = True
    return dead


def eliminate_dead_causal_mask_ops(ops: Dict[str, Any], order: List[str]) -> int:
    """Rewrite every attention fed by the causal-mask chain to its causal flag and drop the chain's ops from
    `order` (in place). Returns the number of attentions rewritten."""
    producer, consumers = producers_and_consumers(ops, order)
    rewrites, candidates = [], set()
    for uid in order:
        if (ops.get(uid) or {}).get("op_type") != _SDPA:
            continue
        chain = _mask_chain(uid, ops, producer, consumers)
        if chain is not None:
            rewrites.append(uid)
            candidates.update(chain)
    for uid in rewrites:
        _rewrite_attention(ops[uid])
    dead = _dead(candidates, ops, order)
    if dead:
        order[:] = [u for u in order if u not in dead]
    return len(rewrites)


keeps_main_diagonal = _keeps_main_diagonal
scalar_fill = _scalar_fill
