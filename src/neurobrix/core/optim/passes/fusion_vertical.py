"""fusion_vertical — shared planner for matmul + unary/binary-epilogue fusion.

EXACT-gate pass (policy.py). ENGINE-NEUTRAL half (scoping doc D2):
pure-dict analysis over the shared in-memory graph at the D1 hook
(`GraphExecutor._init_from_dag`, after MoE fusion). It identifies
anchor -> (layout-transparent)* -> unary-epilogue chains and
anchor -> binary-epilogue (hops == 0, alpha == 1) pairs and annotates
the dag; it never rewrites ops and never imports torch.

PER-ENGINE lowering: the triton engine fuses each verified group at
compile time (TritonSequence Phase -0.28, after the swiglu/rope
fusions) into `custom::mm_epilogue` / `custom::addmm_epilogue`, backed
by the SAME `matmul_kernel` / `addmm_kernel` functions with an
`EPILOGUE` tl.constexpr — one launch for unary pairs, and fused dispatch
with `other` for binary `add`/`mul` at `hops == 0`.
"""

from __future__ import annotations

PLAN_KEY = "_optim_fusion_vertical"
PASS_NAME = "fusion_vertical"

_ANCHORS = ("aten::mm", "aten::addmm")

# Unary elementwise epilogues mapped to nbxtensor epilogue names.
_EPILOGUES = {
    "aten::silu": "silu",
    "aten::gelu": "gelu",
    "aten::relu": "relu",
    "aten::tanh": "tanh",
    "aten::sigmoid": "sigmoid",
}

# Binary elementwise epilogues (hops == 0, alpha == 1 only).
_BINARY_EPILOGUES = {
    "aten::add": "add",
    "aten::mul": "mul",
}

# Layout-only metadata ops the chain may traverse: they commute exactly
# with a unary elementwise epilogue (same storage, reinterpreted).
# `_to_copy` / `to` are deliberately ABSENT (they cast).
LAYOUT_TRANSPARENT = frozenset({
    "aten::view", "aten::_unsafe_view", "aten::reshape",
    "aten::unsqueeze", "aten::squeeze", "aten::alias",
    "aten::detach", "aten::clone", "aten::contiguous",
})

_MUTATING_SUFFIX = "_"
_MAX_HOPS = 6


def graph_output(tid: str, graph_outputs, tensors) -> bool:
    """Output-ness is a UNION at the categorizers."""
    if tid in graph_outputs:
        return True
    t = tensors.get(tid)
    return bool(t and t.get("is_output"))


def _gelu_approximate(op: dict) -> str | None:
    """Parse aten::gelu's `approximate` attribute fail-closed to 'tanh'/'none'/None."""
    attrs = op.get("attributes") or {}
    v = attrs.get("approximate")
    if isinstance(v, str):
        return v if v in ("tanh", "none") else None
    kw = (attrs.get("kwargs") or {}).get("approximate")
    if isinstance(kw, dict):
        kw = kw.get("value")
    if kw is not None:
        return kw if kw in ("tanh", "none") else None
    for a in attrs.get("args") or []:
        if isinstance(a, str) and a in ("tanh", "none"):
            return a
        if isinstance(a, dict) and a.get("value") in ("tanh", "none"):
            return a.get("value")
    if v is not None:
        return None
    return "none"


def _binary_attrs_clean(op: dict) -> bool:
    """Accept aten::add/mul only when alpha is absent or unit and no extra kwargs exist."""
    attrs = op.get("attributes") or {}
    if set(attrs.keys()) - {"args", "kwargs", "alpha"}:
        return False
    kwargs = attrs.get("kwargs") or {}
    if set(kwargs.keys()) - {"alpha"}:
        return False
    args = attrs.get("args") or ()
    if len(args) > 3:
        return False
    alpha = attrs.get("alpha", kwargs.get("alpha"))
    if alpha is None and len(args) == 3:
        alpha = args[2]
    if isinstance(alpha, dict):
        if alpha.get("type") not in (None, "scalar"):
            return False
        alpha = alpha.get("value")
    return alpha is None or (not isinstance(alpha, bool) and alpha == 1)


def _match_binary_epilogue(
    nxt: dict,
    tid: str,
    anchor_pos: int,
    producer_pos: dict[str, int],
    tensors: dict,
    graph_outputs: set[str],
    pinned: set[str],
) -> str | None:
    """Validate binary epilogue (hops == 0, unit alpha, same shape, other ready before anchor)."""
    e_outs = nxt.get("output_tensor_ids") or ()
    e_ins = nxt.get("input_tensor_ids") or ()
    if len(e_outs) != 1 or graph_output(e_outs[0], graph_outputs, tensors) or e_outs[0] in pinned:
        return None
    if len(e_ins) != 2 or tid not in e_ins or not _binary_attrs_clean(nxt):
        return None
    other = e_ins[1] if e_ins[0] == tid else e_ins[0]
    if other == tid or other in pinned:
        return None
    if producer_pos.get(other, -1) >= anchor_pos:
        return None
    t_shape = (tensors.get(tid) or {}).get("shape")
    o_shape = (tensors.get(other) or {}).get("shape")
    if t_shape and o_shape and tuple(t_shape) != tuple(o_shape):
        return None
    return other


def _collect_pinned_tids(ops: dict) -> set[str]:
    """Collect tensor IDs pinned by custom:: attribute contracts or in-place mutators."""
    pinned: set[str] = set()

    def collect_ids(node) -> None:
        if isinstance(node, dict):
            tid = node.get("tensor_id")
            if isinstance(tid, str):
                pinned.add(tid)
            for v in node.values():
                collect_ids(v)
        elif isinstance(node, list):
            for v in node:
                collect_ids(v)
            if all(isinstance(x, str) for x in node):
                pinned.update(x for x in node if "::" in x)

    for op in ops.values():
        op_type = str(op.get("op_type", ""))
        if not op_type.startswith("aten::"):
            pinned.update(op.get("input_tensor_ids") or ())
            collect_ids(op.get("attributes", {}))
        elif op_type.endswith(_MUTATING_SUFFIX):
            pinned.update(op.get("input_tensor_ids") or ())
            pinned.update(op.get("output_tensor_ids") or ())
    return pinned


def plan_fusion_vertical(dag: dict) -> dict | None:
    """Identify fusable anchor->epilogue groups and return the plan."""
    ops: dict = dag.get("ops", {})
    tensors: dict = dag.get("tensors", {})
    order = [u for u in dag.get("execution_order", []) if u in ops]
    graph_outputs = set(dag.get("output_tensor_ids") or [])

    consumers: dict[str, list[str]] = {}
    producer_pos: dict[str, int] = {}
    pos_of_uid: dict[str, int] = {}
    for pos, uid in enumerate(order):
        pos_of_uid[uid] = pos
        for tid in ops[uid].get("input_tensor_ids") or []:
            consumers.setdefault(tid, []).append(uid)
        for tid in ops[uid].get("output_tensor_ids") or []:
            producer_pos[tid] = pos

    pinned = _collect_pinned_tids(ops)
    groups: list[dict] = []
    claimed: set[str] = set()

    for uid in order:
        op = ops.get(uid)
        if op is None or op.get("op_type") not in _ANCHORS or uid in claimed:
            continue
        if len(op.get("output_tensor_ids") or []) != 1:
            continue
        cur, hops, epilogue_uid, other_tid = op, 0, None, None
        while hops <= _MAX_HOPS:
            c_outs = cur.get("output_tensor_ids") or []
            if len(c_outs) != 1 or graph_output(c_outs[0], graph_outputs, tensors) or c_outs[0] in pinned:
                break
            cons = consumers.get(c_outs[0], [])
            if len(cons) != 1 or cons[0] in claimed or cons[0] not in ops:
                break
            nxt = ops[cons[0]]
            nxt_type = nxt.get("op_type")
            if nxt_type in _EPILOGUES:
                e_outs = nxt.get("output_tensor_ids") or []
                e_ins = nxt.get("input_tensor_ids") or []
                if (len(e_outs) == 1 and len(e_ins) == 1
                        and not graph_output(e_outs[0], graph_outputs, tensors)
                        and e_outs[0] not in pinned):
                    epilogue_uid = cons[0]
                break
            if nxt_type in _BINARY_EPILOGUES and hops == 0:
                other_tid = _match_binary_epilogue(
                    nxt, c_outs[0], pos_of_uid[uid], producer_pos, tensors, graph_outputs, pinned
                )
                if other_tid is not None:
                    epilogue_uid = cons[0]
                break
            if nxt_type not in LAYOUT_TRANSPARENT:
                break
            cur = nxt
            hops += 1
        if epilogue_uid is None:
            continue
        e_op = ops[epilogue_uid]
        e_type = e_op["op_type"]
        gelu_tanh = False
        if e_type == "aten::gelu":
            approx = _gelu_approximate(e_op)
            if approx is None:
                continue
            gelu_tanh = approx == "tanh"
        entry = {
            "anchor_uid": uid,
            "epilogue_uid": epilogue_uid,
            "epilogue": _EPILOGUES[e_type] if e_type in _EPILOGUES else _BINARY_EPILOGUES[e_type],
            "gelu_tanh": gelu_tanh,
            "via_hops": hops,
        }
        if other_tid is not None:
            entry["other_tid"] = other_tid
        groups.append(entry)
        claimed.update((uid, epilogue_uid))

    return {"pass": PASS_NAME, "groups": groups} if groups else None


def _lower_one_vertical_group(
    group: dict,
    graph_outputs: set[str],
    tensors: dict,
    ops_metadata: dict,
    consumers: dict[str, list[str]],
    rewire: dict[str, str],
    drops: set[str],
) -> bool:
    """Re-verify one planned vertical group on live ops and mutate its anchor in place."""
    a_op = ops_metadata.get(group["anchor_uid"])
    e_op = ops_metadata.get(group["epilogue_uid"])
    if a_op is None or e_op is None or a_op.get("op_type") not in _ANCHORS:
        return False
    e_type = e_op.get("op_type")
    is_binary = e_type in _BINARY_EPILOGUES
    if e_type not in _EPILOGUES and not is_binary:
        return False

    cur, hops, reached = a_op, 0, False
    while hops <= _MAX_HOPS:
        outs = cur.get("output_tensor_ids") or []
        if len(outs) != 1 or graph_output(outs[0], graph_outputs, tensors):
            break
        cons = consumers.get(outs[0], [])
        if len(cons) != 1:
            break
        if cons[0] == group["epilogue_uid"]:
            reached = True
            break
        nxt = ops_metadata.get(cons[0])
        if is_binary or nxt is None or nxt.get("op_type") not in LAYOUT_TRANSPARENT:
            break
        cur = nxt
        hops += 1

    e_outs = e_op.get("output_tensor_ids") or []
    e_ins = e_op.get("input_tensor_ids") or []
    other_tid = group.get("other_tid")
    if not reached or len(e_outs) != 1 or graph_output(e_outs[0], graph_outputs, tensors):
        return False
    chain_tid = (cur.get("output_tensor_ids") or [None])[0]
    if is_binary:
        if hops != 0 or not other_tid or len(e_ins) != 2 or other_tid not in e_ins or chain_tid not in e_ins:
            return False
    elif len(e_ins) != 1:
        return False

    base = a_op["op_type"].split("::")[-1]
    a_op["op_type"] = f"custom::{base}_epilogue"
    kwargs = a_op.setdefault("attributes", {}).setdefault("kwargs", {})
    kwargs["epilogue"] = {"type": "scalar", "value": group["epilogue"]}
    kwargs["approximate"] = {"type": "scalar", "value": "tanh" if group.get("gelu_tanh") else "none"}
    if is_binary:
        kwargs["other"] = {"type": "tensor", "tensor_id": other_tid}
        a_ins = a_op.setdefault("input_tensor_ids", [])
        if other_tid not in a_ins:
            a_ins.append(other_tid)
        rewire[e_outs[0]] = chain_tid
    else:
        rewire[e_outs[0]] = e_ins[0]
    drops.add(group["epilogue_uid"])
    return True


def lower_fusion_vertical_groups(
    plan: dict,
    graph_outputs: set[str],
    tensors: dict,
    ops_metadata: dict,
    execution_order: list[str],
) -> tuple[dict[str, str], set[str], int, int]:
    """Re-verify planned vertical groups on live ops and mutate anchors into `custom::*_epilogue`."""
    consumers: dict[str, list[str]] = {}
    for op_uid in execution_order:
        od = ops_metadata.get(op_uid)
        if od is not None:
            for t in od.get("input_tensor_ids", []):
                consumers.setdefault(t, []).append(op_uid)

    fused, skipped = 0, 0
    rewire: dict[str, str] = {}
    drops: set[str] = set()
    for group in plan.get("groups", []):
        if _lower_one_vertical_group(group, graph_outputs, tensors, ops_metadata, consumers, rewire, drops):
            fused += 1
        else:
            skipped += 1
    return rewire, drops, fused, skipped
