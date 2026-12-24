"""The SDPA K / V layout pass: records on every attention op whether its K (and V) input arrives transposed, read from
the graph's own transpose chain and cross-checked against the recorded shapes (`GraphExecutor._mark_sdpa_k_layout`
states why: a shape test is undecidable at seq_len == head_dim).

A graph CUT for layer_streaming (`prism.layer_partition.build_segment_graph`) turns each seam tensor into a
producer-less input that names what it aliases (`seam_alias_of`). The chain that made K stops there, inside the piece,
so the walk cannot count the transposes before the seam: read as "the end of the chain" it said K was not transposed
while the shapes said it was (Qwen2.5-Coder-7B compiled refused at seq 23, and at seq 64 the layout was silently
wrong). At a seam the walk takes the layout the WHOLE graph recorded at load (the segment's ops are copies of the
whole graph's, attributes included), still cross-checked against the shapes; a piece that reaches a seam with no
recorded layout is refused by name."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Union

#: the walk reached a seam alias of a cut graph: the chain continues in another piece
CUT = "cut"
_RECORDED = {1: "nbx_k_pre_transposed", 2: "nbx_v_pre_transposed"}
_NAME = {1: "K", 2: "V"}
Walked = Union[bool, None, str]


def _shape_of(tensors: Dict[str, Any], tid: str) -> Optional[List[Any]]:
    shape = (tensors.get(tid) or {}).get("shape")
    return list(shape) if isinstance(shape, (list, tuple)) else None


def _swaps_last_two(tensors: Dict[str, Any], op: Dict[str, Any], in_tid: str) -> bool:
    """Whether the transpose `op` swaps the last two axes of its input `in_tid`."""
    from neurobrix.core.runtime.op_arguments import op_argument, positional_scalars
    in_shape = _shape_of(tensors, in_tid)
    if not in_shape:
        return False
    rank = len(in_shape)
    attrs = op.get("attributes") or {}
    d0 = op_argument(attrs, "dim0", 1, op="aten::transpose", when_none=None)
    d1 = op_argument(attrs, "dim1", 2, op="aten::transpose", when_none=None)
    dims = (d0, d1) if (d0 is not None and d1 is not None) else positional_scalars(attrs)
    if len(dims) != 2 or not all(isinstance(d, int) and not isinstance(d, bool) for d in dims):
        return False
    return {d + rank if d < 0 else d for d in dims} == {rank - 2, rank - 1}


def walk(dag: Dict[str, Any], producer: Dict[str, str], tid: str, passthrough: Iterable[str]) -> Walked:
    """True / False when the chain that made `tid` is understood (an odd count of last-two-axes transposes = True),
    None when it is not, CUT when it reaches a seam alias of a cut graph before its end."""
    ops, tensors = dag.get("ops", {}), dag.get("tensors", {})
    swaps = 0
    for _ in range(16):
        uid = producer.get(tid)
        if uid is None:
            return CUT if (tensors.get(tid) or {}).get("seam_alias_of") else swaps % 2 == 1
        op = ops[uid]
        ins = op.get("input_tensor_ids", [])
        if op.get("op_type", "") == "aten::transpose":
            if not ins:
                return None
            swaps += _swaps_last_two(tensors, op, ins[0])
        elif op.get("op_type", "") not in passthrough:
            return swaps % 2 == 1                  # an op that ends the chain
        if not ins:
            return swaps % 2 == 1
        tid = ins[0]
    return None


def witness(q_shape: Optional[List[Any]], x_shape: Optional[List[Any]]) -> Optional[bool]:
    """What the recorded shapes say of an operand's layout when the build settles it (Q's head_dim where the operand's
    own seq belongs = transposed), else None."""
    if not (q_shape and x_shape and len(q_shape) == 4 and len(x_shape) == 4 and q_shape[-1] != q_shape[-2]):
        return None
    if x_shape[-2] == q_shape[-1] and x_shape[-1] != q_shape[-1]:
        return True
    if x_shape[-1] == q_shape[-1]:
        return False
    return None


def _decide(uid: str, op: Dict[str, Any], pos: int, walked: Walked, seen: Optional[bool], shapes: str) -> bool:
    """The operand's layout from the walk and the shape witness, refusing by name when they disagree or settle
    nothing; at a seam the whole graph's recorded layout stands for the walk."""
    name = _NAME[pos]
    if walked == CUT:
        recorded = (op.get("attributes") or {}).get(_RECORDED[pos])
        if recorded is None:
            raise RuntimeError(
                f"SDPA {uid}: {name} reaches a seam of a cut graph and the op carries no layout recorded on the whole "
                f"graph ({_RECORDED[pos]}): this piece cannot tell whether {name} is pre-transposed. Refusing to "
                f"guess; the whole graph's layout pass must run before it is cut.")
        walked = bool(recorded)
    if walked is None and seen is None:
        raise RuntimeError(
            f"SDPA {uid}: cannot tell whether {name} is pre-transposed. The producer chain is not one this pass "
            f"understands and the recorded shapes {shapes} do not settle it. Refusing to guess: guessing here is "
            f"what silently transposed attention at seq_len == head_dim.")
    if walked is not None and seen is not None and walked != seen:
        raise RuntimeError(
            f"SDPA {uid}: the graph's transpose chain says {name} is {'' if walked else 'not '}pre-transposed while "
            f"the recorded shapes {shapes} say the opposite. One of the two is wrong and neither may be preferred "
            f"silently.")
    return bool(walked if walked is not None else seen)


def mark_sdpa_layout(dag: Dict[str, Any], op_types: Iterable[str], passthrough: Iterable[str]) -> None:
    """Record `nbx_k_pre_transposed` (and `nbx_v_pre_transposed` when the op takes V) on every op of `op_types`."""
    ops, tensors = dag.get("ops", {}), dag.get("tensors", {})
    op_types, passthrough = tuple(op_types), frozenset(passthrough)
    producer = {tid: uid for uid, op in ops.items() for tid in op.get("output_tensor_ids", [])}
    for uid, op in ops.items():
        ins = op.get("input_tensor_ids", [])
        if op.get("op_type") not in op_types or len(ins) < 2:
            continue
        q_shape = _shape_of(tensors, ins[0])
        decided = {}
        for pos in (1, 2)[:len(ins) - 1]:
            x_shape = _shape_of(tensors, ins[pos])
            decided[pos] = _decide(uid, op, pos, walk(dag, producer, ins[pos], passthrough),
                                   witness(q_shape, x_shape), f"{q_shape} / {x_shape}")
        attrs = op.setdefault("attributes", {})
        for pos, value in decided.items():
            attrs[_RECORDED[pos]] = value
