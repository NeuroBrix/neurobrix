"""The interceptors a graph executor's ops call, read and installed as one value, so a request's KV cache can be put back.

A text request registers the interceptors of its own KV cache on the graph executor it runs (`register_op_interceptors`
on the compiled engine, `register_triton_interceptors` on the Triton one); the ops call whatever is registered. When the
units of two requests interleave on one executor, the request that resumes needs its own back
(core/serving/request_scope.py). Both engines' registrations are named here, once; nothing is kept beyond the two dicts.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

KV_TAKEN = "_kv_wrapper_taken"
Held = Tuple[Dict[str, Any], Dict[str, Any]]
_OPS, _TRITON = "_op_interceptors", "_pending_triton_interceptors"      # as core/runtime/replan.py names them


def held(graph_executor: Any) -> Held:
    """The interceptors `graph_executor`'s ops call now: the compiled engine's, by op type, and the Triton engine's."""
    return (dict(getattr(graph_executor, _OPS, None) or {}), dict(getattr(graph_executor, _TRITON, None) or {}))


def hold(graph_executor: Any, state: Held) -> None:
    """Install what `held` returned, through the executor's own registration (its followers hear of it too)."""
    ops, triton = state
    if ops:
        graph_executor.register_op_interceptors(ops)
    if triton:
        graph_executor.register_triton_interceptors(triton)


def follow_registrations(graph_executor: Any, key: str, *, op_uid=None, op_uid_drop=None, op=None, triton=None) -> None:
    """Register follower callbacks on `graph_executor` under `key`."""
    for attr, fn in (
        ("_op_uid_followers", op_uid),
        ("_op_uid_drop_followers", op_uid_drop),
        ("_op_followers", op),
        ("_triton_followers", triton),
    ):
        if fn is not None:
            graph_executor.__dict__.setdefault(attr, {})[key] = fn


def drop_uid_interceptors(graph_executor: Any, op_uids) -> int:
    """Remove per-op_uid interceptors (preserving OpLevelTilingEngine's `_op_uid_planned`) from
    `_op_uid_interceptors` and `_pending_triton_uid_interceptors`, invalidate any compiled or
    Triton sequence that held them so no `CompiledOp.func` closure or `SequenceGraph` retains the
    released interceptor or its device pools, and notify `_op_uid_drop_followers`."""
    planned = getattr(graph_executor, "_op_uid_planned", None) or ()
    targets = [u for u in op_uids if u not in planned]
    if not targets:
        return 0
    ex_dict = getattr(graph_executor, "__dict__", None) or {}
    uid_map = ex_dict.get("_op_uid_interceptors")
    pending = ex_dict.get("_pending_triton_uid_interceptors")
    cseq = getattr(graph_executor, "_compiled_seq", None)
    tseq = getattr(graph_executor, "_triton_seq", None)
    cuids = getattr(cseq, "_op_uid_interceptors", None) or ()
    tuids = getattr(tseq, "_op_uid_interceptors", None) or ()
    dropped = 0
    for uid in targets:
        hit = isinstance(uid_map, dict) and uid_map.pop(uid, None) is not None
        hit = (isinstance(pending, dict) and pending.pop(uid, None) is not None) or hit
        if hit or uid in cuids or uid in tuids:
            dropped += 1
    if dropped:
        if cseq is not None:
            drop_slots = getattr(cseq, "drop_slots", None)
            if callable(drop_slots):
                drop_slots(weights=True)
            ex_dict["_compiled_seq"] = None
        ex_dict["_interceptors_dirty"] = True
        if tseq is not None:
            drop_triton = getattr(graph_executor, "_drop_triton_sequence", None)
            if callable(drop_triton):
                drop_triton()
    drop_followers = getattr(graph_executor, "_op_uid_drop_followers", None)
    if drop_followers:
        for follow in list(drop_followers.values()):
            follow(targets)
    return dropped
