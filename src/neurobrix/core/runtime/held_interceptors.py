"""The interceptors a graph executor's ops call, read and installed as one value, so a request's KV cache can be put back.

A text request registers the interceptors of its own KV cache on the graph executor it runs (`register_op_interceptors`
on the compiled engine, `register_triton_interceptors` on the Triton one); the ops call whatever is registered. When the
units of two requests interleave on one executor, the request that resumes needs its own back
(core/serving/request_scope.py). Both engines' registrations are named here, once; nothing is kept beyond the two dicts.
"""
from __future__ import annotations

import weakref
from typing import Any, Dict, Tuple

KV_TAKEN = "_kv_wrapper_taken"
Held = Tuple[Dict[str, Any], Dict[str, Any]]
_OPS, _TRITON = "_op_interceptors", "_pending_triton_interceptors"      # as core/runtime/replan.py names them
_RELEASED_OWNERS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def mark_released(owner: Any) -> None:
    """Record that a KV wrapper, interceptor, or cache has been released so `hold()` will never re-install it."""
    if owner is None:
        return
    try:
        _RELEASED_OWNERS.add(owner)
    except TypeError:
        pass


def is_released_interceptor(fn: Any) -> bool:
    """True when `fn` is a bound method whose owner or owner's cache was marked released."""
    owner = getattr(fn, "__self__", None)
    if owner is None:
        return False
    try:
        if owner in _RELEASED_OWNERS:
            return True
    except TypeError:
        pass
    cache = getattr(owner, "cache", None)
    if cache is not None:
        try:
            if cache in _RELEASED_OWNERS:
                return True
        except TypeError:
            pass
    return False


def owned_by(fn: Any, owner: Any) -> bool:
    """True when `fn` belongs to `owner` (directly as `__self__` or via `__self__.cache`)."""
    if fn is None or owner is None:
        return False
    self_obj = getattr(fn, "__self__", None)
    if self_obj is owner:
        return True
    if self_obj is not None and getattr(self_obj, "cache", None) is owner:
        return True
    return False


def held(graph_executor: Any) -> Held:
    """The interceptors `graph_executor`'s ops call now: the compiled engine's, by op type, and the Triton engine's."""
    return (dict(getattr(graph_executor, _OPS, None) or {}), dict(getattr(graph_executor, _TRITON, None) or {}))


def hold(graph_executor: Any, state: Held) -> None:
    """Install what `held` returned, through the executor's own registration (its followers hear of it too).
    Interceptors bound to a released KV cache/wrapper are skipped so a stale snapshot never restores a retired cache."""
    ops, triton = state
    live_ops = {t: fn for t, fn in (ops or {}).items() if not is_released_interceptor(fn)}
    live_triton = {t: fn for t, fn in (triton or {}).items() if not is_released_interceptor(fn)}
    if live_ops:
        graph_executor.register_op_interceptors(live_ops)
    if live_triton:
        graph_executor.register_triton_interceptors(live_triton)


def follow_registrations(graph_executor: Any, key: str, *, op_uid=None, op_uid_drop=None,
                         op=None, op_drop=None, triton=None, triton_drop=None) -> None:
    """Register follower callbacks on `graph_executor` under `key`."""
    for attr, fn in (
        ("_op_uid_followers", op_uid),
        ("_op_uid_drop_followers", op_uid_drop),
        ("_op_followers", op),
        ("_op_drop_followers", op_drop),
        ("_triton_followers", triton),
        ("_triton_drop_followers", triton_drop),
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


def drop_op_interceptors(graph_executor: Any, op_types, *, owner: Any = None) -> int:
    """Remove per-op_type compiled interceptors from `_op_interceptors` (if `owner` is given, only
    entries whose callable belongs to `owner`), invalidate `_compiled_seq`, and notify
    `_op_drop_followers`."""
    raw_types = list(dict.fromkeys(op_types))
    if not raw_types:
        return 0
    ex_dict = getattr(graph_executor, "__dict__", None) or {}
    op_map = ex_dict.get(_OPS)
    cseq = getattr(graph_executor, "_compiled_seq", None)
    cseq_map = getattr(cseq, "_op_interceptors", None) or {}
    targets = []
    dropped = 0
    for op_type in raw_types:
        fn = op_map.get(op_type) if isinstance(op_map, dict) else None
        cfn = cseq_map.get(op_type) if isinstance(cseq_map, dict) else None
        if owner is not None:
            in_map = owned_by(fn, owner)
            in_cseq = owned_by(cfn, owner)
            if not (in_map or in_cseq):
                continue
            if in_map:
                op_map.pop(op_type, None)
            targets.append(op_type)
            dropped += 1
        else:
            hit = isinstance(op_map, dict) and op_map.pop(op_type, None) is not None
            targets.append(op_type)
            if hit or op_type in cseq_map:
                dropped += 1
    if dropped:
        if cseq is not None:
            drop_slots = getattr(cseq, "drop_slots", None)
            if callable(drop_slots):
                drop_slots(weights=True)
            ex_dict["_compiled_seq"] = None
        ex_dict["_interceptors_dirty"] = True
    drop_followers = getattr(graph_executor, "_op_drop_followers", None)
    if drop_followers and (targets or owner is None):
        fwd = targets if owner is not None else raw_types
        if fwd:
            for follow in list(drop_followers.values()):
                follow(fwd, owner=owner)
    return dropped


def drop_triton_interceptors(graph_executor: Any, op_types, *, owner: Any = None) -> int:
    """Remove per-op_type Triton interceptors from `_pending_triton_interceptors` (if `owner` is
    given, only entries whose callable belongs to `owner`), invalidate `_triton_seq`, and notify
    `_triton_drop_followers`."""
    raw_types = list(dict.fromkeys(op_types))
    if not raw_types:
        return 0
    ex_dict = getattr(graph_executor, "__dict__", None) or {}
    triton_map = ex_dict.get(_TRITON)
    tseq = getattr(graph_executor, "_triton_seq", None)
    tseq_map = getattr(tseq, "_op_interceptors", None) or {}
    targets = []
    dropped = 0
    for op_type in raw_types:
        fn = triton_map.get(op_type) if isinstance(triton_map, dict) else None
        tfn = tseq_map.get(op_type) if isinstance(tseq_map, dict) else None
        if owner is not None:
            in_map = owned_by(fn, owner)
            in_tseq = owned_by(tfn, owner)
            if not (in_map or in_tseq):
                continue
            if in_map:
                triton_map.pop(op_type, None)
            targets.append(op_type)
            dropped += 1
        else:
            hit = isinstance(triton_map, dict) and triton_map.pop(op_type, None) is not None
            targets.append(op_type)
            if hit or op_type in tseq_map:
                dropped += 1
    if dropped:
        if tseq is not None:
            drop_triton = getattr(graph_executor, "_drop_triton_sequence", None)
            if callable(drop_triton):
                drop_triton()
    drop_followers = getattr(graph_executor, "_triton_drop_followers", None)
    if drop_followers and (targets or owner is None):
        fwd = targets if owner is not None else raw_types
        if fwd:
            for follow in list(drop_followers.values()):
                follow(fwd, owner=owner)
    return dropped


def retire_kv_owner(ex: Any, *, owner: Any = None, cache: Any = None) -> None:
    """Mark `owner` and `cache` released (blocking stale `hold()` restores) and clear `KV_TAKEN` if it points to them."""
    mark_released(owner)
    mark_released(cache)
    ex_dict = getattr(ex, "__dict__", None)
    if ex_dict is None:
        return
    taken = ex_dict.get(KV_TAKEN)
    if (
        (owner is not None and taken is owner)
        or (cache is not None and (taken is cache or getattr(taken, "cache", None) is cache))
    ):
        ex_dict.pop(KV_TAKEN, None)


def owned_op_types(ex_dict: dict, map_attr: str, seq_attr: str, owner: Any, cache: Any = None) -> list:
    """Return distinct op_types registered on `ex_dict[map_attr]` or `ex_dict[seq_attr]._op_interceptors` owned by `owner`/`cache`."""
    target = owner if owner is not None else cache
    if target is None:
        return []
    out = []
    for mapping in (ex_dict.get(map_attr), getattr(ex_dict.get(seq_attr), "_op_interceptors", None)):
        if isinstance(mapping, dict):
            for t, fn in mapping.items():
                if (owned_by(fn, target) or (cache is not None and owned_by(fn, cache))) and t not in out:
                    out.append(t)
    return out


def park_kv_holder(kv_tier: Any, cache: Any, holder: Any, owner: Any) -> None:
    """Park a live KV `holder` in `kv_tier` if eligible, and unconditionally clear `holder` on `cache`/`owner`."""
    if kv_tier is not None and cache is not None and holder is not None:
        if not getattr(cache, "spilled", False) and hasattr(cache, "tier_length") and cache.tier_length():
            kv_tier.park(holder.token_ids, cache)
    if cache is not None and hasattr(cache, "holder"):
        cache.holder = None
    if owner is not None and hasattr(owner, "holder"):
        owner.holder = None


def drop_uid_owner(ex: Any, ex_dict: dict, owner: Any, extra_uids=()) -> None:
    """Drop all op_uid interceptors owned by `owner` on `ex`, refusing by name if `drop_op_uid_interceptors` is missing."""
    uids = list(extra_uids)
    mappings = (
        ex_dict.get("_op_uid_interceptors"),
        ex_dict.get("_pending_triton_uid_interceptors"),
        getattr(ex_dict.get("_compiled_seq"), "_op_uid_interceptors", None),
        getattr(ex_dict.get("_triton_seq"), "_op_uid_interceptors", None),
    )
    for mapping in mappings:
        for u, fn in (mapping or {}).items():
            if getattr(fn, "__self__", None) is owner and u not in uids:
                uids.append(u)
    if uids:
        drop_fn = getattr(ex, "drop_op_uid_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(
                f"ZERO FALLBACK: executor {type(ex).__name__} holds op_uid interceptor(s) "
                f"{uids[:4]} for {type(owner).__name__} but lacks drop_op_uid_interceptors")
        drop_fn(uids)


def drop_type_owner(ex: Any, ex_dict: dict, *, map_attr: str, seq_attr: str, drop_method: str,
                    owner: Any = None, cache: Any = None) -> None:
    """Drop op_type interceptors owned by `owner`/`cache` through `ex.<drop_method>` (or directly on stubs)."""
    target = owner if owner is not None else cache
    rm_types = owned_op_types(ex_dict, map_attr, seq_attr, owner, cache=cache)
    if rm_types:
        drop_fn = getattr(ex, drop_method, None)
        if drop_fn is not None:
            drop_fn(rm_types, owner=target)
        elif drop_method == "drop_triton_interceptors":
            drop_triton_interceptors(ex, rm_types, owner=target)
        else:
            drop_op_interceptors(ex, rm_types, owner=target)
