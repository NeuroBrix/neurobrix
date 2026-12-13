"""The KV cache a request owns when it starts while another is alive on the same executor (core/serving/request_scope.py).

A request that runs alone takes the executor's one memoised cache. One that starts beside another cannot: the other holds
its positions in it, and this request's prefill would clear them. It gets a cache of its own, which must fit beside the
live one on the card within what the plan priced, and whose recorded replay plans leave with the request."""
from __future__ import annotations

_UID = "_uid"        # the identity `PagedKVCache.replay_key` carries; the library states it in its key, not as an attribute


def admit(kv_plan) -> None:
    """Refuse by name a second live cache the card cannot hold. The plan prices ONE cache (`kv_cache_plan.memory_bytes`);
    a cache beside the live one needs that much again, free on the card now. ZERO FALLBACK: never an allocation that
    runs into an out-of-memory instead of a refusal."""
    from nbxtensor.memory import device_free_bytes
    need = int(getattr(kv_plan, "memory_bytes", 0) or 0)
    if need <= 0:
        raise RuntimeError(
            "ZERO FALLBACK: a second request cannot get a KV cache of its own beside the live one: the plan prices "
            "none (kv_cache_plan.memory_bytes), so nothing says it fits; run it after the live one")
    free = int(device_free_bytes())
    if need > free:
        raise RuntimeError(
            f"ZERO FALLBACK: a second request needs a KV cache of its own beside the live one: the plan prices "
            f"{need / 2 ** 20:.0f} MB for one cache and the card has {free / 2 ** 20:.0f} MB free; run it after the "
            f"live one, or serve with a smaller context")


def retire_plans_at_end(scope, cache) -> None:
    """The replay plans recorded against `cache` (keyed on its identity, `PagedKVCache.replay_key`) are dropped when the
    request ends: nothing else would, and each interleaved request would leave its plans, graphs and slabs behind."""
    from neurobrix.triton import replay as _replay
    uid = getattr(cache, _UID)

    def drop():
        _replay.drop_plans_by_contribution(lambda c: isinstance(c, tuple) and len(c) >= 5 and c[0] == "kv_decode_paged"
                                           and c[3] == uid)
    scope.at_end(drop)
