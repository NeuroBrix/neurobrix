"""The KV cache a request owns when it starts while another is alive on the same executor (core/serving/request_scope.py).

A request that runs alone takes the executor's one memoised cache. One that starts beside another cannot: the other holds
its positions in it, and this request's prefill would clear them. It gets a cache of its own, admitted against what the
plan priced for BOTH requests, and whose recorded replay plans leave with the request."""
from __future__ import annotations

from typing import Any, List

from neurobrix.core.serving.request_scope import MustWait

_LIVE = "_private_kv_caches"      # on the executor: the private caches of its live requests


def retire_predicate(uid: int, generation=None):
    """Which recorded replay plans belong to the paged cache `uid` (its `replay_key`: kind, splits, batch, uid, generation):
    those of one generation when `generation` is given (a pool growth), of every generation otherwise (its request ended).
    The ONE reading of the key's layout, shared by the growth retirement and the end-of-request drop."""
    return lambda c: (isinstance(c, tuple) and len(c) >= 5 and c[0] == "kv_decode_paged" and c[3] == uid
                      and (generation is None or c[4] == generation))


def live_caches(executor: Any, memo: dict) -> List[Any]:
    """The KV caches the live requests of `executor` hold: its memoised one and the private ones."""
    return [*memo.values(), *executor.__dict__.get(_LIVE, [])]


def lm_headroom(plan: Any, executor: Any, executors: dict) -> int:
    """What the plan priced the language model beyond its KV cache: its activations and overhead (`ComponentMemory`)."""
    name = next((n for n, e in executors.items() if e is executor), None)
    mem = plan.component_memory.get(name)
    if mem is None:
        raise RuntimeError(
            f"ZERO FALLBACK: a second request cannot get a KV cache of its own beside the live one: the plan carries no "
            f"memory figures for the component '{name}' that decodes, so nothing says what it needs beside the live "
            f"request; run it after the live one")
    return max(0, int(mem.activation_bytes) - int(mem.kv_bytes)) + int(mem.overhead_bytes)


def admit(kv_plan, live: List[Any], headroom: int) -> None:
    """Refuse by name a second live cache the card cannot hold. The plan prices ONE cache at its full size
    (`kv_cache_plan.memory_bytes`) and the language model's activations beside it. The newcomer needs its cache at full
    price and a request's activations (`headroom`); each live cache may still grow to its full price, and the bytes it has
    yet to take are not free for the newcomer. What is free on the card now (`device_free_bytes`) must cover the sum.
    ZERO FALLBACK: never an allocation that runs the LIVE request into an out-of-memory instead of a refusal."""
    from nbxtensor.memory import device_free_bytes
    price = int(getattr(kv_plan, "memory_bytes", 0) or 0)
    if price <= 0:
        raise RuntimeError(
            "ZERO FALLBACK: a second request cannot get a KV cache of its own beside the live one: the plan prices "
            "none (kv_cache_plan.memory_bytes), so nothing says it fits; run it after the live one")
    still_to_grow = sum(max(0, price - int(c.held_bytes())) for c in live)
    need = price + int(headroom) + still_to_grow
    free = int(device_free_bytes())
    if need > free:
        raise MustWait(
            f"ZERO FALLBACK: a second request needs a KV cache of its own beside the live one: the plan prices "
            f"{price / 2 ** 20:.0f} MB for one cache, {int(headroom) / 2 ** 20:.0f} MB of activations, and the "
            f"{len(live)} live cache(s) may still take {still_to_grow / 2 ** 20:.0f} MB; that is "
            f"{need / 2 ** 20:.0f} MB and the card has {free / 2 ** 20:.0f} MB free; run it after the live one, or "
            f"serve with a smaller context")


def refuse_beyond_price(kv_plan, cache: Any, prompt_len: int) -> None:
    """Called once the prompt is known, before the prefill allocates: the positions this request will reserve
    (`cache.capacity_for`: the prompt and its decode budget, bounded by the window) must be within the positions the plan
    priced, which is what `admit` checked the card for. A longer reservation is refused by name here, never an allocation
    that runs out of memory or eats the growth the live caches were counted for."""
    priced = int(kv_plan.max_cache_len)
    reserved = int(cache.capacity_for(int(prompt_len)))
    if reserved > priced:
        raise RuntimeError(
            f"ZERO FALLBACK: a second request beside the live one reserves {reserved} KV positions (its {int(prompt_len)}-token "
            f"prompt and its decode budget) and the plan priced {priced}; the card was checked for the priced cache only; "
            f"run it after the live one, or shorten the prompt or the decode budget")


def keep_until_end(scope, executor: Any, cache: Any) -> None:
    """The private `cache` is counted among the executor's live ones, and when its request ends its replay plans are
    dropped (nothing else would: each interleaved request would leave its plans, graphs and slabs behind) and it leaves
    the count."""
    executor.__dict__.setdefault(_LIVE, []).append(cache)

    def end():
        from neurobrix.triton.core.runtime.executor import release_triton_kv_on_executor
        try:
            release_triton_kv_on_executor(executor, cache=cache)
        finally:
            live = executor.__dict__.get(_LIVE)
            if live is not None and cache in live:
                live.remove(cache)
    scope.ends.append(end)
