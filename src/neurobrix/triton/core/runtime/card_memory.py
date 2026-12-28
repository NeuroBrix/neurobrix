"""What a run holds on a card, read from nbxtensor's allocator and from the KV caches the component executors keep.

The figures a re-plan after an out-of-memory error stands on: what the finished components' outputs still hold once every
component is released (`live_on_cards`), what of the card the allocator never handed out (`outside_mb`), and the KV caches
of the components beside the one measured (`kv_on_card`)."""

from __future__ import annotations
from typing import Dict, Iterable, Optional
from neurobrix.core.runtime.replan import first_in_chain

#: on a component executor: the KV caches a request that runs alone takes, kept between requests
#: (triton/flow/autoregressive.py `_get_or_create_kv_cache`)
KV_MEMO = "_kv_cache_memo"
_KV_TENSORS = ("k_pools", "v_pools", "k_scales", "v_scales", "k_zps", "v_zps")


def kv_table(caches, card=None) -> dict:
    """The device tensors of the paged KV `caches` whose layer runs on `card` (every card when None), as a table
    `nbxtensor.memory.weight_bytes` reads: each pool as allocated, whatever its pages hold now."""
    out = {}
    for n, cache in enumerate(caches):
        on = list(getattr(cache, "layer_device", None) or ())
        for kind in _KV_TENSORS:
            for i, t in enumerate(getattr(cache, kind, None) or ()):
                if t is not None and (card is None or (i < len(on) and on[i] == card)):
                    out[f"{n}.{kind}.{i}"] = t
    return out


def kv_on_card(executor, card) -> dict:
    """`kv_table` of the KV caches `executor` holds: the ones it keeps (`KV_MEMO`), its decoder's
    (`_decoder_kv_interceptor`), and its live requests' own (`private_cache.live_caches`)."""
    from neurobrix.triton.flow.private_cache import live_caches
    caches = list(live_caches(executor, getattr(executor, KV_MEMO, None) or {}))
    dec_cache = getattr(getattr(executor, "_decoder_kv_interceptor", None), "cache", None)
    if dec_cache is not None and not any(c is dec_cache for c in caches):
        caches.append(dec_cache)
    return kv_table(caches, card)


def outside_mb(exc: BaseException) -> Optional[float]:
    """The MB of the card nbxtensor's allocator did not hand out when it refused: another process's, and the driver's own
    for this one. Said with the failure, never counted in what the component needs. None where the error does not say."""
    oom = first_in_chain(exc, lambda e: getattr(e, "driver_total", None) and getattr(e, "driver_free", None) is not None
                         and getattr(e, "live", None) is not None)
    if oom is None:
        return None
    return max(0, int(oom.driver_total) - int(oom.driver_free) - int(oom.live)) / (1024 * 1024)


def live_on_cards(devices: Iterable[str]) -> Dict[str, float]:
    """{device: MB} this run's tensors still hold on each card of `devices`, once every component is released: the
    finished components' outputs, which the run keeps and the new plan runs beside."""
    from nbxtensor import memory as nbx_memory
    live = {d: (nbx_memory.bytes_in_use(int(d.split(":")[1])) - nbx_memory.pool_cached_bytes(int(d.split(":")[1])))
            / (1024 * 1024) for d in sorted({str(d) for d in devices}) if ":" in d}
    return {d: mb for d, mb in live.items() if mb > 0.0}
