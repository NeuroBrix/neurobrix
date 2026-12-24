"""Per-card KV cache accounting and block-sharded weight attribution for PrismSolver."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


def cut_beside_the_cache(cut, room_bytes: int, wanted_bytes: int):
    """The cut (`cut(room) -> Partition`, `LayerPartitioner.hybrid`) of a decoder that holds pieces between runs, with
    `wanted_bytes` of `room_bytes` left to its KV cache; half, then a quarter of them where no cut fits beside them all;
    none at last, a cut that must then hold a piece. None: the plain cut stays. Pieces held to the last byte left an
    answer of unnamed length 50 positions on a 16 GB card, where the plain cut left thousands."""
    wanted = max(0, int(wanted_bytes))
    for left in (wanted, wanted // 2, wanted // 4):
        if 0 < left < room_bytes:
            part = cut(room_bytes - left)
            if part.fits and len(part.segments) > 1 and not (part.chunks or part.swapped):
                return part
    part = cut(room_bytes)
    return part if part.fits and part.resident else None


def fgp_per_card_weights_bytes(
    parse_blocks_fn, container, comp_name: str, mem, shard_map: Dict[str, str],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Per-card compute-dtype weight bytes and block counts for a block-sharded (`fgp:`) component."""
    if container is None or not shard_map:
        return {}, {}
    blocks = parse_blocks_fn(container, comp_name)
    block_sizes = blocks.get("block_sizes") or {}
    block_keys_map = blocks.get("blocks") or {}
    non_block_mb = float(blocks.get("non_block_mb") or 0.0)
    non_block_keys = blocks.get("non_block_keys") or []
    disk_mb = sum(block_sizes.values()) + non_block_mb
    if disk_mb <= 0:
        return {}, {}
    scale = float(mem.weight_bytes) / (disk_mb * 1024 * 1024)
    weights_by_card: Dict[str, float] = {}
    blocks_by_card: Dict[str, int] = {}
    for b_num, keys in block_keys_map.items():
        dev = next((shard_map.get(k) for k in keys if k in shard_map), None)
        if dev is not None:
            weights_by_card[dev] = weights_by_card.get(dev, 0.0) + float(block_sizes.get(b_num, 0.0)) * 1024 * 1024 * scale
            blocks_by_card[dev] = blocks_by_card.get(dev, 0) + 1
    _add_non_block_weights(weights_by_card, non_block_mb, non_block_keys, shard_map, scale)
    return {d: int(b) for d, b in weights_by_card.items()}, blocks_by_card


def _add_non_block_weights(
    weights_by_card: Dict[str, float], non_block_mb: float, non_block_keys: list,
    shard_map: Dict[str, str], scale: float,
) -> None:
    """Distribute non-block weight bytes proportionally across cards holding those keys."""
    if non_block_mb <= 0 or not non_block_keys:
        return
    nb_counts: Dict[str, int] = {}
    for k in non_block_keys:
        dev = shard_map.get(k)
        if dev is not None:
            nb_counts[dev] = nb_counts.get(dev, 0) + 1
    nb_total = sum(nb_counts.values())
    if nb_total <= 0:
        return
    nb_bytes = non_block_mb * 1024 * 1024 * scale
    for dev, cnt in nb_counts.items():
        weights_by_card[dev] = weights_by_card.get(dev, 0.0) + nb_bytes * (cnt / nb_total)


def _component_cost_on_card(
    name: str, m: Any, d_name: str, dev: Any, fgp_cache: Dict[str, Dict[str, int]],
    lm: str, kv_already_counted: int, is_unified_fn, profile,
) -> int:
    """Return held bytes of component `name` on card `d_name`."""
    if name in fgp_cache:
        cost = int(fgp_cache[name].get(d_name, 0) + m.activation_bytes + m.overhead_bytes)
    elif isinstance(dev, str) and dev.startswith("zero3:") and not is_unified_fn(dev, profile):
        cost = int(m.activation_bytes + m.overhead_bytes)
    else:
        cost = int(m.total_bytes)
    return max(cost - int(kv_already_counted), 0) if name == lm else cost


def _build_fgp_weight_cache(component_memory, unloaded, strat_allocs, container, fgp_weights_fn):
    """Precompute per-card weight bytes for every block-sharded component."""
    cache: Dict[str, Dict[str, int]] = {}
    for name, m in component_memory.items():
        if name in unloaded:
            continue
        alloc = strat_allocs.get(name)
        dev = alloc[0] if isinstance(alloc, tuple) else alloc
        smap = alloc[1] if isinstance(alloc, tuple) and len(alloc) >= 2 else None
        if isinstance(dev, str) and dev.startswith("fgp:") and smap:
            cache[name], _ = fgp_weights_fn(container, name, m, smap)
    return cache


def per_card_kv_accounting(
    *, lm: Optional[str], strat_name: str, strat_allocs: Dict, component_memory: Dict,
    cards, profile, kv_already_counted: int, container,
    fgp_weights_fn, unloaded: set, alloc_devices_fn,
    loads_on_demand: bool, phase_peak_fn, is_unified_fn,
) -> Optional[Tuple[Dict[str, int], Dict[str, float]]]:
    """Per-card (held_bytes, kv_layer_share) when a decoder's blocks are spread over several cards (`fgp:`)."""
    if not cards or len(cards) <= 1 or container is None or lm is None or lm not in strat_allocs:
        return None
    lm_alloc = strat_allocs[lm]
    lm_dev = lm_alloc[0] if isinstance(lm_alloc, tuple) else lm_alloc
    lm_smap = lm_alloc[1] if isinstance(lm_alloc, tuple) and len(lm_alloc) >= 2 else None
    if not (isinstance(lm_dev, str) and lm_dev.startswith("fgp:") and lm_smap):
        return None
    lm_mem = component_memory.get(lm)
    if lm_mem is None:
        return None
    _, lm_blocks = fgp_weights_fn(container, lm, lm_mem, lm_smap)
    total_blocks = sum(lm_blocks.values())
    if total_blocks <= 0:
        return None
    card_names = [d.device_string for d in cards]
    kv_share = {d: lm_blocks.get(d, 0) / total_blocks for d in card_names}
    fgp_cache = _build_fgp_weight_cache(component_memory, unloaded, strat_allocs, container, fgp_weights_fn)
    held_by_card: Dict[str, int] = {}
    for d_name in card_names:
        costs: Dict[str, int] = {}
        for name, m in component_memory.items():
            if name in unloaded:
                continue
            alloc = strat_allocs.get(name)
            if alloc is None or d_name not in alloc_devices_fn(alloc):
                continue
            dev = alloc[0] if isinstance(alloc, tuple) else alloc
            costs[name] = _component_cost_on_card(
                name, m, d_name, dev, fgp_cache, lm, kv_already_counted, is_unified_fn, profile,
            )
        held_by_card[d_name] = phase_peak_fn(container, costs) if loads_on_demand else sum(costs.values())
    return held_by_card, kv_share


def clamp_remaining_by_card_kv(
    remaining: int, kv_only, per_card_kv, kv_capacity_fn,
) -> int:
    """Clamp total remaining KV room by the tightest per-card block-sharded KV headroom."""
    if per_card_kv is None:
        return remaining
    held_by_card, kv_share = per_card_kv
    caps = [
        int(max(kv_capacity_fn(d) - held_by_card[d.device_string], 0)
            / kv_share[d.device_string])
        for d in kv_only if kv_share.get(d.device_string, 0.0) > 0
    ]
    return min(remaining, min(caps)) if caps else remaining


def finalize_rung_kv_room(
    per_card_fn, kv_capacity_fn,
    strat_name, strat_allocs, component_memory, kv_only, profile,
    kv_already_counted, container, remaining: int,
):
    """(the per-card KV accounting where the cache spans cards, else None; the remaining KV room for `_solve_at_rung`,
    clamped by it)."""
    per_card_kv = (
        per_card_fn(strat_name, strat_allocs, component_memory, kv_only, profile, kv_already_counted, container=container)
        if kv_only and len(kv_only) > 1 else None
    )
    remaining = clamp_remaining_by_card_kv(remaining, kv_only, per_card_kv, kv_capacity_fn)
    return per_card_kv, remaining


def kv_stage_reserve(remaining: int, cards, kv_share: Optional[Dict[str, float]], room_of, layers: int, page_bytes_of,
                     stage_fn) -> Tuple[int, Dict[str, int]]:
    """(the room a served decode cache is sized from once each card it lives on keeps the staging buffer its KV host
    tier copies go through, each card's buffer). One point before the cache is sized, one card as several:

    * the buffer is the branch's `kv_stage_bytes` (`stage_fn(layers, k_page_bytes, v_page_bytes, pages)`), which stops
      growing past one buffer: it is given the pages the room holds BEFORE the reserve, never a loop;
    * of the layers each card holds: the model's on one card (`kv_share` None), `kv_share` of them on each card the
      decoder's blocks are spread over - never the model's total on every card;
    * `page_bytes_of(card)`: (K, V) bytes of one layer's page on that card; `room_of(card)`: what its cache may take
      there before the reserve, the per-card clamp read again with the buffer off it."""
    remaining = max(int(remaining), 0)
    if not cards or int(layers) <= 0:
        return remaining, {}
    if kv_share is None:
        on_card = {cards[0].device_string: int(layers)}
    else:
        # a share is the card's blocks over the decoder's: its layers rounded UP (a float's last bit never drops one)
        on_card = {d.device_string: math.ceil(round(kv_share[d.device_string] * int(layers), 6))
                   for d in cards if kv_share.get(d.device_string, 0.0) > 0}
    by_card: Dict[str, int] = {}
    for d in cards:
        n = on_card.get(d.device_string, 0)
        if n <= 0:
            continue
        kb, vb = page_bytes_of(d)
        pages = remaining // (int(layers) * (int(kb) + int(vb)))
        by_card[d.device_string] = int(stage_fn(n, int(kb), int(vb), int(pages)))
    after = remaining - sum(by_card.values())
    if kv_share is not None:
        for d in cards:
            share = kv_share.get(d.device_string, 0.0)
            if share > 0:
                after = min(after, int(max(room_of(d) - by_card.get(d.device_string, 0), 0) / share))
    return max(after, 0), by_card


def compute_kv_floor_bytes(defaults: dict, max_context: Optional[int], token_bytes: int) -> int:
    """Compute served KV floor bytes bounded by optional `--max-context`."""
    from neurobrix.core.state.price import kv_min_tokens, DEFAULT_PROMPT_MARGIN
    floor_tokens = kv_min_tokens(defaults.get("max_tokens") or 0, defaults.get("prompt_margin", DEFAULT_PROMPT_MARGIN), True)
    if max_context is not None:
        floor_tokens = min(floor_tokens, max_context)
    return floor_tokens * token_bytes


def extract_max_context(input_config) -> Optional[int]:
    """Return validated `--max-context` cap from `input_config`, or None when uncapped."""
    from neurobrix.core.state.price import validate_max_context
    return validate_max_context(getattr(input_config, "max_context", None))


def make_pages_policy_decision(memory_bytes: int):
    """Construct the standard pages PolicyDecision for a fitting KV cache."""
    from neurobrix.core.state.policy import PolicyDecision
    return PolicyDecision("pages", f"pages: the whole cache fits ({memory_bytes / 2**20:,.0f} MB)")
