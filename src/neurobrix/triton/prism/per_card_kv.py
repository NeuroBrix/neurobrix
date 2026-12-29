"""Per-card KV cache accounting and block-sharded weight attribution for PrismSolver."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


def chosen_kv_quant(solver) -> str:
    """The format this request keeps its decode cache in (`InputConfig.kv_quant`, the user's `--kv-quant`)."""
    return str(getattr(getattr(solver, "_input_config", None), "kv_quant", None) or "none")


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
    *, lm_name: Optional[str] = None, kv_declared_fn=None,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Per-card compute-dtype weight bytes and KV cache share weight (sum of `k_dim + v_dim` of each card's blocks
    when the LM KV declaration specifies per-layer widths, else layer counts) for a block-sharded (`fgp:`) component."""
    if container is None or not shard_map:
        return {}, {}
    layer_weights = None
    if kv_declared_fn is not None and comp_name == lm_name:
        declared = kv_declared_fn(container)
        if declared is not None and declared[1].get("per_layer") is not None:
            from neurobrix.core.state.price import kv_layer_dims
            kd, vd = kv_layer_dims(declared[1])
            layer_weights = [k + v for k, v in zip(kd, vd)]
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
    layers_by_card: Dict[str, int] = {}
    kv_layers = blocks["kv_layers"]
    block_dev: Dict[Any, str] = {}
    for b_num, keys in block_keys_map.items():
        dev = next((shard_map.get(k) for k in keys if k in shard_map), None)
        if dev is not None:
            block_dev[b_num] = dev
            weights_by_card[dev] = weights_by_card.get(dev, 0.0) + float(block_sizes.get(b_num, 0.0)) * 1024 * 1024 * scale
    use_weights = layer_weights is not None and len(layer_weights) == sum(int(c) for c in kv_layers.values())
    cursor = 0
    for b_num, count in kv_layers.items():
        cnt = int(count)
        dev = block_dev.get(b_num)
        if dev is not None and cnt > 0:
            w = sum(int(x) for x in layer_weights[cursor:cursor + cnt]) if use_weights else cnt
            layers_by_card[dev] = layers_by_card.get(dev, 0) + w
        cursor += cnt
    _add_non_block_weights(weights_by_card, non_block_mb, non_block_keys, shard_map, scale)
    return {d: int(b) for d, b in weights_by_card.items()}, layers_by_card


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
    duplex_by_comp: Optional[Dict[str, int]] = None,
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
    _, lm_layers = fgp_weights_fn(container, lm, lm_mem, lm_smap)
    total_layers = sum(lm_layers.values())
    if total_layers <= 0:
        return None
    card_names = [d.device_string for d in cards]
    kv_share = {d: lm_layers.get(d, 0) / total_layers for d in card_names}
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
        duplex_on_card = sum(
            int(b) for comp_n, b in (duplex_by_comp or {}).items()
            if comp_n in strat_allocs and d_name in alloc_devices_fn(strat_allocs[comp_n])
        )
        held_by_card[d_name] = (phase_peak_fn(container, costs) if loads_on_demand else sum(costs.values())) + duplex_on_card
    return held_by_card, kv_share


def clamp_remaining_by_card_kv(
    remaining: int, kv_only, bounded, per_card_kv, kv_capacity_fn,
    duplex_extra: int = 0,
) -> int:
    """Clamp total remaining KV room by the tightest per-card block-sharded KV headroom."""
    if per_card_kv is None:
        return remaining
    held_by_card, kv_share = per_card_kv
    if any(kv_share.get(d.device_string, 0.0) <= 0 and held_by_card[d.device_string] > kv_capacity_fn(d, bounded) for d in kv_only):
        return 0
    caps = [
        int(max(kv_capacity_fn(d, bounded) - held_by_card[d.device_string], 0)
            / kv_share[d.device_string])
        for d in kv_only if kv_share.get(d.device_string, 0.0) > 0
    ]
    return min(remaining, min(caps) + int(duplex_extra)) if caps else remaining


def finalize_rung_kv_room(
    per_card_fn, kv_capacity_fn,
    strat_name, strat_allocs, component_memory, kv_only, profile,
    kv_already_counted, container, remaining: int, bounded,
    duplex_extra: int = 0,
):
    """Compute optional per-card KV accounting and clamp remaining KV room for `_solve_at_rung`."""
    per_card_kv = (
        per_card_fn(strat_name, strat_allocs, component_memory, kv_only, profile, kv_already_counted, container=container)
        if kv_only and len(kv_only) > 1 else None
    )
    remaining = clamp_remaining_by_card_kv(remaining, kv_only, bounded, per_card_kv, kv_capacity_fn, duplex_extra=duplex_extra)
    return per_card_kv, remaining


def kv_card_room_map(cards, held: int, kv_plan, per_card, mode: str, engine_of_fn, rung_part_mb_fn) -> Optional[Dict[str, int]]:
    """Compute per-card remaining room bytes after held components and KV cache on Triton."""
    if kv_plan is None or not cards or engine_of_fn(mode) != "triton":
        return None
    stage = getattr(kv_plan, "stage_reserve", None) or {}     # the KV host tier's staging buffer, kept beside it
    if len(cards) == 1:
        room = int(rung_part_mb_fn(cards[0]) * 1024 * 1024)
        return {cards[0].device_string: room - held - int(kv_plan.memory_bytes) - int(stage.get(cards[0].device_string, 0))}
    if per_card is not None:
        held_by_card, kv_share = per_card
        return {
            d.device_string: (
                int(rung_part_mb_fn(d) * 1024 * 1024)
                - int(held_by_card.get(d.device_string, 0))
                - int((int(kv_plan.memory_bytes) - int(getattr(kv_plan, "duplex_state_bytes", 0))) * kv_share.get(d.device_string, 0.0))
                - int(stage.get(d.device_string, 0))
            )
            for d in cards
        }
    return None


def compute_fgp_drain_costs_mb(fgp_weights_fn, container, name: str, m, shard_map, by_name, whole_mb: Dict[str, float]) -> None:
    """Accumulate per-card whole-component cost (MB) for a block-sharded component."""
    w_by_card, layers_by_card = fgp_weights_fn(container, name, m, shard_map)
    mib = 1024 * 1024
    total_layers = sum(layers_by_card.values())
    kv_bytes = int(getattr(m, "kv_bytes", 0) or 0)
    non_kv_act = max(0, int(m.activation_bytes) - kv_bytes)
    for d_key, w_bytes in w_by_card.items():
        if d_key in by_name:
            kv_share = (layers_by_card.get(d_key, 0) / total_layers) if total_layers > 0 else 0.0
            act_on_card = non_kv_act + kv_share * kv_bytes
            cost_mb = (w_bytes + act_on_card + m.overhead_bytes) / mib
            whole_mb[d_key] = max(whole_mb.get(d_key, 0.0), cost_mb)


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


def reserve_beside_a_cut(kv_estimate: float, kv_minimum: float, stage: int, lm_beside: float) -> tuple:
    """(bytes reserved for the KV cache beside streamed segments, the cache's bytes inside the window, those of them the
    staging buffer takes). `lm_beside`: what a WHOLE language model holds beside them, which carries the estimate already."""
    carried = min(int(kv_estimate), max(0, int(lm_beside)))
    reserved = max(0, int(max(kv_estimate, kv_minimum) + stage) - carried)
    return reserved, reserved + carried, stage


def served_stage_reserve(serve_mode: bool, kv_declared, kv_dtype_of, strat_name: str, cards, per_card_kv,
                         room_of, remaining: int, kv_quant: str = "none") -> Tuple[int, Dict[str, int]]:
    """(the room the decode cache is sized from, the KV host tier's staging buffer on each card it lives on): the
    buffer its copies go through (the branch's `kv_stage_bytes`), reserved before the cache is sized in ONE point
    (`kv_stage_reserve`, one card as several). Only for a served plan (`_serve_mode`) and while
    `serving.kv_host_tier_mb` is not 0: `neurobrix run` never pays it. The tier is decided after the plan
    (`kv_tier_for`); one that then holds back leaves the buffer reserved, and the plan line says it. `kv_declared()`
    gives the solver's declared decode cache (`_kv_declared`), `kv_dtype_of(declared)` its width (`_kv_dtype`), `kv_quant` the
    format its rows are stored in."""
    if not serve_mode or strat_name in ("cpu_execution", "cpu_streaming") or not cards:
        return remaining, {}
    declared = kv_declared()
    if declared is None or int(remaining) <= 0:
        return remaining, {}
    from neurobrix.core.state.kv_tier import host_tier_cap_mb
    if host_tier_cap_mb() == 0:
        return remaining, {}
    from nbxtensor.memory import kv_stage_bytes      # the library's rule, the one its copies stage by
    entry, kv_dtype = declared[1], kv_dtype_of(declared)
    return kv_stage_reserve(remaining, cards, None if per_card_kv is None else per_card_kv[1], room_of,
                            int(entry["layers"]), lambda d: kv_page_bytes(entry, kv_dtype, d, remaining, kv_quant),
                            kv_stage_bytes)


def kv_page_tokens(entry, kv_dtype: str, device: str, spec, cache_bytes: int, kv_quant: str = "none") -> int:
    """The positions of one page of the decode cache on `device`, whose profile entry is `spec`: the page the cache takes there
    (`price.paged_cache_params`, the card's vendor file) at the format its rows are stored in, refused by name when the profile names no vendor file."""
    from neurobrix.core.state import price as P
    from neurobrix.core.config.loader import get_vendor_config
    import nbxtensor.dtype.itemsize as _itemsize
    from nbxtensor import tuning as _tuning
    from neurobrix.triton.prism import prefill_chunk as PC
    vendor, arch, _cls = PC.card_tables(spec) if spec is not None else (None, None, None)
    if not vendor or not arch:
        raise RuntimeError(f"ZERO FALLBACK: the decode cache on {device} is priced in pages "
                           f"of its vendor file (memory.state_page_granule_bytes), and the profile names no vendor "
                           f"file for that card")
    heads = int(entry["kv_heads"])
    return P.paged_cache_params(heads, int(entry["k_dim"]), int(entry["v_dim"]), str(kv_dtype),
                                get_vendor_config(vendor, arch).get("memory"), int(cache_bytes),
                                _tuning.tiling_sizes().PAGED_DECODE_TILE_CANDIDATES, _itemsize.itemsize, kv_quant)[0]


def kv_page_bytes(entry, kv_dtype: str, dev, cache_bytes: int, kv_quant: str = "none") -> Tuple[int, int]:
    """(K, V) bytes of one layer's page of the decode cache on `dev` (`kv_page_tokens`), one sequence."""
    from neurobrix.core.state import price as P
    import nbxtensor.dtype.itemsize as _itemsize
    heads, page = int(entry["kv_heads"]), kv_page_tokens(
        entry, kv_dtype, dev.device_string, getattr(dev, "spec", None), cache_bytes, kv_quant)
    k_bytes, v_bytes = (page * heads * P.kv_row_bytes(entry[d], str(kv_dtype), kv_quant, _itemsize.itemsize) for d in ("k_dim", "v_dim"))
    return k_bytes, v_bytes


def kv_plan_page(entry, kv_dtype: str, kv_devices, profile, room_bytes: int, kv_quant: str = "none") -> int:
    """The positions of one page of the decode cache, the largest among its cards (`kv_page_tokens`); 1 for a cache on
    the host alone, which names no card."""
    specs = {int(d.index): d for d in getattr(profile, "devices", None) or ()}
    return max((kv_page_tokens(entry, kv_dtype, str(d), specs.get(int(str(d).rsplit(":", 1)[1])), room_bytes, kv_quant)
                for d in (kv_devices or ()) if specs and ":" in str(d)), default=1)


def kv_paged_bytes(positions: int, token_bytes: int, entry, kv_dtype: str, kv_devices, profile, room_bytes: int,
                   kv_quant: str = "none") -> int:
    """The bytes the decode cache allocates for `positions`: its pools are cut in whole pages (`kv_plan_page`). A cache on the host alone names no card: its positions are what it is priced at. Priced at
    its positions, a 47-layer cache was planned at 177 MB and held 235 MB beside an expert store sized to the rest of a
    32 GB card, which ran out of memory (2026-12-29)."""
    page = kv_plan_page(entry, kv_dtype, kv_devices, profile, room_bytes, kv_quant)
    return -(-int(positions) // page) * page * int(token_bytes)


def fit_paged_cache_len(positions: int, token_bytes: int, entry, kv_dtype: str, kv_devices, profile, room_bytes: int,
                        kv_quant: str = "none") -> Tuple[int, int]:
    """Return `(max_cache_len, memory_bytes)` fitted to whole KV pages within `room_bytes` when possible."""
    specs = {int(d.index): d for d in getattr(profile, "devices", None) or ()}
    page = max((kv_page_tokens(entry, kv_dtype, str(d), specs.get(int(str(d).rsplit(":", 1)[1])), room_bytes, kv_quant)
                for d in (kv_devices or ()) if specs and ":" in str(d)), default=1)
    pos = int(positions)
    paged_pos = -(-pos // page) * page
    mem = paged_pos * int(token_bytes)
    if page > 1 and int(room_bytes) > 0 and mem > int(room_bytes):
        fitted = (int(room_bytes) // (page * int(token_bytes))) * page
        if fitted > 0:
            return fitted, fitted * int(token_bytes)
    return pos, mem


def plan_beside_the_stage(plan_kv, remaining: int, stage: Dict[str, int]):
    """The decode cache in the room the staging buffer leaves (`served_stage_reserve`), the buffer recorded on it
    (`KVCachePlan.stage_reserve`). The served floor is never lowered for the buffer: where the buffer alone keeps the
    floor out, the refusal names it and how to give it back. `plan_kv(room)` sizes the cache in `room` (the solver's
    `_compute_kv_cache_plan`)."""
    try:
        kv_plan = plan_kv(remaining)
    except RuntimeError as exc:
        if not stage or not _floor_fits(plan_kv, remaining + sum(stage.values())):
            raise
        raise RuntimeError(
            f"{exc} The KV host tier's staging buffer takes the rest: "
            f"{', '.join(f'{nb / 2 ** 20:.0f} MB on {d}' for d, nb in sorted(stage.items()))} for its copies; "
            f"serving.kv_host_tier_mb: 0 in system.yml turns the tier and its buffer off") from exc
    if kv_plan is not None:
        kv_plan.stage_reserve = dict(stage)
    return kv_plan


def _floor_fits(plan_kv, room: int) -> bool:
    """Whether the decode cache's floor fits `room` (`_compute_kv_cache_plan` refuses by name below it)."""
    try:
        plan_kv(room)
    except RuntimeError:
        return False
    return True


def kv_plan_record(kv) -> Dict[str, Any]:
    """The decode cache's entry of a plan's record (`plan_record`)."""
    return {"max_cache_len": kv.max_cache_len, "memory_bytes": int(kv.memory_bytes), "dtype": kv.dtype,
            "kv_quant": getattr(kv, "kv_quant", "none"),
            "num_layers": getattr(kv, "num_layers", None), "num_kv_heads": getattr(kv, "num_kv_heads", None),
            "k_head_dim": getattr(kv, "k_head_dim", None), "v_head_dim": getattr(kv, "v_head_dim", None),
            "layer_k_dims": list(getattr(kv, "layer_k_dims", ()) or ()),
            "layer_v_dims": list(getattr(kv, "layer_v_dims", ()) or ()),
            "session_reach": getattr(kv, "session_reach", None),
            "prefill_chunk": getattr(kv, "prefill_chunk", None), "served": bool(getattr(kv, "served", False)),
            "prefill_chunk_reason": getattr(kv, "prefill_chunk_reason", ""),
            "stage_reserve": dict(getattr(kv, "stage_reserve", None) or {})}


def kv_plan_lines(kv) -> list:
    """The decode cache's lines of a plan's explanation (`explain_plan`): its size, its session, and the KV host
    tier's staging buffer when the plan reserved one."""
    lines = [f"kv cache        up to {kv.max_cache_len} tokens, {kv.memory_bytes / 2**20:.0f} MB, "
             f"{kv.dtype if getattr(kv, 'kv_quant', 'none') == 'none' else kv.kv_quant}",
             f"kv session      reach {kv.session_reach if kv.session_reach is not None else 'none stated'}, "
             f"prefill chunk {kv.prefill_chunk if kv.prefill_chunk else 'one per turn'} - "
             f"{kv.prefill_chunk_reason or 'no reason recorded'}"]
    if getattr(kv, "stage_reserve", None):
        lines.append("kv stage        " + ", ".join(f"{nb / 2**20:.0f} MB on {d}" for d, nb in sorted(kv.stage_reserve.items()))
                     + " reserved for the KV host tier's copies (served, serving.kv_host_tier_mb not 0; kept when "
                     "the tier holds back)")
    return lines


def compute_kv_floor_bytes(
    defaults: dict,
    max_context: Optional[int],
    token_bytes: int,
    prompt_margin: Optional[int] = None,
    request_max_tokens: int = 0,
    prompt_rows: int = 0,
    declared_window: int = 0,
) -> int:
    """Compute served KV floor bytes bounded by effective KV window (`min(declared_window, --max-context)`)."""
    from neurobrix.core.state.price import DEFAULT_PROMPT_MARGIN, effective_kv_window, kv_min_tokens
    margin = int(defaults.get("prompt_margin", DEFAULT_PROMPT_MARGIN)) if prompt_margin is None else int(prompt_margin)
    max_tokens = int(request_max_tokens or 0) or int(defaults.get("max_tokens") or 0)
    rows = int(prompt_rows or 0)
    floor_tokens = kv_min_tokens(max_tokens, margin, True, prompt_rows=rows)
    if max_tokens and rows > 0:
        floor_tokens = max(floor_tokens, rows + max_tokens)
    eff = effective_kv_window(int(declared_window or 0), max_context)
    if eff:
        floor_tokens = min(floor_tokens, eff)
    return floor_tokens * int(token_bytes)


def served_zero3_residency_on_card(
    usable_bytes: int,
    allocated_bytes: int,
    reserved_so_far: int,
    weights_bytes: int,
    floor_bytes: int,
    wanted_bytes: int,
    has_max_tokens: bool,
) -> int:
    """Zero3 weight residency kept on a served KV card: reserves the request floor first, and when neither
    the container nor the request fixes `max_tokens`, keeps the graduated `UNNAMED_ANSWER_TOKENS` preference
    (`wanted`, `/2`, `/4`) whenever it leaves room for zero3 blocks, never dropping below `floor_bytes`."""
    room_for_both = int(usable_bytes) - int(allocated_bytes) - int(reserved_so_far)
    kv_keep = int(floor_bytes)
    if not has_max_tokens and int(wanted_bytes) > kv_keep:
        for left in (int(wanted_bytes), int(wanted_bytes) // 2, int(wanted_bytes) // 4):
            if kv_keep <= left < room_for_both:
                kv_keep = left
                break
    return max(0, min(int(weights_bytes), room_for_both - kv_keep))

def served_zero3_residency_bytes(
    container,
    strat_allocs: Dict,
    component_memory: Dict,
    strat_devices,
    profile,
    allocated_bytes: int,
    *,
    declared,
    defaults: dict,
    token_bytes: int,
    req_max: int,
    req_rows: int,
    max_context: Optional[int],
    kv_cards,
    cost_multiplier_fn,
    usable_mb_fn,
    loads_on_demand: bool,
    phase_peak_fn,
    duplex_extra_bytes: int = 0,
    duplex_window_tokens: Optional[int] = None,
) -> int:
    """What the zero3 components on the cards a SERVED cache lives on keep resident before the window is sized:
    only the phase peak of zero3 weights cohabiting with the KV decoder when zero3 loads on demand, leaving at
    least the request's KV floor and, when neither container nor request fixes max_tokens, the graduated
    UNNAMED_ANSWER_TOKENS preference."""
    from neurobrix.core.state.price import UNNAMED_ANSWER_TOKENS, effective_kv_window, prompt_margin_of
    if declared is None:
        return 0
    prompt_margin = prompt_margin_of(container, defaults)
    declared_window = int((declared[1] or {}).get("window") or 0)
    floor_bytes = compute_kv_floor_bytes(
        defaults, max_context, token_bytes,
        prompt_margin=prompt_margin, request_max_tokens=req_max,
        prompt_rows=req_rows, declared_window=declared_window,
    ) + int(duplex_extra_bytes)
    eff = effective_kv_window(declared_window, max_context)
    wanted_tokens = int(duplex_window_tokens) if duplex_window_tokens is not None else (UNNAMED_ANSWER_TOKENS + prompt_margin)
    if eff:
        wanted_tokens = min(wanted_tokens, eff)
    wanted_bytes = max(floor_bytes, wanted_tokens * int(token_bytes) + int(duplex_extra_bytes))
    by_card: Dict[str, Dict[str, int]] = {}
    card_objs: Dict[str, Any] = {}
    for name, a in strat_allocs.items():
        dev = a[0] if isinstance(a, tuple) else a
        if not (isinstance(dev, str) and dev.startswith("zero3:")) or name not in component_memory:
            continue
        card = dev.split(":", 1)[1]
        if kv_cards is not None and card not in kv_cards:
            continue
        d = next((x for x in strat_devices if x.device_string == card), None)
        if d is None or d.spec is None or getattr(d.spec, "has_unified_memory", False):
            continue
        by_card.setdefault(card, {})[name] = int(
            component_memory[name].weight_bytes * cost_multiplier_fn(card, name, container, profile)
        )
        card_objs[card] = d
    mib = 1024 * 1024
    reserved = 0
    for card, costs in by_card.items():
        weights = phase_peak_fn(container, costs, holding=declared[0]) if loads_on_demand else sum(costs.values())
        reserved += served_zero3_residency_on_card(
            int(usable_mb_fn(card_objs[card]) * mib), int(allocated_bytes), reserved,
            weights, floor_bytes, wanted_bytes, bool(req_max) and duplex_window_tokens is None,
        )
    return reserved



def extract_max_context(input_config) -> Optional[int]:
    """Return validated `--max-context` cap from `input_config`, or None when uncapped."""
    from neurobrix.core.state.price import validate_max_context
    return validate_max_context(getattr(input_config, "max_context", None))


def make_pages_policy_decision(memory_bytes: int):
    """Construct the standard pages PolicyDecision for a fitting KV cache."""
    from neurobrix.core.state.policy import PolicyDecision
    return PolicyDecision("pages", f"pages: the whole cache fits ({memory_bytes / 2**20:,.0f} MB)")


def plan_bounded_cards(strat_name: str, strat_allocs, cards, kv_cards, profile, unified_store_mb_fn):
    """The cards, among the ones the decode cache lives on (`cards`; the target first under layer streaming), whose
    cache is sized from the USABLE part of the rung (`_kv_capacity_bytes`), read from the plan itself:

    * an expert store on a unified device: it was accepted against that part and its expert cache is granted from it
      after the decode cache. Sized against the rung, a served cache took the difference out of the store's floor and
      the grant refused the plan at every rung (DeepSeek-Coder-V2-Lite on Apple silicon's profile);
    * a component zero3 maps to a discrete card: its residency is granted the same way. Qwen3-Coder-30B-A3B served on
      two V100-32GB, 25 769 MB of cache against 32 195, left 763 MB of the 29 619 usable, under the store's floor:
      every block streamed from the host at every token (6.7 s a token, 2026-11-10);
    * a decoder whose weight files are dealt over several cards (`tp:`): accepted against the usable part of each, its
      cache beside them on its own cards (`kv_cards`). From the whole rung, 29 016 MB of files + 3 084 MB of cache
      were planned on a card of 32 195 MB, out of memory in the first prefill (2026-11-11)."""
    if strat_name in ("cpu_execution", "cpu_streaming"):
        return frozenset()
    if strat_name == "layer_streaming":
        return frozenset(d.device_string for d in cards[:1])
    places = [(n, str(a[0] if isinstance(a, tuple) else a)) for n, a in strat_allocs.items()]
    bounded = {p for n, p in places if unified_store_mb_fn(strat_name, n, p, profile) is not None}
    bounded |= {p.split(":", 1)[1] for _, p in places if p.startswith("zero3:")}
    if any(p.startswith("tp:") for _, p in places):
        bounded |= set(kv_cards or ())
    return frozenset(bounded & {d.device_string for d in cards})


def served_stage_pad_bytes(
    serve_mode: bool, strat_allocs: Dict, declared_fn, kv_dtype_fn,
    strat_name: str, cards, pre_room: int, kv_quant: str = "none",
) -> int:
    """Staging buffer bytes reserved by the KV host tier before zero3 residency is priced."""
    if not serve_mode:
        return 0
    if not any(isinstance(a[0] if isinstance(a, tuple) else a, str)
               and (a[0] if isinstance(a, tuple) else a).startswith("zero3:")
               for a in strat_allocs.values()):
        return 0
    try:
        _, pre_stage = served_stage_reserve(
            True, declared_fn, kv_dtype_fn, strat_name, cards, None, lambda _d: pre_room, pre_room, kv_quant)
        return sum(pre_stage.values())
    except RuntimeError:
        return 0


def crushed_served_cache(
    serve_mode: bool, strat_name: str, kv_plan, ranked, container,
    component_memory: Dict, profile, *, read_defaults_fn, request_max_tokens_fn,
    kv_declared_fn, max_context_fn, declined_why_fn, candidate_cache_fn,
) -> Optional[str]:
    """In serve mode with unnamed max_tokens, decline a whole-model GPU strategy whose remaining KV window is
    crushed below a real served reach (`prompt_margin + UNNAMED_ANSWER_TOKENS // 4`, capped by effective window)
    whenever a lower-ranked GPU strategy (such as zero3) fits and leaves at least that served reach."""
    if (kv_plan is None or not serve_mode
            or strat_name not in ("single_gpu", "single_gpu_lifecycle", "lazy_sequential")):
        return None
    from neurobrix.core.state.price import UNNAMED_ANSWER_TOKENS, effective_kv_window, prompt_margin_of
    defaults = read_defaults_fn(container) or {}
    if request_max_tokens_fn(defaults):
        return None
    declared = kv_declared_fn(container)
    window = int((declared[1] or {}).get("window") or 0) if declared is not None else 0
    eff = effective_kv_window(window, max_context_fn())
    min_reach = prompt_margin_of(container, defaults) + UNNAMED_ANSWER_TOKENS // 4
    if eff:
        min_reach = min(min_reach, eff)
    if int(kv_plan.max_cache_len) >= min_reach:
        return None
    idx = next((i for i, c in enumerate(ranked) if c[1] == strat_name), -1)
    for _sc, name, allocs, cards in ranked[idx + 1:]:
        if name in ("single_gpu_lifecycle", "layer_streaming", "cpu_execution", "cpu_streaming") or declined_why_fn(name) is not None:
            continue
        other = candidate_cache_fn(name, allocs, cards, container, component_memory, profile)[0]
        if other is not None and int(other.max_cache_len) >= min_reach:
            return (f"served KV window too small ({kv_plan.max_cache_len} < {min_reach} positions; "
                    f"{name} leaves {other.max_cache_len})")
    return None


def skip_tied_for_component(topology: Optional[Dict], comp_name: str, unloaded) -> frozenset:
    """Graph param names tied to another component already loaded (counted once on its source)."""
    from neurobrix.core.runtime.tied_weights import ties_across
    return frozenset(p for p, (src_c, _w) in ties_across(topology or {}, comp_name).items() if src_c not in unloaded)


def duplex_state_breakdown_for(
    input_config, topo, defaults, declared, container, itemsize_fn, run_dtype_fn, kv_dtype_fn, kv_quant: str,
    sequences: int, max_context: Optional[int], profile=None, kv_devices=None, room_bytes: int = 0,
) -> Optional[Dict[str, Any]]:
    """Duplex session simultaneous state breakdown using each component's solved compute dtype and page size."""
    resolved = getattr(input_config, "resolved", None) or {}
    if not resolved.get("global.duplex"):
        return None
    from neurobrix.core.state.price import duplex_request_breakdown, kv_declarations
    topo = topo or {}
    flow = topo.get("flow") or {}
    backbone = ((flow.get("speech") or {}).get("components") or {}).get("backbone")
    ae_comp = ((flow.get("duplex") or {}).get("components") or {}).get("audio_encoder")
    tts_dt = run_dtype_fn(backbone) if backbone else None
    ae_dt = run_dtype_fn(ae_comp) if ae_comp else None
    tts_page = 1
    if backbone and profile is not None and kv_devices:
        tts_entry = kv_declarations(topo).get(backbone)
        if tts_entry is not None and tts_dt:
            specs = {int(d.index): d for d in getattr(profile, "devices", None) or ()}
            tts_page = max((kv_page_tokens(tts_entry, tts_dt, str(d), specs.get(int(str(d).rsplit(":", 1)[1])), max(int(room_bytes), 1 << 30), kv_quant) for d in kv_devices if specs and ":" in str(d)), default=1)
    return duplex_request_breakdown(
        topo, container, defaults or {}, input_config, itemsize_fn,
        llm_dtype=kv_dtype_fn(declared) if declared is not None else None, kv_quant=kv_quant,
        sequences=sequences, max_context=max_context, tts_dtype=tts_dt, audio_encoder_dtype=ae_dt, tts_page_tokens=tts_page,
    )
