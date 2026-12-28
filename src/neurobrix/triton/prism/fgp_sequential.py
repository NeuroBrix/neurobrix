"""Sequential pipeline_parallel FGP placement for a single component across >=2 GPUs (#3533)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from neurobrix.core.runtime.lm_facts import kv_mb_by_block


def proportional_pipeline_targets(
    fresh: List,
    start_idx: int,
    total_block_mb: float,
    act_reserve_mb: float,
    model_dtype: str,
    reserve_by_dev: Optional[Dict[str, float]] = None,
    kv_mb: float = 0.0,
    kv_by_dev: Optional[Dict[str, float]] = None,
    act_reserve_by_dev: Optional[Dict[str, float]] = None,
) -> Tuple[int, List[float], List[float]]:
    """Minimum contiguous card count `n_pp` from `start_idx`, per-card proportional block targets
    (in each card's real MB), and per-card base-MB room after activation/cache reserve."""
    res_map = reserve_by_dev or {}
    kv_map = kv_by_dev or {}
    act_map = act_reserve_by_dev or {}
    tail = fresh[start_idx:]
    if not tail:
        return 0, [], []
    kv_ratio = (float(kv_mb) / total_block_mb) if (kv_mb > 0.0 and total_block_mb > 0.0) else 0.0
    room_real: List[float] = []
    room_base: List[float] = []
    for d in tail:
        dev_act = act_map.get(d.device_string, act_reserve_mb)
        eff_res = max(res_map.get(d.device_string, 0.0), dev_act)
        rm = max(d.free_mb - kv_map.get(d.device_string, 0.0) - eff_res, 0.0)
        mult = max(d.get_cost_multiplier(model_dtype), 1e-9)
        rb = rm / (mult + kv_ratio)
        room_base.append(rb)
        room_real.append(rb * mult)
    n_pp = len(tail)
    cum = 0.0
    for idx, rb in enumerate(room_base):
        cum += rb
        if cum >= total_block_mb:
            n_pp = idx + 1
            break
    total_room_base = sum(room_base[:n_pp])
    if total_room_base > 0.0:
        targets = [total_block_mb * (room_real[i] / total_room_base) for i in range(n_pp)]
    else:
        targets = [total_block_mb / max(n_pp, 1)] * n_pp
    return n_pp, targets, room_base[:n_pp]


def _place_non_block(
    comp_name: str,
    blocks: Dict,
    dtype_scale: float,
    model_dtype: str,
    act_reserve_by_dev: Dict[str, float],
    fresh: List,
    shard_map: Dict[str, str],
) -> Optional[int]:
    if blocks.get("non_block_mb", 0) <= 0:
        for key in blocks.get("non_block_keys", []):
            shard_map[key] = fresh[0].device_string
        return 0
    idx = 0
    while idx < len(fresh):
        dev = fresh[idx]
        real_nb = dev.get_real_block_size(blocks["non_block_mb"] * dtype_scale, model_dtype)
        if dev.can_fit(real_nb + act_reserve_by_dev.get(dev.device_string, 0.0)):
            dev.used_mb += real_nb
            dev.components.append(f"{comp_name}.non_block")
            for key in blocks.get("non_block_keys", []):
                shard_map[key] = dev.device_string
            return idx
        idx += 1
    return None


def place_component_fgp_sequential(
    comp_name: str,
    mem,
    blocks: Dict,
    fresh: List,
    model_dtype: str,
    place_block_fn: Callable,
    *,
    kv_mb: Optional[float] = None,
    non_kv_act_by_dev: Optional[Dict[str, float]] = None,
) -> Optional[Tuple[str, Dict[str, str]]]:
    """Place one component sequentially across >=2 GPUs (contiguous pipeline_parallel fill)."""
    if len(fresh) < 2 or not blocks.get("blocks"):
        return None
    kv_val = float(kv_mb) if kv_mb is not None else int(getattr(mem, "kv_bytes", 0) or 0) / (1024 * 1024)
    default_non_kv = max(0.0, float(mem.activation_mb) - kv_val)
    act_by_dev = {
        d.device_string: (
            float(non_kv_act_by_dev[d.device_string])
            if non_kv_act_by_dev and d.device_string in non_kv_act_by_dev
            else default_non_kv
        )
        for d in fresh
    }
    min_mult = min(d.get_cost_multiplier(model_dtype) for d in fresh)
    if mem.weight_mb * min_mult + kv_val + min(act_by_dev.values()) > sum(d.free_mb for d in fresh):
        return None

    disk_mb = sum(blocks["block_sizes"].values()) + blocks.get("non_block_mb", 0)
    dtype_scale = (mem.weight_mb / disk_mb) if disk_mb > 0 else 1.0
    block_kv_mb = kv_mb_by_block(comp_name, blocks, kv_val)
    kv_by_dev: Dict[str, float] = {}
    shard_map: Dict[str, str] = {}

    cur = _place_non_block(comp_name, blocks, dtype_scale, model_dtype, act_by_dev, fresh, shard_map)
    if cur is None:
        return None

    total_block_mb = sum(blocks["block_sizes"].values()) * dtype_scale
    start_idx = cur
    n_pp, targets, room_base = proportional_pipeline_targets(
        fresh, start_idx, total_block_mb, default_non_kv, model_dtype,
        kv_mb=kv_val, kv_by_dev=kv_by_dev, act_reserve_by_dev=act_by_dev,
    )
    last_pp_idx = start_idx + n_pp - 1
    if not _place_blocks_sequential(
        comp_name, blocks, dtype_scale, fresh, cur, start_idx, last_pp_idx,
        targets, room_base, total_block_mb, model_dtype, kv_val, block_kv_mb,
        default_non_kv, non_kv_act_by_dev, act_by_dev, kv_by_dev, shard_map, place_block_fn,
    ):
        return None

    devices_used = list(dict.fromkeys(shard_map.values()))
    return (f"fgp:{','.join(devices_used)}", shard_map) if devices_used else None


def _moe_group_key(weight_key: str) -> Optional[str]:
    import re
    m = re.match(
        r"^(.*?\b(?:block|layers?)\.\d+\..*?\bexperts?(?:\.\d+)?)\."
        r"(?:ffn_gate_up|gate_up_proj|gate_proj|up_proj|down_proj|gate|up|down|w1|w2|w3)"
        r"(?:\.(?:weight|bias|qweight|scales|qzeros|qmins|weight_scale))?$",
        weight_key,
    )
    return m.group(1) if m else None


def colocate_moe_weight_shards(
    container,
    comp_name: str,
    shard_map: Dict[str, str],
    group: List,
    loads: List[float],
    cost_mult: float,
) -> Dict[str, str]:
    """Co-locate MoE (in_slab, out_slab) pairs and (gate_i, up_i, down_i) triplets onto one card (#3546)."""
    import json
    from pathlib import Path

    cache_path = getattr(container, "path", None) or getattr(container, "cache_path", None)
    if not cache_path:
        return shard_map
    idx_path = Path(cache_path) / "components" / comp_name / "weights_index.json"
    if not idx_path.is_file():
        return shard_map
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    index_tensors = raw.get("tensors", raw) if isinstance(raw, dict) else {}
    if not isinstance(index_tensors, dict) or not index_tensors:
        return shard_map

    shard_to_dev = {Path(str(p)).name: d for p, d in shard_map.items()}
    dev_to_idx = {g.device_string: i for i, g in enumerate(group)}
    groups: Dict[str, List[Tuple[str, str, float]]] = {}
    mib = 1024.0 * 1024.0
    for k, info in index_tensors.items():
        if not isinstance(info, dict):
            continue
        dev = shard_to_dev.get(str(info.get("shard") or ""))
        gk = _moe_group_key(k) if dev is not None else None
        if gk is not None:
            nbytes = float(info.get("size_bytes") or info.get("bytes") or info.get("nbytes") or 0)
            groups.setdefault(gk, []).append((k, dev, (nbytes / mib) * cost_mult))

    split_groups = {gk: items for gk, items in groups.items() if len({d for _, d, _ in items}) > 1}
    if not split_groups:
        return shard_map

    key_map: Dict[str, str] = {}
    for k, info in index_tensors.items():
        if isinstance(info, dict):
            dev = shard_to_dev.get(str(info.get("shard") or ""))
            if dev is not None:
                key_map[k] = dev

    for _, items in sorted(split_groups.items(), key=lambda kv: (-sum(mb for _, _, mb in kv[1]), kv[0])):
        group_mb = sum(mb for _, _, mb in items)
        on_dev: Dict[int, float] = {}
        for _, d, mb in items:
            di = dev_to_idx.get(d)
            if di is not None:
                on_dev[di] = on_dev.get(di, 0.0) + mb
        target_i = min(range(len(group)), key=lambda i: loads[i] + group_mb - on_dev.get(i, 0.0))
        target_dev = group[target_i].device_string
        for k, old_dev, mb in items:
            if old_dev != target_dev:
                old_i = dev_to_idx.get(old_dev)
                if old_i is not None:
                    loads[old_i] = max(0.0, loads[old_i] - mb)
                loads[target_i] += mb
                key_map[k] = target_dev
    return key_map


def assign_weight_sharding_shards(
    container,
    comp_name: str,
    comp_shards: List[Tuple[str, int]],
    group: List,
    loads: List[float],
    cost_mult: float,
) -> Dict[str, str]:
    """Deal weight files greedily across `group` and co-locate any split MoE pairs/triplets (#3546)."""
    mib = 1024 * 1024
    shard_map: Dict[str, str] = {}
    for shard_name, shard_bytes in comp_shards:
        i = loads.index(min(loads))
        shard_map[shard_name] = group[i].device_string
        loads[i] += shard_bytes / mib * cost_mult
    return colocate_moe_weight_shards(container, comp_name, shard_map, group, loads, cost_mult)


def pick_weight_sharding_group(
    container,
    comp_name: str,
    comp_shards: List[Tuple[str, int]],
    available: List,
    cost_mult: float,
    act_per_gpu: float,
    usable_fn: Callable,
    topology,
    dev_index_fn: Callable,
) -> Tuple[Optional[Tuple[List, List[float], Dict[str, str]]], str]:
    """Pick the smallest card group from `available` whose dealt shards + `act_per_gpu` fit `usable_fn`."""
    last_group: List = []
    last_loads: List[float] = []
    for n in range(2, len(available) + 1):
        group = available[:n]
        if topology:
            for start in range(len(available) - n + 1):
                g = available[start:start + n]
                if topology.devices_have_fast_interconnect([dev_index_fn(d.device_string) for d in g]):
                    group = g
                    break
        loads = [0.0] * n
        shard_map = assign_weight_sharding_shards(container, comp_name, comp_shards, group, loads, cost_mult)
        last_group, last_loads = group, loads
        if all(loads[i] + act_per_gpu <= usable_fn(group[i]) - group[i].used_mb for i in range(n)):
            return (group, loads, shard_map), ""
    detail = ", ".join(
        f"{g.device_string} {ld + act_per_gpu:.0f} MB > {usable_fn(g) - g.used_mb:.0f} MB usable"
        for g, ld in zip(last_group, last_loads)
    )
    return None, detail


def sharded_weight_share(shard_map: Dict[str, str], key_sizes: Dict[str, int], device_string: str) -> float:
    """Fraction of a multi-GPU sharded component's weights placed on `device_string`."""
    distinct_devs = set(shard_map.values())
    total_bytes = sum(key_sizes.get(k, 0) for k in shard_map)
    if total_bytes > 0:
        return sum(key_sizes.get(k, 0) for k, d in shard_map.items() if d == device_string) / total_bytes
    return 1.0 / max(len(distinct_devs), 1)


def dealt_weight_share(container, comp_name: str, shard_map: Dict[str, str], key_sizes: Dict[str, int],
                       device_string: str) -> float:
    """`sharded_weight_share` of a component whichever way its map is keyed: by weight file as it is dealt, or by
    tensor once a routed layer's experts are brought together (`colocate_moe_weight_shards`)."""
    files = container.get_shard_sizes().get(comp_name, {}) if container is not None else {}
    return sharded_weight_share(shard_map, {**files, **key_sizes}, device_string)


def place_block_across_gpus(
    comp_name: str,
    block_num: int,
    block_keys: List[str],
    key_sizes: Dict[str, int],
    devices: List,
    model_dtype: str,
    act_reserve_mb: float = 0.0,
    reserve_by_dev: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, str]]:
    """Distribute a single oversized block's keys across GPUs while honoring per-device reserve."""
    res_map = reserve_by_dev or {}
    shard_map: Dict[str, str] = {}
    for key in sorted(block_keys, key=lambda k: key_sizes.get(k, 0), reverse=True):
        key_mb = key_sizes.get(key, 0) / (1024 * 1024)
        candidates = [
            d for d in devices
            if d.can_fit(d.get_real_block_size(key_mb, model_dtype) + res_map.get(d.device_string, act_reserve_mb))
        ]
        if not candidates:
            return None
        target = max(candidates, key=lambda d: d.free_mb - d.get_real_block_size(key_mb, model_dtype))
        target.used_mb += target.get_real_block_size(key_mb, model_dtype)
        target.components.append(f"{comp_name}.block.{block_num}.key")
        shard_map[key] = target.device_string
    return shard_map


def _spill_block_keys(
    comp_name: str, bnum: int, bkeys: List[str], blocks: Dict, dtype_scale: float,
    fresh: List, model_dtype: str, place_block_fn: Callable, default_non_kv: float,
    kv_val: float, non_kv_act_by_dev: Optional[Dict[str, float]], kv_by_dev: Dict[str, float],
    block_kv_mb: Dict, act_by_dev: Dict[str, float], shard_map: Dict[str, str],
) -> bool:
    scaled_ks = {k: int(v * dtype_scale) for k, v in blocks.get("key_sizes", {}).items()}
    if kv_val > 0.0 or non_kv_act_by_dev is not None:
        res_map = {
            d.device_string: kv_by_dev.get(d.device_string, 0.0) + block_kv_mb[bnum] + act_by_dev[d.device_string]
            for d in fresh
        }
        placed = place_block_fn(
            comp_name, bnum, bkeys, scaled_ks, fresh, model_dtype,
            act_reserve_mb=default_non_kv, reserve_by_dev=res_map,
        )
    else:
        placed = place_block_fn(
            comp_name, bnum, bkeys, scaled_ks, fresh, model_dtype,
            act_reserve_mb=default_non_kv,
        )
    if not placed:
        return False
    shard_map.update(placed)
    owner = next((placed.get(k) for k in bkeys if k in placed), None)
    if owner is not None:
        kv_by_dev[owner] = kv_by_dev.get(owner, 0.0) + block_kv_mb[bnum]
    return True


def net_free_summary(fresh: List, kv_by_dev: Dict[str, float], reserve_by_dev: Dict[str, float]) -> str:
    """Format each card's remaining free MB after per-card KV and non-KV activation reserves."""
    return ", ".join(
        f"{d.device_string} {max(0.0, d.free_mb - kv_by_dev.get(d.device_string, 0.0) - reserve_by_dev.get(d.device_string, 0.0)):.0f} MB"
        for d in fresh
    )


def place_non_block_with_reserves(
    comp_name: str, blocks: Dict, dtype_scale: float, model_dtype: str, fresh: List,
    start_idx: int, non_kv_act_by_dev: Dict[str, float], kv_by_dev: Dict[str, float],
    reserve_by_dev: Dict[str, float], shard_map: Dict[str, str],
) -> Optional[int]:
    """Place a component's non-block weights on the first card from `start_idx` that fits beside KV + activation reserves."""
    if blocks.get("non_block_mb", 0) <= 0:
        return start_idx
    idx = start_idx
    while idx < len(fresh):
        dev = fresh[idx]
        real_size = dev.get_real_block_size(blocks["non_block_mb"] * dtype_scale, model_dtype)
        eff_res = max(reserve_by_dev.get(dev.device_string, 0.0), non_kv_act_by_dev[dev.device_string])
        if dev.can_fit(real_size + kv_by_dev.get(dev.device_string, 0.0) + eff_res):
            dev.used_mb += real_size
            reserve_by_dev[dev.device_string] = eff_res
            dev.components.append(f"{comp_name}.non_block")
            for key in blocks["non_block_keys"]:
                shard_map[key] = dev.device_string
            return idx
        idx += 1
    return None


def place_regular_beside_blocks(
    sorted_comps: List, allocations: Dict, fresh: List, kv_by_dev: Dict[str, float],
    reserve_by_dev: Dict[str, float], shard_sizes: Dict,
) -> Optional[Tuple[str, float]]:
    """Place non-sharded regular components on remaining card room; returns `(comp_name, required_mb)` on failure."""
    regular = sorted(
        [(n, m) for n, m in sorted_comps if n not in allocations],
        key=lambda x: x[1].weight_mb + x[1].activation_mb,
    )
    for comp_name, mem in regular:
        required = mem.weight_mb + mem.activation_mb
        target = next(
            (d for d in fresh if d.can_fit(required + kv_by_dev.get(d.device_string, 0.0) + reserve_by_dev.get(d.device_string, 0.0))),
            None,
        )
        if target is None:
            return comp_name, required
        target.allocate(comp_name, required)
        allocations[comp_name] = (target.device_string, {s: target.device_string for s in shard_sizes.get(comp_name, {})})
    return None


def sharded_held_mb(
    container, comp_name: str, mem, dev, where: str, shard_map: Dict[str, str],
    *, live_act_mb: float, comp_dtype: str, fgp_weights_fn: Callable, parse_blocks_fn: Callable,
    strategy: str = "", devices: Optional[List[str]] = None, kv_cache_bytes: Optional[int] = None,
) -> float:
    """Per-card held MB of a multi-card sharded component (`fgp:` or `tp:`): weights on `dev`, non-KV live
    activation, and `kv_share` of the KV cache (`self-attentions on the card / all of them` for block-sharded placements,
    `1.0` on the first card for `tp:`)."""
    kv_mb = int(getattr(mem, "kv_bytes", 0) or 0) / (1024 * 1024)
    non_kv_act_mb = max(0.0, float(live_act_mb) - kv_mb)
    effective_kv_mb = (float(kv_cache_bytes) / (1024 * 1024)) if kv_cache_bytes is not None else kv_mb
    mult = dev.get_cost_multiplier(comp_dtype)
    is_tp = (str(strategy) == "weight_sharding" or str(where).startswith("tp:"))
    if is_tp:
        ks = (parse_blocks_fn(container, comp_name) or {}).get("key_sizes", {}) if container is not None else {}
        share = dealt_weight_share(container, comp_name, shard_map, ks, dev.device_string)
        weight_on_dev_mb = mem.weight_mb * share * mult
        first_dev = (
            devices[0] if devices
            else (where.split(":", 1)[1].split(",")[0] if ":" in str(where) else next(iter(shard_map.values())))
        )
        kv_share = 1.0 if dev.device_string == first_dev else 0.0
    else:
        w_by_card, layers_by_card = fgp_weights_fn(container, comp_name, mem, shard_map)
        if w_by_card:
            weight_on_dev_mb = (w_by_card.get(dev.device_string, 0) / (1024 * 1024)) * mult
        else:
            ks = (parse_blocks_fn(container, comp_name) or {}).get("key_sizes", {}) if container is not None else {}
            share = dealt_weight_share(container, comp_name, shard_map, ks, dev.device_string)
            weight_on_dev_mb = mem.weight_mb * share * mult
        total_layers = sum(layers_by_card.values())
        kv_share = (layers_by_card.get(dev.device_string, 0) / total_layers) if total_layers > 0 else 0.0
    return weight_on_dev_mb + non_kv_act_mb + kv_share * effective_kv_mb


def _place_blocks_sequential(
    comp_name: str, blocks: Dict, dtype_scale: float, fresh: List, cur: int,
    start_idx: int, last_pp_idx: int, targets: List[float], room_base: List[float],
    total_block_mb: float, model_dtype: str, kv_val: float, block_kv_mb: Dict,
    default_non_kv: float, non_kv_act_by_dev: Optional[Dict[str, float]],
    act_by_dev: Dict[str, float], kv_by_dev: Dict[str, float],
    shard_map: Dict[str, str], place_block_fn: Callable,
) -> bool:
    gpu_weight_mb = 0.0
    remaining_base_mb = total_block_mb
    for bnum in sorted(blocks["blocks"].keys()):
        bkeys = blocks["blocks"][bnum]
        base_b = blocks["block_sizes"][bnum] * dtype_scale
        placed_whole = False
        while cur < len(fresh):
            dev = fresh[cur]
            real_b = dev.get_real_block_size(base_b, model_dtype)
            rel = cur - start_idx
            can_defer = (cur < last_pp_idx and remaining_base_mb <= sum(room_base[rel + 1:]))
            over_share = (can_defer and gpu_weight_mb + real_b > targets[rel])
            dev_res = kv_by_dev.get(dev.device_string, 0.0) + block_kv_mb[bnum] + act_by_dev[dev.device_string]
            if dev.can_fit(real_b + dev_res) and not over_share:
                dev.used_mb += real_b
                gpu_weight_mb += real_b
                kv_by_dev[dev.device_string] = kv_by_dev.get(dev.device_string, 0.0) + block_kv_mb[bnum]
                dev.components.append(f"{comp_name}.block.{bnum}")
                for key in bkeys:
                    shard_map[key] = dev.device_string
                placed_whole = True
                break
            cur += 1
            gpu_weight_mb = 0.0
        if not placed_whole and not _spill_block_keys(
            comp_name, bnum, bkeys, blocks, dtype_scale, fresh, model_dtype,
            place_block_fn, default_non_kv, kv_val, non_kv_act_by_dev,
            kv_by_dev, block_kv_mb, act_by_dev, shard_map,
        ):
            return False
        remaining_base_mb -= base_b
    return True


def place_pipeline_blocks(
    comp_name: str, blocks: Dict, dtype_scale: float, model_dtype: str, fresh: List,
    start_idx: int, total_block_mb: float, default_non_kv: float, kv_mb: float,
    block_kv_mb: Dict, non_kv_act_by_dev: Dict[str, float], kv_by_dev: Dict[str, float],
    reserve_by_dev: Dict[str, float], shard_map: Dict[str, str],
) -> Tuple[int, Optional[int]]:
    """Fill pipeline blocks contiguously across `fresh` starting at `start_idx`; returns `(end_idx, failed_block_num)`."""
    n_pp, targets, room_base = proportional_pipeline_targets(
        fresh, start_idx, total_block_mb, default_non_kv, model_dtype,
        reserve_by_dev=reserve_by_dev, kv_mb=kv_mb, kv_by_dev=kv_by_dev,
        act_reserve_by_dev=non_kv_act_by_dev,
    )
    last_pp_idx = start_idx + n_pp - 1
    cur, gpu_weight_mb, remaining_base_mb = start_idx, 0.0, total_block_mb
    for block_num in sorted(blocks["blocks"].keys()):
        block_keys = blocks["blocks"][block_num]
        base_block = blocks["block_sizes"][block_num] * dtype_scale
        while cur < len(fresh):
            dev = fresh[cur]
            real_block = dev.get_real_block_size(base_block, model_dtype)
            eff_res = max(reserve_by_dev.get(dev.device_string, 0.0), non_kv_act_by_dev[dev.device_string])
            rel = cur - start_idx
            can_defer = (cur < last_pp_idx and remaining_base_mb <= sum(room_base[rel + 1:]))
            over_share = (can_defer and gpu_weight_mb + real_block > targets[rel])
            if dev.can_fit(real_block + kv_by_dev.get(dev.device_string, 0.0) + block_kv_mb[block_num] + eff_res) and not over_share:
                dev.used_mb += real_block
                gpu_weight_mb += real_block
                kv_by_dev[dev.device_string] = kv_by_dev.get(dev.device_string, 0.0) + block_kv_mb[block_num]
                reserve_by_dev[dev.device_string] = eff_res
                dev.components.append(f"{comp_name}.block.{block_num}")
                for key in block_keys:
                    shard_map[key] = dev.device_string
                break
            cur += 1
            gpu_weight_mb = 0.0
        else:
            return cur, block_num
        remaining_base_mb -= base_block
    return cur, None
