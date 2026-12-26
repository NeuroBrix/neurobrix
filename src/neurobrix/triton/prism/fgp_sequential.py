"""Sequential pipeline_parallel FGP placement for a single component across >=2 GPUs (#3533)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple


def proportional_pipeline_targets(
    fresh: List,
    start_idx: int,
    total_block_mb: float,
    act_reserve_mb: float,
    model_dtype: str,
    reserve_by_dev: Optional[Dict[str, float]] = None,
) -> Tuple[int, List[float], List[float]]:
    """Minimum contiguous card count `n_pp` from `start_idx`, per-card proportional block targets
    (in each card's real MB), and per-card base-MB room after activation/cache reserve."""
    res_map = reserve_by_dev or {}
    tail = fresh[start_idx:]
    if not tail:
        return 0, [], []
    room_real: List[float] = []
    room_base: List[float] = []
    for d in tail:
        eff_res = max(res_map.get(d.device_string, 0.0), act_reserve_mb)
        rm = max(d.free_mb - eff_res, 0.0)
        mult = max(d.get_cost_multiplier(model_dtype), 1e-9)
        room_real.append(rm)
        room_base.append(rm / mult)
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
    act_reserve_mb: float,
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
        if dev.can_fit(real_nb + act_reserve_mb):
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
) -> Optional[Tuple[str, Dict[str, str]]]:
    """Place one component sequentially across >=2 GPUs (contiguous pipeline_parallel fill)."""
    if len(fresh) < 2 or not blocks.get("blocks"):
        return None
    min_mult = min(d.get_cost_multiplier(model_dtype) for d in fresh)
    if mem.weight_mb * min_mult + mem.activation_mb > sum(d.free_mb for d in fresh):
        return None

    disk_mb = sum(blocks["block_sizes"].values()) + blocks.get("non_block_mb", 0)
    dtype_scale = (mem.weight_mb / disk_mb) if disk_mb > 0 else 1.0
    act_reserve_mb = mem.activation_mb
    shard_map: Dict[str, str] = {}

    cur = _place_non_block(comp_name, blocks, dtype_scale, model_dtype, act_reserve_mb, fresh, shard_map)
    if cur is None:
        return None

    total_block_mb = sum(blocks["block_sizes"].values()) * dtype_scale
    start_idx = cur
    n_pp, targets, room_base = proportional_pipeline_targets(
        fresh, start_idx, total_block_mb, act_reserve_mb, model_dtype,
    )
    last_pp_idx = start_idx + n_pp - 1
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
            if dev.can_fit(real_b + act_reserve_mb) and not over_share:
                dev.used_mb += real_b
                gpu_weight_mb += real_b
                dev.components.append(f"{comp_name}.block.{bnum}")
                for key in bkeys:
                    shard_map[key] = dev.device_string
                placed_whole = True
                break
            cur += 1
            gpu_weight_mb = 0.0
        if not placed_whole:
            scaled_ks = {k: int(v * dtype_scale) for k, v in blocks.get("key_sizes", {}).items()}
            placed = place_block_fn(
                comp_name, bnum, bkeys, scaled_ks, fresh, model_dtype,
                act_reserve_mb=act_reserve_mb,
            )
            if not placed:
                return None
            shard_map.update(placed)
        remaining_base_mb -= base_b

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
) -> Optional[Dict[str, str]]:
    """Distribute a single oversized block's keys across GPUs while honoring `act_reserve_mb`."""
    shard_map: Dict[str, str] = {}
    for key in sorted(block_keys, key=lambda k: key_sizes.get(k, 0), reverse=True):
        key_mb = key_sizes.get(key, 0) / (1024 * 1024)
        candidates = [
            d for d in devices
            if d.can_fit(d.get_real_block_size(key_mb, model_dtype) + act_reserve_mb)
        ]
        if not candidates:
            return None
        target = max(candidates, key=lambda d: d.free_mb - d.get_real_block_size(key_mb, model_dtype))
        target.used_mb += target.get_real_block_size(key_mb, model_dtype)
        target.components.append(f"{comp_name}.block.{block_num}.key")
        shard_map[key] = target.device_string
    return shard_map
