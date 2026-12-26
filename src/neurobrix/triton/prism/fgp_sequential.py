"""Sequential pipeline_parallel FGP placement for a single component across >=2 GPUs (#3533)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple


def _place_non_block(
    comp_name: str,
    blocks: Dict,
    dtype_scale: float,
    model_dtype: str,
    packing_overhead: float,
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
        real_nb = dev.get_real_block_size(blocks["non_block_mb"] * dtype_scale, model_dtype) * packing_overhead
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
    fgp_target: float,
    place_block_fn: Callable,
) -> Optional[Tuple[str, Dict[str, str]]]:
    """Place one component sequentially across >=2 GPUs (contiguous pipeline_parallel fill)."""
    if len(fresh) < 2 or not blocks.get("blocks"):
        return None
    packing_overhead = 1.0 / fgp_target
    cost_mult = fresh[0].get_cost_multiplier(model_dtype)
    if mem.weight_mb * cost_mult * packing_overhead + mem.activation_mb > sum(d.free_mb for d in fresh):
        return None

    disk_mb = sum(blocks["block_sizes"].values()) + blocks.get("non_block_mb", 0)
    dtype_scale = (mem.weight_mb / disk_mb) if disk_mb > 0 else 1.0
    n_blocks = len(blocks["blocks"])
    act_per_block, act_reserve_mb = mem.activation_mb / n_blocks, mem.activation_mb
    shard_map: Dict[str, str] = {}

    cur = _place_non_block(comp_name, blocks, dtype_scale, model_dtype, packing_overhead, act_reserve_mb, fresh, shard_map)
    if cur is None:
        return None

    total_block_mb = sum(blocks["block_sizes"].values()) * dtype_scale
    n_pp = next(
        (ng for ng in range(1, len(fresh) + 1)
         if (total_block_mb / ng) * packing_overhead + act_reserve_mb <= fresh[ng - 1].capacity_mb),
        len(fresh),
    )
    target_per_gpu = total_block_mb / n_pp if n_pp > 0 else total_block_mb
    gpu_weight_mb = 0.0

    for bnum in sorted(blocks["blocks"].keys()):
        bkeys = blocks["blocks"][bnum]
        real_b = fresh[0].get_real_block_size(blocks["block_sizes"][bnum] * dtype_scale, model_dtype)
        total_b = (real_b + act_per_block) * packing_overhead
        placed_whole = False
        while cur < len(fresh):
            dev = fresh[cur]
            if dev.can_fit(total_b + act_reserve_mb) and not (gpu_weight_mb + real_b > target_per_gpu and cur < n_pp - 1):
                dev.used_mb += total_b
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
                comp_name, bnum, bkeys, scaled_ks, act_per_block, fresh, model_dtype,
                act_reserve_mb=act_reserve_mb,
            )
            if not placed:
                return None
            shard_map.update(placed)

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
    act_budget_mb: float,
    devices: List,
    model_dtype: str,
    act_reserve_mb: float = 0.0,
) -> Optional[Dict[str, str]]:
    """Distribute a single oversized block's keys across GPUs while honoring `act_reserve_mb`."""
    act_per_key = act_budget_mb / max(len(block_keys), 1)
    shard_map: Dict[str, str] = {}
    for key in sorted(block_keys, key=lambda k: key_sizes.get(k, 0), reverse=True):
        key_mb = key_sizes.get(key, 0) / (1024 * 1024)
        total_key = (devices[0].get_real_block_size(key_mb, model_dtype) + act_per_key) * 1.05
        candidates = [d for d in devices if d.can_fit(total_key + act_reserve_mb)]
        if not candidates:
            return None
        target = max(candidates, key=lambda d: d.free_mb)
        target.used_mb += total_key
        target.components.append(f"{comp_name}.block.{block_num}.key")
        shard_map[key] = target.device_string
    return shard_map
