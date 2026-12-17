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
            placed = place_block_fn(comp_name, bnum, bkeys, scaled_ks, act_per_block, fresh, model_dtype)
            if not placed:
                return None
            shard_map.update(placed)

    devices_used = list(dict.fromkeys(shard_map.values()))
    return (f"fgp:{','.join(devices_used)}", shard_map) if devices_used else None
