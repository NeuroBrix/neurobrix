"""Pure-Python Prism planner helpers for disk-backed intra-tensor chunk streaming (PyTorch branch).

Torch-free (`vci` safe): decides which oversized non-block tensors (`embed_tokens`, `lm_head`, etc.)
can be promoted to bounded chunked disk streaming when `layer_streaming` would otherwise be refused
by tight host/unified memory.
"""
from __future__ import annotations

import mmap
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple


def choose_disk_stream_keys(
    non_block_sizes: Mapping[str, int],
    available_bytes: int,
    *,
    budget_fraction: float = 1.0,
    max_chunk_bytes: Optional[int] = None,
) -> Tuple[Dict[str, int], int]:
    """Promote oversized non-block keys to chunked disk streaming until resident bytes fit `available_bytes`.

    Returns `(promoted_chunks, effective_flow_read_bytes)` where `promoted_chunks` maps each
    promoted key to its chunk byte budget and `effective_flow_read_bytes` is the remaining
    resident non-block bytes plus the single largest active chunk buffer.
    """
    if not (0.0 < float(budget_fraction) <= 1.0):
        raise ValueError(f"ZERO FALLBACK: budget_fraction must be in (0, 1], got {budget_fraction}")
    if available_bytes < 0:
        raise ValueError(f"ZERO FALLBACK: available_bytes must be >= 0, got {available_bytes}")

    total_bytes = sum(int(v) for v in non_block_sizes.values())
    if not non_block_sizes or (max_chunk_bytes is None and total_bytes <= available_bytes):
        return {}, total_bytes

    page = max(1, int(mmap.PAGESIZE))
    raw_budget = int(max(available_bytes, page) * float(budget_fraction))
    aligned_budget = max(page, (raw_budget // page) * page)
    if max_chunk_bytes is not None:
        if int(max_chunk_bytes) <= 0:
            raise ValueError(f"ZERO FALLBACK: max_chunk_bytes must be > 0, got {max_chunk_bytes}")
        aligned_budget = min(aligned_budget, max(page, (int(max_chunk_bytes) // page) * page))

    promoted: Dict[str, int] = {}
    residual = total_bytes
    for key, size in sorted(non_block_sizes.items(), key=lambda kv: (-int(kv[1]), kv[0])):
        sz = int(size)
        if sz <= 0:
            continue
        if max_chunk_bytes is not None and sz <= aligned_budget:
            if not promoted and total_bytes <= available_bytes:
                return {}, total_bytes
            if promoted and (residual + max(promoted.values(), default=0)) <= available_bytes:
                break
        chunk_bytes = min(sz, aligned_budget)
        promoted[key] = chunk_bytes
        residual -= sz
        effective = residual + max(promoted.values(), default=0)
        if max_chunk_bytes is None and effective <= available_bytes:
            return promoted, effective

    effective = residual + max(promoted.values(), default=0)
    return promoted, effective


def plan_disk_stream_for_components(
    read_components: Sequence[str],
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    is_block_key: Callable[[str], bool],
    available_bytes: int,
    *,
    budget_fraction: float = 1.0,
    budget_mb: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, int]], int]:
    """Plan disk-backed chunk streaming across `read_components` for non-block weights."""
    flat_sizes: Dict[str, int] = {}
    owners: Dict[str, Tuple[str, str]] = {}
    for comp in read_components:
        for key, size in (sizes_by_comp.get(comp) or {}).items():
            if is_block_key(key):
                continue
            qualified = f"{comp}::{key}"
            flat_sizes[qualified] = int(size)
            owners[qualified] = (comp, key)

    max_chunk_bytes: Optional[int] = None
    if budget_mb is not None:
        validated_mb = validate_ssd_stream_budget_mb(budget_mb)
        if validated_mb == 0:
            return {}, sum(flat_sizes.values())
        max_chunk_bytes = validated_mb * 1024 * 1024
    promoted, effective_bytes = choose_disk_stream_keys(
        flat_sizes, available_bytes, budget_fraction=budget_fraction, max_chunk_bytes=max_chunk_bytes
    )
    by_comp: Dict[str, Dict[str, int]] = {}
    for qualified, chunk_bytes in promoted.items():
        comp, key = owners[qualified]
        by_comp.setdefault(comp, {})[key] = chunk_bytes
    return by_comp, effective_bytes


def effective_key_sizes(
    key_sizes: Mapping[str, Mapping[str, int]],
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, int]]],
) -> Dict[str, Dict[str, int]]:
    """Return `key_sizes` with disk-streamed keys capped at their planned chunk byte budget."""
    if not disk_stream_tensors:
        return {comp: dict(ks) for comp, ks in key_sizes.items()}
    out: Dict[str, Dict[str, int]] = {}
    for comp, ks in key_sizes.items():
        streamed = disk_stream_tensors.get(comp) or {}
        if not streamed:
            out[comp] = dict(ks)
            continue
        out[comp] = {
            k: min(int(sz), int(streamed[k])) if k in streamed else int(sz)
            for k, sz in ks.items()
        }
    return out


def validate_ssd_stream_budget_mb(ssd_stream_budget_mb: int) -> int:
    """Validate `ssd_stream_budget_mb`, refusing negative budgets (`ZERO FALLBACK`)."""
    val = int(ssd_stream_budget_mb)
    if val < 0:
        raise ValueError(f"ZERO FALLBACK: ssd_stream_budget_mb must be >= 0, got {ssd_stream_budget_mb}")
    return val


def resolve_flow_read_budget(
    read_components: Sequence[str],
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    is_block_key: Callable[[str], bool],
    avail_for_flow: int,
    *,
    budget_fraction: float = 1.0,
    ssd_stream_budget_mb: int = 0,
) -> Tuple[int, Dict[str, Dict[str, int]], int]:
    """Compute `(flow_read_bytes, disk_stream_tensors, segment_budget)` for `layer_streaming`."""
    budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    flow_read_bytes = sum(
        int(size) for name in read_components
        for key, size in (sizes_by_comp.get(name) or {}).items()
        if not is_block_key(key)
    )
    segment_budget = avail_for_flow - flow_read_bytes
    disk_stream_tensors: Dict[str, Dict[str, int]] = {}
    if budget_mb > 0 and flow_read_bytes > 0 and avail_for_flow > 0:
        disk_stream_tensors, flow_read_bytes = plan_disk_stream_for_components(
            read_components, sizes_by_comp, is_block_key, avail_for_flow,
            budget_fraction=budget_fraction, budget_mb=budget_mb,
        )
        segment_budget = avail_for_flow - flow_read_bytes
    return flow_read_bytes, disk_stream_tensors, segment_budget


def is_fully_disk_streamed(
    comp_name: str,
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, int]]],
    is_block_key: Callable[[str], bool],
) -> bool:
    """Return True when every key of `comp_name` is non-block and covered by `disk_stream_tensors`."""
    streamed = (disk_stream_tensors or {}).get(comp_name) or {}
    comp_sizes = (sizes_by_comp or {}).get(comp_name) or {}
    if not streamed or not comp_sizes:
        return False
    return all((not is_block_key(k)) and (k in streamed) for k in comp_sizes)


def oversized_flow_read_components(
    comp_names: Sequence[str],
    graphs: Mapping[str, object],
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    is_block_key: Callable[[str], bool],
    flow_reads_fn: Callable[[str, object, object], bool],
    topology: object,
    ssd_stream_budget_mb: int,
) -> set:
    """Return active flow-read components holding a non-block weight larger than `ssd_stream_budget_mb`."""
    budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    if budget_mb <= 0:
        return set()
    limit_bytes = budget_mb * 1024 * 1024
    return {
        name for name in comp_names
        if flow_reads_fn(name, graphs.get(name), topology)
        and any(
            (not is_block_key(key)) and int(size) > limit_bytes
            for key, size in (sizes_by_comp.get(name) or {}).items()
        )
    }
