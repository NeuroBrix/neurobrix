"""Pure-Python Prism planner helpers for disk-backed intra-tensor chunk streaming (Triton branch).

Torch-free (`vci` safe): decides which oversized non-block tensors (`embed_tokens`, `lm_head`, etc.)
can be promoted to bounded chunked disk streaming when `layer_streaming` would otherwise be refused
by tight host/unified memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import mmap
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple


def choose_disk_stream_keys(
    non_block_sizes: Mapping[str, int],
    available_bytes: int,
    *,
    budget_fraction: float = 1.0,
    max_chunk_bytes: Optional[int] = None,
) -> Tuple[Dict[str, int], int]:
    """Promote largest non-block keys to chunked disk streaming until `effective <= available_bytes`."""
    if not (0.0 < float(budget_fraction) <= 1.0):
        raise ValueError(f"ZERO FALLBACK: budget_fraction must be in (0, 1], got {budget_fraction}")
    if available_bytes < 0:
        raise ValueError(f"ZERO FALLBACK: available_bytes must be >= 0, got {available_bytes}")

    total_bytes = sum(int(v) for v in non_block_sizes.values())
    if not non_block_sizes or total_bytes <= available_bytes:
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
        chunk_bytes = min(sz, aligned_budget)
        promoted[key] = chunk_bytes
        residual -= sz
        effective = residual + max(promoted.values(), default=0)
        if effective <= available_bytes:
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
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, Any]]],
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
        comp_out: Dict[str, int] = {}
        for k, sz in ks.items():
            if k in streamed:
                val = streamed[k]
                cap = int(val["chunk_bytes"]) if isinstance(val, Mapping) else int(val)
                comp_out[k] = min(int(sz), cap)
            else:
                comp_out[k] = int(sz)
        out[comp] = comp_out
    return out


def validate_ssd_stream_budget_mb(ssd_stream_budget_mb: int) -> int:
    """Validate `ssd_stream_budget_mb`, refusing negative budgets (`ZERO FALLBACK`)."""
    from neurobrix.core.state.price import validate_ssd_stream_budget_mb as _validate
    return _validate(ssd_stream_budget_mb)


def _streamable_non_block_sizes(
    container: Any,
    read_components: Sequence[str],
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    is_block_key: Callable[[str], bool],
) -> Tuple[Dict[str, Dict[str, int]], int]:
    """Split non-block sizes into `(streamable_by_comp, pinned_bytes)` using container semantic facts."""
    base = getattr(container, "cache_path", None)
    if base is None:
        return {c: dict(sizes_by_comp.get(c) or {}) for c in read_components}, 0
    base_dir = Path(base)
    head_comp: Optional[str] = None
    topo_path = base_dir / "topology.json"
    if topo_path.is_file():
        topo = json.loads(topo_path.read_text(encoding="utf-8"))
        flow = topo.get("flow") or {}
        hc = (flow.get("vlm") or {}).get("head_component") or (flow.get("generation") or {}).get("head_component")
        head_comp = str(hc) if hc else None

    streamable: Dict[str, Dict[str, int]] = {}
    pinned_bytes = 0
    for comp in read_components:
        wi_path = base_dir / "components" / comp / "weights_index.json"
        tensors = json.loads(wi_path.read_text(encoding="utf-8")).get("tensors") or {} if wi_path.is_file() else {}
        for key, size in (sizes_by_comp.get(comp) or {}).items():
            if is_block_key(key):
                continue
            entry = tensors.get(key) or {}
            sem = entry.get("semantic") or {}
            btype = str(sem.get("block_type") or "").strip().lower()
            shape = entry.get("shape") or ()
            is_role = (
                btype == "emb"
                or btype in ("head", "lm_head")
                or (head_comp is not None and comp == head_comp and len(shape) == 2)
            )
            if is_role:
                streamable.setdefault(comp, {})[key] = int(size)
            else:
                pinned_bytes += int(size)
    return streamable, pinned_bytes


def resolve_flow_read_budget(
    read_components: Sequence[str],
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    is_block_key: Callable[[str], bool],
    avail_for_flow: int,
    *,
    budget_fraction: float = 1.0,
    ssd_stream_budget_mb: int = 0,
    defer_to_crowding: bool = False,
    auto_budget_mb: int = 0,
    container: Any = None,
) -> Tuple[int, Dict[str, Dict[str, Any]], int]:
    """Compute `(flow_read_bytes, disk_stream_tensors, segment_budget)` for `layer_streaming`."""
    budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    auto_mb = validate_ssd_stream_budget_mb(auto_budget_mb)
    flow_read_bytes = sum(
        int(size) for name in read_components
        for key, size in (sizes_by_comp.get(name) or {}).items()
        if not is_block_key(key)
    )
    segment_budget = avail_for_flow - flow_read_bytes
    disk_stream_tensors: Dict[str, Dict[str, Any]] = {}
    explicit_trigger = budget_mb > 0 and segment_budget <= 0 and not defer_to_crowding
    auto_trigger = (
        budget_mb == 0
        and auto_mb > 0
        and ((segment_budget <= 0 and not defer_to_crowding) or (segment_budget > 0 and flow_read_bytes > avail_for_flow // 2))
    )
    if (explicit_trigger or auto_trigger) and flow_read_bytes > 0 and avail_for_flow > 0:
        eff_budget_mb = budget_mb if explicit_trigger else auto_mb
        cand_sizes, pinned_bytes = _streamable_non_block_sizes(container, read_components, sizes_by_comp, is_block_key)
        target_avail = avail_for_flow if explicit_trigger else min(avail_for_flow, max(1, avail_for_flow // 4))
        target_for_streamable = max(0, target_avail - pinned_bytes)
        if cand_sizes:
            promoted, eff_streamable = plan_disk_stream_for_components(
                read_components, cand_sizes, is_block_key, target_for_streamable,
                budget_fraction=budget_fraction, budget_mb=eff_budget_mb,
            )
            if promoted and getattr(container, "cache_path", None) is not None:
                from neurobrix.triton.disk_stream_specs import build_disk_stream_specs
                disk_stream_tensors, skipped_bytes = build_disk_stream_specs(
                    container, promoted, cand_sizes
                )
                if disk_stream_tensors:
                    flow_read_bytes = eff_streamable + pinned_bytes + skipped_bytes
                    segment_budget = avail_for_flow - flow_read_bytes
    return flow_read_bytes, disk_stream_tensors, segment_budget


def is_fully_disk_streamed(
    comp_name: str,
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, Any]]],
    is_block_key: Callable[[str], bool],
) -> bool:
    """Return True when every key of `comp_name` is non-block and covered by `disk_stream_tensors`."""
    streamed = (disk_stream_tensors or {}).get(comp_name) or {}
    comp_sizes = (sizes_by_comp or {}).get(comp_name) or {}
    if not streamed or not comp_sizes:
        return False
    return all((not is_block_key(k)) and (k in streamed) for k in comp_sizes)


def has_promotable_beside(
    resident_beside: int,
    sorted_comps: Sequence[Tuple[str, object]],
    streamed: set,
    tiled: Mapping[str, object],
    unstreamable: set,
    graphs: Mapping[str, object],
    sized: Mapping[str, object],
    beside_fn: Optional[Callable[[set], int]] = None,
) -> bool:
    """Return True when `resident_beside > 0` and a whole component can still be promoted with positive gain."""
    if resident_beside <= 0:
        return False
    cands = [
        n for n, _ in sorted_comps
        if n not in streamed and n not in tiled and n not in unstreamable and n in graphs and n in sized
    ]
    if beside_fn is None:
        return bool(cands)
    return any(resident_beside - int(beside_fn(streamed | {n})) > 0 for n in cands)
