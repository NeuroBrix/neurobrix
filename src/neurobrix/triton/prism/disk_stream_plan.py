"""Bounded SSD disk-streaming planner helpers for Triton Prism (zero torch).

Torch-free (`vci` safe): decides which oversized non-block tensors (`embed_tokens`, `lm_head`, etc.)
must be promoted to chunked mmap disk streaming under `ssd_stream_budget_mb` so `layer_streaming`
leaves room for segments and prices host RAM at the chunk budget instead of whole-tensor size.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from nbxtensor.io import SF_DTYPE_INFO


def _page_align_down(nbytes: int) -> int:
    ps = mmap.PAGESIZE
    return max(ps, (int(nbytes) // ps) * ps)


def choose_disk_stream_keys(
    non_block_sizes: Mapping[str, int],
    available_bytes: int,
    *,
    max_chunk_bytes: int,
) -> Tuple[Dict[str, int], int]:
    """Promote largest non-block keys to chunked disk streaming until `effective <= available_bytes`."""
    total_bytes = sum(int(v) for v in non_block_sizes.values())
    if not non_block_sizes or total_bytes <= available_bytes:
        return {}, total_bytes
    if int(max_chunk_bytes) <= 0:
        raise ValueError(f"ZERO FALLBACK: max_chunk_bytes must be > 0, got {max_chunk_bytes}")

    ps = mmap.PAGESIZE
    aligned_budget = _page_align_down(min(max(int(available_bytes), ps), int(max_chunk_bytes)))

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
    budget_mb: int,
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

    validated_mb = validate_ssd_stream_budget_mb(budget_mb)
    if validated_mb == 0:
        return {}, sum(flat_sizes.values())
    max_chunk_bytes = validated_mb * 1024 * 1024
    promoted, effective_bytes = choose_disk_stream_keys(
        flat_sizes, available_bytes, max_chunk_bytes=max_chunk_bytes
    )
    by_comp: Dict[str, Dict[str, int]] = {}
    for qualified, chunk_bytes in promoted.items():
        comp, key = owners[qualified]
        by_comp.setdefault(comp, {})[key] = chunk_bytes
    return by_comp, effective_bytes


def _read_safetensors_header(shard_path: Path) -> Tuple[int, Dict[str, Any]]:
    with open(shard_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header_len, header


_DTYPE_TO_SF = {
    "float32": "F32", "float16": "F16", "bfloat16": "BF16", "float64": "F64",
    "int32": "I32", "int64": "I64", "int16": "I16", "int8": "I8", "uint8": "U8",
}


def _head_component_from_topology(base_dir: Path) -> Optional[str]:
    topo_path = base_dir / "topology.json"
    if not topo_path.is_file():
        return None
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    hc = ((topo.get("flow") or {}).get("vlm") or {}).get("head_component")
    if not hc:
        hc = (topo.get("generation") or {}).get("head_component")
    return str(hc) if hc else None


def _role_from_facts(comp: str, entry: Mapping[str, Any], head_component: Optional[str]) -> Optional[str]:
    sem = entry.get("semantic") or {}
    block_type = sem.get("block_type")
    module = sem.get("module")
    if block_type == "emb" and module in (None, "", "token"):
        return "embed"
    if block_type == "head" or (head_component and comp == head_component):
        return "lm_head"
    return None


def _spec_for_entry(
    comp: str,
    key: str,
    chunk_bytes: int,
    entry: Mapping[str, Any],
    shard_path: Optional[Path],
    header_cache: Dict[Path, Tuple[int, Dict[str, Any]]],
    head_component: Optional[str],
) -> Optional[Dict[str, Any]]:
    kind = _role_from_facts(comp, entry, head_component)
    if kind is None:
        return None
    if shard_path is None or not shard_path.is_file():
        shape = entry.get("shape") or ()
        raw_dt = str(entry.get("dtype", ""))
        sf_dtype = _DTYPE_TO_SF.get(raw_dt, raw_dt)
        if len(shape) != 2 or sf_dtype not in SF_DTYPE_INFO:
            return None
        base_offset = 0
    else:
        if shard_path not in header_cache:
            header_cache[shard_path] = _read_safetensors_header(shard_path)
        header_len, header = header_cache[shard_path]
        meta = header.get(key)
        if not isinstance(meta, dict):
            return None
        shape = meta.get("shape") or ()
        sf_dtype = str(meta.get("dtype", ""))
        offsets = meta.get("data_offsets") or ()
        if len(shape) != 2 or sf_dtype not in SF_DTYPE_INFO or len(offsets) != 2:
            return None
        base_offset = int(8 + header_len + offsets[0])
    return {
        "kind": kind,
        "weight_key": key,
        "chunk_bytes": int(chunk_bytes),
        "shard_path": str(shard_path) if shard_path is not None else "",
        "base_offset": base_offset,
        "shape": [int(shape[0]), int(shape[1])],
        "sf_dtype": sf_dtype,
    }


def build_disk_stream_specs(
    container: Any,
    promoted_by_comp: Mapping[str, Mapping[str, int]],
    sizes_by_comp: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], int]:
    """Resolve `promoted_by_comp` into concrete safetensors mmap specs and return `(specs_by_comp, skipped_bytes)`."""
    base = getattr(container, "cache_path", None)
    if base is None or not promoted_by_comp:
        return {}, 0
    base_dir = Path(base)
    head_component = _head_component_from_topology(base_dir)
    specs_by_comp: Dict[str, Dict[str, Dict[str, Any]]] = {}
    skipped_bytes = 0
    header_cache: Dict[Path, Tuple[int, Dict[str, Any]]] = {}

    for comp, key_chunks in promoted_by_comp.items():
        wi_path = base_dir / "components" / comp / "weights_index.json"
        if not wi_path.is_file():
            skipped_bytes += sum(int((sizes_by_comp or {}).get(comp, {}).get(k, 0)) for k in key_chunks)
            continue
        tensors = json.loads(wi_path.read_text(encoding="utf-8")).get("tensors") or {}
        for key, chunk_bytes in key_chunks.items():
            entry = tensors.get(key) or {}
            shard_name = entry.get("shard")
            shard_path = base_dir / "components" / comp / "weights" / shard_name if shard_name else None
            spec = _spec_for_entry(comp, key, chunk_bytes, entry, shard_path, header_cache, head_component)
            if spec is None:
                skipped_bytes += int((sizes_by_comp or {}).get(comp, {}).get(key, 0))
            else:
                specs_by_comp.setdefault(comp, {})[key] = spec
    return specs_by_comp, skipped_bytes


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
    ssd_stream_budget_mb: int = 0,
    container: Any = None,
) -> Tuple[int, Dict[str, Dict[str, Any]], int]:
    """Compute `(flow_read_bytes, disk_stream_tensors, segment_budget)` for `layer_streaming`."""
    budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    flow_read_bytes = sum(
        int(size) for name in read_components
        for key, size in (sizes_by_comp.get(name) or {}).items()
        if not is_block_key(key)
    )
    segment_budget = avail_for_flow - flow_read_bytes
    disk_stream_tensors: Dict[str, Dict[str, Any]] = {}
    if budget_mb > 0 and segment_budget <= 0 and flow_read_bytes > 0 and avail_for_flow > 0:
        promoted, effective_bytes = plan_disk_stream_for_components(
            read_components, sizes_by_comp, is_block_key, avail_for_flow,
            budget_mb=budget_mb,
        )
        if promoted and getattr(container, "cache_path", None) is not None:
            disk_stream_tensors, skipped_bytes = build_disk_stream_specs(
                container, promoted, sizes_by_comp
            )
            if disk_stream_tensors:
                flow_read_bytes = effective_bytes + skipped_bytes
                segment_budget = avail_for_flow - flow_read_bytes
    return flow_read_bytes, disk_stream_tensors, segment_budget

def attach_disk_stream_to_plan(
    plan: Any,
    parts: Mapping[str, Any],
    graphs: Optional[Mapping[str, Any]],
    moe: Optional[Mapping[str, Any]],
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, Any]]],
) -> None:
    """Populate `layer_stream_*` metadata and `disk_stream_tensors` on `plan`."""
    import copy
    plan.layer_stream_plan = {
        name: [[seg.first_op, seg.last_op] for seg in part.segments]
        for name, part in parts.items()
    }
    plan.layer_stream_graph = dict(graphs or {})
    plan.layer_stream_moe = dict(moe or {})
    plan.layer_stream_chunks = {name: [dict(c) for c in part.chunks] for name, part in parts.items() if part.chunks}
    plan.layer_stream_swapped = sorted(name for name, part in parts.items() if part.swapped)
    plan.layer_stream_resident = {name: list(part.resident) for name, part in parts.items() if part.resident}
    plan.disk_stream_tensors = copy.deepcopy(disk_stream_tensors or {})
    if plan.disk_stream_tensors:
        names = ", ".join(f"{c}:{k}" for c, ks in sorted(plan.disk_stream_tensors.items()) for k in sorted(ks))
        plan.selection_reason = f"{plan.selection_reason} — disk-streamed: {names}"
