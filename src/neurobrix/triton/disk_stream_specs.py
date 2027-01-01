"""Concrete safetensors spec resolution and plan attachment for Triton disk streaming (zero torch)."""
from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from nbxtensor.io import SF_DTYPE_INFO

from neurobrix.core.runtime.flow_reads import disk_role, index_of


def _read_safetensors_header(shard_path: Path) -> Tuple[int, Dict[str, Any]]:
    with open(shard_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header_len, header


def _spec_for_entry(
    comp: str,
    key: str,
    chunk_bytes: int,
    shard_path: Optional[Path],
    header_cache: Dict[Path, Tuple[int, Dict[str, Any]]],
    kind: Optional[str],
) -> Optional[Dict[str, Any]]:
    if kind is None or shard_path is None or not shard_path.is_file():
        return None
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
    rows, cols = int(shape[0]), int(shape[1])
    start, end = int(offsets[0]), int(offsets[1])
    expected_bytes = rows * cols * SF_DTYPE_INFO[sf_dtype][2]
    if rows < 0 or cols < 0 or start < 0 or end < start or (end - start) != expected_bytes:
        raise ValueError(
            f"ZERO FALLBACK: invalid safetensors byte span for {comp}:{key} in {shard_path}: "
            f"shape={(rows, cols)} dtype={sf_dtype} offsets={(start, end)} expected={expected_bytes}"
        )
    base_offset = int(8 + header_len + start)
    file_size = shard_path.stat().st_size
    if (8 + header_len + end) > file_size:
        raise ValueError(
            f"ZERO FALLBACK: safetensors span for {comp}:{key} exceeds {shard_path} ({8 + header_len + end} > {file_size})"
        )
    return {
        "kind": kind,
        "weight_key": key,
        "chunk_bytes": int(chunk_bytes),
        "shard_path": str(shard_path),
        "base_offset": base_offset,
        "shape": [rows, cols],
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
    topology = json.loads((base_dir / "topology.json").read_text(encoding="utf-8"))
    stored = index_of(base_dir)
    specs_by_comp: Dict[str, Dict[str, Dict[str, Any]]] = {}
    skipped_bytes = 0
    header_cache: Dict[Path, Tuple[int, Dict[str, Any]]] = {}

    for comp, key_chunks in promoted_by_comp.items():
        tensors = stored(comp)
        if not tensors:
            skipped_bytes += sum(int((sizes_by_comp or {}).get(comp, {}).get(k, 0)) for k in key_chunks)
            continue
        for key, chunk_bytes in key_chunks.items():
            entry = tensors.get(key) or {}
            shard_name = entry.get("shard")
            shard_path = base_dir / "components" / comp / "weights" / shard_name if shard_name else None
            role = disk_role(topology, stored, comp, key, entry.get("shape") or ())
            if role == "lm_head" and len(tensors) > 1:
                role = None         # the sliced product adds no bias: a head that has one is held whole
            spec = _spec_for_entry(comp, key, chunk_bytes, shard_path, header_cache, role)
            if spec is None:
                skipped_bytes += int((sizes_by_comp or {}).get(comp, {}).get(key, 0))
            else:
                specs_by_comp.setdefault(comp, {})[key] = spec
    return specs_by_comp, skipped_bytes


def attach_disk_stream_to_plan(
    plan: Any,
    parts: Mapping[str, Any],
    graphs: Optional[Mapping[str, Any]],
    moe: Optional[Mapping[str, Any]],
    disk_stream_tensors: Optional[Mapping[str, Mapping[str, Any]]],
) -> None:
    """Populate `layer_stream_*` metadata and `disk_stream_tensors` on `plan`."""
    plan.layer_stream_plan = {
        name: [[seg.first_op, seg.last_op] for seg in part.segments]
        for name, part in parts.items()
    }
    plan.layer_stream_segment_weights = {
        name: [int(seg.weight_bytes) for seg in part.segments]
        for name, part in parts.items()
    }
    plan.layer_stream_graph = dict(graphs or {})
    plan.layer_stream_moe = dict(moe or {})
    plan.layer_stream_chunks = {name: [dict(c) for c in part.chunks] for name, part in parts.items() if part.chunks}
    host_staged = {
        name: [dict(h) for h in (getattr(part, "host_staged", None) or ())]
        for name, part in parts.items() if getattr(part, "host_staged", None)
    }
    if host_staged:
        plan.layer_stream_host_staged = host_staged
    plan.layer_stream_swapped = sorted(name for name, part in parts.items() if part.swapped)
    swapped_pinned = {
        name: bool(getattr(part, "swapped_pinned"))
        for name, part in parts.items() if getattr(part, "swapped_pinned", None) is not None
    }
    if swapped_pinned:
        plan.layer_stream_swapped_pinned = swapped_pinned
    plan.layer_stream_resident = {name: list(part.resident) for name, part in parts.items() if part.resident}
    plan.layer_stream_sizes = {name: dict(part.sizes) for name, part in parts.items()}
    plan.layer_stream_limits = {name: (part.budget_bytes / (1 << 20), part.card_mb) for name, part in parts.items()
                                if part.budget_bytes}
    plan.disk_stream_tensors = copy.deepcopy(disk_stream_tensors or {})
    if plan.disk_stream_tensors:
        names = ", ".join(f"{c}:{k}" for c, ks in sorted(plan.disk_stream_tensors.items()) for k in sorted(ks))
        plan.selection_reason = f"{plan.selection_reason} - disk-streamed: {names}"


def disk_stream_saved_mb(container: Any, comp_name: str, disk_stream_tensors: Optional[Mapping[str, Any]]) -> float:
    """Return host-RAM MB saved for `comp_name` by streaming `disk_stream_tensors` at their chunk budget."""
    streamed = (disk_stream_tensors or {}).get(comp_name) or {}
    base = getattr(container, "cache_path", None)
    if not streamed or base is None:
        return 0.0
    from neurobrix.triton.prism.disk_stream_plan import effective_key_sizes
    wi = Path(base) / "components" / comp_name / "weights_index.json"
    if not wi.is_file():
        return 0.0
    tensors = json.loads(wi.read_text(encoding="utf-8")).get("tensors") or {}
    full_map = {comp_name: {k: int((tensors.get(k) or {}).get("size_bytes") or 0) for k in streamed}}
    eff_map = effective_key_sizes(full_map, disk_stream_tensors)
    saved = sum(full_map[comp_name].values()) - sum(eff_map[comp_name].values())
    return max(0, saved) / (1024 * 1024)


def subtract_disk_stream_saved_mb(entry_mb: float, saved_mb: float, comp_name: str) -> float:
    """Subtract `saved_mb` when `entry_mb > 0` (component charged to `per_comp`), refusing over-subtraction."""
    if float(entry_mb) <= 0.0:
        return 0.0
    if saved_mb > entry_mb + 1e-3:
        raise ValueError(
            f"ZERO FALLBACK: disk_stream_saved_mb ({saved_mb:.2f} MB) exceeds host ledger entry "
            f"({entry_mb:.2f} MB) for component {comp_name!r}"
        )
    return max(0.0, float(entry_mb) - float(saved_mb))
