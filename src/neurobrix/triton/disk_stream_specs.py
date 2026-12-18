"""Concrete safetensors spec resolution and plan attachment for Triton disk streaming (zero torch)."""
from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from nbxtensor.io import SF_DTYPE_INFO


def _read_safetensors_header(shard_path: Path) -> Tuple[int, Dict[str, Any]]:
    with open(shard_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header_len, header


def _head_component_from_topology(base_dir: Path) -> Optional[str]:
    topo_path = base_dir / "topology.json"
    if not topo_path.is_file():
        return None
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    flow = topo.get("flow") or {}
    hc = (flow.get("vlm") or {}).get("head_component")
    if not hc:
        hc = (flow.get("generation") or {}).get("head_component")
    return str(hc) if hc else None


def _role_from_facts(comp: str, entry: Mapping[str, Any], head_component: Optional[str]) -> Optional[str]:
    sem = entry.get("semantic") or {}
    block_type = sem.get("block_type")
    module = sem.get("module")
    if block_type == "emb" and (module in (None, "", "token")):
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
    plan.layer_stream_graph = dict(graphs or {})
    plan.layer_stream_moe = dict(moe or {})
    plan.layer_stream_chunks = {name: [dict(c) for c in part.chunks] for name, part in parts.items() if part.chunks}
    plan.layer_stream_swapped = sorted(name for name, part in parts.items() if part.swapped)
    plan.layer_stream_resident = {name: list(part.resident) for name, part in parts.items() if part.resident}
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
