"""Standalone stdlib-only extraction of compact `neurobrix.plan-inputs/1` metadata from `.nbx` containers.

Reads only metadata (`manifest.json`, `topology.json`, `runtime/defaults.json`,
`components/*/{*config*.json,profile.json,weights_index.json,graph.json,runtime.json,stream*.json}`)
without loading `.safetensors` weights or retaining any constant numeric values.
Zero non-stdlib dependencies so the Hub can vendor this single file directly.
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

PLAN_INPUTS_SCHEMA = "neurobrix.plan-inputs/1"
_SUPPORTED_CONTAINER_VERSION = "0.2"
_COMPACT_TENSOR_FIELDS = ("shard", "dtype", "shape", "size_bytes")
_FIXED_SUBFILES = ("profile.json", "runtime.json", "stream.json", "stream_first.json", "stream_next.json")

#: Sourced ceilings: non-graph metadata JSONs are < 5 MB in real 0.2 containers;
#: real catalogue `graph.json` reaches ~633 MB before `constant_data` stripping.
MAX_METADATA_MEMBER_BYTES = 32 * 1024 * 1024
MAX_GRAPH_MEMBER_BYTES = 1024 * 1024 * 1024


def require_safe_segment(value: Any, *, field: str) -> str:
    """Validate a single path segment (`model_name`, component name, or filename) before any path use."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Unsafe or missing {field}: {value!r}")
    if value in (".", "..") or "/" in value or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError(f"Unsafe path segment for {field}: {value!r}")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"Control character in {field}: {value!r}")
    return value


def get_category_from_config(config: Dict[str, Any]) -> str:
    """Get component category directly from config (`_class_name > architectures[0] > model_type`)."""
    class_name = config.get("_class_name")
    if class_name:
        return str(class_name)
    archs = config.get("architectures") or []
    if archs:
        return str(archs[0])
    model_type = config.get("model_type")
    if model_type:
        return str(model_type)
    return "unknown"


def component_config_priority(comp_name: str, available_names: List[str]) -> List[str]:
    """Return candidate `*config*.json` filenames in `NBXContainer` priority order."""
    preferred = [
        "config.json",
        f"{comp_name}_config.json",
        "scheduler_config.json",
        "tokenizer_config.json",
    ]
    ordered = [name for name in preferred if name in available_names]
    for name in sorted(available_names):
        if "config" in name and name.endswith(".json") and name not in ordered:
            ordered.append(name)
    return ordered


def select_component_config(comp_name: str, config_files: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pick the authoritative component config dictionary using `NBXContainer` priority."""
    for name in component_config_priority(comp_name, list(config_files)):
        cfg = config_files.get(name)
        if isinstance(cfg, dict):
            return cfg
    return {}


def _is_kept_component_file(fname: str, *, include_graph: bool) -> bool:
    if fname in _FIXED_SUBFILES or fname == "weights_index.json":
        return True
    if include_graph and fname == "graph.json":
        return True
    return "config" in fname and fname.endswith(".json")


def _sanitize_strict_json(value: Any) -> Any:
    """Recursively replace non-finite floats so output is strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_strict_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_strict_json(v) for v in value]
    return value


def _strip_op_constant_values(value: Any) -> Any:
    """Strip float constant values inside op attributes while keeping integer shapes/dims."""
    if isinstance(value, float):
        return None
    if isinstance(value, dict):
        if value.get("type") == "scalar" and isinstance(value.get("value"), float):
            stripped = {k: _strip_op_constant_values(v) for k, v in value.items() if k != "value"}
            stripped["value"] = None
            return stripped
        return {k: _strip_op_constant_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_op_constant_values(v) for v in value]
    return value


def strip_graph_constant_data(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Strip all constant data blobs and float constant values from a `graph.json` dict."""
    out = dict(graph)
    tensors = graph.get("tensors")
    if isinstance(tensors, dict):
        compact_tensors: Dict[str, Any] = {}
        for tid, meta in tensors.items():
            if not isinstance(meta, dict):
                compact_tensors[tid] = _sanitize_strict_json(meta)
                continue
            copied = {k: v for k, v in meta.items() if k not in ("constant_value", "data", "values")}
            if copied.get("constant_data"):
                copied["constant_data"] = "1"
            compact_tensors[tid] = _sanitize_strict_json(copied)
        out["tensors"] = compact_tensors

    ops = graph.get("ops")
    if isinstance(ops, dict):
        compact_ops: Dict[str, Any] = {}
        for uid, op in ops.items():
            if isinstance(op, dict) and "attributes" in op:
                copied_op = dict(op)
                copied_op["attributes"] = _strip_op_constant_values(op["attributes"])
                compact_ops[uid] = _sanitize_strict_json(copied_op)
            else:
                compact_ops[uid] = _sanitize_strict_json(op)
        out["ops"] = compact_ops
    return _sanitize_strict_json(out)


def _shard_entry_bytes(val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Invalid shard byte size: {val!r}")
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, dict) and "size_mb" in val:
        return int(round(float(val["size_mb"]) * (1 << 20)))
    raise ValueError(f"Unsupported weights_index shard metadata: {val!r}")


def summarize_weights_index(index: Dict[str, Any], include_tensors: bool = True) -> Dict[str, Any]:
    """Summarize a component's `weights_index.json` without inventing missing dtypes or shard names."""
    tensors = index.get("tensors") if isinstance(index.get("tensors"), dict) else {}
    shards: Dict[str, int] = {}
    dtype_bytes: Dict[str, int] = {}
    total_bytes = 0
    compact_tensors: Dict[str, Dict[str, Any]] = {}
    raw_shards = index.get("shards") if isinstance(index.get("shards"), dict) else {}
    only_shard = next(iter(raw_shards)) if len(raw_shards) == 1 else None

    for name, meta in tensors.items():
        if not isinstance(meta, dict):
            continue
        sz = int(meta.get("size_bytes") or 0)
        dt = meta.get("dtype") or index.get("dtype")
        if not dt:
            raise ValueError(f"Missing dtype in weights_index for tensor {name!r}")
        sh = meta.get("shard") or only_shard
        if not sh:
            raise ValueError(f"Missing shard in weights_index for tensor {name!r}")
        dt_s, sh_s = str(dt), str(sh)
        total_bytes += sz
        dtype_bytes[dt_s] = dtype_bytes.get(dt_s, 0) + sz
        shards[sh_s] = shards.get(sh_s, 0) + sz
        if include_tensors:
            compact_tensors[name] = {k: meta[k] for k in _COMPACT_TENSOR_FIELDS if k in meta}

    if not shards and raw_shards:
        shards = {str(k): _shard_entry_bytes(v) for k, v in raw_shards.items()}
        total_bytes = int(index.get("total_bytes") or sum(shards.values()))
        if not dtype_bytes and total_bytes and index.get("dtype"):
            dtype_bytes = {str(index["dtype"]): total_bytes}

    out: Dict[str, Any] = {
        "version": index.get("version", "1.0"),
        "format": index.get("format", "safetensors"),
        "component": index.get("component"),
        "dtype": index.get("dtype"),
        "total_bytes": total_bytes,
        "dtype_bytes": dtype_bytes,
        "shards": shards,
        "tensor_count": len(tensors) if tensors else int(index.get("tensor_count") or 0),
    }
    if include_tensors and compact_tensors:
        out["tensors"] = compact_tensors
    return out


def _read_json_bytes(raw: Optional[bytes]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    obj = json.loads(raw.decode("utf-8"))
    return obj if isinstance(obj, dict) else None


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    """Decompress a single ZIP member with a strict uncompressed byte cap against zip bombs."""
    if int(info.file_size) > limit:
        raise ValueError(f"ZIP member {info.filename!r} declared size {info.file_size} exceeds cap {limit}")
    with zf.open(info, "r") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"ZIP member {info.filename!r} exceeds decompression cap ({limit} bytes)")
    return data


def _build_component_entry(
    comp_name: str,
    files: Dict[str, bytes],
    shard_sizes: Dict[str, int],
    *,
    include_graph: bool,
    include_tensors: bool,
) -> Dict[str, Any]:
    config_files: Dict[str, Dict[str, Any]] = {}
    for fname, raw in files.items():
        if "config" in fname and fname.endswith(".json"):
            parsed = _read_json_bytes(raw)
            if parsed is not None:
                config_files[fname] = parsed
    config = select_component_config(comp_name, config_files)
    profile = _read_json_bytes(files.get("profile.json"))
    wi_raw = _read_json_bytes(files.get("weights_index.json"))
    graph_raw = _read_json_bytes(files.get("graph.json")) if include_graph else None

    comp_dtype = (profile or {}).get("hints", {}).get("dtype") or config.get("torch_dtype")
    if comp_dtype is None and wi_raw is not None:
        comp_dtype = wi_raw.get("dtype")
    entry: Dict[str, Any] = {
        "category": get_category_from_config(config),
        "dtype": comp_dtype,
    }
    if config:
        entry["config"] = config
    if any(fname != "config.json" for fname in config_files):
        entry["config_files"] = config_files
    if profile is not None:
        entry["profile"] = profile
    if wi_raw is not None:
        wi = summarize_weights_index(wi_raw, include_tensors=include_tensors)
        if shard_sizes:
            wi["shards"] = {Path(k).name: int(v) for k, v in shard_sizes.items()}
            wi["total_bytes"] = max(int(wi.get("total_bytes") or 0), sum(wi["shards"].values()))
        entry["weights_index"] = wi
    elif shard_sizes:
        if not comp_dtype:
            raise ValueError(f"Missing dtype for component {comp_name!r} weights")
        tot = sum(shard_sizes.values())
        entry["weights_index"] = {
            "version": "1.0",
            "component": comp_name,
            "dtype": comp_dtype,
            "total_bytes": tot,
            "dtype_bytes": {str(comp_dtype): tot},
            "shards": {Path(k).name: int(v) for k, v in shard_sizes.items()},
            "tensor_count": 0,
        }
    if graph_raw is not None:
        entry["graph"] = strip_graph_constant_data(graph_raw)
    for extra_name in ("runtime.json", "stream.json", "stream_first.json", "stream_next.json"):
        if extra_name in files:
            extra_obj = _read_json_bytes(files[extra_name])
            if extra_obj is not None:
                entry[extra_name[:-5]] = extra_obj
    return entry


def _accumulate_totals(comp_summary: Dict[str, Any], dtype_totals: Dict[str, int]) -> int:
    wi = comp_summary.get("weights_index") or {}
    comp_bytes = int(wi.get("total_bytes") or sum((wi.get("shards") or {}).values()))
    for dt, val in (wi.get("dtype_bytes") or {}).items():
        dtype_totals[dt] = dtype_totals.get(dt, 0) + int(val)
    return comp_bytes


def _validate_manifest_version(manifest: Dict[str, Any]) -> str:
    ver = manifest.get("nbx_container_version")
    if not isinstance(ver, str) or ver.strip() != _SUPPORTED_CONTAINER_VERSION:
        raise RuntimeError(
            f"NBX CONTAINER VERSION: plan-inputs requires nbx_container_version={_SUPPORTED_CONTAINER_VERSION!r}, "
            f"got {ver!r}"
        )
    return ver.strip()


def _assemble_plan_inputs(
    manifest: Dict[str, Any],
    topology: Dict[str, Any],
    runtime_defaults: Dict[str, Any],
    comp_files: Dict[str, Dict[str, bytes]],
    shard_sizes_by_comp: Dict[str, Dict[str, int]],
    *,
    download_size_bytes: Optional[int],
    include_graph: bool,
    include_tensors: bool,
) -> Dict[str, Any]:
    ver = _validate_manifest_version(manifest)
    components: Dict[str, Any] = {}
    total_weight_bytes = 0
    dtype_breakdown: Dict[str, int] = {}
    for cname in sorted(set(comp_files) | set(shard_sizes_by_comp)):
        entry = _build_component_entry(
            cname,
            comp_files.get(cname, {}),
            shard_sizes_by_comp.get(cname, {}),
            include_graph=include_graph,
            include_tensors=include_tensors,
        )
        components[cname] = entry
        total_weight_bytes += _accumulate_totals(entry, dtype_breakdown)
    payload = _sanitize_strict_json({
        "schema": PLAN_INPUTS_SCHEMA,
        "nbx_container_version": ver,
        "model_name": manifest.get("model_name"),
        "family": manifest.get("family"),
        "dtype": manifest.get("dtype"),
        "download_size_bytes": download_size_bytes,
        "total_weight_bytes": total_weight_bytes,
        "dtype_breakdown": dtype_breakdown,
        "manifest": manifest,
        "topology": topology,
        "runtime_defaults": runtime_defaults,
        "components": components,
    })
    json.dumps(payload, allow_nan=False)
    return payload


def extract_plan_inputs_from_zip(
    zf: zipfile.ZipFile,
    *,
    download_size_bytes: Optional[int] = None,
    include_graph: bool = True,
    include_tensors: bool = True,
    max_metadata_member_bytes: int = MAX_METADATA_MEMBER_BYTES,
    max_graph_member_bytes: int = MAX_GRAPH_MEMBER_BYTES,
) -> Dict[str, Any]:
    """Extract compact plan-inputs from an open `.nbx` ZipFile without reading `.safetensors` weights."""
    names = {info.filename: info for info in zf.infolist() if not info.is_dir()}
    read_meta = lambda fn: _read_json_bytes(_read_zip_member_bounded(zf, names[fn], max_metadata_member_bytes))
    manifest = read_meta("manifest.json") if "manifest.json" in names else {}
    topology = read_meta("topology.json") if "topology.json" in names else {}
    runtime_defaults = read_meta("runtime/defaults.json") if "runtime/defaults.json" in names else {}

    comp_files: Dict[str, Dict[str, bytes]] = {}
    shard_sizes: Dict[str, Dict[str, int]] = {}
    for fn, info in names.items():
        if not fn.startswith("components/"):
            continue
        parts = fn.split("/")
        if len(parts) < 3:
            continue
        cname = parts[1]
        if fn.endswith(".safetensors"):
            shard_sizes.setdefault(cname, {})[Path(fn).name] = int(info.file_size)
        elif len(parts) == 3 and _is_kept_component_file(parts[2], include_graph=include_graph):
            cap = max_graph_member_bytes if parts[2] == "graph.json" else max_metadata_member_bytes
            comp_files.setdefault(cname, {})[parts[2]] = _read_zip_member_bounded(zf, info, cap)

    return _assemble_plan_inputs(
        manifest or {},
        topology or {},
        runtime_defaults or {},
        comp_files,
        shard_sizes,
        download_size_bytes=download_size_bytes,
        include_graph=include_graph,
        include_tensors=include_tensors,
    )


def _extract_from_dir(root: Path, *, include_graph: bool, include_tensors: bool) -> Dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").is_file() else {}
    topology = json.loads((root / "topology.json").read_text()) if (root / "topology.json").is_file() else {}
    defaults_p = root / "runtime" / "defaults.json"
    runtime_defaults = json.loads(defaults_p.read_text()) if defaults_p.is_file() else {}
    comp_files: Dict[str, Dict[str, bytes]] = {}
    shard_sizes: Dict[str, Dict[str, int]] = {}
    comp_root = root / "components"
    if comp_root.is_dir():
        for cdir in sorted(p for p in comp_root.iterdir() if p.is_dir()):
            cname = cdir.name
            for fpath in sorted(p for p in cdir.iterdir() if p.is_file()):
                if _is_kept_component_file(fpath.name, include_graph=include_graph):
                    comp_files.setdefault(cname, {})[fpath.name] = fpath.read_bytes()
            for sf in cdir.rglob("*.safetensors"):
                shard_sizes.setdefault(cname, {})[sf.name] = sf.stat().st_size
    return _assemble_plan_inputs(
        manifest,
        topology,
        runtime_defaults,
        comp_files,
        shard_sizes,
        download_size_bytes=None,
        include_graph=include_graph,
        include_tensors=include_tensors,
    )


def extract_plan_inputs(
    source: Path | str, *, include_graph: bool = True, include_tensors: bool = True
) -> Dict[str, Any]:
    """Extract compact plan-inputs from a local `.nbx` archive or extracted cache directory."""
    src = Path(source)
    if src.is_dir():
        return _extract_from_dir(src, include_graph=include_graph, include_tensors=include_tensors)
    if not src.is_file():
        raise FileNotFoundError(f"Container not found: {src}")
    with zipfile.ZipFile(src, "r") as zf:
        return extract_plan_inputs_from_zip(
            zf,
            download_size_bytes=src.stat().st_size,
            include_graph=include_graph,
            include_tensors=include_tensors,
        )
