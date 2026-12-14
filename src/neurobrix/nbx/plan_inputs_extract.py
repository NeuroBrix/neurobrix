"""Standalone stdlib-only extraction of compact `neurobrix.plan-inputs/2` metadata from `.nbx` containers.

Reads only metadata (`manifest.json`, `topology.json`, `runtime/defaults.json`,
`components/*/{*config*.json,profile.json,weights_index.json,graph.json,runtime.json,stream*.json,
vendor_tiling.json}`)
without loading `.safetensors` weights. The payload is public (a hub publishes it): from the manifest and every
graph it keeps only what the planner reads (the allow-lists below, each with its reader), never a constant value,
and it shows a build-time name under the planner's neutral name (`PAYLOAD_NAMES`; the reader,
`plan_inputs.materialize_plan_inputs`, maps it back with `CONTAINER_NAMES`).
Zero non-stdlib dependencies so the Hub can vendor this single file directly.
"""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

PLAN_INPUTS_SCHEMA = "neurobrix.plan-inputs/2"
#: the payloads published before the allow-list: the container's own names, read as they are
PLAN_INPUTS_SCHEMA_CONTAINER_NAMES = "neurobrix.plan-inputs/1"
_SUPPORTED_CONTAINER_VERSION = "0.2"
_COMPACT_TENSOR_FIELDS = ("shard", "dtype", "shape", "size_bytes")
_FIXED_SUBFILES = ("profile.json", "runtime.json", "stream.json", "stream_first.json", "stream_next.json",
                   "vendor_tiling.json")

# --- What the planner reads: the allow-list. A key not named here never leaves the container. ---------------------
#: manifest keys read while planning: the version gate (`nbx/spec.refuse_unsupported_nbx_container_version`), the
#: name and family (`cli/commands/run.plan_container`), the dtype (`prism/request_config.py`), the component table
#: (`prism/solver.py`), the modules (`cli/commands/run.py`, the prompt's tokenizer), the scale and the build size
#: (`core/runtime/resolution/container_size.vae_scale_factor`)
PLANNED_MANIFEST_KEYS = frozenset({
    "nbx_container_version", "model_name", "family", "dtype", "components", "modules", "vae_scale_factor",
    "trace_resolution",
})
#: graph-shaped files (graph.json, stream_first.json, stream_next.json): the keys Prism, its profiler and the
#: plan-time graph passes read (`pytorch|triton/prism/{solver,profiler,layer_partition}.py`,
#: `core/optim/passes/normalize.py`, `core/module/tiling_engine.py`)
PLANNED_GRAPH_KEYS = frozenset({
    "format", "version", "component_name", "torch_dtype", "input_tensor_ids", "output_tensor_ids",
    "execution_order", "forks", "ops", "tensors", "symbolic_context",
})
#: a tensor record: shapes, dtypes, its role (input, parameter, constant, computable) and its links
#: (`prism/runtime_widths.py`, `prism/layer_partition.py`, `prism/solver._graph_constant_bytes`); `constant_data`
#: leaves as a presence mark only, `constant_inline` (64 bytes or less) as the digest of its bytes, `constant_key` (a name
#: into the constants file) as it is
PLANNED_TENSOR_KEYS = frozenset({
    "tensor_id", "shape", "dtype", "device", "symbolic_shape", "is_input", "is_parameter", "constant",
    "constant_data", "constant_key", "constant_inline", "is_computable", "weight_name", "input_name", "output_name", "output_index",
    "producer_op_uid", "consumer_op_uids", "seam_alias_of",
})
#: an op record, priced by the profiler and rewritten by the plan-time passes (`prism/profiler.py`,
#: `core/runtime/graph/moe_fusion.py`, `core/runtime/graph/promotion.py`); its attributes leave without a float
PLANNED_OP_KEYS = frozenset({
    "op_uid", "op_type", "input_tensor_ids", "output_tensor_ids", "input_shapes", "output_shapes",
    "input_dtypes", "output_dtypes", "attributes", "device", "parent_module",
})
#: the symbols and their bounds (`core/runtime/shape_resolver.py`, `core/runtime/symbols.py`, `prism/loop_state.py`)
PLANNED_SYMBOLIC_CONTEXT_KEYS = frozenset({"symbols", "expressions"})
PLANNED_SYMBOL_KEYS = frozenset({"name", "source", "constraints", "trace_value"})
#: the graph-shaped files of a component
GRAPH_SHAPED_ENTRIES = ("graph", "stream_first", "stream_next")
#: the declarations derived from a component's graph.json, which name its bytes' sha256 (`clip_graph_sha256`) and
#: which Prism reads (`prism/temporal_stream.load`, `load_vendor_tiling`)
DECLARED_FROM_GRAPH = ("stream", "vendor_tiling")
DECLARED_GRAPH_DIGEST = "clip_graph_sha256"
#: a build-time name the planner reads, shown in the payload under its neutral name (container -> payload)
PAYLOAD_NAMES = {"trace": "build", "trace_value": "build_value", "trace_resolution": "build_resolution"}
CONTAINER_NAMES = {v: k for k, v in PAYLOAD_NAMES.items()}

#: Sourced ceilings: non-graph metadata JSONs are < 5 MB in real 0.2 containers.
MAX_METADATA_MEMBER_BYTES = 32 * 1024 * 1024
# Source: largest catalogue graph 1.54 GB, hub fill 06/12 (2 GiB ceiling with margin).
MAX_GRAPH_MEMBER_BYTES = 2 * 1024 * 1024 * 1024
_MEMBER_READ_CHUNK_BYTES = 8 * 1024 * 1024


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


def _is_kept_component_file(fname: str) -> bool:
    if fname in _FIXED_SUBFILES or fname in ("weights_index.json", "graph.json"):
        return True
    return "config" in fname and fname.endswith(".json")


def rename_keys(value: Any, names: Dict[str, str]) -> Any:
    """`value` with every dict key named in `names` renamed, at every depth (the payload's names both ways). A key
    that already bears one of the new names is refused by name: the renaming must read back to what it was."""
    taken = frozenset(names.values()) - frozenset(names)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            clash = taken.intersection(node)
            if clash:
                raise ValueError(f"key {sorted(clash)[0]!r} is the name another key is shown under; "
                                 f"the names {sorted(names)} cannot be renamed here")
            return {names.get(k, k): walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(value)


def _allowed(record: Any, keys: frozenset) -> Any:
    return {k: v for k, v in record.items() if k in keys} if isinstance(record, dict) else record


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


def _planned_tensor(meta: Any) -> Any:
    kept = _allowed(meta, PLANNED_TENSOR_KEYS)
    if isinstance(kept, dict) and kept.get("constant_data"):
        kept["constant_data"] = "1"
    if isinstance(kept, dict) and kept.get("constant_inline") is not None:
        # no constant value leaves: the bytes become their digest, which keeps the presence and the equality of two
        # inline constants (the plan-time CSE) and nothing of the value
        kept["constant_inline"] = "sha256:" + hashlib.sha256(str(kept["constant_inline"]).encode()).hexdigest()
    return kept


def _planned_op(op: Any) -> Any:
    kept = _allowed(op, PLANNED_OP_KEYS)
    if isinstance(kept, dict) and "attributes" in kept:
        kept["attributes"] = _strip_op_constant_values(kept["attributes"])
    return kept


def _planned_symbolic_context(context: Any) -> Any:
    kept = _allowed(context, PLANNED_SYMBOLIC_CONTEXT_KEYS)
    if isinstance(kept, dict) and isinstance(kept.get("symbols"), dict):
        kept["symbols"] = {sid: _allowed(sym, PLANNED_SYMBOL_KEYS) for sid, sym in kept["symbols"].items()}
    return kept


def planned_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
    """What the planner reads of a graph-shaped file, under the payload's names: the allow-listed keys of the graph,
    its tensors, ops and symbols; no constant value (a constant's data leaves as a presence mark, an attribute's
    float as null)."""
    out = _allowed(graph, PLANNED_GRAPH_KEYS)
    if isinstance(out.get("tensors"), dict):
        out["tensors"] = {tid: _planned_tensor(meta) for tid, meta in out["tensors"].items()}
    if isinstance(out.get("ops"), dict):
        out["ops"] = {uid: _planned_op(op) for uid, op in out["ops"].items()}
    if "symbolic_context" in out:
        out["symbolic_context"] = _planned_symbolic_context(out["symbolic_context"])
    return _sanitize_strict_json(rename_keys(out, PAYLOAD_NAMES))


def planned_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """What the planner reads of the manifest, under the payload's names."""
    return rename_keys(_allowed(manifest, PLANNED_MANIFEST_KEYS), PAYLOAD_NAMES)


def _shard_entry_bytes(val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Invalid shard byte size: {val!r}")
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, dict) and "size_mb" in val:
        return int(round(float(val["size_mb"]) * (1 << 20)))
    raise ValueError(f"Unsupported weights_index shard metadata: {val!r}")


def summarize_weights_index(index: Dict[str, Any]) -> Dict[str, Any]:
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
    if compact_tensors:
        out["tensors"] = compact_tensors
    return out


def _read_json_bytes(raw: Optional[Union[bytes, bytearray]]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    text = raw.decode("utf-8")
    if isinstance(raw, bytearray):
        raw.clear()
    obj = json.loads(text)
    del text
    return obj if isinstance(obj, dict) else None


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytearray:
    """Stream-decompress a single ZIP member in bounded chunks with a strict uncompressed byte cap."""
    if int(info.file_size) > limit:
        raise ValueError(f"ZIP member {info.filename!r} declared size {info.file_size} exceeds cap {limit}")
    buf = bytearray()
    with zf.open(info, "r") as fh:
        while True:
            remaining = (limit + 1) - len(buf)
            if remaining <= 0:
                break
            chunk = fh.read(min(_MEMBER_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > limit:
                raise ValueError(f"ZIP member {info.filename!r} exceeds decompression cap ({limit} bytes)")
    return buf


def _build_component_entry(
    comp_name: str,
    files: Dict[str, Union[bytes, bytearray]],
    shard_sizes: Dict[str, int],
) -> Dict[str, Any]:
    config_files: Dict[str, Dict[str, Any]] = {}
    for fname in list(files):
        if "config" in fname and fname.endswith(".json"):
            parsed = _read_json_bytes(files.pop(fname))
            if parsed is not None:
                config_files[fname] = parsed
    config = select_component_config(comp_name, config_files)
    profile = _read_json_bytes(files.pop("profile.json", None))
    wi_raw = _read_json_bytes(files.pop("weights_index.json", None))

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
        wi = summarize_weights_index(wi_raw)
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
    graph_digest = hashlib.sha256(files["graph.json"]).hexdigest() if "graph.json" in files else None
    for key in GRAPH_SHAPED_ENTRIES:
        graph_raw = _read_json_bytes(files.pop(f"{key}.json", None))
        if graph_raw is not None:
            entry[key] = planned_graph(graph_raw)
            del graph_raw
    for key in ("runtime",) + DECLARED_FROM_GRAPH:
        extra_obj = _read_json_bytes(files.pop(f"{key}.json", None))
        if extra_obj is not None:
            if key in DECLARED_FROM_GRAPH:
                _require_declared_from(extra_obj, graph_digest, comp_name, key)
            entry[key] = extra_obj
    return entry


def _require_declared_from(decl: Dict[str, Any], graph_digest: Optional[str], comp_name: str, name: str) -> None:
    """A declaration leaves only with the graph it was derived from (the rule Prism holds a container to)."""
    if decl.get(DECLARED_GRAPH_DIGEST) != graph_digest:
        raise ValueError(f"Component {comp_name!r}: {name}.json was derived from a graph of sha256 "
                         f"{decl.get(DECLARED_GRAPH_DIGEST)}, the component's graph.json is {graph_digest}")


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
    comp_names: Iterable[str],
    read_component_files: Callable[[str], Dict[str, Union[bytes, bytearray]]],
    shard_sizes_by_comp: Dict[str, Dict[str, int]],
    *,
    download_size_bytes: Optional[int],
) -> Dict[str, Any]:
    ver = _validate_manifest_version(manifest)
    components: Dict[str, Any] = {}
    total_weight_bytes = 0
    dtype_breakdown: Dict[str, int] = {}
    for cname in sorted(set(comp_names) | set(shard_sizes_by_comp)):
        entry = _build_component_entry(
            cname,
            read_component_files(cname),
            shard_sizes_by_comp.get(cname, {}),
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
        "manifest": planned_manifest(manifest),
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
) -> Dict[str, Any]:
    """Extract compact plan-inputs from an open `.nbx` ZipFile without reading `.safetensors` weights."""
    names = {info.filename: info for info in zf.infolist() if not info.is_dir()}
    read_meta = lambda fn: _read_json_bytes(_read_zip_member_bounded(zf, names[fn], MAX_METADATA_MEMBER_BYTES))
    manifest = read_meta("manifest.json") if "manifest.json" in names else {}
    topology = read_meta("topology.json") if "topology.json" in names else {}
    runtime_defaults = read_meta("runtime/defaults.json") if "runtime/defaults.json" in names else {}

    comp_infos: Dict[str, Dict[str, zipfile.ZipInfo]] = {}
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
        elif len(parts) == 3 and _is_kept_component_file(parts[2]):
            comp_infos.setdefault(cname, {})[parts[2]] = info

    def _read_comp(cname: str) -> Dict[str, Union[bytes, bytearray]]:
        out: Dict[str, Union[bytes, bytearray]] = {}
        for fname, info in comp_infos.get(cname, {}).items():
            cap = MAX_GRAPH_MEMBER_BYTES if fname == "graph.json" else MAX_METADATA_MEMBER_BYTES
            out[fname] = _read_zip_member_bounded(zf, info, cap)
        return out

    return _assemble_plan_inputs(
        manifest or {},
        topology or {},
        runtime_defaults or {},
        comp_infos,
        _read_comp,
        shard_sizes,
        download_size_bytes=download_size_bytes,
    )


def _extract_from_dir(root: Path) -> Dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8")) if (root / "manifest.json").is_file() else {}
    topology = json.loads((root / "topology.json").read_text(encoding="utf-8")) if (root / "topology.json").is_file() else {}
    defaults_p = root / "runtime" / "defaults.json"
    runtime_defaults = json.loads(defaults_p.read_text(encoding="utf-8")) if defaults_p.is_file() else {}
    comp_paths: Dict[str, Dict[str, Path]] = {}
    shard_sizes: Dict[str, Dict[str, int]] = {}
    comp_root = root / "components"
    if comp_root.is_dir():
        for cdir in sorted(p for p in comp_root.iterdir() if p.is_dir()):
            cname = cdir.name
            for fpath in sorted(p for p in cdir.iterdir() if p.is_file()):
                if _is_kept_component_file(fpath.name):
                    comp_paths.setdefault(cname, {})[fpath.name] = fpath
            for sf in cdir.rglob("*.safetensors"):
                shard_sizes.setdefault(cname, {})[sf.name] = sf.stat().st_size

    def _read_comp(cname: str) -> Dict[str, Union[bytes, bytearray]]:
        return {fname: fpath.read_bytes() for fname, fpath in comp_paths.get(cname, {}).items()}

    return _assemble_plan_inputs(
        manifest,
        topology,
        runtime_defaults,
        comp_paths,
        _read_comp,
        shard_sizes,
        download_size_bytes=None,
    )


def extract_plan_inputs(source: Path | str) -> Dict[str, Any]:
    """Extract compact plan-inputs from a local `.nbx` archive or extracted cache directory."""
    src = Path(source)
    if src.is_dir():
        return _extract_from_dir(src)
    if not src.is_file():
        raise FileNotFoundError(f"Container not found: {src}")
    with zipfile.ZipFile(src, "r") as zf:
        return extract_plan_inputs_from_zip(zf, download_size_bytes=src.stat().st_size)
