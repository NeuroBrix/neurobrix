"""Pre-download plan-inputs materialization, Hub/remote-ZIP fetching, and strict validation.

Extraction lives in `neurobrix.nbx.plan_inputs_extract` (pure stdlib). This module adds
safe-path materialization (`materialize_plan_inputs`), bounded Range ZIP reading
(`RemoteZipReader`), strict `<org>/<name>` slug validation, and `registry.hub_json` Hub fetching.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from neurobrix.nbx.container import NBXContainer
from neurobrix.nbx.plan_inputs_extract import (
    CONTAINER_NAMES,
    DECLARED_FROM_GRAPH,
    DECLARED_GRAPH_DIGEST,
    GRAPH_SHAPED_ENTRIES,
    MAX_GRAPH_MEMBER_BYTES,
    MAX_METADATA_MEMBER_BYTES,
    PLAN_INPUTS_SCHEMA,
    PLAN_INPUTS_SCHEMA_CONTAINER_NAMES,
    extract_plan_inputs,
    extract_plan_inputs_from_zip,
    rename_keys,
    require_safe_segment,
)
from neurobrix.nbx.spec import refuse_unsupported_nbx_container_version

__all__ = [
    "MAX_CENTRAL_DIR_BYTES",
    "MAX_GRAPH_MEMBER_BYTES",
    "MAX_HUB_JSON_BYTES",
    "MAX_METADATA_MEMBER_BYTES",
    "MAX_REMOTE_RANGE_READ_BYTES",
    "PLAN_INPUTS_SCHEMA",
    "RemoteZipReader",
    "extract_plan_inputs",
    "extract_plan_inputs_from_zip",
    "fetch_hub_plan_inputs",
    "fetch_plan_inputs_url",
    "fetch_remote_nbx_plan_inputs",
    "materialize_plan_inputs",
    "require_safe_segment",
    "validate_hub_slug",
]

MAX_HUB_JSON_BYTES = 64 * 1024 * 1024
MAX_REMOTE_RANGE_READ_BYTES = 64 * 1024 * 1024
MAX_CENTRAL_DIR_BYTES = 32 * 1024 * 1024
#: the seconds a plan-inputs fetch (hub JSON, remote `.nbx` Range read) waits for an answer
FETCH_TIMEOUT_S = 15.0

_SLUG_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _safe_child_path(base: Path, *segments: Any, field: str = "path_segment") -> Path:
    """Validate child path segments and verify `realpath` containment strictly inside `base`."""
    if not segments:
        raise ValueError("Expected at least one child path segment.")
    clean_segments = [require_safe_segment(seg, field=field) for seg in segments]
    base_real = os.path.realpath(str(base))
    candidate = os.path.realpath(os.path.join(base_real, *clean_segments))
    if not candidate.startswith(base_real + os.sep):
        raise ValueError(f"Unsafe path {candidate!r} escapes {base_real!r}")
    return Path(candidate)


def validate_hub_slug(slug: Any) -> Tuple[str, str]:
    """Validate a strict `<org>/<name>` Hub slug and return `(org, name)`."""
    if not isinstance(slug, str) or not slug or slug != slug.strip():
        raise ValueError(f"Invalid Hub model slug {slug!r}; expected <org>/<name>.")
    if "://" in slug or "?" in slug or "#" in slug or "\\" in slug or "\x00" in slug:
        raise ValueError(f"Invalid Hub model slug {slug!r}; expected <org>/<name>.")
    parts = slug.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid Hub model slug {slug!r}; expected <org>/<name>.")
    for part in parts:
        if ".." in part or not _SLUG_PART_RE.match(part):
            raise ValueError(f"Invalid Hub model slug {slug!r}; expected <org>/<name>.")
    return parts[0], parts[1]


class RemoteZipReader(io.RawIOBase):
    """Seekable read-only file-like view over an HTTP(S) resource strictly enforcing HTTP 206 Range."""

    def __init__(
        self,
        url: str,
        timeout: float = FETCH_TIMEOUT_S,
        headers: Optional[Dict[str, str]] = None,
        max_read_bytes: int = MAX_REMOTE_RANGE_READ_BYTES,
    ) -> None:
        import requests

        self._url = url
        self._timeout = float(timeout)
        self._headers = dict(headers or {})
        self._max_read_bytes = int(max_read_bytes)
        self._session = requests.Session()
        self._pos = 0
        head = self._session.head(url, headers=self._headers, allow_redirects=True, timeout=self._timeout)
        head.raise_for_status()
        length = head.headers.get("Content-Length")
        if length is None:
            probe = self._session.get(url, headers={**self._headers, "Range": "bytes=0-0"}, timeout=self._timeout)
            try:
                probe.raise_for_status()
                if probe.status_code != 206:
                    raise RuntimeError(f"Remote resource at {url} ignored Range probe (HTTP {probe.status_code}).")
                cr = probe.headers.get("Content-Range", "")
                if "/" not in cr:
                    raise RuntimeError(f"Remote resource at {url} did not advertise Content-Range.")
                length = cr.rsplit("/", 1)[1]
            finally:
                probe.close()
        self._size = int(length)

    @property
    def size(self) -> int:
        return self._size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._size, int(target)))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size or size == 0:
            return b""
        req_len = (self._size - self._pos) if size < 0 else size
        if req_len > self._max_read_bytes:
            raise ValueError(f"Remote read size {req_len} exceeds cap ({self._max_read_bytes} bytes)")
        end = min(self._size - 1, self._pos + req_len - 1)
        expected = end - self._pos + 1
        hdrs = {**self._headers, "Range": f"bytes={self._pos}-{end}"}
        resp = self._session.get(self._url, headers=hdrs, timeout=self._timeout, stream=True)
        try:
            resp.raise_for_status()
            if resp.status_code != 206:
                raise RuntimeError(
                    f"Remote server at {self._url} ignored HTTP Range request (expected 206, got {resp.status_code})."
                )
            cl = resp.headers.get("Content-Length")
            if cl is not None and str(cl).isdigit() and int(cl) > expected:
                raise RuntimeError(f"Remote Range response exceeded requested length ({cl} > {expected}).")
            buf = bytearray()
            for part in resp.iter_content(chunk_size=65536):
                if not part:
                    continue
                buf.extend(part)
                if len(buf) > expected:
                    raise RuntimeError(f"Remote Range response exceeded requested length ({len(buf)} > {expected}).")
            chunk = bytes(buf)
        finally:
            resp.close()
        self._pos += len(chunk)
        return chunk


def _validate_zip_eocd_limits(reader: RemoteZipReader) -> None:
    """Verify EOCD central-directory byte size is within `MAX_CENTRAL_DIR_BYTES` before opening `ZipFile`."""
    tail_len = min(reader.size, 65536 + 22)
    reader.seek(reader.size - tail_len)
    tail = reader.read(tail_len)
    idx = tail.rfind(b"PK\x05\x06")
    if idx < 0 or idx + 22 > len(tail):
        raise ValueError("Remote resource is not a valid ZIP archive (missing EOCD).")
    cd_size = struct.unpack_from("<I", tail, idx + 12)[0]
    if cd_size != 0xFFFFFFFF and cd_size > MAX_CENTRAL_DIR_BYTES:
        raise ValueError(f"ZIP central directory size {cd_size} exceeds cap ({MAX_CENTRAL_DIR_BYTES} bytes).")
    z64_idx = tail.rfind(b"PK\x06\x06", 0, idx)
    if z64_idx >= 0 and z64_idx + 56 <= len(tail):
        z64_cd_size = struct.unpack_from("<Q", tail, z64_idx + 40)[0]
        if z64_cd_size > MAX_CENTRAL_DIR_BYTES:
            raise ValueError(f"ZIP64 central directory size {z64_cd_size} exceeds cap ({MAX_CENTRAL_DIR_BYTES} bytes).")
    reader.seek(0)


def _normalize_shard_entry(cname: str, raw_key: Any) -> Tuple[str, str]:
    """Validate shard entry and return `(shard_basename, installed_rel_path)`."""
    if not isinstance(raw_key, str) or not raw_key or "\\" in raw_key or "\x00" in raw_key:
        raise ValueError(f"Unsafe shard key for component {cname!r}: {raw_key!r}")
    if "/" not in raw_key:
        base = require_safe_segment(raw_key, field="shard_name")
        return base, f"components/{cname}/weights/{base}"
    parts = raw_key.split("/")
    for seg in parts:
        require_safe_segment(seg, field="shard_path_segment")
    if len(parts) < 3 or parts[0] != "components" or parts[1] != cname:
        raise ValueError(f"Shard path {raw_key!r} escapes component {cname!r}")
    return parts[-1], raw_key


def _synthesize_weights_index_payload(
    cname: str, comp_spec: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Dict[str, int]]:
    wi = comp_spec.get("weights_index")
    if not isinstance(wi, dict):
        return None, {}
    shard_sizes_rel: Dict[str, int] = {}
    shards_by_name: Dict[str, int] = {}
    for k, v in (wi.get("shards") or {}).items():
        base, rel_path = _normalize_shard_entry(cname, k)
        sz = int(v["size_mb"] * (1 << 20)) if isinstance(v, dict) and "size_mb" in v else int(v)
        shards_by_name[base] = sz
        shard_sizes_rel[rel_path] = sz
    raw_tensors = wi.get("tensors")
    tensors = dict(raw_tensors) if isinstance(raw_tensors, dict) else {}
    full_wi = {
        "version": wi.get("version", "1.0"),
        "format": wi.get("format", "safetensors"),
        "component": wi.get("component") or cname,
        "dtype": wi.get("dtype") or comp_spec.get("dtype"),
        "shards": shards_by_name,
        "tensors": tensors,
    }
    return full_wi, shard_sizes_rel


class _SchemaReading(NamedTuple):
    """How a payload of one schema is read back into the container's files."""
    names: Dict[str, str]            # the payload's name -> the container's name the planner reads
    declarations_checked: bool       # its graph-derived declarations were checked against the graph when it was cut


_READING_BY_SCHEMA = {
    PLAN_INPUTS_SCHEMA: _SchemaReading(CONTAINER_NAMES, True),
    PLAN_INPUTS_SCHEMA_CONTAINER_NAMES: _SchemaReading({}, False),
}


def _schema_reading(plan_inputs: Dict[str, Any]) -> _SchemaReading:
    schema = plan_inputs.get("schema")
    if schema not in _READING_BY_SCHEMA:
        raise ValueError(f"plan-inputs schema {schema!r} is not one this engine reads ({sorted(_READING_BY_SCHEMA)}).")
    return _READING_BY_SCHEMA[schema]


def _write_json(path: Path, obj: Any) -> bytes:
    raw = json.dumps(obj, allow_nan=False).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _write_component_files(comp_path: Path, spec: Dict[str, Any], reading: _SchemaReading) -> None:
    """The component's files under the container's names. A declaration derived from the graph, checked against the
    container's graph.json when the payload was cut, names the sha256 of the graph.json written here."""
    cfg_files = spec.get("config_files")
    if isinstance(cfg_files, dict) and cfg_files:
        for fname, cfg_obj in cfg_files.items():
            target = _safe_child_path(comp_path, fname, field="config_filename")
            if isinstance(cfg_obj, dict):
                _write_json(target, cfg_obj)
    elif isinstance(spec.get("config"), dict):
        _write_json(comp_path / "config.json", spec["config"])
    for key in ("profile", "runtime"):
        if isinstance(spec.get(key), dict):
            _write_json(comp_path / f"{key}.json", spec[key])
    graph_digest = None
    for key in GRAPH_SHAPED_ENTRIES:
        if isinstance(spec.get(key), dict):
            raw = _write_json(comp_path / f"{key}.json", rename_keys(spec[key], reading.names))
            if key == "graph":
                graph_digest = hashlib.sha256(raw).hexdigest()
    for key in DECLARED_FROM_GRAPH:
        if isinstance(spec.get(key), dict):
            decl = dict(spec[key])
            if reading.declarations_checked and graph_digest is not None and DECLARED_GRAPH_DIGEST in decl:
                decl[DECLARED_GRAPH_DIGEST] = graph_digest
            _write_json(comp_path / f"{key}.json", decl)


def materialize_plan_inputs(plan_inputs: Dict[str, Any], root_dir: Path) -> Tuple[NBXContainer, Path]:
    """Materialize validated `plan_inputs` under `root_dir/<model_name>` and return `(NBXContainer, cache_dir)`: the
    files the planner reads, under the container's names (`_schema_reading`: the payload's schema says which)."""
    reading = _schema_reading(plan_inputs)
    manifest = rename_keys(dict(plan_inputs.get("manifest") or {}), reading.names)
    if "model_name" not in manifest and plan_inputs.get("model_name") is not None:
        manifest["model_name"] = plan_inputs["model_name"]
    if "family" not in manifest and plan_inputs.get("family") is not None:
        manifest["family"] = plan_inputs["family"]
    if "nbx_container_version" not in manifest and plan_inputs.get("nbx_container_version") is not None:
        manifest["nbx_container_version"] = plan_inputs["nbx_container_version"]
    if "dtype" not in manifest and plan_inputs.get("dtype") is not None:
        manifest["dtype"] = plan_inputs["dtype"]

    refuse_unsupported_nbx_container_version(manifest, container="plan-inputs")
    cdir = _safe_child_path(Path(root_dir), manifest.get("model_name"), field="model_name")

    components_spec = plan_inputs.get("components") or {}
    if not isinstance(components_spec, dict):
        raise ValueError("plan_inputs['components'] must be a mapping.")

    comps_root = _safe_child_path(cdir, "components", field="components_dir")
    validated_components: List[Tuple[str, Path, Dict[str, Any], Optional[Dict[str, Any]], Dict[str, int]]] = []
    for cname, spec in components_spec.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Component {cname!r} spec must be a mapping.")
        comp_path = _safe_child_path(comps_root, cname, field="component_name")
        cfg_files = spec.get("config_files")
        if isinstance(cfg_files, dict):
            for fname in cfg_files:
                _safe_child_path(comp_path, fname, field="config_filename")
        wi_obj, shards_rel = _synthesize_weights_index_payload(cname, spec)
        validated_components.append((cname, comp_path, spec, wi_obj, shards_rel))

    rt_dir: Optional[Path] = None
    if plan_inputs.get("runtime_defaults") is not None:
        rt_dir = _safe_child_path(cdir, "runtime", field="runtime_dir")

    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
    if plan_inputs.get("topology") is not None:
        (cdir / "topology.json").write_text(json.dumps(plan_inputs["topology"], allow_nan=False), encoding="utf-8")
    if rt_dir is not None:
        rt_dir.mkdir(exist_ok=True)
        (rt_dir / "defaults.json").write_text(json.dumps(plan_inputs["runtime_defaults"], allow_nan=False), encoding="utf-8")

    shard_sizes_all: Dict[str, Dict[str, int]] = {}
    weight_paths_all: Dict[str, List[str]] = {}
    for cname, comp_path, spec, wi_obj, shards_rel in validated_components:
        comp_path.mkdir(parents=True, exist_ok=True)
        _write_component_files(comp_path, spec, reading)
        if wi_obj is not None:
            (comp_path / "weights_index.json").write_text(json.dumps(wi_obj, allow_nan=False), encoding="utf-8")
        if shards_rel:
            shard_sizes_all[cname] = shards_rel
            weight_paths_all[cname] = sorted(shards_rel)

    container = NBXContainer.load(str(cdir))
    container.set_preloaded_plan_metadata(shard_sizes_all, weight_paths_all)
    return container, cdir


def _unwrap_hub_plan_payload(body: Any) -> Tuple[Dict[str, Any], Optional[int]]:
    if not isinstance(body, dict):
        raise ValueError("Hub plan-inputs response must be a JSON object.")
    payload = body.get("plan_inputs") if isinstance(body.get("plan_inputs"), dict) else body
    raw_size = body.get("fileSize") or payload.get("download_size_bytes")
    dl_size = int(raw_size) if raw_size is not None else None
    return payload, dl_size


def fetch_hub_plan_inputs(registry: str, slug: str) -> Tuple[Dict[str, Any], Optional[int]]:
    """Fetch plan-inputs for a validated `<org>/<name>` slug via `registry.hub_json`."""
    from neurobrix.cli.commands.registry import hub_json

    org, name = validate_hub_slug(slug)
    base = str(registry).rstrip("/")
    url = f"{base}/api/models/{org}/{name}/plan-inputs"
    body = hub_json(base, url, max_bytes=MAX_HUB_JSON_BYTES, timeout=FETCH_TIMEOUT_S)
    return _unwrap_hub_plan_payload(body)


def fetch_remote_nbx_plan_inputs(url: str) -> Tuple[Dict[str, Any], Optional[int]]:
    """CLI-only: extract plan-inputs from a Range-capable remote `.nbx` URL without downloading weights."""
    reader = RemoteZipReader(url)
    _validate_zip_eocd_limits(reader)
    with zipfile.ZipFile(reader, "r") as zf:
        pi = extract_plan_inputs_from_zip(zf, download_size_bytes=reader.size)
    return pi, reader.size


def fetch_plan_inputs_url(url: str) -> Tuple[Dict[str, Any], Optional[int]]:
    """CLI-only: fetch a bounded compact `plan-inputs` JSON document from an explicit URL."""
    from neurobrix.cli.commands.registry import hub_json

    body = hub_json(url, url, max_bytes=MAX_HUB_JSON_BYTES, timeout=FETCH_TIMEOUT_S)
    return _unwrap_hub_plan_payload(body)
