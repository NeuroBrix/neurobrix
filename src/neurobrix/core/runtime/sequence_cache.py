"""Persistent disk cache for compiled Sequence liveness plans (Chantier F3).

Pure Python (zero torch, zero nbxtensor, zero triton). Opt-in via
`NBX_SEQUENCE_CACHE=1`. Cache keys include engine version, library version,
component name, liveness/DAG hash, precision contract, fusion policy version,
hardware profile, and compute dtype.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

CACHE_SCHEMA_VERSION = 2
DEFAULT_MAX_ENTRIES = 256


class SequenceCacheError(ValueError):
    """Raised when a cached sequence entry is corrupt, mismatched, or non-JSON."""


def sequence_cache_dir(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Return the opt-in sequence disk cache directory, or None when not enabled."""
    environ = os.environ if env is None else env
    if environ.get("NBX_SEQUENCE_CACHE") != "1":
        return None
    base = environ.get("NEUROBRIX_HOME")
    root_dir = Path(base) if base else (Path.home() / ".neurobrix")
    return root_dir / "sequence_cache"


def compute_dag_hash(dag: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a DAG ops, order, outputs, and tensor specs."""
    ops = dag.get("ops") or {}
    if isinstance(ops, list):
        ops_norm = {
            op["op_uid"]: {
                "op_type": op.get("op_type"),
                "ins": op.get("input_tensor_ids"),
                "outs": op.get("output_tensor_ids"),
                "attrs": op.get("attributes"),
            }
            for op in ops
        }
    else:
        ops_norm = {
            uid: {
                "op_type": op.get("op_type"),
                "ins": op.get("input_tensor_ids"),
                "outs": op.get("output_tensor_ids"),
                "attrs": op.get("attributes"),
            }
            for uid, op in sorted(ops.items())
        }
    tensors = dag.get("tensors") or {}
    tensors_norm = {
        tid: {
            "shape": t.get("shape"),
            "dtype": t.get("dtype"),
            "is_parameter": bool(t.get("is_parameter")),
            "is_constant": bool(t.get("is_constant")),
            "is_output": bool(t.get("is_output")),
        }
        for tid, t in sorted(tensors.items())
    }
    payload = {
        "execution_order": dag.get("execution_order") or [],
        "output_tensor_ids": dag.get("output_tensor_ids") or [],
        "ops": ops_norm,
        "tensors": tensors_norm,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_sequence_cache_key(
    *,
    engine_kind: str,
    component_name: str,
    dag_hash: str,
    precision_contract: Any = None,
    fusion_policy_version: str = "",
    hardware_profile: str = "",
    compute_dtype: str = "",
    engine_version: str = "",
    library_version: str = "",
) -> str:
    """Compute a strict invalidation-safe SHA-256 key for a compiled sequence plan."""
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "engine_kind": engine_kind,
        "component_name": component_name,
        "dag_hash": dag_hash,
        "precision_contract": precision_contract,
        "fusion_policy_version": fusion_policy_version,
        "hardware_profile": hardware_profile,
        "compute_dtype": compute_dtype,
        "engine_version": engine_version,
        "library_version": library_version,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_cached_sequence(
    key: str,
    cache_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Load and validate a cached sequence plan by exact key.

    Returns None on cache miss (or when disabled). Raises `SequenceCacheError`
    when the entry exists on disk but is corrupt, mismatched, or invalid.
    """
    target_dir = cache_dir if cache_dir is not None else sequence_cache_dir(env)
    if target_dir is None:
        return None
    path = target_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SequenceCacheError(f"Corrupt sequence cache entry {path.name}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA_VERSION or data.get("key") != key:
        raise SequenceCacheError(f"Mismatched schema/key in sequence cache entry {path.name}")
    payload = data.get("payload")
    if not isinstance(payload, dict):
        raise SequenceCacheError(f"Non-dict payload in sequence cache entry {path.name}")
    return payload


def _evict_oldest(target_dir: Path, max_entries: int) -> None:
    if max_entries <= 0:
        return
    entries = sorted(target_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    excess = len(entries) - max_entries + 1
    for old in entries[:max(0, excess)]:
        try:
            old.unlink()
        except OSError:
            # Concurrent eviction or already unlinked by another worker.
            pass


def save_cached_sequence(
    key: str,
    payload: Dict[str, Any],
    cache_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> Optional[Path]:
    """Atomically persist a strict-JSON compiled sequence plan payload under `key`."""
    target_dir = cache_dir if cache_dir is not None else sequence_cache_dir(env)
    if target_dir is None:
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    _evict_oldest(target_dir, max_entries)
    dest = target_dir / f"{key}.json"
    envelope = {"schema": CACHE_SCHEMA_VERSION, "key": key, "payload": payload}
    try:
        raw = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise SequenceCacheError(f"Non-JSON-serializable sequence cache payload: {exc}") from exc
    fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=str(target_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            # Best-effort temp cleanup before re-raising the original failure.
            pass
        raise
    return dest
