"""TritonSequence Phase 3 liveness disk-cache hook (Chantier F3)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Callable, Dict, List, Tuple

import nbxtensor
import neurobrix

from neurobrix.core.runtime.sequence_cache import (
    SequenceCacheError,
    compute_sequence_cache_key,
    load_cached_sequence,
    save_cached_sequence,
    sequence_cache_dir,
)

_log = logging.getLogger(__name__)


def _liveness_input_hash(
    seq: Any,
    ops_by_uid: Dict[str, Any],
    exec_order: List[str],
) -> str:
    """Hash every exact Phase 3 liveness input so hits cannot serve stale kill lists."""
    op_io = [
        [
            uid,
            list(ops_by_uid[uid].get("input_tensor_ids") or ()),
            list(ops_by_uid[uid].get("output_tensor_ids") or ()),
        ]
        for uid in exec_order
        if uid in ops_by_uid
    ]
    payload = {
        "op_io": op_io,
        "tid_to_slot": sorted((str(k), int(v)) for k, v in getattr(seq, "_tid_to_slot", {}).items()),
        "num_weights": int(getattr(seq, "_num_weights", 0)),
        "num_inputs": int(getattr(seq, "_num_inputs", 0)),
        "consumed_input_tids": sorted(str(t) for t in getattr(seq, "_consumed_input_tids", ())),
        "output_ids": [str(t) for t in getattr(seq, "_output_ids", ())],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _hardware_identity(seq: Any) -> str:
    vendor = str(getattr(seq, "vendor", "") or "")
    arch = str(getattr(seq, "arch", "") or "")
    hw = str(getattr(seq, "hardware_profile", "") or "")
    return f"{vendor}:{arch}:{hw}"


def _cache_key_for_sequence(
    seq: Any,
    ops_by_uid: Dict[str, Any],
    exec_order: List[str],
) -> str:
    dag = seq.dag
    fusion_ver = str((dag.get("_fusion_plan") or {}).get("policy_version", ""))
    flags = "|".join(
        f"{k}={os.environ.get(k, '')}"
        for k in ("NBX_DISABLE_SWIGLU_FUSION", "NBX_DISABLE_ROPE_FUSION", "NBX_DISABLE_FUSION_VERTICAL")
    )
    return compute_sequence_cache_key(
        engine_kind="triton",
        component_name=str(dag.get("component_name") or ""),
        dag_hash=_liveness_input_hash(seq, ops_by_uid, exec_order),
        precision_contract=dag.get("precision_contract"),
        fusion_policy_version=f"{fusion_ver}|{flags}",
        hardware_profile=_hardware_identity(seq),
        compute_dtype=str(getattr(seq, "compute_dtype", "")),
        engine_version=str(getattr(neurobrix, "__version__", "")),
        library_version=str(getattr(nbxtensor, "__version__", "")),
    )


def _validate_and_decode(cached: Dict[str, Any]) -> tuple[Dict[int, List[int]], Dict[int, int]]:
    raw_dead = cached.get("dead_at_op")
    raw_last = cached.get("slot_last_use")
    if not isinstance(raw_dead, dict) or not isinstance(raw_last, dict):
        raise SequenceCacheError("Cached liveness payload missing dead_at_op or slot_last_use dicts")
    dead_at_op: Dict[int, List[int]] = {}
    for k, v in raw_dead.items():
        if not isinstance(v, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in v):
            raise SequenceCacheError(f"Invalid dead_at_op entry for op index {k!r}")
        dead_at_op[int(k)] = list(v)
    slot_last_use: Dict[int, int] = {}
    for k, v in raw_last.items():
        if not isinstance(v, int) or isinstance(v, bool):
            raise SequenceCacheError(f"Invalid slot_last_use entry for slot {k!r}")
        slot_last_use[int(k)] = v
    return dead_at_op, slot_last_use


def compile_with_disk_cache(
    seq: Any,
    ops_by_uid: Dict[str, Any],
    exec_order: List[str],
    compute_liveness_fn: Callable[[], Dict[int, List[int]]],
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """Return Phase 3 `(dead_at_op, slot_last_use)` from disk cache when enabled and valid, else compute and persist."""
    if sequence_cache_dir() is None:
        return compute_liveness_fn(), dict(getattr(seq, "_slot_last_use", {}))
    key = _cache_key_for_sequence(seq, ops_by_uid, exec_order)
    cached = load_cached_sequence(key)
    if cached is not None:
        dead_at_op, slot_last_use = _validate_and_decode(cached)
        _log.debug(f"[SequenceCache] HIT key={key[:12]} ({seq.dag.get('component_name')})")
        return dead_at_op, slot_last_use
    dead_at_op = compute_liveness_fn()
    slot_last_use = getattr(seq, "_slot_last_use", {})
    payload = {
        "dead_at_op": {str(k): list(v) for k, v in dead_at_op.items()},
        "slot_last_use": {str(k): int(v) for k, v in slot_last_use.items()},
    }
    save_cached_sequence(key, payload)
    return dead_at_op, dict(slot_last_use)
