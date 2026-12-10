"""TritonSequence persistent disk-cache hook (Chantier F3)."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List

import nbxtensor

from neurobrix.core.runtime.sequence_cache import (
    compute_dag_hash,
    compute_sequence_cache_key,
    load_cached_sequence,
    save_cached_sequence,
)

_log = logging.getLogger(__name__)
_SET_FIELDS = ("weight_slots", "input_slots", "output_slots", "intermediate_slots", "constant_slots")


def _cache_key_for_sequence(seq: Any) -> str:
    dag = seq.dag
    fusion_ver = str((dag.get("_fusion_plan") or {}).get("policy_version", ""))
    flags = "|".join(
        f"{k}={os.environ.get(k, )}"
        for k in ("NBX_DISABLE_SWIGLU_FUSION", "NBX_DISABLE_ROPE_FUSION", "NBX_DISABLE_FUSION_VERTICAL")
    )
    return compute_sequence_cache_key(
        engine_kind="triton",
        component_name=str(dag.get("component_name") or ""),
        dag_hash=compute_dag_hash(dag),
        precision_contract=dag.get("precision_contract"),
        fusion_policy_version=f"{fusion_ver}|{flags}",
        hardware_profile=str(getattr(seq, "hardware_profile", "") or getattr(seq, "device_idx", 0)),
        compute_dtype=str(getattr(seq, "compute_dtype", "")),
        engine_version=str(getattr(nbxtensor, "__version__", "")),
    )


def _restore_cached(seq: Any, ops_by_uid: Dict[str, Any], exec_order: List[str], cached: Dict[str, Any]) -> Dict[int, List[int]]:
    ops_by_uid.clear()
    ops_by_uid.update(cached["ops"])
    exec_order[:] = cached["execution_order"]
    seq.dag["tensors"] = cached["tensors"]
    setattr(seq, "_tid_to_slot", dict(cached["tid_to_slot"]))
    setattr(seq, "_slot_to_tid", {int(k): v for k, v in cached["slot_to_tid"].items()})
    setattr(seq, "_num_slots", int(cached["num_slots"]))
    for name in _SET_FIELDS:
        setattr(seq, f"_{name}", set(cached[name]))
    return {int(k): list(v) for k, v in cached["dead_at_op"].items()}


def compile_with_disk_cache(
    seq: Any,
    ops_by_uid: Dict[str, Any],
    exec_order: List[str],
    pre_phase4_fn: Callable[[], Dict[int, List[int]]],
) -> Dict[int, List[int]]:
    """Return `dead_at_op` from disk cache when valid, else run `pre_phase4_fn` and persist atomically."""
    if os.environ.get("NBX_DISABLE_SEQUENCE_CACHE") == "1" or getattr(seq, "_const_fold_ops", None):
        return pre_phase4_fn()
    key = _cache_key_for_sequence(seq)
    cached = load_cached_sequence(key)
    if cached is not None:
        try:
            dead = _restore_cached(seq, ops_by_uid, exec_order, cached)
            comp = seq.dag.get("component_name")
            _log.debug(f"[SequenceCache] HIT key={key[:12]} ({comp})")
            return dead
        except (KeyError, TypeError, ValueError):
            pass
    dead = pre_phase4_fn()
    if (not getattr(seq, "_const_fold_ops", None)
            and not getattr(seq, "_pretranspose_weight_tids", None)
            and getattr(seq, "_symbol_resolver", None) is None):
        payload = {
            "ops": ops_by_uid,
            "execution_order": exec_order,
            "tensors": seq.dag.get("tensors", {}),
            "tid_to_slot": getattr(seq, "_tid_to_slot"),
            "slot_to_tid": {str(k): v for k, v in getattr(seq, "_slot_to_tid").items()},
            "num_slots": getattr(seq, "_num_slots"),
            "dead_at_op": {str(k): v for k, v in dead.items()},
        }
        for name in _SET_FIELDS:
            payload[name] = sorted(getattr(seq, f"_{name}"))
        save_cached_sequence(key, payload)
    return dead
