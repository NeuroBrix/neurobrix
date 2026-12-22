"""Per-solve caching and helper utilities for PrismSolver."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Tuple

_MEMORY_CACHE_ATTRS = (
    "_lm_component_name",
    "_expert_topology",
    "_executed_graphs",
    "_weight_dtype_mult",
    "_output_elements",
    "_request_sizing",
    "_conv_tiles",
    "_conv_band_bytes",
    "_live_floor",
)

_SOLVE_CACHE_ATTRS = ("_memory_cache", "_device_sharing_cache")


def init_solve_caches(solver: Any) -> None:
    """Initialize per-solve caches on the solver instance."""
    for attr in _SOLVE_CACHE_ATTRS:
        setattr(solver, attr, {})


def clear_solve_caches(solver: Any) -> None:
    """Clear per-solve caches from the solver instance."""
    for attr in _SOLVE_CACHE_ATTRS:
        solver.__dict__.pop(attr, None)


def memory_cache_key(
    solver: Any,
    container: Any,
    input_config: Any,
    profile: Any,
    component_dtypes: Optional[Mapping[str, str]],
) -> tuple:
    """Build cache key for PrismSolver._compute_memory."""
    return (
        id(container),
        repr(input_config),
        str(getattr(solver, "_mode", "compiled")),
        id(profile),
        tuple(sorted((component_dtypes or {}).items())),
    )


def restore_memory_result(solver: Any, cached_entry: Tuple[Any, Dict[str, Any]]) -> Any:
    """Restore solver side-effect attributes from a cached _compute_memory entry."""
    cached_result, cached_state = cached_entry
    for attr in _MEMORY_CACHE_ATTRS:
        if attr in cached_state:
            val = cached_state[attr]
            setattr(solver, attr, dict(val) if isinstance(val, dict) else val)
        else:
            solver.__dict__.pop(attr, None)
    return dict(cached_result) if isinstance(cached_result, dict) else cached_result


def capture_memory_result(solver: Any, result: Any) -> Tuple[Any, Dict[str, Any]]:
    """Capture _compute_memory result and solver side-effect attributes for caching."""
    state: Dict[str, Any] = {}
    for attr in _MEMORY_CACHE_ATTRS:
        if attr in solver.__dict__:
            val = solver.__dict__[attr]
            state[attr] = dict(val) if isinstance(val, dict) else val
    copied_result = dict(result) if isinstance(result, dict) else result
    return (copied_result, state)


def lookup_memory_cache(
    solver: Any,
    container: Any,
    input_config: Any,
    profile: Any,
    component_dtypes: Optional[Mapping[str, str]],
) -> Tuple[Optional[Any], Optional[tuple]]:
    """Look up a cached _compute_memory result; returns (result_or_None, key_or_None)."""
    mem_cache = getattr(solver, "_memory_cache", None)
    if mem_cache is None:
        return None, None
    key = memory_cache_key(solver, container, input_config, profile, component_dtypes)
    if key in mem_cache:
        return restore_memory_result(solver, mem_cache[key]), key
    return None, key


def store_memory_cache(solver: Any, mem_key: Optional[tuple], result: Any) -> None:
    """Store _compute_memory result in solver._memory_cache if active."""
    mem_cache = getattr(solver, "_memory_cache", None)
    if mem_cache is not None and mem_key is not None:
        mem_cache[mem_key] = capture_memory_result(solver, result)


def cached_device_sharing(solver: Any, dev_index: int, reader_fn: Callable[[int], Any]) -> Any:
    """Read device sharing via solver._device_sharing_cache when active."""
    cache = getattr(solver, "_device_sharing_cache", None)
    if cache is not None and dev_index in cache:
        return cache[dev_index]
    reading = reader_fn(dev_index)
    if cache is not None:
        cache[dev_index] = reading
    return reading


def resolve_lm_component(
    lm_config: Optional[dict],
    flow_topology: dict,
    components: list,
    needs_kv_cache: bool,
) -> Optional[str]:
    """Identify which component is the language model for KV cache budgeting."""
    if not needs_kv_cache:
        return None
    lm_name = lm_config.get("component_name") if lm_config else None
    if lm_name:
        return lm_name
    # The component the flow decodes with, read from the flow (`lm_facts.decode_lm_component`):
    # an omni model's thinker (`thinker.model`) carried the KV plan under no name, so the plan
    # charged its KV cache to nobody and the expert store's grant took that room
    # (Qwen3-Omni-30B 32g triton, 2026-10-13). The historical names stay as the last reading.
    from neurobrix.core.runtime.lm_facts import decode_lm_component

    comp_names = [c.name for c in components]
    lm_name = decode_lm_component(flow_topology, comp_names)
    if lm_name:
        return lm_name
    for candidate in ("language_model", "model", "llm"):
        if candidate in comp_names:
            return candidate
    return None
