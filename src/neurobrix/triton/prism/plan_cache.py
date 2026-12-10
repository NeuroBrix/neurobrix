"""Per-solve caching and helper utilities for PrismSolver."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Mapping, Optional, Set, Tuple

from neurobrix.triton.prism.profiler import ActivationProfiler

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

_SOLVE_CACHE_ATTRS = ("_memory_cache", "_device_sharing_cache", "_force_fp32_cache")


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
    target_dtype_str: str,
    input_config: Any,
    profile: Any,
    component_dtypes: Optional[Mapping[str, str]],
) -> tuple:
    """Build cache key for PrismSolver._compute_memory."""
    return (
        id(container),
        target_dtype_str,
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
    target_dtype_str: str,
    input_config: Any,
    profile: Any,
    component_dtypes: Optional[Mapping[str, str]],
) -> Tuple[Optional[Any], Optional[tuple]]:
    """Look up a cached _compute_memory result; returns (result_or_None, key_or_None)."""
    mem_cache = getattr(solver, "_memory_cache", None)
    if mem_cache is None:
        return None, None
    key = memory_cache_key(solver, container, target_dtype_str, input_config, profile, component_dtypes)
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


def force_fp32_cached_get(solver: Any, container: Any, profile: Any) -> Optional[Set[str]]:
    """Return cached forced-fp32 component set, or None on miss."""
    cache = getattr(solver, "_force_fp32_cache", None)
    key = (id(container), id(profile))
    if cache is not None and key in cache:
        return set(cache[key])
    return None


def force_fp32_cached_set(solver: Any, container: Any, profile: Any, comps: Set[str]) -> Set[str]:
    """Cache forced-fp32 component set when cache is active and return it."""
    cache = getattr(solver, "_force_fp32_cache", None)
    if cache is not None:
        cache[(id(container), id(profile))] = frozenset(comps)
    return comps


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


def _apply_expert_bytes(
    solver: Any,
    container: Any,
    comp_name: str,
    input_config: Any,
    held_blocks: Optional[Dict[str, set]],
    store_cache_mb: Optional[Dict[str, float]],
    prompt: Dict[str, Any],
    w: Any,
    ranked: list,
) -> Optional[Dict[str, Any]]:
    """Populate expert_bytes_per_use on work objects; return error dict on missing reuse curve."""
    # a routed component served off the card reads its experts over the host link at every use
    topo = (getattr(solver, "_expert_topology", None) or {}).get(comp_name)
    if topo is None or not getattr(topo, "layers", None):
        return None
    held = (held_blocks or {}).get(comp_name) or set()
    left = [layer for layer in topo.layers if layer.block not in held]
    per_token = sum(int(layer.top_k) * int(layer.expert_bytes) for layer in left)
    if comp_name in (store_cache_mb or {}) and left:
        # the home cache's misses, at the routing's measured reuse (`expert_topology.routing_reuse`): the
        # experts a token routes cross the host link only when the cache does not hold them
        from neurobrix.triton.prism.expert_topology import hit_rate, routing_reuse

        curve = routing_reuse(getattr(container, "cache_path", None), comp_name)
        if not curve:
            msg = (
                f"not estimated: {comp_name}'s expert cache misses need the routing's reuse curve "
                f"(components/{comp_name}/profile.json routing_reuse), which the artifact does not state"
            )
            return {name: msg for _s, name, _a, _d in ranked}
        slot_mb = left[0].expert_bytes / 2 ** 20 * getattr(solver, "_expert_mult", {}).get(comp_name, 1.0)
        slots = float(store_cache_mb[comp_name]) / slot_mb / len(left)
        per_token = int(per_token * (1.0 - hit_rate(curve, slots)))
    w.expert_bytes_per_use = per_token
    if comp_name in prompt:
        plen = int(getattr(input_config, "seq_len", 0) or 0)
        prompt[comp_name].expert_bytes_per_use = (
            min(int(topo.routed_bytes), plen * per_token) if plen else int(topo.routed_bytes)
        )
    return None


def build_component_works(
    solver: Any,
    container: Any,
    input_config: Any,
    uses: Mapping[str, Tuple[str, int]],
    held_blocks: Optional[Dict[str, set]],
    store_cache_mb: Optional[Dict[str, float]],
    ranked: list,
    unloaded: Set[str],
) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Build per-component Work, run counts, and prompt Work for _estimate_times."""
    from neurobrix.triton.prism.work import component_work

    works, runs, prompt = {}, {}, {}
    # a component the request never loads (`_unloaded_by_request`) does no work in it
    for comp in (c for c in getattr(solver, "_neural_components", []) or [] if c.name not in unloaded):
        prof = ActivationProfiler(comp.graph)
        kind, n = uses.get(comp.name, ("once", 1))
        w = component_work(prof, prof.build_symbol_map(input_config))
        if kind == "token":                               # the prompt pass once, then one token per run
            one = copy.copy(input_config)
            one.seq_len = 1
            prompt[comp.name], w = w, component_work(prof, prof.build_symbol_map(one))
        err = _apply_expert_bytes(
            solver, container, comp.name, input_config, held_blocks, store_cache_mb, prompt, w, ranked
        )
        if err is not None:
            return works, runs, prompt, err
        works[comp.name], runs[comp.name] = w, n
    return works, runs, prompt, None
