"""Per-solve caching and helper utilities for PrismSolver."""

from __future__ import annotations

import copy
import functools
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple

from neurobrix.core.runtime.lm_facts import kv_layers_by_block

_ACTIVE_PLAN_MEMO: ContextVar[Optional[Dict[str, Dict[Any, Any]]]] = ContextVar(
    "nbx_triton_prism_plan_memo", default=None
)


def active_plan_memo() -> Optional[Dict[str, Dict[Any, Any]]]:
    """Return the active PrismSolver session memo dict, or None outside a solve session."""
    memo = _ACTIVE_PLAN_MEMO.get()
    if memo is None:
        return None
    return memo


def plan_memo_bucket(name: str) -> Optional[Dict[Any, Any]]:
    """Return the named compartment of the active session memo, or None outside a session."""
    memo = active_plan_memo()
    if memo is None:
        return None
    return memo.setdefault(name, {})


@contextmanager
def use_plan_session_memo(solver: Any) -> Iterator[Dict[str, Dict[Any, Any]]]:
    """Bind a reentrant session memo to `solver` for the duration of `solve` / `solve_smart`.

    When `solver.keeps_fusions` is True (e.g. multi-rung `solve_served`), the memo lives in
    `solver._kept_plan_memo` and persists across rungs until the solver is garbage-collected.
    Otherwise it lives in `solver._declared_plan_memo` and is purged when the outermost
    reentrant context exits (including on exception), leaving zero retained references.
    """
    attr = "_kept_plan_memo" if getattr(solver, "keeps_fusions", False) else "_declared_plan_memo"
    memo = solver.__dict__.setdefault(attr, {})
    depth = int(solver.__dict__.get("_plan_memo_depth", 0))
    solver.__dict__["_plan_memo_depth"] = depth + 1
    token = _ACTIVE_PLAN_MEMO.set(memo)
    try:
        yield memo
    finally:
        _ACTIVE_PLAN_MEMO.reset(token)
        remaining = int(solver.__dict__.get("_plan_memo_depth", 1)) - 1
        if remaining <= 0:
            solver.__dict__.pop("_plan_memo_depth", None)
            if not getattr(solver, "keeps_fusions", False):
                solver.__dict__.pop("_declared_plan_memo", None)
        else:
            solver.__dict__["_plan_memo_depth"] = remaining


def with_plan_session_memo(fn: Callable) -> Callable:
    """Wrap a `PrismSolver` entry method (`solve`, `solve_smart`) in `use_plan_session_memo(self)`."""
    @functools.wraps(fn)
    def _wrapped(self, *args, **kwargs):
        with use_plan_session_memo(self):
            return fn(self, *args, **kwargs)
    return _wrapped


def memo_read_defaults(container: Any) -> Optional[Dict[str, Any]]:
    """Read `runtime/defaults.json` once per `cache_path` in the active session memo."""
    if container is None or not container.cache_path:
        return None
    bucket = plan_memo_bucket("defaults")
    key = str(container.cache_path)
    if bucket is not None and key in bucket:
        cached = bucket[key]
        return copy.deepcopy(cached) if cached is not None else None
    p = container.cache_path / "runtime" / "defaults.json"
    if not p.exists():
        val = None
    else:
        with open(p, encoding="utf-8") as f:
            val = json.load(f)
    if bucket is not None:
        bucket[key] = copy.deepcopy(val) if val is not None else None
    return val


def memo_stored_dtypes_by_component(container: Any) -> Dict[str, set]:
    """Read per-component stored floating dtypes once per `cache_path` in the active session memo."""
    out: Dict[str, set] = {}
    base = getattr(container, "cache_path", None)
    if base is None:
        return out
    bucket = plan_memo_bucket("stored_dtypes_by_component")
    key = str(base)
    if bucket is not None and key in bucket:
        return {k: set(v) for k, v in bucket[key].items()}
    for index in (Path(base) / "components").glob("*/weights_index.json"):
        tensors = (json.loads(index.read_text(encoding="utf-8")).get("tensors") or {})
        out[index.parent.name] = {
            str(v.get("dtype")) for v in tensors.values()
            if isinstance(v, dict) and str(v.get("dtype", "")).startswith(("float", "bfloat"))
        }
    if bucket is not None:
        bucket[key] = {k: set(v) for k, v in out.items()}
    return out


def memo_weight_sizes_by_component(container: Any) -> Dict[str, Dict[str, int]]:
    """Read per-component stored weight sizes once per `cache_path` in the active session memo."""
    out: Dict[str, Dict[str, int]] = {}
    base = getattr(container, "cache_path", None)
    if base is None:
        return out
    bucket = plan_memo_bucket("weight_sizes_by_component")
    key = str(base)
    if bucket is not None and key in bucket:
        return {k: dict(v) for k, v in bucket[key].items()}
    comp_dir = Path(base) / "components"
    if not comp_dir.is_dir():
        if bucket is not None:
            bucket[key] = {}
        return out
    for entry in comp_dir.iterdir():
        index = entry / "weights_index.json"
        if not index.is_file():
            continue
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except Exception:
            continue
        tensors = data.get("tensors")
        if isinstance(tensors, dict):
            out[entry.name] = {
                k: int(v.get("size_bytes", 0))
                for k, v in tensors.items() if isinstance(v, dict)
            }
    if bucket is not None:
        bucket[key] = {k: dict(v) for k, v in out.items()}
    return out


def _request_key(container: Any, asked: Any) -> tuple:
    return str(getattr(container, "cache_path", None)), json.dumps(asked, sort_keys=True, default=repr)


def memo_flow_topology(container: Any, asked: Any) -> Dict[str, Any]:
    """`topology_as_asked`, read once per `(cache_path, asked)` in the active session memo and shared READ-ONLY by every
    reader (`core/read_only.py`): copied at each read, it was two thirds of the time of a served plan."""
    from neurobrix.core.read_only import read_only
    from neurobrix.core.runtime.speech_model import topology_as_asked
    cache_path = getattr(container, "cache_path", None)
    bucket = plan_memo_bucket("flow_topology") if cache_path is not None else None
    if bucket is None:
        return read_only(topology_as_asked(cache_path, asked))
    key = _request_key(container, asked)
    if key not in bucket:
        bucket[key] = read_only(topology_as_asked(cache_path, asked))
    return bucket[key]


def memo_flow_fact(name: str, container: Any, asked: Any, given: tuple, read: Callable[[], Any]) -> Any:
    """What the flow declares under `name` for `given` (engine, served, output mode, inputs), read once per container and
    request in the active session memo. `read` returns a value no caller can change (a tuple, a frozenset)."""
    bucket = plan_memo_bucket(name) if getattr(container, "cache_path", None) is not None else None
    if bucket is None:
        return read()
    key = (*_request_key(container, asked), *given)
    if key not in bucket:
        bucket[key] = read()
    return bucket[key]


def asked_of_the_flow(request: Any) -> Any:
    """What `request` asks of the flow (`FlowBindings.asked`), None where the plan has no request."""
    return getattr(getattr(request, "flow", None), "asked", None)


def memo_flow_phases(container: Any, resident_together: Callable, topology: Callable[[Any], Any], request: Any,
                     engine: str, served: bool) -> Any:
    """`resident_together` of the flow `topology(container)` declares, one frozenset per phase (None: not declared)."""
    duplex = bool((getattr(request, "resolved", None) or {}).get("global.duplex"))
    def read():
        phases = resident_together(topology(container), engine, served=served, duplex=True) if duplex else resident_together(topology(container), engine, served=served)
        return None if phases is None else tuple(frozenset(ph) for ph in phases)
    return memo_flow_fact("flow_phases", container, asked_of_the_flow(request), (engine, served, duplex), read)


def memo_unloaded_by_request(container: Any, unloaded_by_request: Callable, topology: Callable[[Any], Any], request: Any,
                             served: bool) -> frozenset:
    """`unloaded_by_request` of the flow `topology(container)` declares, for the output mode and the inputs of `request`."""
    mode, inputs = getattr(request, "mode", None), getattr(request, "inputs", None)
    duplex = bool((getattr(request, "resolved", None) or {}).get("global.duplex"))
    return memo_flow_fact(
        "unloaded_by_request", container, asked_of_the_flow(request),
        (mode, served, None if inputs is None else frozenset(inputs), duplex),
        lambda: frozenset(unloaded_by_request(topology(container), mode, served, inputs, duplex=True) if duplex else unloaded_by_request(topology(container), mode, served, inputs)))


def memo_parse_blocks(
    container: Any,
    comp_name: str,
    parse_fn: Callable,
    parse_index_fn: Callable,
    dtype_reader: Any,
) -> Dict[str, Any]:
    """Parse transformer blocks, with the KV cache layers each one holds (`kv_layers`), once per `(container, cache_path, preloaded, comp_name)` in the active session."""
    preloaded = bool(getattr(container, "has_preloaded_plan_metadata", False))
    bucket = plan_memo_bucket("parse_blocks")
    key = (id(container), str(getattr(container, "cache_path", None) or ""), preloaded, str(comp_name))
    if bucket is not None:
        hit = bucket.get(key)
        if hit is not None and hit[0] is container:
            return dict(hit[1])
    res = (parse_index_fn if preloaded else parse_fn)(container, comp_name, dtype_reader)
    res["kv_layers"] = kv_layers_by_block(container.get_component(comp_name).graph) if res["blocks"] else {}
    if bucket is not None:
        bucket[key] = (container, res)
    return dict(res) if isinstance(res, dict) else res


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
    "_lora_target_keys",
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
