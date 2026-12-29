"""Session-scoped memoization utilities for PyTorch PrismSolver."""

from __future__ import annotations

import copy
import functools
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from neurobrix.core.runtime.lm_facts import kv_layers_by_block

_ACTIVE_PLAN_MEMO: ContextVar[Optional[Dict[str, Dict[Any, Any]]]] = ContextVar(
    "nbx_pytorch_prism_plan_memo", default=None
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
