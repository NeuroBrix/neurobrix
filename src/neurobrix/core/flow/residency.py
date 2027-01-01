"""Which components' weights are on the device while a component runs - the flow's release schedule, read by the flow
that releases (`core/flow/iterative_process`) and by Prism that prices (`PrismSolver._try_operation_split`): one rule.

An iterative flow outside serve mode runs its stages in order and releases as it goes: each pre-loop component is
released once it has run (forced, even eager: it runs once per request), every loop and pre-loop component is released
before the post-loop stage, and the post-loop components stay until the request ends. So while a component runs, the
resident others are: none for a pre-loop one; the other loop components for a loop one; the post-loop components before
it for a post-loop one.

The same module owns the last-reader release schedule for per-request resolved tensors in `iterative_process`
(`iterative_live_keys`, `purge_dead_resolved_tensors`, `PurgeGuardedResolved`, `PurgedResolvedValueError`): a tensor in
`variable_resolver.resolved` is released as soon as no remaining declared stage or component reads it (even in serve
mode, where component weights stay resident), and any subsequent read of a purged key raises `PurgedResolvedValueError`
naming the key, the reading stage, and the purging stage.

Serve mode (`persistent_mode`) releases no weights, and a flow with no stated schedule is not known to release weights:
None, the caller counts every component - the rule before this one. Standard library only (the Triton branch imports
it, R33)."""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

_MISSING = object()

_LOOP_CONDITIONING_KEYS: FrozenSet[str] = frozenset({
    "global.i2v_condition",
    "global.control_hidden_states",
    "global.control_hidden_states_scale",
    "global.img_ids",
    "global.txt_ids",
    "global.guidance",
    "global.timestep",
    "global.cond",
    "global.mask",
    "global.masks",
    "global.encoder_attention_mask",
})

_LOOP_INIT_EXTRA_KEYS: FrozenSet[str] = frozenset({
    "global.vace_pixel_mask",
    "global.vace_reference_images",
    "global.encoder_attention_mask",
})


class PurgedResolvedValueError(LookupError):
    """Raised when a flow stage reads a resolved value already purged after its last declared reader.

    Subclasses `LookupError` (neither `KeyError` nor `RuntimeError`) so `InputResolver.resolve_source_chain`
    never catches it and never falls back to another source in the chain."""

    def __init__(self, key: Any, read_stage: str, purged_stage: str):
        self.key = key
        self.read_stage = str(read_stage)
        self.purged_stage = str(purged_stage)
        super().__init__(
            f"Resolved value {key!r} was purged at stage {self.purged_stage!r} "
            f"and cannot be read at stage {self.read_stage!r}."
        )


class PurgeGuardedResolved(dict):
    """`VariableResolver.resolved` wrapper for `iterative_process` that turns any read of a purged key
    (`resolved[k]`, `resolved.get(k)`, `k in resolved`) into `PurgedResolvedValueError`."""

    def __init__(self, initial: Any = (), *, stage: str = "init"):
        super().__init__(initial)
        self._purged_at: Dict[Any, str] = {}
        self._stage: str = str(stage)

    @property
    def stage(self) -> str:
        return self._stage

    def set_stage(self, stage: str) -> None:
        self._stage = str(stage)

    def _guard(self, key: Any) -> None:
        if key in self._purged_at:
            raise PurgedResolvedValueError(key, self._stage, self._purged_at[key])

    def purge(self, key: Any, purged_at_stage: Optional[str] = None) -> bool:
        existed = super().pop(key, _MISSING) is not _MISSING
        self._purged_at[key] = str(purged_at_stage or self._stage)
        return existed

    def is_purged(self, key: Any) -> bool:
        return key in self._purged_at

    def purged_stage_of(self, key: Any) -> Optional[str]:
        return self._purged_at.get(key)

    def has_live(self, key: Any) -> bool:
        return super().__contains__(key)

    def pop_temporary(self, key: Any, default: Any = None) -> Any:
        return super().pop(key, default)

    def __getitem__(self, key: Any) -> Any:
        self._guard(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._guard(key)
        return super().get(key, default)

    def __contains__(self, key: Any) -> bool:
        self._guard(key)
        return super().__contains__(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._purged_at.pop(key, None)
        super().__setitem__(key, value)

    def update(self, *args: Any, **kwargs: Any) -> None:
        for k, v in dict(*args, **kwargs).items():
            self._purged_at.pop(k, None)
            super().__setitem__(k, v)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._purged_at.pop(key, None)
        return super().setdefault(key, default)

    def clear(self) -> None:
        super().clear()

    def to_plain_dict(self) -> Dict[Any, Any]:
        return dict(super().items())


def is_tensor_value(value: Any) -> bool:
    """True when `value` carries tensor/array storage (torch.Tensor, nbxtensor.Tensor, numpy.ndarray,
    or a non-empty list/tuple of them), False for scalars, strings, dicts and plain metadata. Pure stdlib."""
    if value is None or isinstance(value, (bool, int, float, str, bytes, bytearray, dict, set, frozenset)):
        return False
    if isinstance(value, (list, tuple)):
        return bool(value) and any(is_tensor_value(item) for item in value)
    return hasattr(value, "shape") and (
        hasattr(value, "dtype")
        or hasattr(value, "nbx_dtype")
        or hasattr(value, "nbytes")
        or hasattr(value, "element_size")
    )


def _stages(topology: Mapping[str, Any]):
    flow = (topology or {}).get("flow") or {}
    if flow.get("type") != "iterative_process":
        return None
    pre = list(flow.get("pre_loop") or [])
    loop = list((flow.get("loop") or {}).get("components") or [])
    post = list(flow.get("post_loop") or [])
    return pre, loop, post


def resident_beside(topology: Mapping[str, Any], component: str, persistent: bool) -> Optional[FrozenSet[str]]:
    """The OTHER components whose weights are on the device while `component` runs, or None when the flow states no
    release schedule (serve mode, a flow this module does not read): the caller then counts every component."""
    stages = None if persistent else _stages(topology)
    if stages is None:
        return None
    pre, loop, post = stages
    if component in pre:
        return frozenset()
    if component in loop:
        return frozenset(c for c in loop if c != component)
    if component in post:
        return frozenset(post[:post.index(component)])
    return None


def released_after_run(topology: Mapping[str, Any], component: str) -> bool:
    """Whether the flow releases `component` as soon as it has run: a pre-loop component (once per request)."""
    stages = _stages(topology)
    return stages is not None and component in stages[0]


def released_before_post_loop(topology: Mapping[str, Any], loop_components: List[str]) -> List[str]:
    """What the flow releases before its post-loop stage: the loop components, then the pre-loop ones."""
    stages = _stages(topology)
    pre = stages[0] if stages is not None else []
    return list(loop_components) + list(pre)


def _add_name(target: Set[str], name: Any) -> None:
    if isinstance(name, str) and name:
        target.add(name)
        if "." not in name:
            target.add(f"global.{name}")


def _add_refs(target: Set[str], raw: Any) -> None:
    if isinstance(raw, str) and raw:
        target.add(raw)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, str) and item:
                target.add(item)


def _reads_from_mapping_or_seq(target: Set[str], entries: Any, *, dotted_values: bool) -> None:
    if isinstance(entries, Mapping):
        for name, val in entries.items():
            _add_name(target, name)
            if dotted_values:
                if isinstance(val, str) and "." in val:
                    target.add(val)
            else:
                _add_refs(target, val)
    elif isinstance(entries, (list, tuple)):
        for name in entries:
            _add_name(target, name)


def _reads_from_dag(target: Set[str], dag: Optional[Mapping[str, Any]]) -> None:
    if not isinstance(dag, Mapping):
        return
    for inp in dag.get("inputs") or ():
        name = (inp[7:] if inp.startswith("input::") else inp) if isinstance(inp, str) else (
            inp.get("input_name") or inp.get("name") if isinstance(inp, Mapping) else None
        )
        _add_name(target, name)
    tensors = dag.get("tensors")
    if not isinstance(tensors, Mapping):
        return
    for tid, meta in tensors.items():
        name = meta.get("input_name") if isinstance(meta, Mapping) else None
        if not isinstance(name, str) and isinstance(tid, str) and tid.startswith("input::"):
            name = tid[7:]
        _add_name(target, name)


def component_declared_reads(
    topology: Mapping[str, Any],
    comp_name: str,
    dag: Optional[Mapping[str, Any]] = None,
) -> Set[str]:
    """Return all resolved variable names declared as inputs of `comp_name` in topology and its DAG."""
    reads: Set[str] = set()
    spec = ((topology or {}).get("components") or {}).get(comp_name)
    if isinstance(spec, Mapping):
        _reads_from_mapping_or_seq(reads, spec.get("inputs"), dotted_values=False)
        iface = spec.get("interface")
        if isinstance(iface, Mapping):
            _reads_from_mapping_or_seq(reads, iface.get("inputs"), dotted_values=True)
    prefix = f"{comp_name}."
    for conn in (topology or {}).get("connections") or ():
        if isinstance(conn, Mapping):
            to = str(conn.get("to") or "")
            if to == comp_name or to.startswith(prefix):
                _add_refs(reads, conn.get("from"))
    _reads_from_dag(reads, dag)
    return reads


def _dag_of(executors: Mapping[str, Any], comp: str) -> Optional[Mapping[str, Any]]:
    ex = executors.get(comp)
    dag = getattr(ex, "_dag", None) if ex is not None else None
    return dag if isinstance(dag, Mapping) else None


def _add_text_encoder_loop_reads(
    exact: Set[str], prefixes: Set[str], txt_vars: Mapping[str, Tuple[str, ...]]
) -> None:
    for enc, vars_tuple in txt_vars.items():
        prefixes.add(f"{enc}.")
        exact.update(v for v in vars_tuple if "attention_mask" in v)


def _add_referenced_pre_prefixes(exact: Set[str], prefixes: Set[str], pre: List[str]) -> None:
    for enc in pre:
        p = f"{enc}."
        if any(k.startswith(p) for k in exact):
            prefixes.add(p)


def _live_after_pre_loop(
    topology: Mapping[str, Any],
    pre: List[str],
    loop: List[str],
    post: List[str],
    exact: Set[str],
    exec_map: Mapping[str, Any],
    txt_vars: Mapping[str, Tuple[str, ...]],
    cond_comps: Set[str],
    told_image_vars: Iterable[str],
    after_comp: Optional[str],
    remaining_pre: Optional[Iterable[str]],
) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    if remaining_pre is not None:
        rem_pre = list(remaining_pre)
    elif after_comp in pre:
        rem_pre = pre[pre.index(after_comp) + 1:]
    else:
        rem_pre = list(pre)
    prefixes: Set[str] = set()
    exact.add("global.latents")
    for c in rem_pre + loop + post:
        exact.update(component_declared_reads(topology, c, _dag_of(exec_map, c)))
    for c in rem_pre:
        exact.update(txt_vars.get(c, ()))
    if any(c in cond_comps for c in rem_pre):
        exact.update(v for v in (told_image_vars or ()) if isinstance(v, str))
    if loop:
        exact.update(_LOOP_INIT_EXTRA_KEYS)
        prefixes.update(f"{cc}." for cc in cond_comps)
        _add_text_encoder_loop_reads(exact, prefixes, txt_vars)
    _add_referenced_pre_prefixes(exact, prefixes, pre)
    return frozenset(exact), frozenset(prefixes)


def _live_after_loop_init(
    topology: Mapping[str, Any],
    pre: List[str],
    loop: List[str],
    post: List[str],
    exact: Set[str],
    exec_map: Mapping[str, Any],
    txt_vars: Mapping[str, Tuple[str, ...]],
) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    prefixes: Set[str] = set()
    exact.add("global.latents")
    for c in loop + post:
        exact.update(component_declared_reads(topology, c, _dag_of(exec_map, c)))
    if loop:
        exact.update(_LOOP_CONDITIONING_KEYS)
        _add_text_encoder_loop_reads(exact, prefixes, txt_vars)
    _add_referenced_pre_prefixes(exact, prefixes, pre)
    return frozenset(exact), frozenset(prefixes)


def _live_before_post_loop(
    topology: Mapping[str, Any],
    post: List[str],
    state_var: Any,
    exact: Set[str],
    exec_map: Mapping[str, Any],
) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    prefixes: Set[str] = set()
    if not state_var:
        exact.add("global.latents")
    for c in post:
        exact.update(component_declared_reads(topology, c, _dag_of(exec_map, c)))
        prefixes.add(f"{c}.")
    return frozenset(exact), frozenset(prefixes)


def iterative_live_keys(
    topology: Mapping[str, Any],
    *,
    stage: str,
    executors: Optional[Mapping[str, Any]] = None,
    contract: Optional[Mapping[str, Any]] = None,
    after_pre_loop_component: Optional[str] = None,
    remaining_pre_loop: Optional[Iterable[str]] = None,
    text_encoder_vars: Optional[Mapping[str, Iterable[str]]] = None,
    conditioning_components: Iterable[str] = (),
    told_image_vars: Iterable[str] = (),
) -> Optional[Tuple[FrozenSet[str], FrozenSet[str]]]:
    """Compute `(exact_live, live_prefixes)` of resolved keys that still have at least one declared reader
    after `stage` (`after_pre_loop`, `after_loop_init`, or `before_post_loop`), or None when the topology
    declares no `iterative_process` schedule."""
    stages = _stages(topology)
    if stages is None:
        return None
    pre, loop, post = stages
    exec_map = executors or {}
    txt_vars = {k: tuple(v) for k, v in (text_encoder_vars or {}).items()}
    exact: Set[str] = {k for k in (contract or ()) if isinstance(k, str) and not k.startswith("_")}
    state_var = (((topology or {}).get("flow") or {}).get("loop") or {}).get("state_variable")
    if isinstance(state_var, str) and state_var:
        exact.add(state_var)
    if stage == "after_pre_loop":
        return _live_after_pre_loop(
            topology, pre, loop, post, exact, exec_map, txt_vars,
            set(conditioning_components or ()), told_image_vars,
            after_pre_loop_component, remaining_pre_loop,
        )
    if stage == "after_loop_init":
        return _live_after_loop_init(topology, pre, loop, post, exact, exec_map, txt_vars)
    if stage == "before_post_loop":
        return _live_before_post_loop(topology, post, state_var, exact, exec_map)
    raise ValueError(f"Unknown iterative_live_keys stage: {stage!r}")


def purge_dead_resolved_tensors(
    resolved: Dict[str, Any],
    *,
    exact_live: FrozenSet[str],
    live_prefixes: FrozenSet[str],
    stage_label: str,
) -> List[str]:
    """Purge every tensor value in `resolved` that is neither in `exact_live` nor matched by `live_prefixes`.
    Returns the list of purged keys."""
    purged: List[str] = []
    for key, val in list(dict.items(resolved)):
        if not is_tensor_value(val):
            continue
        if key in exact_live or any(isinstance(key, str) and key.startswith(p) for p in live_prefixes):
            continue
        if isinstance(resolved, PurgeGuardedResolved):
            resolved.purge(key, stage_label)
        else:
            resolved.pop(key, None)
        purged.append(key)
    return purged
