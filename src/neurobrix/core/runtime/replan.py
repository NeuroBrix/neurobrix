"""A run that meets a device out-of-memory at a component re-plans once and re-enters its flow at that component (the
owner's rule 7; the reference GPU host + Apple silicon, 2026-11-08 18:51): mochi-1-preview's first compiled run on an M4 Pro met an MPS
out-of-memory in its VAE after the streamed transformer, recorded its growth (10 033 MB) and exited 1; only the second
run, planned with the record, was green. The first run now records, releases the cache, asks Prism again and calls the
VAE again, the transformer's latents kept (`RuntimeExecutor._execute_component`). The entry point arms it with its
engine's facts (`cli/commands/run.py` `arm_replan`); same plan or Prism's refusal: the run's named refusal - unless the
user consented to a slow plan: then the run descends below the plans that ran out of device memory (`Replan.consented`).
Every re-planned plan passes the slow-plan consent (`Replan.consent`). No torch (R33).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from neurobrix.core.runtime.held_interceptors import KV_TAKEN
from neurobrix.core.runtime.streamed_weights import StreamedWeights

#: the vendor file's `memory.` key naming the message of an allocator that raises its out-of-memory untyped
UNTYPED_OOM_KEY = "compiled_untyped_oom_message"

# what of a plan decides how a component executes: its allocation, and the plan's per-component entries
_ALLOCATION = ("devices", "dtype", "sharded", "shard_map", "strategy", "resident_weight_mb", "deferred_drain_cliff_bytes",
               "attention_scores_budget_bytes", "captured_phases", "expert_cache_mb", "expert_files", "expert_cards",
               "expert_host_pinned_mb", "expert_host_homes", "expert_frequency",
               "expert_decode_on_host", "expert_decode_on_host_reason")
_PER_COMPONENT = ("component_tiling", "component_stream", "operation_split", "batch_split_components",
                  "layer_stream_plan", "layer_stream_segment_weights", "layer_stream_graph", "layer_stream_moe", "layer_stream_chunks",
                  "layer_stream_resident", "layer_stream_host_held", "layer_stream_prefetch", "layer_stream_host_staged",
                  "layer_stream_swapped_pinned")
_MEMBERSHIP = ("transient_components", "layer_stream_swapped", "cfg_split_components")
# where a flow attaches state to a component's executor between its calls (a KV cache, a decoder's interceptors)
_HELD = ("_op_interceptors", "_op_uid_interceptors", "_pending_triton_interceptors")


@dataclass
class Replan:
    """What the run's engine gives its executor to recover from a device out-of-memory at a component."""
    is_device_oom: Callable[[BaseException], bool]      # this engine's device out-of-memory, anywhere in the chain
    record_growth: Callable[[], Optional[float]]        # records the run's measured growth, its MB (None: not measured)
    solve: Callable[..., Any]                           # Prism's plan with the facts in force now; raises its refusal
    # a serving daemon's warm or cold decision for a plan, applied before any executor is rebuilt (None: a run's,
    # whose persistence the re-plan leaves as it was)
    persistent: Optional[Callable[[Any], bool]] = None
    # whether the user consented to a slow plan: then a run is never refused while a slower rung can run it (the owner's
    # rule 11) - a plan that ran out of device memory is declined and Prism asked below it (`solve(declined=...)`), down
    # to CPU offload, then the CPU (None or False: the plan Prism gives again is the run's named refusal, as before)
    consented: Optional[Callable[[], bool]] = None
    # the slow-plan consent a re-planned plan passes before it is applied (core/slow_consent.py): returns when the plan
    # needs none or the user gave it, else asks or raises the named question (None: not asked)
    consent: Optional[Callable[[Any], None]] = None
    # persists a component's observed activation floor (MB) at a device OOM so the next run plans with the record
    record_observed: Optional[Callable[..., Optional[float]]] = None


def in_chain(exc: Optional[BaseException], test: Callable[[BaseException], bool]) -> bool:
    """`exc` or one it was raised from passes `test` (both sequences raise "Failed at op" `from` the allocator's error)."""
    return first_in_chain(exc, test) is not None


class Restaged(Exception):
    """Raised by the executor's component call (`RuntimeExecutor._execute_component(still=)`) when the plan a re-plan
    after a device out-of-memory adopted no longer runs the call as its caller staged it (a guidance engine's batch of
    both branches, for a component the adopted plan splits): the caller stages the call again under that plan, never
    the executor retrying inputs priced for the previous one."""


def first_in_chain(exc: Optional[BaseException], test: Callable[[BaseException], bool]) -> Optional[BaseException]:
    """The first of `exc` and those it was raised from that passes `test`, else None."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if test(exc):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def _fact(value):
    if isinstance(value, dict):
        return sorted((str(k), _fact(v)) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_fact(v) for v in value]
    if hasattr(value, "__dict__"):
        return _fact(vars(value))
    return value


def signature(plan: Any, component: str) -> str:
    """How `plan` executes `component`: its strategy, the component's allocation and the plan's entries for it."""
    alloc = (getattr(plan, "components", None) or {}).get(component)
    parts = [getattr(plan, "strategy", None), getattr(plan, "loading_mode", None), getattr(plan, "kv_cache_plan", None)]
    parts += [getattr(alloc, k, None) for k in _ALLOCATION]
    parts += [(getattr(plan, k, None) or {}).get(component) for k in _PER_COMPONENT]
    parts += [component in (getattr(plan, k, None) or ()) for k in _MEMBERSHIP]
    return repr(_fact(parts))


def held_state(executor, plan, component: str) -> list:
    """The interceptor registries holding state on `component`'s executor between its calls - a call that failed part
    way through them cannot be run again, nor the executor rebuilt; the plan's own op tiling holds none."""
    g = getattr(executor, "graph_executor", None) or executor
    own = "_op_uid_interceptors" if (getattr(plan, "operation_split", None) or {}).get(component) else None
    return [k for k in _HELD if k != own and getattr(g, k, None)]


def streaming_states_beside(strategy, component: str) -> list:
    """The block-streaming states (Zero3's ratchets, its expert stores and held experts with them) `strategy` keeps for
    the components other than `component`, their pieces' own included (`component::piece`)."""
    owners = [o for o in (strategy, getattr(strategy, "_zero3_brick", None)) if o is not None]
    return [state for o in owners for key, state in (getattr(o, "_ratchet", None) or {}).items()
            if isinstance(state, dict) and str(key).split("::", 1)[0] != component]


def streamed_tensors(state: dict) -> list:
    """The device tensors a block-streaming state holds: its cached blocks', its expert store's slots, and the experts it
    holds whole on other cards (views of one allocation each: the reader counts a storage once)."""
    held = [t for block in (state.get("gpu_cache") or {}).values() for t in (block or {}).values()]
    held += [t for slot in getattr(state.get("expert_store"), "slots", None) or () for t in slot]
    held += [t for holder in state.get("held_experts") or () for layer in holder.layers.values() for ts in layer for t in ts]
    return held


def _cut_on_another_graph(runtime_exec: Any, comp_name: str, normalize_fn: Callable[..., Any]) -> bool:
    """Whether `comp_name`, cut in pieces by the plan in force, was cut on another graph than the one its precision
    contract gives now (a record written since: the fusions a measured run leaves out are made again)."""
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    executor = runtime_exec.executors[comp_name]
    norm = normalize_fn(executor.source_graph(), runtime_exec.mode, executor.family, runtime_exec.pkg, comp_name,
                        executor.compute_dtype_name())
    return runtime_exec.plan.layer_stream_graph[comp_name] != graph_fingerprint(norm)


def reload_component_contract(runtime_exec: Any, comp_name: str, normalize_fn: Callable[..., Any],
                              retire_cache_fn: Optional[Callable[[str], None]] = None, warm: bool = False) -> None:
    """Reload `comp_name` from its source graph under the current precision contract. Where its planned normalized graph
    (`layer_stream_graph`) differs or it is cut by operation, and `runtime_exec.replan` is armed, Prism plans again on
    cards this run has given back, and every component the new plan executes otherwise is rebuilt (`_plan_again`).
    `comp_name` itself, where that plan leaves it as it was or none was asked for, reloads in place."""
    executor = runtime_exec.executors.get(comp_name)
    if executor is None:
        return
    needs_replan = False
    if runtime_exec.replan is not None:
        planned_graphs = getattr(runtime_exec.plan, "layer_stream_graph", None) or {}
        if comp_name in planned_graphs:
            needs_replan = _cut_on_another_graph(runtime_exec, comp_name, normalize_fn)
        elif comp_name in (getattr(runtime_exec.plan, "operation_split", None) or {}):
            needs_replan = True
    if needs_replan:
        if retire_cache_fn is not None:
            retire_cache_fn(comp_name)
        if comp_name in _plan_again(runtime_exec, lengths_covered(runtime_exec.plan), warm):
            return
    executor.reload_from_source_graph()
    runtime_exec.refresh_component_tiling(comp_name)


def lengths_covered(plan: Any) -> dict:
    """What a plan made in place of `plan` while its request runs is asked with (`solve(lengths=)`): the lengths it covers,
    none where it covers the most - never planned shorter than the length being run."""
    covered = getattr(plan, "awaited_lengths", None)
    return {} if covered is None else {"lengths": covered}


def cover_the_length_made(runtime_exec: Any, comp_name: str, fed_by: dict, bind: Callable[[dict, dict], dict], warm: bool) -> None:
    """Before `comp_name` runs: where its plan covers a length its producer has just made longer
    (`ExecutionPlan.awaited_lengths`), Prism's plan at that length is taken; one it covers changes nothing. The lengths
    covered only grow, so a request decides again once per longer segment at most. `fed_by`:
    {input: ports} the topology feeds it by; `bind(graph, {input: shape})`: the branch's own binder of a graph's symbols
    (`prism.flow_bindings.bind_from_shapes`); `warm`: whether this run keeps its components between requests."""
    awaited = getattr(runtime_exec.plan, "awaited_lengths", None) or {}
    if comp_name not in awaited:
        return
    resolved = runtime_exec.variable_resolver.resolved
    fed = {name: list(resolved[port].shape) for name, ports in fed_by.items()
           for port in ports if not port.startswith("global.") and resolved.get(port) is not None}
    made = bind(runtime_exec.executors[comp_name].source_graph(), fed)
    covered = awaited[comp_name]
    if missing := sorted(set(covered) - set(made)):
        raise RuntimeError(f"ZERO FALLBACK: {comp_name} was planned for a length made before it, and no output handed to it "
                           f"gives {', '.join(missing)}.")
    if all(made[sid] <= extent for sid, extent in covered.items()):
        return
    replan = runtime_exec.replan
    if replan is None:
        raise RuntimeError(f"ZERO FALLBACK: {comp_name} is handed {({sid: made[sid] for sid in covered})}, its plan covers "
                           f"{covered}, and this run was given no way to plan again (RuntimeExecutor.replan).")
    lengths = {**awaited, comp_name: {sid: max(made[sid], extent) for sid, extent in covered.items()}}
    _plan_again(runtime_exec, {"lengths": lengths}, warm)


def _plan_again(runtime_exec: Any, facts: dict, warm: bool) -> list:
    """Prism's plan with `facts` (`Replan.solve`) beside what this run still holds on its cards (`_live_left`), past the
    slow-plan consent, taken for every component it changes. Returns those components."""
    replan = runtime_exec.replan

    def solve():
        live = getattr(runtime_exec, "_live_left", None)
        plan = replan.solve(**facts, **({"live_before": live} if live else {}))
        if replan.consent is not None:
            replan.consent(plan)
        return plan
    return runtime_exec.replan_between_requests(solve, replan.persistent or (lambda _plan: warm))


def plan_on_the_records_written(runtime_exec: Any, written: set, normalize_fn: Callable[..., Any], warm: bool) -> None:
    """Before a request's first step: `written`, the components whose precision record the request before it wrote at its
    end. One the plan cut in pieces was cut on the graph a measured run executes; its next load reads the record and makes
    the fusions that run left out. Prism then plans again on that graph, as a process started now would, instead of the
    pieces being refused where they are built (`layer_streaming._graph_prism_cut`): Open-Sora-v2 on a 16 GB card wrote its
    first video and lost the second. Emptied once a plan stands on them; without a re-plan armed the refusal by name stands."""
    cut = getattr(runtime_exec.plan, "layer_stream_graph", None) or {}
    streamed = sorted(c for c in written if c in cut and c in runtime_exec.executors)
    if runtime_exec.replan is not None and any(_cut_on_another_graph(runtime_exec, c, normalize_fn) for c in streamed):
        _plan_again(runtime_exec, lengths_covered(runtime_exec.plan), warm)
    written.clear()


def read_source_graph(cache_path: Optional[str], component_name: Optional[str], saved_dag: Optional[dict]) -> dict:
    """Return a fresh copy of the unrewritten source DAG (from disk `graph.json`, or the saved initial copy)."""
    import copy, json
    from pathlib import Path
    if cache_path and component_name:
        p = Path(cache_path) / "components" / component_name / "graph.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    if saved_dag is not None:
        return copy.deepcopy(saved_dag)
    raise RuntimeError(f"reload_from_source_graph: no source graph for {component_name!r}")


def maybe_keep_source_dag(cache_path: Optional[str], dag: dict, existing: Optional[dict]) -> Optional[dict]:
    """Keep an initial deep copy of `dag` only when no on-disk `graph.json` exists for it."""
    if existing is not None:
        return existing
    import copy
    from pathlib import Path
    comp = dag.get("component_name")
    if cache_path and comp and (Path(cache_path) / "components" / comp / "graph.json").exists():
        return None
    return copy.deepcopy(dag)


class RunReplanSteps:
    """The re-plan steps the compiled `RuntimeExecutor` and the Triton one run alike; each inherits them."""

    @property
    def has_live_requests(self) -> bool:
        shared = self.__dict__.get('_request_shared')
        return shared is not None and shared.has_live

    def component_ended(self, comp_name: str) -> None:
        """`comp_name` ended its work in this request, said by the flow whose loop it ran: a re-plan after a later
        component's out-of-memory may move it, and the kept KV cache it took is no live request's now. A turn of a kept
        conversation ends nothing: its cache still serves this executor, and a re-plan that moves it stays refused."""
        if getattr(self._flow_ctx, "kv_session", None) is not None:
            return
        self._completed.add(comp_name)
        self._ended.add(comp_name)
        self.executors[comp_name].__dict__.pop(KV_TAKEN, None)

    def hold_components(self, persistent: bool) -> None:
        """Warm (True) or cold serving: whether every component executor keeps its weights between requests
        (`_persistent`), the flag the executors built from now on take (`_build_executor`) and the one the flow running
        now releases by (`FlowContext.persistent_mode`). Said by the serving daemon, and by a re-plan it armed."""
        self._persistent_mode = bool(persistent)
        for ex in self.executors.values():
            ex._persistent = self._persistent_mode
        if self._flow_ctx is not None:
            self._flow_ctx.persistent_mode = self._persistent_mode

    def _slow_consented(self) -> bool:
        """The user consented to a slow plan (`Replan.consented`): a plan that ran out of device memory is then declined
        and the run descends the ladder, never refused while a slower rung can run it (the owner's rule 11)."""
        return bool(self.replan is not None and self.replan.consented is not None and self.replan.consented())

    def replan_between_requests(self, solve, persistent) -> list:
        """The plan `solve()` gives, taken before a request's first step (a serving daemon whose request is of another
        size than its plan's, `serving/request_plan`) or inside one (`replan._plan_again`), whose own tensors stay on
        their card: the strategy brings a component's inputs to it and its output back. Every component released first, so
        the plan is priced on the card as the request will find it. A refusal leaves the plan and the persistence as they
        were; the weights load again at the next request. `persistent`: the daemon's warm or cold decision for a plan.
        Returns the components the plan executes otherwise."""
        was_warm = self._release_for_a_new_plan()
        try:
            new_plan = solve()
        except BaseException:
            self.hold_components(was_warm)
            raise
        changed = [c for c in self.executors if signature(self.plan, c) != signature(new_plan, c)]
        self._take_plan(new_plan, changed, persistent(new_plan))
        return changed


class GraphReloadMixin(StreamedWeights):
    """Source-graph reload and short-calibration helpers inherited by `GraphExecutor`."""

    def compute_dtype_name(self) -> str:
        cd = self._dtype_engine.compute_dtype if self._dtype_engine is not None else self.dtype
        return str(cd or "").replace("torch.", "")

    def unload_for_replan(self) -> None:
        prev = self._persistent
        self._persistent = False
        try:
            getattr(self, "strategy_uninstall", lambda: None)()
            if self._weights_loaded or getattr(self, "_weights", None):
                self.unload_weights()
        finally:
            self._persistent = prev

    def take_the_request_of(self, replaced: Any) -> None:
        """The runtime size the running request gave the executor this one replaces, where it gave one."""
        height, width = getattr(replaced, "_runtime_height", None), getattr(replaced, "_runtime_width", None)
        if height is not None and width is not None:
            self.set_runtime_resolution(height, width)

    def source_graph(self) -> dict:
        cache_path = None if self._contract_from is not None else self._cache_path
        return read_source_graph(cache_path, self._component_name, getattr(self, "_source_dag", None))

    def uses_short_calibration(self) -> bool:
        if self._contract_from is not None:
            return self._contract_from.uses_short_calibration()
        if getattr(self, "_contract_is_short", None) is not None:
            return bool(self._contract_is_short)
        from neurobrix.core.runtime.precision_contract import is_short_record
        return is_short_record(self._cache_path, self._component_name, self._dag, self.compute_dtype_name())

    def load_graph_from_dict(self, dag: dict) -> None:
        cache_path = None if self._contract_from is not None else self._cache_path
        self._source_dag = maybe_keep_source_dag(cache_path, dag, getattr(self, "_source_dag", None))
        self._dag = dag
        self._init_from_dag()

    def _drop_compiled_sequences_and_caches(self, *, restore_triton_constants: bool = False) -> None:
        """Drop pre-compiled sequences (PyTorch and Triton) and stale graph/contract caches."""
        from neurobrix import branch_door as _bd
        cseq = getattr(self, "_compiled_seq", None)
        if cseq is not None:
            cseq.drop_slots(weights=True)
            self._compiled_seq = None
        if getattr(self, "mode", None) in _bd.TRITON_MODES:
            tside = self._triton_side()
            tside.end_triton_run_tensors(self)
            if getattr(self, "_triton_seq", None) is not None:
                self._drop_triton_sequence()
            tside.retire_size_cache(self)
            if restore_triton_constants:
                tside.restore_fp32_constants(self)
        self._sequential_dispatcher = self._weight_map_held = self._ctx = self._resolver = self._contract_is_short = None
        if hasattr(self, "_tritonseq_captured"):
            self._tritonseq_captured = {}
        for k in ("_tseq_loader_consumers", "_triton_seq_view", "_contract_at_first_compile", "_unpinned"):
            self.__dict__.pop(k, None)

    def _patch_fused_moe_norm_topk(self, norm_topk_prob: bool) -> None:
        if not self._dag:
            return
        for _uid, op in self._dag.get("ops", {}).items():
            if op.get("op_type") != "custom::moe_fused":
                continue
            _a = op.setdefault("attributes", {})
            if _a.get("routing_from_graph"):
                if bool(_a.get("norm_topk_prob")) != bool(norm_topk_prob):
                    raise RuntimeError(
                        f"ZERO FALLBACK: {_uid}: the registry declares "
                        f"norm_topk_prob={bool(norm_topk_prob)} but the container's graph "
                        f"computes norm_topk_prob={bool(_a.get('norm_topk_prob'))} - "
                        "fix the data at its source.")
                continue
            if _a.get("routing_rewritten"):
                continue
            _a["norm_topk_prob"] = norm_topk_prob

    def _refresh_contract_after_moe_fusion(self) -> None:
        """After late declared MoE fusion rewrote self._dag (and patched norm_topk_prob):
        drop pre-compiled sequences with what their compile wrote in the graph, discard any unfused
        measurement enrolled by this load, then resolve the precision contract on the fused graph. That
        contract is kept: a later asking comes after a compile has rewritten the graph."""
        from neurobrix.core.runtime.sequence_steps import SEQUENCE_KEYS
        for key in SEQUENCE_KEYS:
            self._dag.pop(key, None)
        self._drop_compiled_sequences_and_caches()
        enrolled = getattr(self, "_enrolled_measurement", None)
        if enrolled is not None:
            from neurobrix.core.dtype import calibration as _cal
            cache_path = getattr(self, "_cache_path", None)
            comp_name = getattr(self, "_component_name", None)
            if _cal.current_census(comp_name, cache_path) is enrolled:
                _cal.discard_component_measurement(cache_path, comp_name)
            self._enrolled_measurement = None
        if getattr(self, "_dtype_engine", None) is not None:
            self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids = (
                self._resolve_fp16_activation_policy(self._dtype_engine.compute_dtype)
            )
            self._dtype_engine.set_precision_contract(
                self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids
            )

    def reload_from_source_graph(self) -> None:
        """Reload normally from source graph under current precision contract, keeping weights in VRAM."""
        is_sub = self._contract_from is not None
        prev_comp = self._component_name
        raw_dag = self.source_graph()
        self._drop_compiled_sequences_and_caches(restore_triton_constants=True)
        self._weights_bound = self._devices_computed = False
        self.load_graph_from_dict(raw_dag)
        if is_sub and prev_comp:
            self._component_name = prev_comp
        if self._weights_loaded and self._load_args is not None:    # loaded whole here, not a base its strategy streams
            self._compute_computable_buffers()
            self._load_what_the_rewrite_added()
        reload_hook = getattr(self, "strategy_reload_contract", None)
        if callable(reload_hook):
            reload_hook()
