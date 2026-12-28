"""
NeuroBrix Runtime Executor

coordinator ONLY: This file coordinates execution flow.
Flow logic is delegated to flow handlers in triton/flow/.

ZERO SEMANTIC: Executes flow defined in topology.json mechanically.
ZERO HARDCODE: All bindings come from topology.json connections.
"""
from __future__ import annotations
import copy
import dataclasses
import gc
import json
from pathlib import Path
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence
from neurobrix.core.runtime.connections import index_connections
from neurobrix.core.runtime.lm_facts import (
    answers_in_words, defaults_of_the_request, lm_component, reads_rows_at_every_layer,
)
from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.memory.observed_demand import failed_piece, failed_stretch, not_finer, record_runtime_observed
from neurobrix.core.runtime.loader import RuntimePackage
from neurobrix.core.runtime.tied_weights import bind_ties_across
from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver
from neurobrix.core.runtime.factory import ExecutorFactory
from neurobrix.nbx.cache import ensure_extracted
from neurobrix.core.flow import FlowContext
from neurobrix.core.flow.base import requests_speech
from neurobrix.core.flow.conversation import MESSAGES
from neurobrix.core.flow.shared_steps import sole_input_name
from neurobrix.core.module import vendor_tiling as vendor_cut
from neurobrix.core.runtime.resolution.input_resolver import InputResolver
from neurobrix.core.runtime.resolution.input_synthesizer import InputSynthesizer
from neurobrix.core.runtime.resolution.output_extractor import OutputExtractor
from neurobrix.triton.core.module.tiling_engine import TilingEngine
from neurobrix.core.runtime.tensor_compat import is_tensor as _is_tensor, is_torch_tensor
from neurobrix import branch_door as _branch_door      # Prism's names are asked at the call: the branch is chosen later
from neurobrix.core.runtime.phase_trace import load_span
from neurobrix.core.runtime.executor import DESCENT_NEEDS_CONSENT, logger  # this file's pure names: one object, shared state
if TYPE_CHECKING:  # annotations only: the Triton branch's tensors are the library's
    import nbxtensor


def _release_device_memory(mode: str, device, component_released: bool = False) -> None:
    """Each engine's own release of `device`: sync, collect, the allocator's cache returned to the driver.

    `component_released` (a component's weights released, `_unload_component_weights`): on the Triton branch the
    expandable range's free chunks go back to the driver too (`return_to_driver`). The flow release empties the pool
    and leaves them mapped, the next request's pages, and they are counted live. Every block a component's run and its
    zero3 ratchet took from the range (activations, the window, the blocks kept on the card) then stayed held from
    the driver after its release: on a V100-16GB with 3 452 MB free, Sana's text encoder left 1 554 MB, the
    transformer 2 454 MB, under a VAE whose weights are a driver allocation (out of memory at its upsample). The
    compiled engine's release returns torch's cache whole. Not between a stream's chunks (the same component,
    the same pages)."""
    if _branch_door.module("prism", "host_footprint").engine_of(mode) == "compiled":
        from neurobrix.core.memory.manager import release_flow_memory
        release_flow_memory(device)
        return
    from nbxtensor.memory import release_flow_memory     # the Triton branch's own (R33: no torch there)
    release_flow_memory(device)
    if component_released:
        import re
        from nbxtensor import memory as nbx_memory
        for idx in sorted({int(i) for i in re.findall(r"[a-z]+:(\d+)", str(device or ""))}):   # "fgp:cuda:0,cuda:1"
            nbx_memory.return_to_driver(idx)


#: on a component executor: the KV caches a request that runs alone takes, kept between requests
#: (triton/flow/autoregressive.py `_get_or_create_kv_cache`)
from neurobrix.core.runtime.held_interceptors import KV_TAKEN
from neurobrix.core.runtime.replan import cover_the_length_made as _cover, first_in_chain
KV_MEMO = "_kv_cache_memo"
_KV_TENSORS = ("k_pools", "v_pools", "k_scales", "v_scales", "k_zps", "v_zps")


def _kv_table(caches, card=None) -> dict:
    """The device tensors of the paged KV `caches` whose layer runs on `card` (every card when None), as a table
    `nbxtensor.memory.weight_bytes` reads: each pool as allocated, whatever its pages hold now."""
    out = {}
    for n, cache in enumerate(caches):
        on = list(getattr(cache, "layer_device", None) or ())
        for kind in _KV_TENSORS:
            for i, t in enumerate(getattr(cache, kind, None) or ()):
                if t is not None and (card is None or (i < len(on) and on[i] == card)):
                    out[f"{n}.{kind}.{i}"] = t
    return out


def _kv_on_card(executor, card) -> dict:
    """`_kv_table` of the KV caches `executor` holds: the ones it keeps (`KV_MEMO`), its decoder's
    (`_decoder_kv_interceptor`), and its live requests' own (`private_cache.live_caches`)."""
    from neurobrix.triton.flow.private_cache import live_caches
    caches = list(live_caches(executor, getattr(executor, KV_MEMO, None) or {}))
    dec_cache = getattr(getattr(executor, "_decoder_kv_interceptor", None), "cache", None)
    if dec_cache is not None and not any(c is dec_cache for c in caches):
        caches.append(dec_cache)
    return _kv_table(caches, card)


def _drop_triton_uid_owner(ex, ex_dict: dict, owner, extra_uids=()) -> None:
    from neurobrix.core.runtime.held_interceptors import drop_uid_owner
    drop_uid_owner(ex, ex_dict, owner, extra_uids)


def _drop_triton_cache_interceptors(ex, ex_dict: dict, owner=None, cache=None) -> None:
    from neurobrix.core.runtime.held_interceptors import drop_type_owner
    if owner is not None:
        _drop_triton_uid_owner(ex, ex_dict, owner)
    drop_type_owner(ex, ex_dict, map_attr="_pending_triton_interceptors", seq_attr="_triton_seq", drop_method="drop_triton_interceptors", owner=owner, cache=cache)


def release_triton_kv_on_executor(ex, *, owner=None, cache=None, kv_tier=None) -> int:
    """Single Triton release path for a KV cache/interceptor on `ex`."""
    from neurobrix.core.runtime.held_interceptors import park_kv_holder, retire_kv_owner
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.flow.private_cache import retire_predicate
    cache = cache if cache is not None else (getattr(owner, "cache", None) if owner is not None else None)
    park_kv_holder(kv_tier, cache, getattr(cache, "holder", None), owner)
    retire_kv_owner(ex, owner=owner, cache=cache)
    if cache is not None and getattr(cache, "uid", None) is not None:
        _replay.drop_plans_by_contribution(retire_predicate(cache.uid))
    _drop_triton_cache_interceptors(ex, ex.__dict__, owner=owner, cache=cache)
    if cache is None:
        return 0
    try:
        return int(cache.release())
    except AttributeError as exc:
        raise TypeError(f"ZERO FALLBACK: Triton KV cache {type(cache).__name__} exposes no public release() method") from exc


def _release_triton_recurrent_states(ex, ex_dict: dict, attrs=("_decoder_recurrent_state", "_recurrent_state")) -> bool:
    dropped = False
    for rec_attr in attrs:
        rec = ex_dict.pop(rec_attr, None)
        if rec is None:
            continue
        dropped = True
        if hasattr(rec, "reset"):
            rec.reset()
        _drop_triton_uid_owner(ex, ex_dict, rec, list(rec.get_interceptors().keys()) if hasattr(rec, "get_interceptors") else [])
    return dropped


def release_decoder_kv_on_executor(ex) -> int:
    """Hand off from `open_decoder_cache` on `ex` through the single Triton release path."""
    ex_dict = getattr(ex, "__dict__", None) or {}
    dec_itc = ex_dict.pop("_decoder_kv_interceptor", None)
    released = release_triton_kv_on_executor(ex, owner=dec_itc) if dec_itc is not None else 0
    _release_triton_recurrent_states(ex, ex_dict, attrs=("_decoder_recurrent_state",))
    return released


def release_autoregressive_kv_on_executor(ex, *, kv_tier=None) -> int:
    """Hand off from `autoregressive_generation` on `ex` through the single Triton release path."""
    ex_dict = getattr(ex, "__dict__", None) or {}
    memo = ex_dict.get(KV_MEMO)
    released = sum(release_triton_kv_on_executor(ex, cache=c, kv_tier=kv_tier) for c in ([memo.pop(k) for k in list(memo)] if isinstance(memo, dict) else []) if c is not None)
    _release_triton_recurrent_states(ex, ex_dict, attrs=("_recurrent_state",))
    return released


#: what one request sets up on the executor and its units read back: held per request while requests interleave
#: (core/serving/request_scope.py); the graph executors' interceptors and the branch's run streams ride with them
_PER_REQUEST = ("variable_resolver", "_input_resolver", "_input_synthesizer", "_output_extractor", "_flow_ctx",
                "_completed", "_replanned", "_oom_strategies", "_oom_observed", "_binned_request",
                "_loop_id")



def _release_kept_kv_caches_of(runtime) -> int:
    released, dropped_any = 0, False
    for ex in (runtime.executors or {}).values():
        ex_dict = getattr(ex, "__dict__", None)
        if ex_dict is None:
            continue
        taken = ex_dict.get(KV_TAKEN)
        memo = ex_dict.get(KV_MEMO) or {}
        for key, cache in list(memo.items()):
            if cache is taken or getattr(cache, "holder", None) is not None:
                continue
            del memo[key]
            released += release_triton_kv_on_executor(ex, cache=cache)
            dropped_any = True
        dec_itc = ex_dict.get("_decoder_kv_interceptor")
        dec_cache = getattr(dec_itc, "cache", None) if dec_itc is not None else None
        if dec_itc is not None and dec_itc is not taken and getattr(dec_cache, "holder", None) is None:
            ex_dict.pop("_decoder_kv_interceptor", None)
            dropped_any = True
            released += release_triton_kv_on_executor(ex, owner=dec_itc, cache=dec_cache)
        has_held = (
            ex_dict.get(KV_TAKEN) is not None
            or any(getattr(c, "holder", None) is not None for c in memo.values())
            or getattr(getattr(ex_dict.get("_decoder_kv_interceptor"), "cache", None), "holder", None) is not None
        )
        if not has_held and _release_triton_recurrent_states(ex, ex_dict):
            dropped_any = True
    if released or dropped_any:
        gc.collect()
        mode, get_dev = getattr(runtime, "mode", None), getattr(runtime, "_get_primary_device", None)
        if mode is not None and callable(get_dev):
            _release_device_memory(mode, get_dev(), component_released=True)
    if released:
        logger.info(f"[KV] released {released / 2 ** 20:.0f} MB of KV cache kept between requests")
    return released

def _outside_mb(exc: BaseException) -> Optional[float]:
    """The MB of the card nbxtensor's allocator did not hand out when it refused: another process's, and the driver's own
    for this one. Said with the failure, never counted in what the component needs. None where the error does not say."""
    oom = first_in_chain(exc, lambda e: getattr(e, "driver_total", None) and getattr(e, "driver_free", None) is not None
                         and getattr(e, "live", None) is not None)
    if oom is None:
        return None
    return max(0, int(oom.driver_total) - int(oom.driver_free) - int(oom.live)) / (1024 * 1024)


class RuntimeExecutor:
    """
    NeuroBrix Runtime Executor - Coordinator Only

    RESPONSIBILITY: Setup and dispatch to flow handlers.
    DOES NOT: Contain flow logic, CFG logic, synthesis logic.

    Flow handlers (in flow/) contain the actual execution logic.
    Helper classes handle input resolution, synthesis, output extraction, and CFG.
    """
    kv_tier = None      # the serving daemon's KV host tier (core/state/kv_tier.py), set by serving per instance
    kv_quant = "none"
    chunked_prefill_tokens = 0
    speculative = "none"
    quantize_weights = "none"
    drop_original_weights = False

    def __init__(self, runtime_package: RuntimePackage, execution_plan: Any, mode: str = "triton",
                 keep_host_tier: bool = False):
        """
        Args:
            runtime_package: Loaded NBX package (immutable).
            execution_plan: Prism ExecutionPlan (contains allocations).
            mode: Execution engine mode, one of the Triton branch's:
                  - "triton" (default): Triton-pure compiled (TritonSequence)
                  - "triton_sequential": Triton-pure op-by-op (debug)
                  A PyTorch mode is refused by name: it runs the PyTorch branch's own executor.
        """
        if _branch_door.side_of(mode) != "triton":
            raise RuntimeError(f"ZERO FALLBACK: the Triton branch's executor runs --triton and --triton-sequential; mode "
                               f"{mode!r} runs the PyTorch branch's executor (chosen through neurobrix.branch_door)")
        self.pkg = runtime_package
        self.plan = execution_plan
        from neurobrix.core.workspace import adopt_load_ceiling
        adopt_load_ceiling(self.plan)          # the loads read at the ceiling of the plan this executor runs
        self.mode = mode
        _branch_door.choose(mode)               # an executor runs one branch: its process's Prism is that branch's
        self.executors: Dict[str, Any] = {}
        self.modules: Dict[str, Any] = {}
        self.variable_resolver: Optional[VariableResolver] = None

        # Strategy from Prism - initialized after executors are set up
        self.strategy: Optional[Any] = None     # the branch's ExecutionStrategy (`neurobrix.<side>.strategies`)
        self._strategy_name = getattr(self.plan, 'strategy', 'single_gpu')

        # Path string for ExecutorFactory
        self._nbx_path_str = str(self.pkg.root_path)

        # Index connections from topology.json for O(1) lookup
        self._connections_index = index_connections(self.pkg.topology)

        # ZERO HARDCODE: Get loop_id from variables contract
        self._loop_id = self._get_loop_id()

        # Helper modules (initialized in execute)
        self._input_resolver: Optional[InputResolver] = None
        # Set per request by _prepare_defaults (resolution binning); None = not binned.
        self._binned_request = None
        self._input_synthesizer: Optional[InputSynthesizer] = None
        self._output_extractor: Optional[OutputExtractor] = None
        # Note: CFGEngine is created in _create_flow_handler where FlowContext is available

        # Universal tiling - DATA-DRIVEN per component from graph.json + profile.json
        self._component_tiling: Dict[str, TilingEngine] = {}
        # Cache of the auto-detected per-component TilingEngines (each parsed
        # from that component's STATIC graph.json/profile.json). Built once and
        # reused across warm-path requests so execute() does not re-read and
        # re-parse those files from disk on every call (P-COLD-WARM-PATH #1);
        # the parsed parameters are input-independent, only should_tile() /
        # tiled_execute() are per-request. None = not built yet.
        self._tiling_autodetect_cache: Optional[Dict[str, TilingEngine]] = None
        self._graph_io: Dict[str, Dict[str, Any]] = {}     # each loaded graph's inputs and outputs (`_setup_executors`)

        # Setup flag - allows InferenceEngine to call setup() once, then execute() many times
        self._is_setup = False

        # Persistent mode: when True, FlowContext propagates _persistent to GraphExecutors
        # so cleanup() preserves weights in VRAM. Set by serving layer for warm strategies.
        self._persistent_mode = False
        # A serving daemon's: the streamed pieces Prism holds in host RAM stay between requests, warm or cold serving
        # alike, until `release_host_tiers` (the model's unload, the daemon's stop, a re-plan). False: a one-shot run
        # gives them back with their component.
        self.keep_host_tier = keep_host_tier

        # the recovery from a device out-of-memory at a component (core/runtime/replan.py), armed by the entry point
        self.replan, self._completed, self._replanned, self._flow_ctx = None, set(), set(), None
        self._oom_strategies = set()       # the plans' strategies that ran out of device memory in this run
        self._oom_observed = {}            # {component: MB it was seen to need where it ran out of device memory}

    def _get_loop_id(self) -> str:
        """Get loop_id from variables.json contract. ZERO HARDCODE."""
        for var_name, var_def in self.pkg.variables.items():
            if not isinstance(var_def, dict):
                continue
            if var_def.get("role") == "loop_index":
                loop_id = var_def.get("resolver", {}).get("loop_id")
                if loop_id:
                    return loop_id
        return "default_loop"

    def _detect_flow_type(self) -> str:
        """DATA-DRIVEN flow type detection from topology.flow.type."""
        flow = self.pkg.topology.get("flow", {})
        if flow and "type" in flow:
            flow_type = flow["type"]
            # Legacy compatibility: forward_pass + generation.type override
            gen_type = flow.get("generation", {}).get("type", "")
            if gen_type == "encoder_decoder_audio":
                return "audio"
            # Modality-driven selection for multimodal understanding
            # builds (Qwen3-Omni lineage): a vlm-typed topology serves both
            # image+text (vlm flow) and pure-text requests - the latter
            # on the AR flow (KV-cached, the Stage-1-proven path) with
            # empty visual stubs. Request datum: the preprocessed image
            # input's presence. A language model fed rows of a table at
            # every layer (gemma-4-E4B) stays on the vlm flow, the one
            # that feeds them.
            if answers_in_words(self.pkg.topology, self.variable_resolver.resolved.get("global.mode")):
                return "vlm"
            if flow_type == "vlm" and self.variable_resolver is not None:
                _gen_lm = lm_component(self.pkg.topology)
                _img_var = read_fact(flow.get("vlm"), "image_variable", where="topology.json flow.vlm", kind=str)
                _resolved = self.variable_resolver.resolved
                _has_modal = (
                    _resolved.get(_img_var) is not None
                    or _resolved.get("global.audio_path") is not None
                    or bool(_resolved.get(MESSAGES)))
                # In-graph-splice builds never take the AR shortcut: their
                # LM graph's FIRST op is a mandatory bool-mask
                # masked_scatter fed by modality embed + pos-mask inputs
                # the AR flow cannot synthesize (proven twice on first
                # probes: 'input::vision_hidden_states could not be
                # resolved' at op 1/3592 on the staged MiniCPM-o class,
                # 'input::image_pos_masks could not be resolved' at op
                # 1/19204 on the bailingmm M-RoPE masked-splice class).
                # The topology connections carry the contract - a
                # `<m>_pos_masks` port PAIRED with its exact modality
                # source port `<m>_embeds` / `<m>_hidden_states` is an
                # in-graph splice, whatever the modality is named. The
                # deepstack omni contract declares `visual_pos_masks`
                # with `deepstack_visual_embeds.N` - additive injection,
                # NOT a splice source (its visual merge happens in the
                # flow, prefix+vision+suffix concat), so it keeps the AR
                # shortcut bit-for-bit. Data-driven, no graph read.
                # Text-only requests on a splice build run the vlm flow's
                # inert-stub form (all-False masks + one zero row).
                _lm_ports = set()
                _prefix = f"{_gen_lm}."
                for _c in (self.pkg.topology.get("connections") or []):
                    _to = _c.get("to") or ""
                    if _to.startswith(_prefix):
                        _lm_ports.add(_to[len(_prefix):])
                _lm_splice = "vision_hidden_states" in _lm_ports or any(
                    _p.endswith("_pos_masks")
                    and (f"{_p[:-len('_pos_masks')]}_embeds" in _lm_ports
                         or f"{_p[:-len('_pos_masks')]}_hidden_states"
                         in _lm_ports)
                    for _p in _lm_ports)
                # A mode=audio request on a build that declares the
                # generative-speech contract MUST stay on the vlm flow:
                # its speech leg lives there, and the leg's ZERO
                # FALLBACK gates degrade loudly. Diverting it to the
                # plain AR flow silently drops the speech leg (the
                # warm-daemon text-only prompt→wav class, 2026-08-08).
                _wants_speech = (
                    requests_speech(_resolved.get("global.mode"))
                    and bool(flow.get("speech")))
                if not (_has_modal or _lm_splice or _wants_speech
                        or reads_rows_at_every_layer(self.pkg.topology, _gen_lm)):
                    return "autoregressive_generation"
            return flow_type

        raise RuntimeError(
            "ZERO FALLBACK: Cannot detect flow_type from topology.\n"
            "Expected: topology.flow.type\n"
            "Model data may use old schema. Rebuild the container."
        )

    def setup(self) -> None:
        """
        One-time setup: modules, executors, strategy. Idempotent.

        Called explicitly by InferenceEngine (serving layer) for warm reuse,
        or implicitly by execute() for cold-start compatibility.
        """
        if self._is_setup:
            return
        # The census sites of what this setup compiles read this container's censuses (core/dtype/calibration.py).
        from neurobrix.core.dtype import calibration as _cal
        with _cal.container_scope(self._container_identity()):
            if _branch_door.module("prism", "host_footprint").engine_of(self.mode) == "compiled":
                # before any executor loads a weight (pytorch/core/runtime/torch_allocator.py, read through the branch door)
                configure_torch_allocator, configure_memory_fraction, bound_to_imposed_rung = _branch_door.names(
                    "core.runtime", "torch_allocator", "configure_torch_allocator", "configure_memory_fraction",
                    "bound_to_imposed_rung", mode="compiled")
                configure_torch_allocator(self.plan)
                bound_to_imposed_rung(self.plan, declared=configure_memory_fraction(self.plan))
            self._setup_modules()
            self._setup_executors()
            self._init_strategy()
            self._is_setup = True

    def _arm_random_stream(self, inputs: Dict[str, Any], merged_defaults: Dict[str, Any]) -> None:
        """Arm the run's one random stream, once per request and in every mode, with the seed of the run
        (`core.runtime.run_seed`), and record that seed as `global.seed`.

        THE ONE DRAW (owner 2026-10-13): the initial noise, the random ops of the graphs and the noise of the
        scheduler's steps are the next values of this stream, the creator's one CPU generator for the seed, the same
        bytes in both branches."""
        from nbxtensor import random as run_stream
        from neurobrix.core.runtime.run_seed import run_seed
        seed = run_seed(inputs, merged_defaults)
        if seed is not None:
            self.variable_resolver.set("global.seed", seed)
        run_stream.set_run_seed(seed)

    def execute(self, inputs: Dict[str, Any], kv_session: Any = None, constraint: Any = None) -> Dict[str, Any]:
        """A request run to its end: `execute_steps` drained, the same operations in the same order."""
        from neurobrix.core.runtime.steps import drain
        return drain(self.execute_steps(inputs, kv_session, constraint))

    def execute_steps(self, inputs: Dict[str, Any], kv_session: Any = None, constraint: Any = None):
        """Main execution entry point as a generator, a yield per unit of the request (a prefill chunk, a token step; a
        flow without units is one). `kv_session`: a serving session's KV cache record (pytorch/kv_session.KVSession or
        nbxtensor.memory.kv_session.KVSession) - the request is one turn of that session, and only an autoregressive
        flow takes one.

        1. Setup modules & executors (idempotent - skipped if already done)
        2. Initialize variables and helpers
        3. Dispatch to appropriate flow handler

        The request is a `RequestScope` on this executor: what it sets up here, and the KV interceptors its ops call,
        are held per request while the units of several requests interleave (core/serving/request_scope.py)."""
        # 1. Setup Phase (no-op if already called by serving layer) - time the
        # run spends becoming ready (core/runtime/run_timings.py); before the first unit, outside any unit's thread state
        with load_span():
            self.setup()
        scope = self._request_state().scope(f"{self.mode} request")
        # Each unit runs as this container's work: a census site reads this container's censuses.
        from neurobrix.core.dtype import calibration as _cal
        from neurobrix.core.runtime.steps import in_context
        identity = self._container_identity()
        stimulus: Dict[str, Any] = {}        # this request's, filled at its start, named inside each of its units
        return in_context(scope.run(self._request_units(scope, inputs, kv_session, constraint, stimulus)),
                          lambda: _cal.container_scope(identity, stimulus))

    def _container_identity(self) -> str:
        """The container this executor runs, as the engine identifies it: its extracted cache path (the graph
        executors' `_cache_path`, the key of its censuses and of its records' model name), read once."""
        identity = self.__dict__.get("_container_id")
        if identity is None:
            identity = self._container_id = str(ensure_extracted(Path(self._nbx_path_str)))
        return identity

    def _process_wide_slots(self):
        """The branch's process-wide request state: none the engine can hold (the run stream is the library's, which a
        request that draws from it - a sampling one - demands to run alone for)."""
        return []

    @property
    def has_live_requests(self) -> bool:
        shared = self.__dict__.get('_request_shared')
        return shared is not None and shared.has_live

    def _request_state(self):
        """The slots this executor's requests hold per request, built once."""
        shared = self.__dict__.get("_request_shared")
        if shared is None:
            from neurobrix.core.serving.request_scope import SharedState, executor_slots
            shared = SharedState(executor_slots(self, _PER_REQUEST, self._process_wide_slots()), name="executor")
            self._request_shared = shared
        return shared

    def _request_defaults(self, asked: Dict[str, Any]) -> Dict[str, Any]:
        """The container's generation values for the request `asked` (`lm_facts.defaults_of_the_request`)."""
        return defaults_of_the_request(self.pkg.defaults, self.pkg.topology, asked)

    def _flow_context(self, kv_session: Any, constraint: Any, scope: Any) -> FlowContext:
        """The request's FlowContext: the executor's shared parts, and the request's own (session, constraint, scope)."""
        return FlowContext(
            pkg=dataclasses.replace(self.pkg, defaults=self._request_defaults(self.variable_resolver.resolved)),
            plan=self.plan,
            variable_resolver=self.variable_resolver,
            executors=self.executors,
            modules=self.modules,
            strategy=self.strategy,
            connections_index=self._connections_index,
            loop_id=self._loop_id,
            nbx_path_str=self._nbx_path_str,
            mode=self.mode,
            primary_device=self._get_primary_device(),
            open_stream=self.open_stream,
            reload_component_contract=self.reload_component_contract,
            cover_the_length_made=self.cover_the_length_made,
            persistent_mode=self._persistent_mode,
            binned_request=self._binned_request,
            kv_session=kv_session, scope=scope,
            kv_tier=self.kv_tier, constraint=constraint,
            kv_quant=self.kv_quant, chunked_prefill_tokens=int(self.chunked_prefill_tokens or 0),
            speculative=str(self.speculative or "none"),
        )

    def _request_units(self, scope, inputs: Dict[str, Any], kv_session: Any, constraint: Any,
                       stimulus: Dict[str, Any]):
        """The request's setup and its flow's units, one generator (`execute_steps` runs it a unit per turn);
        `stimulus`: the request's own, filled here, that `execute_steps` names inside each of its units."""
        # 2. Variable Resolution Phase
        # The input boundary: arrays from the media processors (image,
        # audio, tokens) enter the engine's container here - torch on the
        # ATen branch, NBXTensor on the Triton branch (R33) - before the
        # resolver binds them.
        from neurobrix.core.runtime.resolution.variable_resolver import to_engine_container
        inputs = to_engine_container(inputs, self.mode)
        from neurobrix.core.dtype import calibration as _cal
        _stimulus = _cal.stimulus_of_inputs(inputs)
        # the stimulus the records this request measures will name: a census enrolled before it (`measure_request`)
        # and one this request's first compile enrolls (inside its units, `container_scope`)
        stimulus.update(_stimulus)
        if _cal.measuring():
            _cal.measure_request(self._container_identity(), _stimulus)
        merged_defaults = self._prepare_defaults(inputs)
        if self._binned_request is not None:
            # The request's own height/width are bound into the resolver as given; a binned
            # request binds the bin in their place, the requested size travels to the flow.
            from neurobrix.core.runtime.resolution.resolution_binning import rebind_request_size
            inputs = rebind_request_size(inputs, self._binned_request)
        self._init_variable_resolver(inputs, merged_defaults)
        self._set_runtime_resolution_on_executors(merged_defaults)

        # 3. Initialize helper modules
        self._init_helpers()

        # 4. Create FlowContext and dispatch to handler
        flow_type = self._detect_flow_type()
        logger.debug(f"Flow type: {flow_type}")
        if kv_session is not None and flow_type != "autoregressive_generation":
            raise RuntimeError(f"ZERO FALLBACK: a serving session's turn needs an autoregressive flow; this "
                               f"container's flow is '{flow_type}'")
        from neurobrix.triton.flow.ngram_speculative import refuse_unsupported_flow
        refuse_unsupported_flow(self.speculative, flow_type)
        if self._binned_request is not None and self._binned_request.contract.restores and flow_type != "iterative_process":
            raise RuntimeError(
                f"ZERO FALLBACK: flow.resolution_binning is active but the '{flow_type}' flow does not "
                f"restore the requested size; only iterative_process does.")

        assert self.variable_resolver is not None, "variable_resolver must be initialized"
        assert self.strategy is not None, "strategy must be initialized"

        ctx = self._flow_context(kv_session, constraint, scope)

        self._arm_random_stream(inputs, merged_defaults)
        self._flow_ctx = ctx
        self._completed, self._replanned, self._oom_strategies, self._oom_observed = set(), set(), set(), {}
        # Get and execute flow handler
        handler = self._create_flow_handler(flow_type, ctx)
        completed = None
        try:
            self._arm_user_lora(inputs, merged_defaults)
            if not hasattr(handler, "execute_steps"):
                completed = handler.execute()         # a flow without units: the whole request is one
                return completed
            from neurobrix.core.runtime.steps import in_context
            completed = yield from in_context(handler.execute_steps(), handler.unit_context)
            return completed
        finally:
            self._end_of_request(scope, completed)

    def _arm_user_lora(self, inputs: Dict[str, Any], defaults: Dict[str, Any]) -> None:
        from neurobrix.core.module.weights.user_lora import parse_lora_request, resolve_lora_deltas
        self._active_user_lora, self._lora_restores = None, []
        targets = parse_lora_request(self.pkg.topology, defaults, inputs)
        if not targets:
            return
        self._active_user_lora = {c: resolve_lora_deltas(self.pkg.cache_path, c, files) for c, files in targets.items()}
        try:
            for comp_name in self._active_user_lora:
                ex = (self.executors or {}).get(comp_name)
                if ex is not None:
                    ex.user_lora_on_load = lambda _c=comp_name, _e=ex: self._apply_user_lora_to_component(_c, _e)
                    self._apply_user_lora_to_component(comp_name, ex)
        except Exception:
            self._disarm_user_lora()
            raise

    def _apply_user_lora_to_component(self, comp_name: str, executor) -> None:
        deltas = (getattr(self, "_active_user_lora", None) or {}).get(comp_name)
        if not deltas:
            return
        import numpy as _np
        from neurobrix.core.module.weights.user_lora import apply_lora_to_weights_dict, invalidate_executor_weight_bindings
        def _to_f32(t):
            if str(getattr(t, "dtype", "")) == "int8":
                return _np.asarray(t.numpy(), dtype=_np.float32)
            return _np.asarray(t.float().numpy() if hasattr(t, "float") else t.numpy(), dtype=_np.float32)
        def _from_f32(arr, orig):
            d = getattr(orig, "device", None)
            dev = d.index if getattr(d, "type", None) == "cuda" else (str(d) if d is not None else None)
            t = type(orig).from_numpy(_np.ascontiguousarray(arr), device=dev) if dev is not None else type(orig).from_numpy(_np.ascontiguousarray(arr))
            if hasattr(t, "to") and hasattr(orig, "dtype") and t.dtype != orig.dtype:
                t = t.to(orig.dtype)
            return t
        executor.user_lora_apply = lambda w: apply_lora_to_weights_dict(
            w, deltas, to_f32_np=_to_f32, from_f32_np=_from_f32, allow_missing_for_streaming=True,
        )
        if not getattr(executor, "_weights_loaded", False):
            return
        weights = getattr(executor, "_weights", None)
        if not isinstance(weights, dict) or not weights:
            return
        applied_list = getattr(self, "_lora_restores", None)
        if applied_list is None:
            applied_list = self._lora_restores = []
        for _c, prev_ex, prev_w_id, patched_ids, _r in applied_list:
            if prev_ex is executor and prev_w_id == id(weights) and all(id(weights.get(k)) == pid for k, pid in patched_ids.items()):
                return
        restores = apply_lora_to_weights_dict(
            weights, deltas, to_f32_np=_to_f32, from_f32_np=_from_f32,
            allow_missing_for_streaming=bool(getattr(executor, "_is_streaming_weights", False)),
        )
        if restores:
            invalidate_executor_weight_bindings(executor, getattr(self, "strategy", None), comp_name)
        patched_ids = {k: id(weights[k]) for k in restores}
        applied_list.append((comp_name, executor, id(weights), patched_ids, restores))

    def _disarm_user_lora(self) -> None:
        from neurobrix.core.module.weights.user_lora import invalidate_executor_weight_bindings
        strat = getattr(self, "strategy", None)
        for comp_name, ex, _w_id, _pids, restores in reversed(list(getattr(self, "_lora_restores", None) or ())):
            w = getattr(ex, "_weights", None)
            if getattr(ex, "_weights_loaded", False) and isinstance(w, dict) and id(w) == _w_id:
                for k, orig in restores.items():
                    w[k] = orig
                if restores:
                    invalidate_executor_weight_bindings(ex, strat, comp_name)
        for _ex in (self.executors or {}).values():
            if getattr(_ex, "user_lora_apply", None) is not None:
                _ex.user_lora_apply = None
        self._lora_restores = []
        for _ex in (getattr(self, "executors", None) or {}).values():
            _ex.__dict__.pop("user_lora_on_load", None)
        self._active_user_lora = None

    def _end_of_request(self, scope: Any, completed: Optional[Dict[str, Any]] = None) -> None:
        """What ends with a request, in whatever way it ends."""
        # The invariant state each repeated component kept for this request (state engine step 4) ends with it,
        # when no other request is alive to use it (the last one out drops it).
        self._disarm_user_lora()
        alone = scope.alone()
        for _ex in (self.executors or {}).values() if alone else ():
            _rel = getattr(_ex, "release_invariant_state", None)
            if _rel is not None:
                _rel()
            if getattr(_ex, KV_TAKEN, None) is not None:
                delattr(_ex, KV_TAKEN)
        from neurobrix.core.dtype import calibration as _cal
        if alone and _cal.measuring():
            self._write_measured_records(completed)
        from nbxtensor import tuning as _tuning
        _cert = _tuning.certified()
        _served = _cert.served()
        if _served.get("certified") or _served.get("swept") or _served.get("local"):
            logger.debug(f"[autotune] certified directory: {_served['certified']} key(s) served without a sweep, "
                         f"{_served['swept']} swept at runtime (kept locally), {_served.get('local', 0)} from the local "
                         f"replay cache")

    def _write_measured_records(self, completed: Optional[Dict[str, Any]]) -> None:
        """Write precision records measured during this conservative Triton run (`precision_contract.resolve(measure=True)`)."""
        from neurobrix.core.dtype import calibration as cal
        identity = self._container_identity()
        taken = cal.take_enrolled(identity)
        if not taken or completed is None:
            return
        for component, census in taken.items():
            cal.write_measured(identity, component, census, self.mode)

    def _prepare_defaults(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare merged defaults: the container's runtime/defaults.json under the user's inputs (red line 23: no
        family file supplies a model value)."""
        merged_defaults = self._request_defaults(inputs)
        # A run with a conditioning image generates at the size its container's size policy gives
        # (`size_policy.resolve_size`): the image processor fitted the image through that reader and hands its
        # result as global.height/global.width (applied below); an image that arrives without them is sized by
        # the same reader here. The image's own size is never the run's. Otherwise the container's declared
        # size (runtime/defaults.json `height`, `width`, contract 2.7.4) under the request's: the engine never
        # derives one from a built latent extent (red line 23).
        if "global.image" in inputs and ("global.height" not in inputs or "global.width" not in inputs):
            merged_defaults["height"], merged_defaults["width"] = self._conditioning_run_size(inputs)

        for key, value in inputs.items():
            default_key = key.replace("global.", "") if key.startswith("global.") else key
            merged_defaults[default_key] = value

        # Resolution binning (the vendor's `use_resolution_binning`, recorded by the container builder under
        # `flow.resolution_binning`): the request is classified to its trained bin HERE, after
        # every source of height/width has spoken and before the latent extent is derived from
        # them, so the whole pipeline runs at the bin. The flow restores the requested size
        # after the decoder (`resolution.resolution_binning`, both branches).
        from neurobrix.core.runtime.resolution.resolution_binning import bin_request, REQUEST_FLAG
        self._binned_request = bin_request(
            self.pkg.topology, merged_defaults, inputs.get(REQUEST_FLAG))

        # Compute dynamic latent dimensions
        merged_defaults = self._inject_dynamic_latent_dimensions(merged_defaults)

        return merged_defaults

    def _init_variable_resolver(self, inputs: Dict[str, Any], merged_defaults: Dict[str, Any]) -> None:
        """Initialize VariableResolver with all context."""
        self.variable_resolver = VariableResolver(
            variables_contract=self.pkg.variables,
            runtime_defaults=merged_defaults,
            cache_path=self.pkg.cache_path,
            modules=self.modules,
            loop_state={},
            device=self._get_primary_device(),
            mode=self.mode,
        )

        # Inject user inputs
        for name, value in inputs.items():
            self.variable_resolver.set(name, value)
        self.variable_resolver.explicit_keys = frozenset(inputs.keys())

        # The container's generation values as global.* variables where the request set none
        _global_default_keys = ("num_inference_steps", "guidance_scale", "height", "width",
                                "temperature", "top_p", "top_k", "negative_prompt")
        for key in _global_default_keys:
            global_key = f"global.{key}"
            if global_key not in self.variable_resolver.resolved and key in merged_defaults:
                self.variable_resolver.set(global_key, merged_defaults[key])

        # Register component handlers
        for comp_name, executor in self.executors.items():
            self.variable_resolver.register_module_handler(
                comp_name, lambda args, e=executor: e.run(args)
            )

    def _init_helpers(self) -> None:
        """Initialize helper modules (resolver, synthesizer, extractor, cfg)."""
        assert self.variable_resolver is not None, "variable_resolver must be initialized before _init_helpers"

        self._input_resolver = InputResolver(
            variable_resolver=self.variable_resolver,
            connections_index=self._connections_index,
            topology=self.pkg.topology,
            loop_id=self._loop_id,
            executors=self.executors,
        )

        self._input_synthesizer = InputSynthesizer(
            topology=self.pkg.topology,
            variable_resolver=self.variable_resolver,
            plan=self.plan,
            modules=self.modules,
            executors=self.executors
        )

        self._output_extractor = OutputExtractor(
            topology=self.pkg.topology,
            variable_resolver=self.variable_resolver
        )

        # Universal tiling - DATA-DRIVEN per component. The auto-detect reads
        # each component's static graph.json/profile.json from disk; parse them
        # ONCE and cache the resulting engines so the warm serving path does not
        # re-read/re-parse every component per request (P-COLD-WARM-PATH #1 -
        # ~100ms-to-seconds/request for nothing). The Prism-plan override and
        # op-level registration below run per request (in-memory plan, cheap)
        # and keep their prior semantics untouched.
        if self._tiling_autodetect_cache is None:
            cache: Dict[str, TilingEngine] = {}
            components_dir = self.pkg.cache_path / "components"
            for comp_name in self.pkg.topology.get("components", {}):
                try:
                    io = self._graph_io.get(comp_name)
                    ppath = components_dir / comp_name / "profile.json"
                    if io is not None:
                        engine = (TilingEngine.from_graph(io, json.loads(ppath.read_text(encoding="utf-8")))
                                  if ppath.exists() else None)
                    else:
                        engine = TilingEngine.from_component_config(
                            graph_path=components_dir / comp_name / "graph.json", profile_path=ppath)
                    if engine is not None:
                        cache[comp_name] = engine
                except (FileNotFoundError, ValueError) as e:
                    logger.debug(f"Tiling not available for {comp_name}: {e}")
            self._tiling_autodetect_cache = cache
        self._apply_plan_tiling()

        # Note: CFGEngine is created in _create_flow_handler where FlowContext is available

    def _apply_plan_tiling(self, components=None) -> None:
        """The plan's tiling over the auto-detected one, and its op-level interceptors on the executors of
        `components` (every one when None): at each request, and after a re-plan for the rebuilt executors."""
        self._component_tiling = dict(self._tiling_autodetect_cache)

        # Prism-driven component-level tiling - overrides the auto-detect above.
        # Emitted when Prism kept a spatial-overflow component (e.g. a high-res
        # video VAE) on GPU by tiling its decode instead of host offload
        # (solver Strategy 3.5). The auto-detect from_component_config declines
        # symbolic / spatial-adaptive graphs, so this is how a symbolic VAE
        # gets a TilingEngine with the Prism-chosen tile_size.
        for comp_name, spec in (getattr(self.plan, 'component_tiling', None) or {}).items():
            if spec.get("vendor"):
                # The vendor's own cut (`core/module/vendor_tiling.py`), run by `_run_vendor_tiling`.
                self._component_tiling.pop(comp_name, None)
                continue
            self._component_tiling[comp_name] = TilingEngine(
                build_size=spec["trace_size"],
                overlap=spec["overlap"],
                scale_factor=spec["scale_factor"],
                window_alignment=spec.get("window_alignment", 1),
                tile_size=spec["tile_size"],
                t_tile=spec.get("t_tile"),
                t_overlap=spec.get("t_overlap", 0),
                t_scale=spec.get("t_scale", 1),
                # D2-ENCODER: downscale direction (VAE encoder) - absent
                # from decode specs, so defaults keep them byte-identical.
                downscale=spec.get("downscale", False),
                t_axis_out=spec.get("t_axis_out", 2),
            )
            logger.debug(
                f"[TilingEngine] {comp_name}: Prism component-tiling "
                f"tile_size={spec['tile_size']} scale={spec['scale_factor']}"
                + (f" t_tile={spec['t_tile']} t_scale={spec['t_scale']}"
                   if spec.get("t_tile") else "")
                + (" direction=encode(downscale)"
                   if spec.get("downscale") else "")
                + " (kept on GPU instead of host offload)"
            )

        # Op-level tiling - wires per-op_uid interceptors on the component's
        # GraphExecutor so upsample→conv fusion pairs stream band-by-band
        # without materializing the OOM intermediate. Plan emitted by Prism
        # when single-op overflow is detected (e.g. Sana 4Kpx VAE).
        op_tiling_plans = getattr(self.plan, 'runtime_op_tiling', None) or {}
        if op_tiling_plans:
            from neurobrix.triton.core.module.tiling_engine import OpLevelTilingEngine
            for comp_name, op_plan in op_tiling_plans.items():
                if components is not None and comp_name not in components:
                    continue
                comp_executor = self.executors.get(comp_name)
                if comp_executor is None:
                    logger.debug(f"Op-level tiling skipped: no executor for '{comp_name}'")
                    continue
                graph_exec = getattr(comp_executor, 'graph_executor', None) or comp_executor
                if not hasattr(graph_exec, 'register_op_uid_interceptors'):
                    logger.warning(
                        f"Op-level tiling skipped for '{comp_name}': "
                        f"graph executor missing register_op_uid_interceptors"
                    )
                    continue
                engine = OpLevelTilingEngine.from_op_level_constraint(op_plan)
                if engine is None:
                    continue
                count = engine.register_into_graph_executor(graph_exec)
                logger.debug(
                    f"[OpLevelTiling] {comp_name}: registered {count} op_uid "
                    f"interceptors ({len(op_plan.fusion_pairs)} fusion pairs)"
                )

    @staticmethod
    def _standard_flow_cls(flow_type: str):
        """Return the Triton flow handler class for standard 5-arg flows, or None."""
        if flow_type == "forward_pass":
            from neurobrix.triton.flow.forward_pass import TritonForwardPassHandler
            return TritonForwardPassHandler
        if flow_type == "audio":
            from neurobrix.triton.flow.audio import TritonAudioEngine
            return TritonAudioEngine
        if flow_type == "rnnt":
            from neurobrix.triton.flow.rnnt import TritonRNNTEngine
            return TritonRNNTEngine
        if flow_type == "encoder_decoder":
            from neurobrix.triton.flow.encoder_decoder import TritonEncoderDecoderEngine
            return TritonEncoderDecoderEngine
        if flow_type == "audio_llm":
            from neurobrix.triton.flow.audio_llm import TritonAudioLLMEngine
            return TritonAudioLLMEngine
        if flow_type == "vlm":
            from neurobrix.triton.flow.vlm import TritonVLMEngine
            return TritonVLMEngine
        if flow_type == "dual_ar":
            from neurobrix.triton.flow.dual_ar import TritonDualAREngine
            return TritonDualAREngine
        if flow_type == "tts_llm":
            from neurobrix.triton.flow.tts_llm import TritonTTSLLMEngine
            return TritonTTSLLMEngine
        if flow_type == "next_token_diffusion":
            from neurobrix.triton.flow.next_token_diffusion import TritonNextTokenDiffusionEngine
            return TritonNextTokenDiffusionEngine
        return None

    def _create_flow_handler(self, flow_type: str, ctx: FlowContext):
        """Create appropriate flow handler based on flow type."""
        assert self._output_extractor is not None, "output_extractor must be initialized"
        assert self._input_resolver is not None, "input_resolver must be initialized"
        assert self._input_synthesizer is not None, "input_synthesizer must be initialized"

        if flow_type == "iterative_process":
            # Triton mode: use TritonCFGEngine (zero torch dependency)
            from neurobrix.triton.cfg.engine import TritonCFGEngine
            from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
            from neurobrix.triton.guidance_conditioning import prepare_guidance_conditioning
            cfg_engine = TritonCFGEngine.from_topology(
                ctx=ctx,
                execute_component_fn=self._execute_component,
                extract_primary_output_fn=self._output_extractor.extract_primary_output,
            )
            prepare_guidance_conditioning(ctx, cfg_engine.guidance_scale)
            return TritonIterativeProcessHandler(
                ctx=ctx,
                execute_component_fn=self._execute_component,
                extract_primary_output_fn=self._output_extractor.extract_primary_output,
                cfg_engine=cfg_engine,
                output_extractor=self._output_extractor,
                unload_weights_fn=self._unload_component_weights,
            )
        if flow_type == "static_graph":
            from neurobrix.triton.flow.static_graph import TritonStaticGraphHandler
            return TritonStaticGraphHandler(ctx=ctx, execute_component_fn=self._execute_component, unload_weights_fn=self._unload_component_weights)
        if flow_type == "autoregressive_generation":
            from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
            return TritonAutoregressiveHandler(
                ctx=ctx, execute_component_fn=self._execute_component,
                ensure_weights_fn=self._ensure_weights_loaded, unload_weights_fn=self._unload_component_weights,
                input_resolver=self._input_resolver, input_synthesizer=self._input_synthesizer,
                output_extractor=self._output_extractor,
            )
        flow_cls = self._standard_flow_cls(flow_type)
        if flow_cls is not None:
            return flow_cls(
                ctx=ctx, execute_component_fn=self._execute_component,
                resolve_inputs_fn=self._input_resolver.resolve_component_inputs,
                ensure_weights_fn=self._ensure_weights_loaded, unload_weights_fn=self._unload_component_weights,
            )
        raise RuntimeError(
            f"ZERO FALLBACK: Unsupported flow type '{flow_type}'.\n"
            f"Supported: iterative_process, static_graph, forward_pass, "
            f"autoregressive_generation, audio, rnnt, encoder_decoder, audio_llm, "
            f"dual_ar, tts_llm, next_token_diffusion"
        )

    # ========== SETUP METHODS ==========

    def _setup_modules(self) -> None:
        """Instantiate auxiliary modules from pkg.modules."""
        for mod_name, mod_data in self.pkg.modules.items():
            mod_type = mod_data.get("type")
            config = mod_data.get("config", {})

            if mod_type == "scheduler":
                # The pipeline's sigma schedule and the length its dynamic shift reads are the scheduler's own
                # keys (contract 2.4 `sigma_schedule`, `dynamic_shift_length`), in the config this factory reads.
                # The Triton branch's own zero-torch scheduler (the PyTorch branch's executor builds the torch one).
                from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
                self.modules[mod_name] = TritonSchedulerFactory.create(
                    config, f"{self.pkg.manifest.get('model_name') or ''} modules/{mod_name}/{mod_name}_config.json")
            elif mod_type == "tokenizer":
                self._setup_tokenizer(mod_name, mod_data)
            else:
                self.modules[mod_name] = config

    def _setup_tokenizer(self, mod_name: str, mod_data: Dict) -> None:
        """The tokenizer module: its runner and every fact from modules/<tok>/tokenizer_config.json alone
        (container contract 2.3); no length is taken from a graph shape or another file."""
        module_path = mod_data.get("path", f"modules/{mod_name}").rstrip("/")
        self.modules[mod_name] = self._load_tokenizer(module_path)

    def _setup_executors(self) -> None:
        """Instantiate Neural Executors via Factory."""
        topology_components = self.pkg.topology.get("components", {})

        # Non-neural component types that never need executors
        NON_NEURAL_TYPES = {"module", "scheduler"}

        for comp_name, comp_info in topology_components.items():
            comp_type = comp_info.get("type", "")
            if comp_type in NON_NEURAL_TYPES:
                continue

            if comp_name in self.modules:
                continue

            self.executors[comp_name] = self._build_executor(comp_name)

    def _build_executor(self, comp_name: str):
        """The executor of `comp_name` under the plan's allocation (setup, and a re-plan that moves it)."""
        allocation = self._get_allocation(comp_name)
        if allocation is None:
            raise RuntimeError(
                f"ZERO FALLBACK: No allocation for component '{comp_name}'.\n"
                f"Prism plan must provide allocation for all neural components."
            )

        dag = self._load_graph(comp_name)
        # what the tiling auto-detect reads of the graph (its inputs and outputs), kept before the graph is
        # handed over and fused, so the graph is not parsed again for it (`TilingEngine.from_graph`)
        io_ids = list(dag.get("input_tensor_ids", [])) + list(dag.get("output_tensor_ids", []))
        self._graph_io[comp_name] = {
            "input_tensor_ids": list(dag.get("input_tensor_ids", [])),
            "output_tensor_ids": list(dag.get("output_tensor_ids", [])),
            "tensors": {str(t): copy.deepcopy(dag["tensors"][str(t)])
                        for t in io_ids if str(t) in (dag.get("tensors") or {})}}
        from neurobrix.core.runtime.lm_facts import declared_component_moe
        executor = ExecutorFactory.create(
            component=comp_name, allocation=allocation, nbx_path=self._nbx_path_str, dag=dag, mode=self.mode,
            declared_moe=declared_component_moe(getattr(self.pkg, "topology", None), getattr(self.pkg, "defaults", None), comp_name))
        # Warm-serving contract: propagate persistent mode to the
        # GraphExecutor so its cleanup() keeps weights in VRAM between
        # requests. The serving engine sets _persistent_mode BEFORE
        # setup() precisely so this creation site can forward it -
        # without the forward, GraphExecutor._persistent stays False,
        # end-of-generation cleanup silently UNLOADS the full weight
        # set, and the next request re-loads it mid-flight (57 GB churn
        # on Qwen3-30B block_scatter: stale ptr-table fingerprints +
        # concurrent deferred-free drains → layout-dependent illegal
        # access at the first cross-device fused-MoE; D9 layer 2).
        executor._persistent = self._persistent_mode
        executor.quantize_weights = self.quantize_weights
        executor.drop_original_weights = self.drop_original_weights
        return executor

    def _get_allocation(self, comp_name: str) -> Optional[Any]:
        """Get allocation from Prism plan."""
        if hasattr(self.plan, 'get_allocation'):
            return self.plan.get_allocation(comp_name)
        elif hasattr(self.plan, 'components'):
            return self.plan.components.get(comp_name)
        return None

    @staticmethod
    def _allocation_entry(alloc) -> Dict[str, Any]:
        if hasattr(alloc, 'device'):
            return {
                'device': str(alloc.device),
                'shard_map': getattr(alloc, 'shard_map', {}),
                'dtype': getattr(alloc, 'dtype', None),
                'strategy': getattr(alloc, 'strategy', 'single_gpu'),
                'resident_weight_mb': float(getattr(alloc, 'resident_weight_mb', 0.0)),
                'expert_cache_mb': float(getattr(alloc, 'expert_cache_mb', 0.0)),
                'expert_files': bool(getattr(alloc, 'expert_files', False)),
                'expert_host_pinned_mb': getattr(alloc, 'expert_host_pinned_mb', None),
                'expert_host_homes': getattr(alloc, 'expert_host_homes', None),
                'expert_frequency': getattr(alloc, 'expert_frequency', None),
                'expert_cards': {k: dict(v) for k, v in (getattr(alloc, 'expert_cards', None) or {}).items()},
            }
        is_pair = isinstance(alloc, tuple) and len(alloc) >= 2
        return {
            'device': alloc[0] if is_pair else str(alloc),
            'shard_map': alloc[1] if is_pair else {},
            'dtype': (alloc[2] if len(alloc) > 2 else None) if is_pair else None,
            'strategy': (alloc[3] if len(alloc) > 3 else 'single_gpu') if is_pair else 'single_gpu',
            'resident_weight_mb': 0.0, 'expert_cache_mb': 0.0, 'expert_files': False,
            'expert_host_pinned_mb': None, 'expert_host_homes': None, 'expert_frequency': None, 'expert_cards': {},
        }

    def _init_strategy(self) -> None:
        """Initialize execution strategy from Prism's allocation decision."""
        allocations = {}
        for comp_name in self.executors:
            alloc = self._get_allocation(comp_name)
            if alloc is not None:
                allocations[comp_name] = self._allocation_entry(alloc)

        for _n, _a in allocations.items():     # what each component executes under, as the strategy will read it
            logger.debug(f"[Strategy] {_n}: {_a['strategy']} on {_a['device']}"
                         + (f", experts held on {sorted(_a['expert_cards'])}" if _a['expert_cards'] else "")
                         + (f", expert cache {_a['expert_cache_mb']:.0f} MB" if _a['expert_cache_mb'] else ""))

        context = _branch_door.names("strategies", "", "StrategyContext")[0](       # the branch's own strategies
            strategy_name=self._strategy_name,
            allocations=allocations,
            component_executors=self.executors,
            variable_resolver=self.variable_resolver,
            topology=self.pkg.topology,
            runtime_package=self.pkg,
            loading_mode=getattr(self.plan, 'loading_mode', 'lazy'),
            transient_components=frozenset(getattr(self.plan, "transient_components", None) or ()),
            layer_segments=dict(getattr(self.plan, "layer_stream_plan", None) or {}),
            layer_graphs=dict(getattr(self.plan, "layer_stream_graph", None) or {}),
            layer_moe=dict(getattr(self.plan, "layer_stream_moe", None) or {}),
            layer_chunks=dict(getattr(self.plan, "layer_stream_chunks", None) or {}),
            layer_swapped=frozenset(getattr(self.plan, "layer_stream_swapped", None) or ()),
            layer_resident={k: frozenset(v) for k, v in
                            (getattr(self.plan, "layer_stream_resident", None) or {}).items()},
            layer_host_held=dict(getattr(self.plan, "layer_stream_host_held", None) or {}),
            cpu_ram_mb=int(getattr(self.plan, "cpu_ram_mb", 0) or 0), keep_host_tier=self.keep_host_tier,
            disk_stream_tensors=dict(getattr(self.plan, "disk_stream_tensors", None) or {}),
            kv_quant=self.kv_quant, chunked_prefill_tokens=int(self.chunked_prefill_tokens or 0),
            mode=self.mode,
            residency_plan=getattr(self.plan, "residency_plan", None),
        )

        self.strategy = _branch_door.names("strategies", "", "get_strategy")[0](self._strategy_name, context)
        logger.debug(f"Strategy: {self._strategy_name}")

    # ========== COMPONENT EXECUTION ==========

    def _execute_component(
        self,
        comp_name: str,
        phase: str = "default",
        loop_timestep: Optional[nbxtensor.Tensor] = None,
        still: Optional[Callable[[], bool]] = None,
    ) -> Optional[Any]:
        """Execute a single component, the one component boundary of both engines' flows: a device out-of-memory there,
        the recovery armed (`self.replan`), re-plans once and calls it again from this frame, finished outputs kept.
        `still`: the caller's test that the adopted plan still runs the call as the caller staged it (a guidance
        engine's batch of both branches); False after a re-plan, the call is not retried here: `replan.Restaged` is
        raised and the caller stages it again."""
        while True:
            try:
                output = self._execute_component_call(comp_name, phase, loop_timestep)
                break
            except Exception as exc:
                if self.replan is None or not self.replan.is_device_oom(exc):
                    raise
                failure = (str(exc).splitlines() or [type(exc).__name__])[0]
                demand_mb, tried_mb, cap_mb = self._observed_oom_figures_mb(comp_name, exc)
                outside_mb = _outside_mb(exc)
                # with the user's consent to a slow plan the run descends again, below every plan that failed it: the
                # ladder is finite (each re-plan declines one more strategy), its end the CPU
                if comp_name in self._replanned and not self._slow_consented():
                    raise RuntimeError(
                        f"{comp_name} ran out of device memory again after its one re-plan in this run ({failure}): "
                        f"the plan Prism gives it now needs more device memory than is free; a component is "
                        f"re-planned once, never in a loop{DESCENT_NEEDS_CONSENT}") from exc
            # out of the except block: the failed call's frames and their tensors are gone before anything is released
            self.release_host_tiers()      # the plan's host-held pieces: the re-plan reads the RAM free without them
            self._last_oom_extra = (comp_name, tried_mb, cap_mb, outside_mb)
            self._replan_after_oom(comp_name, failure, demand_mb)
            if still is not None and not still():
                from neurobrix.core.runtime.replan import Restaged
                raise Restaged(f"{comp_name}: the adopted plan runs this call as its caller stages it again")
        self._completed.add(comp_name)
        return output

    def _observed_oom_figures_mb(self, comp_name: str, exc: BaseException) -> tuple:
        """(demand_mb, tried_mb, cap_mb) at a device out-of-memory, or (None, None, None)."""
        oom = first_in_chain(exc, lambda e: getattr(e, "live", None) is not None
                             and getattr(e, "requested", None) is not None)
        if oom is None:
            return None, None, None
        demand_mb = self._observed_demand_mb(comp_name, exc)
        tried_mb = max(0, int(oom.requested)) / (1024 * 1024)
        cap = getattr(oom, "driver_total", None) or getattr(oom, "capacity", None) or getattr(oom, "total", None)
        cap_mb = (int(cap) / (1024 * 1024)) if cap else None
        return demand_mb, tried_mb, cap_mb

    def _observed_demand_mb(self, comp_name: str, exc: BaseException) -> Optional[float]:
        """What `comp_name` was seen to need where it ran out of device memory: the bytes live on the card and the ask
        that failed (the allocator's out-of-memory facts), less the weights the other components loaded on that card
        hold now. Read at the failure, never from a baseline taken at the component's load: a warm daemon reuses an
        early-loaded component after later ones loaded beside it, and their weights are not its demand; nor is the KV
        cache another component keeps on that card, its weights loaded or not (`_kv_on_card`: its pools as allocated;
        R30 mirror of the compiled engine's `_kv_tensors`). None where the error states no figures."""
        oom = first_in_chain(exc, lambda e: getattr(e, "live", None) is not None
                             and getattr(e, "requested", None) is not None)
        if oom is None:
            return None
        from nbxtensor import memory as nbx_memory
        card = getattr(oom, "device_idx", None)
        beside = [getattr(e, "_weights", None) or {} for c, e in self.executors.items()
                  if c != comp_name and getattr(e, "_weights_loaded", False)
                  and (card is None or (getattr(e, "_held_window", None) or (None,))[0] == card)]
        beside += [_kv_on_card(e, card) for c, e in self.executors.items() if c != comp_name]   # outlives its weights
        return max(0, int(oom.live) + int(oom.requested) - int(nbx_memory.weight_bytes(*beside))) / (1024 * 1024)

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

    def _replanned_plan(self, comp_name: str, said: str, held: dict, again: bool = False):
        """Prism's plan for the run after `comp_name`'s device out-of-memory, or the run's named refusal: Prism refuses,
        gives the same plan for the components left, or moves a component that holds state between its calls. Prism is
        asked with what each component that ran out of device memory in this run was seen to need there
        (`solve(observed=)`): the estimate the card refuted is never derived again, so the plan given is priced at least
        at the failure's own figures. With the
        user's consent to a slow plan the same plan is not the end, nor is a component's out-of-memory `again` after its
        re-plan: Prism is asked below every strategy that failed in this run (`solve(declined=...)`) - one more each
        time, so the descent is finite - down to CPU offload, then the CPU. The plan given passes the slow-plan consent
        (`Replan.consent`). Returns (the plan, the components whose placement it changes)."""
        from neurobrix.core.runtime.replan import lengths_covered, signature
        plan_cfg_split = bool(getattr(self.plan, "cfg_split_components", None))
        self._oom_strategies.add(self.plan.strategy)
        if plan_cfg_split:
            self._oom_strategies.add(f"{self.plan.strategy}:cfg_split")
        left = [c for c in self.executors if c == comp_name or c not in self._completed]
        observed = {**({"observed": dict(self._oom_observed)} if self._oom_observed else {}), **lengths_covered(self.plan),
                    **({"live_before": live} if (live := self.__dict__.get("_live_left")) else {})}

        def asked(**below):
            try:
                plan = self.replan.solve(**observed, **below)
            except RuntimeError as refusal:
                where = (f"below {', '.join(sorted(self._oom_strategies))} (out of device memory in this run)"
                         if below else "with it")
                raise RuntimeError(f"{said}; re-planned {where}, Prism refuses:\n{refusal}") from refusal
            moved = [c for c in self.executors if signature(self.plan, c) != signature(plan, c)]
            same = (comp_name not in moved) if self.plan.strategy == "lazy_sequential" else (not any(c in moved for c in left))
            return plan, moved, same

        below = dict(declined=tuple(sorted(self._oom_strategies)))
        new_plan, changed, same = asked(**(below if again else {}))
        if same and not again and self._slow_consented():
            new_plan, changed, same = asked(**below)
        if same:
            raise RuntimeError(
                f"{said}; re-planned with it, Prism gives the same plan ({new_plan.strategy}) for the components left "
                f"({', '.join(left)}): nothing else to try in this run - that plan needs more device memory than is free"
                + ("" if self._slow_consented() else DESCENT_NEEDS_CONSENT))
        if any(c in held for c in changed):
            raise RuntimeError(f"{said}; re-planned with it, Prism moves {', '.join(c for c in changed if c in held)}, "
                               f"which holds state between its calls: not rebuilt mid-run - the next run plans with it")
        coarse = not_finer(getattr(self, "strategy", None), self.plan, new_plan, comp_name)
        if coarse is not None:
            raise RuntimeError(f"{said}; re-planned with it, Prism runs {coarse}: that asks the card again for what it "
                               f"refused")
        if self.replan.consent is not None:
            self.replan.consent(new_plan)       # a slower plan runs only with the user's consent, as a planned one does
        return new_plan, changed

    def _observed_activation_mb(self, comp_name: str, demand_mb: float) -> tuple:
        """Activation+KV floor (MB) implied by `demand_mb` after subtracting `comp_name`'s own weights on the card
        and its overhead. Returns `(activation_mb, is_streamed)`."""
        alloc = (getattr(self.plan, "components", None) or {}).get(comp_name)
        mem = (getattr(self.plan, "component_memory", None) or {}).get(comp_name)
        overhead_mb = float(getattr(mem, "overhead_bytes", 0) or 0) / (1024 * 1024)
        strat = getattr(alloc, "strategy", None)
        if strat in ("zero3", "expert_store"):
            ratchet = ((getattr(self.strategy, "_ratchet", None) or {}).get(comp_name)
                       if getattr(self, "strategy", None) is not None else None)
            if isinstance(ratchet, dict) and "resident_bytes" in ratchet:
                on_card_mb = (int(ratchet["resident_bytes"]) + int(ratchet.get("window_bytes", 0))) / (1024 * 1024)
            else:
                on_card_mb = (float(getattr(alloc, "resident_weight_mb", 0.0) or 0.0)
                              + float(getattr(alloc, "expert_cache_mb", 0.0) or 0.0))
            return max(0.0, float(demand_mb) - on_card_mb - overhead_mb), True
        piece = failed_piece(getattr(self, "strategy", None), comp_name)    # in pieces: only these weights were on the card
        weight_mb = piece["weight_bytes"] / (1024 * 1024) if piece else float(getattr(mem, "weight_mb", 0.0) or 0.0)
        return max(0.0, float(demand_mb) - weight_mb - overhead_mb), piece is not None

    def _live_on_the_cards(self) -> Dict[str, float]:
        """{device: MB} this run's tensors still hold on each card its components run on, once every component is
        released: the finished components' outputs, which the run keeps and the new plan runs beside."""
        from nbxtensor import memory as nbx_memory
        cards = {str(getattr(e, "device", "")) for e in self.executors.values()}
        live = {d: (nbx_memory.bytes_in_use(int(d.split(":")[1])) - nbx_memory.pool_cached_bytes(int(d.split(":")[1])))
                / (1024 * 1024) for d in sorted(cards) if ":" in d}
        return {d: mb for d, mb in live.items() if mb > 0.0}

    def _release_for_a_new_plan(self) -> bool:
        """Every component released and the cache returned, so that Prism reads a card this process no longer holds.
        Returns the persistence in force before, which a refused plan gives back (`hold_components`)."""
        was_warm = self._persistent_mode
        # a warm daemon's components keep their weights through an unload (`_unload_component_weights`): released cold
        self.hold_components(False)
        stream_rt = self.__dict__.get("_stream_runtime")
        if isinstance(stream_rt, dict):
            stream_rt.clear()
        for name, ex in list(self.executors.items()):
            self._unload_component_weights(name)
            getattr(ex, "release_invariant_state", lambda: None)()
        _release_kept_kv_caches_of(self)
        gc.collect()
        _release_device_memory(self.mode, self._get_primary_device(), component_released=True)
        self._live_left = self._live_on_the_cards()
        return was_warm

    def _take_plan(self, new_plan, changed: list, persistent: bool) -> None:
        """`new_plan` becomes the plan this executor runs: `changed` (the components it executes otherwise) rebuilt, the
        strategy, the flow and the op tiling read from it. `persistent` is applied before any executor is rebuilt
        (`_build_executor` copies it): a plan priced phase by phase is served cold, its components never held together."""
        from neurobrix.core.workspace import adopt_load_ceiling
        self.plan, self._strategy_name = new_plan, new_plan.strategy
        adopt_load_ceiling(self.plan)          # the loads again under the new plan read at its ceiling
        self.hold_components(persistent)
        for c in changed:
            self.executors[c] = self._build_executor(c)
            if (getattr(self, "_active_user_lora", None) or {}).get(c):
                _ne = self.executors[c]
                _ne.user_lora_on_load = lambda _c=c, _e=_ne: self._apply_user_lora_to_component(_c, _e)
            self.__dict__.get("_stream_runtime", {}).pop(c, None)      # its stream pieces borrowed the old executor
        self._init_strategy()
        if self._input_synthesizer is None:    # before the first request: _init_helpers will read self.plan
            return
        if self._flow_ctx is not None:
            self._flow_ctx.plan, self._flow_ctx.strategy = self.plan, self.strategy
        self._input_synthesizer.plan = self.plan
        self._apply_plan_tiling(components=set(changed))

    def adopt_component_plan(self, new_plan, comp_name: str) -> None:
        persist = self.replan.persistent(new_plan) if (self.replan and self.replan.persistent is not None) else self._persistent_mode
        self._take_plan(new_plan, [comp_name], persist)

    def refresh_component_tiling(self, comp_name: str) -> None:
        self._apply_plan_tiling(components={comp_name})

    def reload_component_contract(self, comp_name: str) -> None:
        from neurobrix.core.runtime.replan import reload_component_contract as _reload
        from neurobrix.triton.core.optim.passes.normalize import normalize_for_container
        from neurobrix.triton import replay as _triton_replay
        _reload(self, comp_name, normalize_for_container, _triton_replay.retire_component_size_cache)

    def cover_the_length_made(self, comp_name: str) -> None:
        from neurobrix.triton.prism.flow_bindings import bind_from_shapes
        _cover(self, comp_name, self._connections_index[comp_name], bind_from_shapes, self._persistent_mode)

    def replan_between_requests(self, solve, persistent) -> list:
        """The plan `solve()` gives, taken before a request's first step (a serving daemon whose request is of another
        size than its plan's, `serving/request_plan`): every component released first, so the plan is priced on the card
        as the request will find it. A refusal leaves the plan and the persistence as they were; the weights load again
        at the next request. `persistent`: the daemon's warm or cold decision for a plan. Returns the components the plan
        executes otherwise."""
        from neurobrix.core.runtime.replan import signature
        was_warm = self._release_for_a_new_plan()
        try:
            new_plan = solve()
        except BaseException:
            self.hold_components(was_warm)
            raise
        changed = [c for c in self.executors if signature(self.plan, c) != signature(new_plan, c)]
        from neurobrix.triton import replay as _triton_replay
        for c in changed:
            _triton_replay.retire_component_size_cache(c)
        self._take_plan(new_plan, changed, persistent(new_plan))
        return changed

    def _replan_after_oom(self, comp_name: str, failure: str, demand_mb: Optional[float] = None) -> None:
        """Growth and the component's observed demand (`demand_mb`) recorded, every component unloaded and the cache
        released, Prism asked again; its plan applied where it changes a component left, else (or on Prism's refusal)
        the run's named refusal."""
        from neurobrix.core.runtime.replan import held_state
        from neurobrix.triton import replay as _triton_replay
        extra = self.__dict__.pop("_last_oom_extra", None)
        tried_mb, cap_mb = (extra[1], extra[2]) if (extra and extra[0] == comp_name) else (None, None)
        outside_mb = extra[3] if extra and extra[0] == comp_name and len(extra) > 3 else None
        in_cfg_split = comp_name in (getattr(self.plan, "cfg_split_components", None) or ())
        finer = False
        if demand_mb is not None:
            obs_act_mb, is_streamed = self._observed_activation_mb(comp_name, demand_mb)
            stretch, finer = failed_stretch(getattr(self, "strategy", None), self.plan, comp_name, in_cfg_split,
                                            obs_act_mb, self._oom_observed)
            record_runtime_observed(
                self._oom_observed, comp_name, obs_act_mb=obs_act_mb, demand_mb=demand_mb,
                is_streamed=is_streamed, in_cfg_split=in_cfg_split, tried_mb=tried_mb, cap_mb=cap_mb, **stretch)
            if self.replan.record_observed is not None and obs_act_mb > 0.0:
                self.replan.record_observed(comp_name, obs_act_mb, split=in_cfg_split, **stretch)
        _triton_replay.retire_component_size_cache(comp_name)
        # reached only with the user's consent (`_execute_component`); a stretch that failed for the first time in this run
        # is a new measure, asked at the same strategy: Prism cuts it finer, and a stretch fails once per slice at most
        again = comp_name in self._replanned
        self._replanned.add(comp_name)
        grown = self.replan.record_growth()
        said = (f"{comp_name} ran out of device memory ({failure}); the growth this run measured "
                + (f"({grown:.0f} MB) is recorded" if grown is not None else "is not measured on this engine and device")
                + (f", the component seen to need {demand_mb:.0f} MB there" if demand_mb is not None else "")
                + (f", {outside_mb:.0f} MB of the card held outside this run's tensors" if outside_mb else ""))
        held = {c: held_state(e, self.plan, c) for c, e in self.executors.items() if held_state(e, self.plan, c)}
        if comp_name in held:
            raise RuntimeError(f"{said}; {comp_name} holds state between its calls ({', '.join(held[comp_name])}), so "
                               f"its failed call cannot be run again in this run: the next run plans with the record")
        loaded = [c for c, e in self.executors.items() if getattr(e, "_weights_loaded", False) and c != comp_name]
        was_warm = self._release_for_a_new_plan()
        try:
            new_plan, changed = self._replanned_plan(comp_name, said, held, again=again and not finer)
        except RuntimeError:
            self.hold_components(was_warm)          # refused: the daemon keeps the decision it had
            raise
        old_strategy = self.plan.strategy
        # a daemon's warm or cold decision for the new plan (a run's persistence as it was)
        self._take_plan(new_plan, changed, self.replan.persistent(new_plan) if self.replan.persistent is not None else was_warm)
        for c in self._held_beside_after_replan(comp_name, loaded):
            self._ensure_weights_loaded(c)      # loaded again under the new plan (flows may run it directly)
        note = (f"[Prism] re-planned after a device out-of-memory: {said}; plan {old_strategy} -> {new_plan.strategy}, "
                f"re-placed {', '.join(changed)}; the flow re-enters at {comp_name}, the outputs of "
                f"{', '.join(sorted(self._completed - {comp_name})) or 'no finished component'} kept")
        logger.warning(note)                # a fact the user must know: shown whatever the level (nbxtensor.terminal)

    def _held_beside_after_replan(self, comp_name: str, loaded: list) -> list:
        """Which of `loaded` (what the flow had loaded when `comp_name` ran out of device memory) the new plan holds
        beside `comp_name` as it re-enters: all of them under a warm plan, or a flow that declares no phases (Prism
        prices them together, the SUM); under a cold plan, those of the phases that hold `comp_name` and those no phase
        names - the flow's phases Prism priced the plan by (`core/flow/base.py resident_together`, `_phase_peak`). A
        cold replacement reloaded the warm plan's whole set before the retry: a text encoder and a transformer held
        beside the VAE that plan budgets alone."""
        if self._persistent_mode:
            return list(loaded)
        from neurobrix.core.flow.base import resident_together
        engine = _branch_door.module("prism", "host_footprint").engine_of(self.mode)
        phases = resident_together(self.pkg.topology, engine, served=self.replan.persistent is not None)
        named = set().union(*phases) if phases else set()
        if comp_name not in named:
            return list(loaded)
        beside = set().union(*(ph for ph in phases if comp_name in ph))
        return [c for c in loaded if c in beside or c not in named]

    def _execute_component_call(self, comp_name: str, phase: str, loop_timestep) -> Optional[Any]:
        """One call of a single component. ZERO HARDCODE."""
        assert self._input_resolver is not None, "input_resolver must be initialized"
        assert self._input_synthesizer is not None, "input_synthesizer must be initialized"
        assert self._output_extractor is not None, "output_extractor must be initialized"

        if comp_name not in self.executors:
            raise RuntimeError(
                f"ZERO FALLBACK: Component '{comp_name}' not in executors.\n"
                f"Available: {list(self.executors.keys())}"
            )

        # Update loop state if timestep provided
        if loop_timestep is not None and self.variable_resolver:
            if hasattr(loop_timestep, 'unsqueeze') and loop_timestep.dim() == 0:
                loop_timestep = loop_timestep.unsqueeze(0)
            self.variable_resolver.loop_state[self._loop_id] = loop_timestep

        # Lazy load weights
        self._ensure_weights_loaded(comp_name)
        # Get component handler (DATA-DRIVEN component-specific behavior)
        executor = self.executors[comp_name]
        handler = getattr(executor, '_component_handler', None)

        # Resolve, synthesize, and transform inputs
        comp_inputs = self._input_resolver.resolve_component_inputs(comp_name)

        # Apply input transformations for post_loop phase
        if phase == "post_loop":
            # Step 1: Replace inputs with state variable (always needed for post_loop VAE)
            comp_inputs = self._replace_with_state_variable(comp_name, comp_inputs)

            # Step 2: Apply handler-specific transformations (e.g., scaling_factor)
            if handler is not None:
                comp_inputs = handler.transform_inputs(comp_inputs, phase)

        comp_inputs = self._input_synthesizer.remap_inputs_to_graph(comp_name, comp_inputs)
        comp_inputs = self._input_synthesizer.synthesize_missing_inputs(comp_name, comp_inputs)
        comp_inputs = self._input_synthesizer.apply_shape_transforms(comp_name, comp_inputs)

        # A component the flow feeds a stack of independent items that its vendor's reference runs in separate
        # passes (`ExecutionPlan.batch_split_components`, the container's declaration): run item group by item
        # group, at the batch every figure of the plan was priced at, and join the outputs on the batch axis.
        split = (getattr(self.plan, "batch_split_components", None) or {}).get(comp_name)
        if split:
            output = self._run_in_item_passes(comp_name, phase, executor, comp_inputs,
                                              int(split["fed"]), int(split["per_pass"]))
        else:
            output = self._run_component_once(comp_name, phase, executor, comp_inputs)
        # Store outputs
        self._output_extractor.store_component_outputs(comp_name, output)
        return output

    def _run_in_item_passes(self, comp_name: str, phase: str, executor, comp_inputs: Dict[str, Any],
                            fed: int, per_pass: int) -> Any:
        """`comp_name` run over its `fed` items `per_pass` at a time: every tensor input whose leading extent is
        `fed` is cut into item groups (the others are handed whole to each pass), each group runs the component's own
        cascade, and the outputs of leading extent `per_pass` are joined on the batch axis in order - in the run's
        tensor kind (torch or NBXTensor), as the temporal stream runner joins its chunks. An output no pass batches
        (a scalar, a table) is the first pass's. A call no input of which is the stack is one pass, its output as it is."""
        from neurobrix.core.module.temporal_stream_runner import empty_like_shape
        if fed <= 0 or per_pass <= 0 or fed % per_pass:
            raise ValueError(f"ZERO FALLBACK: {comp_name}: {per_pass} items per pass do not cover {fed} items")
        def leading(t):
            return int(t.shape[0]) if hasattr(t, "shape") and len(t.shape) > 0 else None
        if not any(leading(t) == fed for t in comp_inputs.values()):
            # not the stack: one item the flow hands alone (a reference image after the control pair), run once
            return self._run_component_once(comp_name, phase, executor, comp_inputs)
        joined: Dict[str, Any] = {}
        passes = fed // per_pass
        for k in range(passes):
            lo, hi = k * per_pass, (k + 1) * per_pass
            pass_inputs = {name: (t[lo:hi].contiguous() if leading(t) == fed else t) for name, t in comp_inputs.items()}
            out = self._run_component_once(comp_name, phase, executor, pass_inputs)
            del pass_inputs
            items = out if isinstance(out, dict) else {None: out}
            for key, y in items.items():
                if leading(y) == per_pass:
                    if key not in joined:
                        joined[key] = empty_like_shape(y, [fed, *y.shape[1:]])
                    joined[key][lo:hi] = y
                elif key not in joined:
                    joined[key] = y
            del out, items
        if None in joined:
            return joined[None]
        return joined

    def _run_component_once(self, comp_name: str, phase: str, executor, comp_inputs: Dict[str, Any]) -> Any:
        """One pass of `comp_name` on `comp_inputs`: the vendor's tiling, the temporal stream, the spatial tiling, the
        strategy's execution or the plain run - whichever the plan says. The cascade `_execute_component` ran inline
        until 2026-10-18; it runs here so a component split into item passes runs it once per pass."""
        output = None

        # VENDOR TILING: the cut the component's vendor's own reference makes (declared with its source), each
        # tile run whole or in its temporal stream.
        vendor_tiling = (getattr(self.plan, "component_tiling", None) or {}).get(comp_name)
        decl, cut = self._vendor_cut_of_run(comp_name, executor, comp_inputs,
                                            bool(vendor_tiling and vendor_tiling.get("vendor")))
        if cut:
            output = self._run_vendor_tiling(comp_name, phase, executor, comp_inputs, vendor_tiling, decl)

        # TEMPORAL STREAM: the plan runs this component in exact time chunks (Prism Strategy 3.4, or the
        # chunks its vendor's own reference runs in) through the two graphs the container builder derived from its clip graph.
        stream = (getattr(self.plan, "component_stream", None) or {}).get(comp_name)
        if output is None and stream is not None:
            output = self._run_temporal_stream(comp_name, executor, comp_inputs, stream)

        # UNIVERSAL TILING: Any component with a TilingEngine gets tiled
        # when its spatial input exceeds build size
        tiling = self._component_tiling.get(comp_name)
        if output is None and tiling is not None:
            spatial_input = self._find_spatial_input(comp_inputs)
            if spatial_input is not None and tiling.should_tile(spatial_input):
                spatial_key = next(k for k, v in comp_inputs.items() if v is spatial_input)
                H, W = int(spatial_input.shape[-2]), int(spatial_input.shape[-1])
                for k, v in comp_inputs.items():
                    if k == spatial_key:
                        continue
                    if _is_tensor(v) and len(v.shape) >= 3 and (int(v.shape[-2]), int(v.shape[-1])) == (H, W):
                        raise ValueError(
                            f"ZERO FALLBACK: spatial tiling cannot pass secondary spatial tensor "
                            f"{k!r} {tuple(v.shape)} matching tiled input {spatial_key!r} ({H}x{W}) whole"
                        )

                def execute_tile(tile):
                    tile_inputs = {**comp_inputs, spatial_key: tile}
                    result = self._execute_component_inputs(comp_name, phase, executor, tile_inputs)
                    if isinstance(result, dict):
                        result = next(iter(result.values()))
                    return result

                output = tiling.tiled_execute(spatial_input, execute_tile)

        # Standard execution if tiling didn't happen
        if output is None:
            output = self._execute_component_inputs(comp_name, phase, executor, comp_inputs)

        # What the vendor runs once after the component, whether it tiled it or not.
        if decl is not None and decl["tail_component"] is not None:
            whole = output[self._sole_output_key(comp_name)] if isinstance(output, dict) else output
            return self._run_the_tail(decl["tail_component"], phase, whole)
        return output

    def _execute_component_inputs(
        self, comp_name: str, phase: str, executor, comp_inputs: Dict[str, Any]
    ) -> Any:
        """Route component execution through the active managed strategy when required."""
        if self._is_tp_component(comp_name):
            assert self.strategy is not None, "strategy must be initialized for TP components"
            return self.strategy.execute_component(comp_name, phase, comp_inputs)
        if self._component_manages_own_residency(comp_name) and self.strategy is not None:
            # Zero3 components: delegate to strategy for pinned memory + GPU transfer
            return self.strategy.execute_component(comp_name, phase, comp_inputs)
        if self._is_hybrid_strategy() and self.strategy is not None:
            # Hybrid placement strategies (lazy_sequential with mixed
            # CPU/GPU, cpu_execution, any strategy where different
            # components live on different devices) MUST go through
            # `strategy.execute_component` so the strategy can transfer
            # inputs to the destination component's device. Otherwise
            # inputs produced on cuda:0 by one component would arrive
            # on the consumer's CPU dispatcher unchanged and either hang
            # or raise a device-mismatch error.
            # P-RUNTIME-HYBRID-DEVICE-DISPATCH 2026-05-12.
            return self.strategy.execute_component(comp_name, phase, comp_inputs)
        return executor.run(comp_inputs)

    def _is_tp_component(self, comp_name: str) -> bool:
        """Check if component uses Tensor Parallel allocation."""
        if hasattr(self.plan, 'components'):
            alloc = self.plan.components.get(comp_name)
            if alloc:
                device = getattr(alloc, 'device', '')
                return device.startswith('tp:')

        if hasattr(self.plan, 'allocations'):
            for alloc in self.plan.allocations:
                if alloc.name == comp_name:
                    device = getattr(alloc, 'device', '')
                    return device.startswith('tp:')

        return False

    def _component_manages_own_residency(self, comp_name: str) -> bool:
        """Does the strategy responsible for this component manage where its
        own weights live?

        This used to be `_is_zero3_component`, and it asked a NAME. A name
        cannot be extended: the second strategy to manage its own residency -
        layer streaming, which holds one segment at a time - had no way to say
        so, and the runtime would have loaded its whole component while the
        plan promised one segment. That is the same shape of defect as a
        vendor prefix hard-coded into a device test.

        So the question is put to the strategy. Plan-level: the live strategy
        object declares it. Per-component: the allocation names a
        sub-strategy - `lazy_sequential` mapping one component to `zero3` -
        and the name is a KEY into the registry, never a test; what is read is
        that class's own declaration.

        Byte-identical for zero3, which is the whole point of the change being
        safe: `Zero3Strategy.manages_weight_residency` is True and nothing
        else declared it before layer streaming did, so every component that
        answered True before answers True now, and no other answers change.
        """
        strategy = getattr(self, "strategy", None)
        if strategy is not None and getattr(
                strategy, "manages_weight_residency", False):
            return True
        if hasattr(self.plan, 'components'):
            alloc = self.plan.components.get(comp_name)
            if alloc:
                sub = getattr(alloc, 'strategy', '') or ''
                if sub:
                    return _branch_door.names("strategies", "", "strategy_manages_weight_residency")[0](sub)
        return False

    def _is_hybrid_strategy(self) -> bool:
        """Check whether the active strategy needs per-component device
        transfer of inputs (lazy_sequential with hybrid CPU+GPU
        placement, cpu_execution, etc.). Strategies where every
        component lives on the same device (single_gpu, component
        placement on a single GPU class, ...) do not need this - the
        producer's output is already on the consumer's device.

        Heuristic: a strategy is "hybrid" if it can route different
        components to devices with different families (`cpu` vs
        `cuda:*`). `lazy_sequential` is the canonical case after
        `_place_component` Strategy 4 (CPU fallback) lands. Also
        triggers for `cpu_execution` so its `prepare_inputs` runs
        consistently - host-resident producer outputs are still
        tensors that need explicit `.to('cpu')` if they
        crossed a graph executor boundary.

        P-RUNTIME-HYBRID-DEVICE-DISPATCH 2026-05-12.
        """
        if self._strategy_name in ("lazy_sequential", "cpu_execution"):
            return True
        # Generic detection: if allocations route any component to "cpu"
        # AND any other to "cuda:*" / "hip:*" / "xpu:*", we're hybrid.
        if hasattr(self.plan, 'components'):
            seen_cpu = False
            seen_gpu = False
            for alloc in self.plan.components.values():
                dev = getattr(alloc, 'device', '')
                if dev == 'cpu' or dev.startswith('cpu'):
                    seen_cpu = True
                elif _branch_door.module("prism", "structure").names_accelerator(dev):
                    # Was ('cuda', 'hip', 'xpu') - omitting mps, so on Apple
                    # seen_gpu never became true and a plan mixing cpu and GPU
                    # components was not detected as hybrid. The explicit
                    # transfers this gates were then skipped, which is the
                    # silent kind of wrong: a host-resident producer output
                    # crossing a graph-executor boundary with no `.to()`.
                    seen_gpu = True
            if seen_cpu and seen_gpu:
                return True
        return False

    # ========== TILING HELPERS ==========

    def _find_spatial_input(self, comp_inputs: Dict[str, Any]) -> Optional[Any]:
        """Find the first spatial tensor in component inputs for tiling.

        Accepts 4D images [B, C, H, W] and 5D video [B, C, T, H, W] - the
        TilingEngine tiles the trailing (H, W) pair for both. Returns either
        torch.Tensor or NBXTensor; both expose .dim() and are usable
        downstream by the tiling engine.
        """
        for value in comp_inputs.values():
            if _is_tensor(value) and value.dim() in (4, 5):
                return value
        return None

    # ========== WEIGHT MANAGEMENT ==========

    def _stream_pieces(self, comp_name: str, executor, park: bool):
        """(the component's stream declaration, its two chunk graphs' executors, their weights loaded). The pieces
        BORROW the component's loaded weights (one copy, the layer-streaming pieces' rule), on its device, in the run's
        engine; `park` puts the states a chunk leaves on the host. A container without the declaration is refused."""
        memo = self.__dict__.setdefault("_stream_runtime", {})
        if memo.get(comp_name, (None, None, park))[2] != park:
            memo.pop(comp_name)                 # the pieces were built for the other state placement
        if comp_name not in memo:
            _ts = _branch_door.names("prism", "", "temporal_stream")[0]
            LayerStreamingStrategy = _branch_door.names("strategies", "layer_streaming", "LayerStreamingStrategy")[0]
            from neurobrix.core.module.temporal_stream_runner import chunk_pieces
            decl = _ts.declared(ensure_extracted(Path(self._nbx_path_str)), comp_name)
            pieces = chunk_pieces(decl, park, lambda dag, handed: LayerStreamingStrategy._piece_executor(
                executor, dag, comp_name, executor, consumed_inputs=handed))
            memo[comp_name] = (decl, pieces, park)
        decl, pieces, _ = memo[comp_name]
        params = getattr(executor, "_weight_loading_params", None) or {}
        for p in pieces.values():
            p.load_weights(params.get("nbx_path", self._nbx_path_str), comp_name, params.get("shard_map"))
        strategy = getattr(self, "strategy", None)
        if strategy is not None:
            for kind, p in pieces.items():
                strategy.install_piece(comp_name, kind, p)
        return decl, pieces

    def _close_stream_pieces(self, comp_name: str, pieces: Dict[str, Any]) -> None:
        """The stream is over: the strategy lets each piece go, then the piece gives back the weights it borrowed."""
        strategy = getattr(self, "strategy", None)
        for kind, p in pieces.items():
            if strategy is not None:
                strategy.uninstall_piece(comp_name, kind)
            p.unload_weights()

    def _where_it_runs(self, comp_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """`inputs` on the device `comp_name` computes on. `strategy.execute_component` moves them for the component's
        own executor; a piece or a tile the runtime runs itself goes through here, under the same two conditions as
        `_execute_component_inputs`."""
        strategy = getattr(self, "strategy", None)
        if strategy is not None and (self._component_manages_own_residency(comp_name) or self._is_hybrid_strategy()):
            return strategy.prepare_inputs(comp_name, inputs)
        return inputs

    @contextmanager
    def open_stream(self, comp_name: str, lengths: Sequence[int]):
        """The component's stream (`core/module/temporal_stream_runner.Stream`), open for a flow that makes its input
        a chunk at a time: `lengths` are the input frames of the first chunk and of each later one. A length the
        declaration does not hold exact is refused before anything runs."""
        from neurobrix.core.module.temporal_stream_runner import Stream, pieces_runs, stream_input
        _ts = _branch_door.names("prism", "", "temporal_stream")[0]
        decl, pieces = self._stream_pieces(comp_name, self.executors[comp_name], park=False)
        try:
            _ts.refuse_broken(decl, list(lengths), comp_name)
            yield Stream(decl, *pieces_runs(pieces, stream_input(decl), partial(self._where_it_runs, comp_name)),
                         stream_input(decl), release=lambda kind: pieces[kind].release_run_tensors())
        finally:
            self._close_stream_pieces(comp_name, pieces)

    def _run_temporal_stream(self, comp_name: str, executor, comp_inputs: Dict[str, Any], spec: Dict[str, Any]):
        """The component's output, computed in the plan's temporal chunks (`core/module/temporal_stream_runner.py`)."""
        from neurobrix.core.module.temporal_stream_runner import pieces_runs, run_stream, streamed_input
        _ts = _branch_door.names("prism", "", "temporal_stream")[0]
        decl, pieces = self._stream_pieces(comp_name, executor, park=bool(spec.get("park_states")))
        try:
            input_name, x = streamed_input(decl, comp_name, comp_inputs)
            return run_stream(decl, _ts.own_schedule(decl, spec["schedule"], int(x.shape[2]), comp_name), x, input_name,
                              *pieces_runs(pieces, input_name, partial(self._where_it_runs, comp_name)),
                              release=lambda kind: (pieces[kind].release_run_tensors(),     # + its freed heaps
                                                    _release_device_memory(self.mode, getattr(executor, "device", None))))
        finally:
            self._close_stream_pieces(comp_name, pieces)

    def _vendor_cut_of_run(self, comp_name: str, executor, comp_inputs: Dict[str, Any], planned: bool):
        """(the component's vendor tiling declaration or None, whether its vendor tiles this run's input). A plan that
        says otherwise (`planned`) was made for another input: refused by name."""
        memo = self.__dict__.setdefault("_vendor_cuts", {})
        if comp_name not in memo:
            _ts = _branch_door.names("prism", "", "temporal_stream")[0]
            memo[comp_name] = _ts.load_vendor_tiling(ensure_extracted(Path(self._nbx_path_str)), comp_name)
        decl, cut, extents = memo[comp_name], False, None
        if decl is not None:
            name = sole_input_name(executor, comp_name)
            if set(comp_inputs) != {name}:
                raise RuntimeError(f"ZERO FALLBACK: '{comp_name}' tiles one input, {name!r}; the run gives "
                                   f"{sorted(comp_inputs)}")
            extents = [int(comp_inputs[name].shape[axis]) for axis in decl["in_axes"]]
            cut = vendor_cut.tiles(decl, extents)
        if cut != planned:
            raise RuntimeError(f"ZERO FALLBACK: the plan runs '{comp_name}' {'in' if planned else 'without'} its vendor's "
                               f"tiles and its vendor {'tiles' if cut else 'does not tile'} an input of {extents} on its "
                               f"tiled axes")
        return decl, cut

    def _run_vendor_tiling(self, comp_name: str, phase: str, executor, comp_inputs: Dict[str, Any],
                           spec: Dict[str, Any], decl: Dict[str, Any]):
        """The component's output through its vendor's own tiling (`core/module/vendor_tiling.py`): each tile run
        by the component's executor, or in the plan's temporal stream for that tile (CogVideoX's tiles in its
        frame batches)."""
        from neurobrix.triton.core.module.vendor_tiling import run_vendor_tiling
        input_name, out_key = sole_input_name(executor, comp_name), self._sole_output_key(comp_name)
        if spec.get("tile_stream"):
            stream_spec = dict(spec, schedule=list(spec["tile_stream"]), park_states=spec.get("tile_stream_park"))

            def run_tile(tile):
                return self._run_temporal_stream(comp_name, executor, {input_name: tile}, stream_spec)
        else:
            def run_tile(tile):
                return executor.run(self._where_it_runs(comp_name, {input_name: tile}))[out_key]
        return run_vendor_tiling(comp_inputs[input_name], decl, run_tile)

    def _sole_output_key(self, comp_name: str) -> str:
        """The key under which `comp_name`'s executor answers its one output; a graph of several is refused by name."""
        dag = self.executors[comp_name]._dag
        if len(dag["output_tensor_ids"]) != 1:
            raise RuntimeError(f"ZERO FALLBACK: a vendor's tiling reads one output of '{comp_name}' and its graph gives "
                               f"{dag['output_tensor_ids']}")
        tid = dag["output_tensor_ids"][0]
        return dag["tensors"][tid].get("output_name") or tid

    def _run_the_tail(self, tail: str, phase: str, whole):
        """The output of the component the vendor runs once on the whole output of another, its tiles joined when it is
        tiled: that component's own output."""
        if tail not in self.executors:
            raise RuntimeError(f"ZERO FALLBACK: a vendor runs '{tail}' on the whole output of a component and the run holds no such "
                               f"component (it holds {sorted(self.executors)})")
        self._ensure_weights_loaded(tail)
        executor = self.executors[tail]
        output = self._execute_component_inputs(tail, phase, executor, {sole_input_name(executor, tail): whole})
        self._unload_component_weights(tail)
        return output[self._sole_output_key(tail)] if isinstance(output, dict) else output

    def _ensure_weights_loaded(self, comp_name: str) -> None:
        """Lazily load weights for a component if not already loaded."""
        executor = self.executors.get(comp_name)
        if executor is None:
            raise RuntimeError(
                f"ZERO FALLBACK: asked to load weights for component "
                f"'{comp_name}', which has no executor. Known components: "
                f"{sorted(self.executors)}. Returning here used to let the "
                f"run continue without the component it just asked for.")

        if getattr(executor, '_weights_loaded', False):
            return
        # The load is time the run spent becoming ready: counted in its load
        # time, never in its time to first output (core/runtime/run_timings.py).
        with load_span():
            self._load_component_weights_now(comp_name, executor)
            bind_ties_across(self.pkg.topology, comp_name, self.executors, self._ensure_weights_loaded)
            self._apply_user_lora_to_component(comp_name, executor)

    def _load_component_weights_now(self, comp_name: str, executor) -> None:
        """The body of `_ensure_weights_loaded` once it is known the weights are absent."""
        params = getattr(executor, '_weight_loading_params', None)
        if params is None:
            raise RuntimeError(
                f"ZERO FALLBACK: '{comp_name}' has no weights loaded and its "
                f"executor ({type(executor).__name__}) carries no loading "
                f"params. Every executor built by RuntimeFactory gets them "
                f"(factory.py); one that has none was built off that path and "
                f"nobody will load its weights. Running it would compute with "
                f"whatever is in memory.")

        nbx_path = params["nbx_path"]
        component = params["component"]
        shard_map = params.get("shard_map", {})

        # A strategy that loads its OWN weights must be installed BEFORE the load, and the
        # whole-component load must then not happen at all. `install_for_executor` reads the
        # executor's `_dag` to cut its segments and needs no weights to do it.
        #
        # This is narrower than `manages_weight_residency`, which zero3 also declares: zero3
        # manages residency THROUGH `load_component_weights` (partitioning blocks onto pinned
        # host) and needs the load. layer_streaming loads per segment inside `segmented_run`,
        # so the whole-component load is fatal to it - measured on all four class-1 MoE
        # models, every one dying at `live_tracked=0MB` with a single 32 332 025 856-byte
        # request on a 16 151 MB card, before one LAYERDIAG line was printed.
        _manages = (self._component_manages_own_residency(comp_name)
                    and self.strategy is not None)
        _loads_own = _manages and getattr(self.strategy, "loads_own_weights", False)

        if _loads_own:
            install_fn = getattr(self.strategy, 'install_for_executor', None)
            # A strategy declaring `loads_own_weights` does not necessarily take over
            # EVERY component it manages. `layer_streaming` streams the components the
            # plan cut into segments and leaves the others whole beside them - and a
            # whole component still needs the runtime to load it.
            #
            # `install_for_executor` returns True when it took the component over.
            # Treating the declaration as the answer skipped lm_head's load and the run
            # died in it: `Failed at aten.mm::0 - None args at positions [1] of 2`, the
            # weight matrix that was never read. Measured 2026-09-22 on
            # DeepSeek-Coder-V2-Lite-Instruct, after the three streamed segments ran.
            took_over = bool(install_fn(comp_name, executor)) if install_fn else False
            if took_over:
                # The strategy now owns loading. The flag records "the runtime has done
                # what it must for this component", which is what it gates - re-entry -
                # and not a claim that bytes are resident.
                executor._weights_loaded = True
                return

        if shard_map:
            executor.load_weights(nbx_path, component, shard_map)
        else:
            executor.load_weights(nbx_path, component)

        executor._weights_loaded = True

        # Zero3 needs to install its per-executor hooks (pipeline callback
        # + post-run teardown) BEFORE any executor.run() call. Flow
        # handlers that bypass strategy.execute_component (autoregressive
        # LLM prefill) still funnel through here for weight loading, so
        # this is the natural install point. Other strategies ignore -
        # the method is zero3-specific by design.
        if _manages:
            install_fn = getattr(self.strategy, 'install_for_executor', None)
            if install_fn is not None:
                install_fn(comp_name, executor)
                import os as _os_d
                if _os_d.environ.get("NBX_ZERO3_DIAG") == "1":
                    logger.debug(f"[Z3DIAG] post-install({comp_name}) "
                                 f"exec_id={id(executor) & 0xffffff:06x} cb="
                                 f"{getattr(executor, '_persistent_pre_op_callback', None) is not None}")

    def _unload_component_weights(self, comp_name: str) -> None:
        """Unload weights for a component to free GPU memory."""
        executor = self.executors.get(comp_name)
        if executor is None:
            return

        if not getattr(executor, '_weights_loaded', False):
            return
        if getattr(executor, '_persistent', False):
            # a serving daemon's executor keeps its weights (`unload_weights` declines them): marking it unloaded made
            # the next request load a SECOND copy and free the first under the replay plans recorded on it - Janus
            # served: every request after an image's language-model "unload" failed "replay input-copy failed at slot
            # 0" (the freed [102400, 4096] weight), the one after it re-recorded, 2 in 3 failing (2026-11-13)
            return

        if hasattr(executor, 'unload_weights'):
            # Strategy uninstall FIRST - the lifecycle mirror of the
            # install in _ensure_weights_loaded. Zero3-class installs
            # (pin + block ratchet + prefetch hooks) track the exact
            # tensors being dropped; leaving the install armed makes
            # the NEXT load's install_for_executor a stale no-op and
            # the hot loop runs against replaced CPU weights (the
            # warm-daemon request-2 device-mismatch class on the
            # pinned qwen3vl row).
            if self.strategy is not None:
                _uninstall = getattr(self.strategy,
                                     'uninstall_for_executor', None)
                if _uninstall is not None:
                    _uninstall(comp_name, executor)
            executor.unload_weights()
            if getattr(self, "_lora_restores", None):
                self._lora_restores = [e for e in self._lora_restores if e[0] != comp_name]
            executor._weights_loaded = False
            # The per-op device classification derives from WEIGHT
            # placement and is cached one-shot ("static after
            # load_weights") - an unload invalidates that premise: the
            # next load's bind must recompute, or the sequence loses
            # its multi-device classification and the single-device hot
            # loop runs CPU weights without the zero3 callback (the
            # request-2 device-mismatch class - the callback is only
            # honored on the multi-device path).
            if hasattr(executor, '_devices_computed'):
                executor._devices_computed = False
            # ONE collect per released component (the reference GPU host 2026-11-04 08:14; never per segment, 4d1187f9): cycles still
            # holding device memory leave before the next component (mochi's VAE met 1-2 GB of them on Metal)
            _release_device_memory(self.mode, getattr(executor, "device", None), component_released=True)

    def release_kept_kv_caches(self) -> int:
        """Between requests (a serving daemon's unload, serving/engine.py, or `_release_for_a_new_plan`): the KV
        caches the component executors keep (`KV_MEMO`), decoder caches (`_decoder_kv_interceptor`), and recurrent
        states (`_decoder_recurrent_state`, `_recurrent_state`) that hold no serving session's conversation let go -
        the replay plans recorded against them retired (`private_cache.retire_predicate`, as a private cache's end
        does), the interceptors registered for them dropped from the executor (the next request registers its own) -
        so collection frees their pools. Returns the bytes their pools held. Not while a request runs: a compiled
        sequence of the live request holds its interceptors, and only the library's paged cache can give its pools
        back under it."""
        return _release_kept_kv_caches_of(self)


    def release_host_tiers(self) -> None:
        """Every component's streamed pieces held in host RAM given back (the strategy's `release_host_tier`): at a
        re-plan, before Prism reads the free host RAM and the strategy is replaced, and at a serving daemon's unload
        or stop. A strategy that holds none has nothing to give back."""
        release = getattr(self.strategy, "release_host_tier", None)
        if release is not None:
            for name in self.executors:
                release(name)

    # ========== UTILITY METHODS ==========

    def _get_primary_device(self) -> str:
        """Returns the primary device. ZERO FALLBACK."""
        if self.executors:
            first_exec = next(iter(self.executors.values()))
            if hasattr(first_exec, "device"):
                return str(first_exec.device)

        if hasattr(self.plan, 'primary_device'):
            return str(self.plan.primary_device)

        raise RuntimeError(
            "ZERO FALLBACK: Cannot determine primary device.\n"
            "No executors instantiated and execution_plan has no 'primary_device'."
        )

    def _load_graph(self, component_name: str) -> Dict[str, Any]:
        """Load graph.json for a component from cache."""
        cache_path = ensure_extracted(Path(self._nbx_path_str))
        graph_path = cache_path / "components" / component_name / "graph.json"

        if not graph_path.exists():
            raise RuntimeError(
                f"ZERO FALLBACK: graph.json not found for '{component_name}'.\n"
                f"Expected path: {graph_path}\n"
                f"Model graph invalid. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
            )

        with open(graph_path, encoding="utf-8") as f:
            dag = json.load(f)
        # The graph binds by the same names: every `param::`/`buffer::` id the parser can read is its
        # fixed point (a lifted literal, `constant_T_*`, carries no module path and is no name).
        refuse_non_canonical = _branch_door.module("neurotax").refuse_non_canonical
        refuse_non_canonical((t.split("::", 1)[1] for t in dag.get("tensors") or {}
                              if t.startswith(("param::", "buffer::"))),
                             container=cache_path.name, component=component_name,
                             what="graph tensor id", unknown_is_literal=True)
        plan = getattr(self, "_yarn_plan", None)
        if plan is not None and component_name == plan.component:
            from neurobrix.core.runtime.long_context import patch_yarn_dag
            dag = patch_yarn_dag(dag, plan, constants_dir=cache_path / "components" / component_name)
        return dag

    @property
    def yarn_plan(self):
        return getattr(self, "_yarn_plan", None)

    def set_yarn_plan(self, plan) -> bool:
        """Activate or change the YaRN long-context plan; rebuilds the target component if already loaded. The one it
        replaces leaves the card first, its weights and its KV caches (positions of the other table): a warm daemon's
        executor declines a plain unload, and the rebuilt one then loaded a second copy of the weights beside it."""
        prev = getattr(self, "_yarn_plan", None)
        if self.kv_tier is not None:
            self.kv_tier.set_rope_regime(plan)
        if prev == plan:
            return False
        prev_f = None if prev is None else prev.factor
        new_f = None if plan is None else plan.factor
        self._yarn_plan = plan
        comp = (plan or prev).component
        if comp in getattr(self, "executors", {}):
            from neurobrix.triton import replay as _triton_replay
            was_warm = self._release_for_a_new_plan()
            for cache in (getattr(self.executors[comp], KV_MEMO, None) or {}).values():
                session = cache.holder          # it names its cache until its next turn: an unallocated twin instead
                if session is not None:
                    session.bind(None, None, cache.clone_empty())
                    session.forget()
                cache.holder = None
            self.release_kept_kv_caches()
            _triton_replay.retire_component_size_cache(comp)
            self.hold_components(was_warm)
            self.executors[comp] = self._build_executor(comp)
            _release_device_memory(self.mode, self._get_primary_device(), component_released=True)
            logger.info(f"[LongContext] Rebuilt '{comp}' for YaRN rope_factor={new_f} (was {prev_f})")
        return True

    def _load_tokenizer(self, module_path: str):
        """Load tokenizer from extracted NBX cache."""
        from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path

        cache_path = ensure_extracted(Path(self._nbx_path_str))
        tokenizer_dir = cache_path / module_path

        if not tokenizer_dir.exists():
            raise RuntimeError(
                f"ZERO FALLBACK: Tokenizer directory not found.\n"
                f"Expected: {tokenizer_dir}\n"
                f"NBX path: {self._nbx_path_str}"
            )

        return load_tokenizer_from_path(tokenizer_dir, f"{self.pkg.manifest.get('model_name')} {module_path}")

    def _set_runtime_resolution_on_executors(self, merged_defaults: Dict[str, Any]) -> None:
        """Set runtime resolution on all executors for pos_embed scaling."""
        # Autoregressive models don't use resolution-dependent pos_embed
        flow_type = self.pkg.topology.get("flow", {}).get("type", "")
        if flow_type == "autoregressive_generation":
            return

        height = merged_defaults.get("height")
        width = merged_defaults.get("width")

        if height is None or width is None:
            return

        height, width = int(height), int(width)
        logger.debug(f"Setting runtime resolution {height}x{width} on all executors")

        for comp_name, executor in self.executors.items():
            if hasattr(executor, 'set_runtime_resolution'):
                executor.set_runtime_resolution(height, width)

    def _inject_dynamic_latent_dimensions(self, merged_defaults: Dict[str, Any]) -> Dict[str, Any]:
        """The latent extents of the request: its frames over the VAE's temporal compression, its height and width
        over the VAE's spatial one - both the VAE components' declared `config.*` (contract 2.2,
        `resolution.container_size`)."""
        from neurobrix.core.runtime.resolution.container_size import vae_scale_factor, vae_temporal_ratio
        # Autoregressive models don't use VAE latent space - skip entirely
        flow_type = self.pkg.topology.get("flow", {}).get("type", "")
        if flow_type == "autoregressive_generation":
            return merged_defaults

        # The TEMPORAL latent extent first: it needs neither height, nor width, nor the spatial scale, so it does
        # not sit behind their guards (Open-Sora-v2 states frames and a temporal ratio, its size comes later).
        num_frames = merged_defaults.get("num_frames")
        temporal_cr = vae_temporal_ratio(self.pkg.cache_path) if num_frames is not None else None
        if num_frames is not None and temporal_cr is not None:
            num_frames = int(num_frames)
            temporal_cr = int(temporal_cr)
            latent_frames = (num_frames - 1) // temporal_cr + 1 + int(merged_defaults.get("vace_num_refs") or 0)
            merged_defaults["latent_frames"] = latent_frames
            logger.debug(f"Video latent frames: ({num_frames}-1)//{temporal_cr}+1 = {latent_frames}")

        height = merged_defaults.get("height")
        width = merged_defaults.get("width")

        # No height/width: the container declares none (contract 2.7.4 places them in runtime/defaults.json) and
        # the request names none. `latent_height` stays underived and a flow that resolves it is refused by name;
        # the engine never invents a size (a family constant was removed for cause, 2026-09-05).
        if height is None or width is None:
            return merged_defaults

        height, width = int(height), int(width)
        scale = vae_scale_factor(self.pkg.cache_path)
        if scale is None:
            # No VAE component states a scale: no latent extent is derived, and a flow that resolves one is
            # refused by name where it reads it (`runtime.latent_height`).
            return merged_defaults

        latent_height = height // scale
        latent_width = width // scale

        merged_defaults["latent_height"] = latent_height
        merged_defaults["latent_width"] = latent_width

        logger.debug(f"Dynamic latent dims: {height}x{width} / {scale} = {latent_height}x{latent_width}")
        return merged_defaults

    def _conditioning_run_size(self, inputs: Dict[str, Any]) -> tuple:
        """(height, width) of a run with a conditioning image: the container's size policy
        (`size_policy.resolve_size`) over the request's global.height/global.width - which the image
        processor sets to the size it fitted the image to, through the same reader - and the image's
        extents as it entered (the last two axes of [C,H,W], [C,T,H,W] or [B,C,T,H,W]). Refused by
        name when the container declares no policy."""
        from neurobrix.core.runtime.size_policy import resolve_size
        shape = tuple(getattr(inputs["global.image"], "shape", None) or ())
        image_hw = (int(shape[-2]), int(shape[-1])) if len(shape) >= 2 else None
        return resolve_size(self.pkg.defaults, image_hw, inputs.get("global.height"),
                            inputs.get("global.width"), where="the container's runtime/defaults.json")

    def _replace_with_state_variable(self, comp_name: str, comp_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Replace tensor inputs with the final state variable for post_loop components.

        For VAE decoding after the denoising loop, the input should be the final
        latent tensor from the state variable, not whatever the input_resolver returned.

        Args:
            comp_name: Component name
            comp_inputs: Resolved inputs

        Returns:
            Inputs with tensor values replaced by state variable
        """
        assert self.variable_resolver is not None, "variable_resolver must be initialized"

        loop_def = self.pkg.topology.get("flow", {}).get("loop", {})
        state_variable = loop_def.get("state_variable")

        if not state_variable:
            return comp_inputs

        final_latents = self.variable_resolver.get(state_variable)
        if final_latents is None:
            raise RuntimeError(
                f"ZERO FALLBACK: state_variable '{state_variable}' is None after loop.\n"
                "The denoising loop did not produce final latents."
            )

        # Replace all tensor inputs with the final latents
        fixed_inputs = {}
        for input_name, value in comp_inputs.items():
            if _is_tensor(value):
                fixed_inputs[input_name] = final_latents
            else:
                fixed_inputs[input_name] = value

        return fixed_inputs

    def get_final_output(self, outputs: Dict[str, Any]) -> Optional[Any]:
        """
        Get the final tensor output from execution outputs.

        Searches for the primary output tensor in order:
        1. vae.last_output (image generation)
        2. decoder.last_output (any decoder)
        3. First tensor in outputs dict

        Args:
            outputs: Dict from execute() - resolved variables

        Returns:
            Final tensor output, or None if not found
        """
        def _is_tensor(v):
            return is_torch_tensor(v) or hasattr(v, 'data_ptr')

        def _to_torch(v):
            # The engine's own container comes back - torch on the ATen
            # branch, NBXTensor on the Triton branch; the output boundary
            # (output_dispatch) reads either as an array (R33: no NBX→torch
            # round trip on the Triton branch).
            return v

        # Try known output keys (order: AR image → diffusion → generic)
        for key in [
            "output_image",               # Autoregressive image (Janus, LlamaGen)
            "global.output_image",         # Fully-qualified AR image
            "vae.last_output",             # Diffusion VAE output
            "decoder.last_output",         # Generic decoder
            "final_output",                # Generic fallback
        ]:
            if key in outputs and _is_tensor(outputs[key]):
                return _to_torch(outputs[key])

        # Get post_loop component from topology
        flow = self.pkg.topology.get("flow", {})
        post_loop = flow.get("post_loop", [])
        if post_loop:
            final_comp = post_loop[-1]
            for key in [f"{final_comp}.last_output", f"{final_comp}.output_0"]:
                if key in outputs and _is_tensor(outputs[key]):
                    return _to_torch(outputs[key])

        # forward_pass flow (no loop): the final output is produced by
        # the LAST component in `flow.order`. Without this branch the
        # generic "first tensor" fallback below could return an
        # intermediate trunk output (e.g. an upscaler's feature trunk
        # at input resolution) instead of the head's upscaled image.
        # DATA-DRIVEN (R34): the component name comes from the
        # container topology, never hardcoded.
        if flow.get("type") == "forward_pass":
            order = flow.get("order", [])
            if order:
                final_comp = order[-1]
                for key in (f"{final_comp}.last_output",
                            f"{final_comp}.output_0"):
                    if key in outputs and _is_tensor(outputs[key]):
                        return _to_torch(outputs[key])

        # Fallback: find first tensor in outputs
        for key, value in outputs.items():
            if _is_tensor(value) and (value.dim() if hasattr(value, 'dim') else value.ndim) >= 3:
                return _to_torch(value)

        return None
