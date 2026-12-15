"""
Graph Executor - Execute TensorDAG directly.

ZERO IR: The TensorDAG JSON is the ONLY truth.
ZERO RECONSTRUCTION: No intermediate data structures.

Architecture (decomposed):
- ExecutionContext: Shared state for a single run()
- the PyTorch branch's half (pytorch/core/runtime/graph_executor_torch.py): every
  torch call of the compiled / sequential modes, reached through the branch
  door with the executor's mode (`_torch_side`), its TensorResolver included
- Op dispatch delegated to kernels/ infrastructure:
  - kernels/dispatch.py: Triton kernel dispatch (--triton mode)
  - kernels/metadata_ops.py: execute_metadata_op() for PyTorch native
  - pytorch/core/runtime/graph/sequential_dispatcher.py: NativeATenDispatcher for ATen ops

Execution Modes:
- "compiled": Pre-compiled PyTorch execution sequence (DEFAULT, zero-overhead)
- "sequential": Pure PyTorch ATen ops, op-by-op eager (debug/compatibility)
- "triton": Triton-pure compiled (NeuroBrix arena + closures + fused kernels)
- "triton_sequential": Triton-pure op-by-op (debug Triton kernels)
See project guidelines "Execution Modes" section for the full performance contract
between the four modes. The string value "native" is deprecated and
remapped to "sequential".

The executor mechanically plays the DAG:
1. Read op_data DIRECTLY from dag["ops"][op_uid]
2. Gather inputs via the mode's resolver
3. Dispatch to kernel based on op_type
4. Store outputs via ExecutionContext
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from neurobrix.core.runtime.host_held import decoded_constants_of
from neurobrix.core.runtime.stored_constants import place_constants, refuse_unplaceable
from neurobrix.core.module.temporal_stream_runner import ParkedTensor
import json
import time

import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Any, Optional, Sequence, Union

from neurobrix.core.runtime.op_execution import OpExecution
from neurobrix.core.runtime.graph_weight_map import graph_weight_map

if TYPE_CHECKING:
    from neurobrix.core.components.base import ComponentHandler

from .graph.execution_context import ExecutionContext
from .graph.sdpa_layout import mark_sdpa_layout
from neurobrix.core.memory import MemoryManager
import logging
from neurobrix import branch_door as _branch_door
_log = logging.getLogger(__name__)


def output_key(meta: Optional[dict], tid: str) -> str:
    """The key a run returns the tensor `tid` under: its `output_name`, else the tid. ONE rule for
    every engine's gather (torch and triton), for a `layer_streaming` component answering as a
    whole run (`LayerStreamingStrategy._run_pieces`), and for anything standing in for a run. A
    null name is an ABSENT name: `.get("output_name", tid)` returned None for a present-but-null
    key and collapsed every such output onto the key None (measured 2026-09-09 building segment
    graphs: four seam outputs declared, `{None: ...}` returned). Pure Python (R33)."""
    return (meta or {}).get("output_name") or tid


def _primary_output_tids(dag: dict) -> list:
    """Declared-contract-first ordering of a DAG's output tensor ids.

    An output NAMED as a principal surface (output / last_hidden_state /
    logits / sample - the OutputExtractor's primary-preference set) outranks
    positional order: auxiliary named outputs (e.g. a mid-stack hidden tap
    exposed for a generative-speech leg) must never shadow the component's
    principal output. Positional order is the fallback for unnamed outputs,
    so single-output and legacy graphs keep their behavior bit-for-bit.
    """
    from neurobrix.core.runtime.resolution.output_extractor import (
        PRIMARY_OUTPUT_NAMES,
    )
    tids = dag.get("output_tensor_ids", []) or []
    tens = dag.get("tensors", {}) or {}
    named = [t for t in tids
             if (tens.get(t) or {}).get("output_name") in PRIMARY_OUTPUT_NAMES]
    return named or tids


class GraphStructureError(Exception):
    """Error in graph structure or format."""
    pass


_SAVED_INPUTS: set = set()


def _save_inputs_if_asked(component: str, inputs: Dict[str, Any], mode: str) -> None:
    """NBX_SAVE_INPUTS=<component>:<dir>[,<component>:<dir>]: the FIRST call's inputs of that component
    saved whole as .npy - a hand-off instrument (2026-09-28: one latent, the VAE's input of a
    Triton run at 3072x4096, decoded by the vendor's own autoencoder on another machine; the
    per-op dump keeps norms and heads only). Both modes, one path: a torch tensor through the
    PyTorch branch's `host_array` (bf16 upcast to float32, since numpy has no bf16), an NBXTensor through
    `.numpy()` (bf16 arrives as 2-byte void bits: saved as uint16 beside a float32 copy). Off
    unless the variable names this component. Never raises into the run: a failure is said."""
    spec = os.environ.get("NBX_SAVE_INPUTS")
    if not spec:
        return
    targets = dict(item.split(":", 1) for item in spec.split(",") if ":" in item)
    out = targets.get(component)
    if not out or (component, mode) in _SAVED_INPUTS:
        return
    _SAVED_INPUTS.add((component, mode))
    import numpy as np
    os.makedirs(out, exist_ok=True)
    for name, t in (inputs or {}).items():
        try:
            safe = re.sub(r'[\\/.:<>"|?*]', "_", str(name))      # no character a file name refuses on any OS
            if getattr(type(t), "__module__", "").split(".")[0] == "torch":
                torch_mod = _branch_door.module("core", "runtime.graph_executor_torch", mode="compiled")
                if torch_mod.is_torch_value(t):
                    np.save(os.path.join(out, f"{component}.{mode}.{safe}.npy"), torch_mod.host_array(t))
                else:
                    continue
            elif hasattr(t, "numpy"):
                host = np.asarray(t.numpy())
                if host.dtype.kind == "V" and host.dtype.itemsize == 2:
                    bf16_u16, f32_host = _branch_door.module(
                        "core", "runtime.graph_executor_triton",
                        mode=mode if mode in _branch_door.TRITON_MODES else "triton",
                    ).save_host_arrays(t)
                    np.save(os.path.join(out, f"{component}.{mode}.{safe}.bf16bits.npy"), bf16_u16)
                    np.save(os.path.join(out, f"{component}.{mode}.{safe}.npy"), f32_host)
                else:
                    np.save(os.path.join(out, f"{component}.{mode}.{safe}.npy"), host)
            elif isinstance(t, np.ndarray):
                np.save(os.path.join(out, f"{component}.{mode}.{safe}.npy"), t)
            else:
                continue
            _log.debug(f"[save-inputs] {component} ({mode}) {name}: {getattr(t, 'shape', '?')} saved under {out}")
        except Exception as exc:                                       # noqa: BLE001
            _log.debug(f"[save-inputs] {component} ({mode}) {name}: NOT saved ({type(exc).__name__}: {exc})")

def _left_after_release(device, mode) -> str:
    """'; the device still holds A MB' after a compiled release, read after the device drained: what crosses into the
    next component (Apple silicon, 2026-10-15 04:57: 5.3 GiB live at the transformer's load after the text encoder's release,
    ~4 GB more than one segment). The Triton branch reads its own allocator."""
    dev = str(device or "")
    from neurobrix.core.device_utils import device_sync
    if dev:
        device_sync(dev)
    if mode in _branch_door.TRITON_MODES:
        return _branch_door.module("core", "runtime.graph_executor_triton", mode=mode).left_after_release(dev)
    from neurobrix.core.device_utils import device_allocator_figures
    f = device_allocator_figures(dev or None)
    if "allocated_mb" not in f:
        return ""
    driver = f" (driver {f['driver_mb']:.0f} MB)" if "driver_mb" in f else ""
    return f"; the device still holds {f['allocated_mb']:.0f} MB allocated{driver}"


def _cuda_peak_since_load(device, mode, window=None) -> str:
    """', peak allocated since its load N MB' on the compiled branch on CUDA (torch's peak, reset at the load); on the
    Triton branch ', held at most N MB from the driver since its load' - the device allocator's window the load opened
    (`window`: (device index, token), `DeviceAllocator.open_window`), live and pooled bytes, the figure Prism prices a
    component's weights and held activations against; '' elsewhere (MPS keeps no peak)."""
    if mode in _branch_door.TRITON_MODES:
        return _branch_door.module("core", "runtime.graph_executor_triton", mode=mode).cuda_peak_since_load(window)
    from neurobrix.core.device_utils import device_allocator_figures
    f = device_allocator_figures(str(device or "") or None)
    return f", peak allocated since its load {f['peak_allocated_mb']:.0f} MB" if "peak_allocated_mb" in f else ""


class GraphExecutor:
    """
    Execute TensorDAG directly.

    NO intermediate representation.
    NO reconstruction.
    The DAG JSON is the ONLY truth.

    Delegates to:
    - TensorResolver for tensor resolution
    - ExecutionContext for state management
    - kernels/ for op dispatch (EXISTING infrastructure)

    Usage:
        executor = GraphExecutor(family="image", vendor="nvidia", arch="volta")
        executor.load_graph("path/to/graph.json")
        executor.load_weights("path/to/model.nbx", "transformer", shard_map)
        outputs = executor.run(inputs)
    """

    # Inputs a caller hands over to each run (see `__init__`): none unless the caller declares them - a class
    # default, immutable, so an executor made without `__init__` (a test double) means the same.
    _consumed_input_tids: frozenset = frozenset()
    _expert_cards = None      # {layer key: (card, (gate, up, down))} held whole on other cards (S3)
    _parked_inputs: Dict[str, Any] = {}     # {tid: ParkedTensor} of the run in flight (`_run_triton`), never mutated here

    #: Whether this executor serves the FLOW's by-name reads (the token embedding, the head,
    #: the norms, outside the graph) - so its load keeps every non-block key. False for a
    #: `layer_streaming` piece: the flow reads its component's BASE executor, which holds those
    #: keys resident, and a piece loads only what its own ops consume. Class-level so an executor
    #: built without __init__ (several cells) keeps the whole-executor rule.
    _flow_reads_weights = True
    #: The executor whose weights this one BORROWS instead of loading (a `layer_streaming` piece
    #: borrows its base's resident non-block weights: one copy, held by the base). None: load all.
    _borrow_from = None
    #: The executor whose precision contract this one runs under when it is not its own to
    #: resolve: a `layer_streaming` piece runs under its COMPONENT's, resolved through the base
    #: on the whole graph. Resolved on the piece's graph, the calibration record - keyed to the
    #: whole graph's signature - was refused for every piece, and each piece ran the
    #: conservative contract: GLM-4.1V streamed, same tokens, logits off from whole (30.3190 vs
    #: 30.3169 at step 0) while whole run twice was identical. None: resolve as a component.
    _contract_from = None
    #: Ops a plan pins at the accumulator width (`pin_fp32_ops`): computed in fp32 with an fp32
    #: output in every mode, merged into the contract `precision_contract` hands every engine.
    _plan_fp32_pins: frozenset = frozenset()
    #: The executor whose COMPONENT state this one loads under: the runtime resolution the
    #: runtime sets per request (`set_runtime_resolution`, on the component's executor only) and
    #: the component handler the factory attaches to it. A `layer_streaming` piece is built by the
    #: strategy, not the factory, and the runtime never reaches it - so its computable buffers
    #: (a sincos pos_embed, absent from the weights by construction) were never computed, and the
    #: op reading one met None: Sana_1600M_4Kpx_BF16 streamed in 24 pieces, `aten.add::0` (patch
    #: embed + pos_embed), Apple silicon 2026-09-29. Read at EVERY load, never copied once at build: a
    #: piece outlives a request, and the next request may ask another resolution. None: its own.
    _component_from = None
    #: What a `layer_streaming` BASE's last run left behind, collected from its pieces: the
    #: component's declared outputs and its persistent tids (`enable_hidden_states_capture`),
    #: each read from the piece that produced it before that piece unloaded. A streamed base
    #: runs no op - its `run` walks the pieces - so its own run state stays empty, and
    #: `get_hidden_states` answered None on it: the compiled session refused, the triton one
    #: fell to its output scan and handed the image-AR head the text-vocab logits as "hidden"
    #: (Janus-Pro-7B streamed on Apple silicon: gen_head's addmm asked M = 102400 / 4096 = 25).
    #: Rebuilt by every streamed run. None: not a streamed base, read this executor's own run.
    _pieces_capture = None
    #: A `layer_streaming` piece Prism holds in host RAM between its component's runs (`core/runtime/host_held.py`
    #: `HeldPiece`), as its strategy hands it to this load (`load_weights(host_held=)`): read from the container to
    #: the host at its first load, uploaded from there at every later one. None: the container serves every load.
    host_held = None
    #: A streamed piece's graph constants as their decode left them on the host (`host_held.decoded_constant`), kept
    #: with the piece from its first load so every later one only places them; None until then, and for an executor
    #: that is not a piece. Given back with the plan's host tier (`host_held.drop_decoded_constants`).
    decoded_constants: Optional[Dict[str, Any]] = None
    #: The run in flight is one decode step of an autoregressive flow (set by the flow around its decode run): the
    #: compiled sequence replays it as its device sequence graph where it can (the PyTorch branch's
    #: `sequence_graph.DecodeSequenceGraph`). False: any other run.
    decode_step = False

    def __init__(
        self,
        family: str,
        vendor: str,
        arch: str,
        device: str,
        dtype: str = "float32",
        mode: str = "compiled",
        vendor_profile: Optional[str] = None,
    ):
        """
        Initialize GraphExecutor.

        Args:
            family: Model family (image, llm, audio, video)
            vendor: Hardware vendor (nvidia, amd, intel)
            arch: Architecture (volta, ampere, hopper)
            vendor_profile: the chip's vendor profile Prism resolved (`ComponentAllocation.vendor_profile`: an
                  Apple M4 Pro's apple_m4_pro, where `arch` is the family apple_silicon); None where none is planned
            device: Device string (cuda:0, cuda:1, etc.)
            dtype: Execution dtype
            mode: Execution engine mode:
                  - "compiled": Pre-compiled PyTorch sequence (DEFAULT)
                  - "sequential": PyTorch ATen op-by-op eager (debug)
                  - "triton": Triton-pure compiled (NeuroBrix arena+closures)
                  - "triton_sequential": Triton-pure op-by-op (debug)
        """
        # A mode no engine answers, or the PyTorch branch without torch installed: refused by name here too, for
        # whatever reached the executor without the CLI (core/runtime/engines.py).
        from neurobrix.core.runtime.engines import require_engine
        require_engine(mode)
        self.family = family
        self.vendor, self.arch, self.vendor_profile = vendor, arch, vendor_profile
        self.device = device
        self.dtype = dtype
        self.mode = mode
        self._sequential_dispatcher = None  # For ATen op dispatch (sequential mode)
        # Prism's deferred-drain cliff for this component's device (`ComponentAllocation.
        # deferred_drain_cliff_bytes`), handed to the Triton sequence; None drains at the profile's.
        self._deferred_drain_cliff_bytes: Optional[int] = None
        # Prism's attention scores budget for this component (`ComponentAllocation.attention_scores_budget_bytes`),
        # handed to the compiled engines; None where the plan states none.
        self._attention_scores_budget_bytes: Optional[int] = None
        self._compiled_seq: Optional["Any"] = None  # For compiled mode (zero-overhead)
        self._compiled_exec_count = 0  # Track executions for verbose control

        self._dag = None
        self._weights = {}
        # Followers of the interceptor registrations (`follow_interceptor_registrations`): a
        # strategy whose executors run this executor's ops (layer_streaming's pieces) is told
        # every later registration through this explicit hook.
        self._op_uid_followers: Dict[str, Callable] = {}
        self._op_followers: Dict[str, Callable] = {}
        self._triton_followers: Dict[str, Callable] = {}
        self._last_symbols = {}  # For CFG batch inference
        self._component_name = "unknown"
        # POINT 2bis - cache_path of the .nbx archive this executor's
        # component lives in. Set by ExecutorFactory.create after
        # construction; None for manually-instantiated executors (tests).
        # Used by registry-driven flag init (activations_fp16_safe etc.)
        # to resolve model_name = Path(cache_path).name.
        self._cache_path: Optional[str] = None
        self.quantize_weights: str = "none"

        # Symbolic shape resolver
        self._shape_resolver = None
        self._symbolic_shapes_enabled = False

        # Execution context and resolver (created per-run)
        self._ctx: Optional[ExecutionContext] = None
        self._resolver: Optional[Any] = None       # the PyTorch run's TensorResolver (its branch's)

        # Runtime resolution for pos_embed scaling
        self._runtime_height = None
        self._runtime_width = None

        # Component handler for component-specific behavior (DATA-DRIVEN)
        # Set by ExecutorFactory after creation
        self._component_handler: Optional["ComponentHandler"] = None

        # Persistent tensor IDs - prevent GC for specific tensors (e.g., hidden_states)
        self._persistent_tensor_ids: set = set()
        # Inputs the caller HANDS OVER to each run (`input::` tids): taken out of the caller's dict, each freed at
        # its last use in every engine instead of held for the whole run (a temporal stream's states and chunk -
        # mochi's 5 GB of states alive through every 13 GB chunk, 2026-10-17). Set before the graph compiles.
        self._consumed_input_tids: frozenset = frozenset()

        # Op interceptors for KV cache injection (LLM execution)
        # Maps op_type (e.g., "aten::scaled_dot_product_attention") to interceptor callable
        # When empty (diffusion models), zero overhead - dict.get() on empty dict is ~30ns
        self._op_interceptors: Dict[str, Callable] = {}
        self._interceptors_dirty = False  # Track if interceptors changed after compilation

        # Weight loading params for lazy loading (set by ExecutorFactory)
        self._weight_loading_params: Optional[Dict[str, Any]] = None
        self._weights_loaded: bool = False
        self._fp32_constants_bound: bool = False   # the Triton constants bound in fp32 (`_bind_fp32_constants`)

        # Persistent mode: when True, cleanup() and unload_weights() preserve weights in VRAM.
        # Set by serving layer for warm-compatible strategies (load once, serve many).
        self._persistent: bool = False

        # Per-call pre-op callback forwarded to CompiledSequence.run.
        # Set by run() and cleared in its finally block - used exclusively
        # by zero3 block-wise pipelining. None on the fast path.
        self._pre_op_callback: Optional[Callable[[int, Any], None]] = None

        # Persistent hooks installed by ExecutionStrategy (zero3) at
        # weight-load time. Survive across run() calls and are picked up
        # transparently, which is essential for flow handlers that
        # bypass strategy.execute_component and call executor.run
        # directly (e.g. GraphLMSession.prefill for autoregressive LLMs).
        # The pre-op hook takes priority over the per-call callback only
        # when the per-call one is None - explicit per-call wins.
        self._persistent_pre_op_callback: Optional[Callable[[int, Any], None]] = None
        self._post_run_hook: Optional[Callable[[], None]] = None

    # =========================================================================
    # Op Interceptor Registration (Phase 2.1: KV Cache Support)
    # =========================================================================

    def register_op_interceptor(self, op_type: str, interceptor: Callable) -> None:
        """
        Register an interceptor for a specific op type.

        Used for KV cache injection in LLM execution. The interceptor is called
        instead of the native op with the same arguments.

        Args:
            op_type: ATen op type (e.g., "aten::scaled_dot_product_attention")
            interceptor: Callable that receives (q, k, v, attn_mask, dropout_p, is_causal, scale, layer_idx)

        Note: If called after compilation, requires re-compilation for changes to take effect.
              Use register_op_interceptors() to batch-register and avoid repeated recompilation.
        """
        self._op_interceptors[op_type] = interceptor
        self._interceptors_dirty = True
        # Re-compile if already compiled to pick up new interceptor
        if self._compiled_seq is not None:
            self._compile_execution_sequence()
            self._interceptors_dirty = False
        for follow in list(self._op_followers.values()):
            follow({op_type: interceptor})

    def register_op_interceptors(self, interceptors: Dict[str, Callable]) -> None:
        """
        Batch-register multiple op interceptors.

        If compiled sequence exists, hot-swaps interceptor functions
        without recompilation. Otherwise marks dirty for next compile.

        Args:
            interceptors: Dict mapping op_type to interceptor callable
        """
        for op_type, interceptor in interceptors.items():
            self._op_interceptors[op_type] = interceptor
        if self._compiled_seq is not None:
            # Hot-swap: patch func references in existing compiled ops
            self._compiled_seq.update_op_interceptors(interceptors)
            self._interceptors_dirty = False
        else:
            self._interceptors_dirty = True
        for follow in list(self._op_followers.values()):
            follow(interceptors)


    def register_op_uid_interceptors(self, interceptors: Dict[str, Callable],
                                     groups: Sequence[Sequence[str]] = (),
                                     planned: Sequence[str] = ()) -> None:
        """
        Register fine-grained per-op_uid interceptors on BOTH the compiled
        and triton sequences (R30: native + triton + triton_sequential).

        Targets specific op INSTANCES (e.g. only "aten.convolution::62") rather
        than every op of a given type. Used by the op-level tiling engine to
        intercept exactly the ops Prism flagged as VRAM overflows while
        leaving sibling ops of the same type on the native path.

        Hot-swaps if already compiled, otherwise marks dirty for next compile.
        Op_uid interceptors take priority over op_type interceptors.

        What a streamed component's pieces are told by (`LayerStreamingStrategy`):
        `groups`, op uids whose interceptors hand each other a value no executor knows (a
        fusion proxy, a chain's stashed band) - one executor runs all of a group; `planned`,
        the uids the PLAN tiles - a piece runs each of them intercepted, or refuses.
        """
        self.__dict__.setdefault('_op_uid_interceptors', {})
        if not hasattr(self, '_op_uid_groups'):
            self._op_uid_groups = []
            self._op_uid_planned = set()
        self._op_uid_groups.extend(tuple(g) for g in groups)
        self._op_uid_planned.update(planned)
        for op_uid, interceptor in interceptors.items():
            self._op_uid_interceptors[op_uid] = interceptor
        if self._compiled_seq is not None:
            self._compiled_seq.update_op_uid_interceptors(interceptors)
            self._interceptors_dirty = False
        else:
            self._interceptors_dirty = True
        # Triton path mirror - register on _triton_seq if it exists, otherwise
        # stash for _ensure_triton_compiled to pick up.
        if hasattr(self, '_triton_seq') and self._triton_seq is not None:
            self._triton_seq.update_op_uid_interceptors(interceptors)
        else:
            self.__dict__.setdefault('_pending_triton_uid_interceptors', {}).update(interceptors)
        for follow in list(self._op_uid_followers.values()):
            follow(interceptors, groups=groups, planned=planned)


    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the graph with given inputs: run() with its defaults, under the
        executor interface's name (serving, the strategies).

        Args:
            inputs: Input tensors

        Returns:
            Output tensors
        """
        return self.run(inputs)

    def _setup_executors(self) -> None:
        """
        Setup component executors.

        For GraphExecutor, this is a no-op as the executor is self-contained.
        Required by interface for compatibility with RuntimeExecutor.
        """
        pass

    def _setup_modules(self) -> None:
        """
        Setup auxiliary modules.

        For GraphExecutor, this is a no-op as modules are handled externally.
        Required by interface for compatibility with RuntimeExecutor.
        """
        pass

    def set_moe_config(self, norm_topk_prob: bool = True) -> None:
        """Set MoE routing configuration from lm_config.

        TIMING FIX: MoE fusion runs in __init__ (before this is called) and
        bakes norm_topk_prob into fused op attributes. We patch the DAG so
        that CompiledSequence reads the correct value when it compiles later.

        DECLARED-MoE LATE FUSION: __init__'s fusion pass short-circuits on
        non-llm families (its historical fast path). A MoE LM packaged
        under another family (Qwen3-Omni thinker → multimodal) reaches
        here with an UNFUSED dag while the flow has just read
        num_experts > 1 from lm_config - run the fusion NOW, explicitly
        declared. Timing is safe: the graph is loaded, nothing has
        executed, and the compiled/triton sequences compile lazily after
        this call. Registry-driven declaration, never a family/model name.

        The declared pass runs whenever ANY router is still unfused - not only
        when none is fused: an llm-family graph fused undeclared at __init__
        with 47 of 48 routers would otherwise run the 48th with its built
        routing, unrefused. The declared pass fuses it or refuses it by name.
        """
        self._moe_norm_topk_prob = norm_topk_prob

        from .graph.moe_fusion import detect_and_fuse_moe, unfused_routers
        src = self._component_from
        if src is not None:
            # A PIECE is a slice of its component's graph, fused and verified WHOLE under this
            # declaration (the plan cut the fused graph: layer_streaming._graph_prism_cut). Its
            # routers are judged on that whole graph, never on the slice: a multi-gate layer keeps
            # its gates in the graph and binds them to its fused op by `gate_group`, and a seam may
            # fall between the two - Ming-Lite-Omni-1.5's three modality gates per layer (36 ops
            # before their fused op) sat in piece 0 with their block in piece 1, 16 GB, both
            # engines, 2026-10-13: the piece re-ran the declared pass on its slice and refused
            # "no matcher recognised an expert block behind it". A piece takes the flag; the
            # component's own declaration has fused and refused before any piece runs.
            left = unfused_routers(getattr(src, "_dag", None) or {})
            if left:
                raise RuntimeError(
                    f"ZERO FALLBACK: [MoE Fusion] the component this piece was cut from holds "
                    f"{len(left)} unfused router(s) ({', '.join(left[:3])}) under a MoE declaration "
                    f"- its own declaration must fuse or refuse them before a piece takes it.")
        elif self._dag and unfused_routers(self._dag):
            def _n_fused():
                return sum(1 for op in self._dag.get("ops", {}).values()
                           if op.get("op_type") == "custom::moe_fused")
            n_before = _n_fused()
            self._dag = detect_and_fuse_moe(
                self._dag, self.family,
                norm_topk_prob=norm_topk_prob,
                declared=True, tokens=_branch_door.names("neurotax", "", "moe_tokens")[0](),
            )
            # A rewrite that adds readers loads what it now reads. The
            # weights were chosen from the un-fused graph, in which no op
            # consumes the experts the build never routed to; the fused
            # kernel reads them all (2026-09-13, Ming-Lite-Omni triton:
            # `moe_fused::block.0` met None - register 54).
            if _n_fused() > n_before:
                self._load_what_the_rewrite_added()

        # Patch fused op attributes in the DAG (fusion already ran with default=True)
        #
        # NOTE (multi-gate): fused ops bound to a blended routing
        # (`topk_indices_tid`/`topk_weights_tid`) IGNORE this flag - their
        # weights were normalized per gate inside the graph before the mask
        # blend, so re-normalizing at dispatch would double-normalize. The
        # patch is still written for uniformity; the runtime dispatchers gate
        # on the presence of the blended tids.
        if self._dag:
            for _uid, op in self._dag.get("ops", {}).items():
                if op.get("op_type") == "custom::moe_fused":
                    _a = op.setdefault("attributes", {})
                    if _a.get("routing_from_graph"):
                        # The renormalisation was READ off the built graph (the dense
                        # stacked block: sum + div present or not) - the vendor code's
                        # own answer. A registry flag that contradicts it is a defect
                        # of the data, named here, never patched over either way.
                        if bool(_a.get("norm_topk_prob")) != bool(norm_topk_prob):
                            raise RuntimeError(
                                f"ZERO FALLBACK: {_uid}: the registry declares "
                                f"norm_topk_prob={bool(norm_topk_prob)} but the container's graph "
                                f"computes norm_topk_prob={bool(_a.get('norm_topk_prob'))} - "
                                "fix the data at its source.")
                        continue
                    if _a.get("routing_rewritten"):
                        # A fused op whose rewrite moved the softmax past the top-k
                        # (softmax-after-topk block shape) OWNS its renormalisation:
                        # the registry's flag would change the math it proved.
                        continue
                    _a["norm_topk_prob"] = norm_topk_prob

    def _take_the_component_moe_declaration(self) -> None:
        """A `layer_streaming` piece routes its experts under its COMPONENT's declaration.

        The flow declares on the component's executor (`set_moe_config`), after the strategy cut
        the pieces from a graph an `llm` load had already fused at the default True - and that
        executor's `run` walks the pieces, so its patched graph never runs. Read from the base
        as it is now (`_component_from`), at every run, like the rest of the component's state:
        DeepSeek-Coder-V2-Lite (`norm_topk_prob` false) streamed every piece renormalising its
        top-6, and left the vendor's greedy ids at step 2 (2026-10-12). Nothing to do for a
        whole executor, or for a component nothing declared."""
        src = self._component_from
        if src is None or not hasattr(src, "_moe_norm_topk_prob"):
            return
        if not hasattr(self, "_moe_norm_topk_prob") or self._moe_norm_topk_prob != src._moe_norm_topk_prob:
            self.set_moe_config(norm_topk_prob=src._moe_norm_topk_prob)

    def _load_what_the_rewrite_added(self) -> None:
        """After a DAG rewrite that adds consumers (the declared MoE fusion),
        load the weights the graph now reads and did not before, through the
        engine's own loader with the same filter. Nothing to do before the
        first load (the load then reads the rewritten graph) or when the load
        was unfiltered."""
        args = getattr(self, "_load_args", None)
        weights = getattr(self, "_weights", None)
        if not args or not weights:
            return
        wanted = self._consumed_in_loader_space(
            self.consumed_weight_names(), args["nbx_path"], args["component"])
        missing = (set(wanted) - set(weights.keys())) if wanted is not None else None
        if not missing:
            return
        if self.mode in ("triton", "triton_sequential"):
            self._load_weights_triton(args["nbx_path"], args["component"],
                                      args["shard_map"], only=missing)
        else:
            self._load_weights_native(args["nbx_path"], args["component"],
                                      args["shard_map"], only=missing)
        _log.debug(f"   [{'Triton' if self.mode.startswith('triton') else 'Compiled'}] "
                   f"'{args['component']}': {len(missing)} more weights loaded - the "
                   f"declared MoE fusion reads them")

    def set_runtime_resolution(self, height: int, width: int) -> None:
        """
        Set runtime resolution for positional embedding scaling.

        Called by RuntimeExecutor when resolution differs from build-time.
        Stores resolution; scaling happens after weights are loaded.

        Args:
            height: Runtime pixel height
            width: Runtime pixel width
        """
        self._runtime_height = height
        self._runtime_width = width
        # Note: Scaling happens in load_weights() after weights are loaded

    # =========================================================================
    # Computable Buffer Methods (Position Embeddings)
    # =========================================================================

    def _compute_computable_buffers(self) -> None:
        """
        Compute all registered computable buffers at runtime resolution.

        This is called from load_weights() when:
        1. We have computable buffer specs registered from graph.json
        2. We have runtime resolution set (different from build-time)

        For each computable buffer, calls the appropriate computation method
        based on the computation_spec stored in graph.json.
        """
        if not hasattr(self, "_computable_specs") or not self._computable_specs:
            return

        if not hasattr(self, "_maybe_to_nbx"):
            # Bind helper once. A computed-at-runtime buffer (sincos 2D pos
            # embed, interpolated pos embed, built buffer) is produced as an
            # array and enters the engine's container HERE: torch on the ATen
            # branch (cast + placed exactly as before), NBXTensor on the
            # Triton branch - no torch on that path (R33).
            def _maybe_to_nbx(t):
                import numpy as np
                if self.mode not in _branch_door.TRITON_MODES:
                    return self._torch_side().array_to_engine(self, t)
                if isinstance(t, np.ndarray):
                    return self._triton_side().array_to_engine(self, t)
                if getattr(type(t), "__module__", "").split(".")[0] == "torch":
                    torch_mod = _branch_door.module("core", "runtime.graph_executor_torch", mode="compiled")
                    return self._triton_side().array_to_engine(self, torch_mod.host_array(t), from_torch_host=True) if torch_mod.is_torch_value(t) else t
                return t
            self._maybe_to_nbx = _maybe_to_nbx

        if self._runtime_height is None or self._runtime_width is None:
            # No runtime resolution set - use built constant (should already be loaded)
            return

        computed_count = 0
        for weight_name, spec in self._computable_specs.items():
            method = spec.get("method")
            params = spec.get("params", {})

            if method == "sincos_2d_pos_embed":
                # Get vae_scale from spec params (may be pre-computed during import)
                vae_scale = params.get("vae_scale")
                if vae_scale is None and self._component_handler is not None:
                    # DATA-DRIVEN: Get from handler which reads from profile.json
                    vae_scale = self._component_handler.get_latent_scale()
                if vae_scale is None:
                    # ZERO FALLBACK: Crash explicitly - don't guess
                    raise RuntimeError(
                        "ZERO FALLBACK: Cannot determine vae_scale for sincos_2d_pos_embed. "
                        "Neither 'vae_scale' in spec params nor component_handler available. "
                        "Ensure profile.json has 'block_out_channels' or 'vae_scale_factor'."
                    )

                # Get patch_size from spec (Sana=1, PixArt=2)
                patch_size = params.get("patch_size", 1)

                # Compute sincos positional embeddings at runtime resolution
                tensor = self._compute_sincos_2d_pos_embed(
                    runtime_height=self._runtime_height,
                    runtime_width=self._runtime_width,
                    embed_dim=params.get("embed_dim"),
                    base_size=params.get("base_size"),
                    interpolation_scale=params.get("interpolation_scale"),
                    vae_scale=vae_scale,
                    patch_size=patch_size,
                )
                self._weights[weight_name] = self._maybe_to_nbx(tensor)
                computed_count += 1
            elif method == "traced_buffer":
                # Init-computed buffer absent from the snapshot weights,
                # shipped verbatim as built data (e.g. CogVideoX's composite
                # learned pos embedding [1, text_len + T*H*W, dim] - not
                # 2D-interpolable; the graph's own symbolic slicing handles
                # dynamic lengths).
                import base64
                import numpy as np
                built_shape = spec.get("traced_shape")
                built_data = spec.get("traced_data")
                if not built_data or not built_shape:
                    raise RuntimeError(
                        f"ZERO FALLBACK: traced_buffer spec for '{weight_name}' "
                        f"missing traced_data/built_shape.")
                arr = np.frombuffer(
                    base64.b64decode(built_data), dtype=np.float32
                ).reshape(built_shape)
                self._weights[weight_name] = self._maybe_to_nbx(arr.copy())
                computed_count += 1
            elif method == "interpolate_learned_pos_embed":
                # Bilinearly interpolate learned positional embeddings
                tensor = self._interpolate_learned_pos_embed(
                    weight_name=weight_name,
                    runtime_height=self._runtime_height,
                    runtime_width=self._runtime_width,
                    built_grid_h=params.get("traced_grid_h"),
                    built_grid_w=params.get("traced_grid_w"),
                    embed_dim=params.get("embed_dim"),
                    built_data=spec.get("traced_data"),  # Base64-encoded built tensor
                    patch_size=params.get("patch_size", 2),  # Transformer patch size
                )
                self._weights[weight_name] = self._maybe_to_nbx(tensor)
                computed_count += 1

    def _compute_sincos_2d_pos_embed(
        self,
        runtime_height: int,
        runtime_width: int,
        embed_dim: int,
        base_size: int,
        interpolation_scale: float,
        vae_scale: int,
        patch_size: int,
    ) -> Any:
        """
        Compute 2D sincos positional embeddings at runtime resolution.

        This replicates the exact computation used by diffusers SanaTransformer2DModel.
        Formula: grid_pos = arange(grid_size) / (grid_size / base_size) / interpolation_scale

        Args:
            runtime_height: Runtime pixel height
            runtime_width: Runtime pixel width
            embed_dim: Embedding dimension (e.g., 2240 for Sana)
            base_size: Base grid size from config (e.g., 128 for Sana 4K)
            interpolation_scale: Interpolation scale from config (e.g., 2.0 for Sana 4K)
            vae_scale: VAE scale factor (8 for PixArt/SD, 32 for Sana)
            patch_size: Transformer patch size (1 for Sana, 2 for PixArt)

        Returns:
            Positional embeddings array [1, seq_len, embed_dim] (float64; the
            caller places it in the engine's container at the compute dtype)
        """
        import numpy as np

        # Calculate runtime grid size (latent dimensions / patch_size)
        # For Sana: 4096 / 32 / 1 = 128x128 grid
        # For PixArt: 1024 / 8 / 2 = 64x64 grid
        grid_h = runtime_height // vae_scale // patch_size
        grid_w = runtime_width // vae_scale // patch_size

        # Create grid positions with proper scaling (matches diffusers exactly)
        # Formula: grid_pos = arange(grid_size) / (grid_size / base_size) / interpolation_scale
        grid_h_positions = np.arange(grid_h, dtype=np.float64) / (grid_h / base_size) / interpolation_scale
        grid_w_positions = np.arange(grid_w, dtype=np.float64) / (grid_w / base_size) / interpolation_scale

        # Create 2D grid using meshgrid (x, y indexing)
        grid_w_coords, grid_h_coords = np.meshgrid(grid_w_positions, grid_h_positions)

        # Compute sincos embeddings
        # Half of embed_dim for height, half for width
        half_dim = embed_dim // 2

        # Frequency bands (same as diffusers get_1d_sincos_pos_embed_from_grid)
        omega = np.arange(half_dim // 2, dtype=np.float64)
        omega /= (half_dim / 2.0)
        omega = 1.0 / (10000.0 ** omega)

        # Width embeddings: [grid_h * grid_w, half_dim]
        # NOTE: Diffusers computes W first, H second (despite misleading variable names in their code)
        w_flat = grid_w_coords.flatten()[:, np.newaxis]  # [seq, 1]
        w_emb = w_flat * omega[np.newaxis, :]  # [seq, half_dim/2]
        w_emb = np.concatenate([np.sin(w_emb), np.cos(w_emb)], axis=1)  # [seq, half_dim]

        # Height embeddings: [grid_h * grid_w, half_dim]
        h_flat = grid_h_coords.flatten()[:, np.newaxis]  # [seq, 1]
        h_emb = h_flat * omega[np.newaxis, :]  # [seq, half_dim/2]
        h_emb = np.concatenate([np.sin(h_emb), np.cos(h_emb)], axis=1)  # [seq, half_dim]

        # Concatenate: [W_emb, H_emb] to match diffusers exactly
        pos_embed = np.concatenate([w_emb, h_emb], axis=1)

        # Add batch dimension: [1, seq, embed_dim]
        pos_embed = pos_embed[np.newaxis, :, :]

        return np.ascontiguousarray(pos_embed)

    def _interpolate_learned_pos_embed(
        self,
        weight_name: str,
        runtime_height: int,
        runtime_width: int,
        built_grid_h: int,
        built_grid_w: int,
        embed_dim: int,
        built_data: Optional[str] = None,
        patch_size: int = 2,
    ) -> Any:
        """
        Bilinearly interpolate learned positional embeddings at runtime resolution.

        This is used for models like PixArt that use learned (not sincos) pos_embed.
        The built embedding is reshaped to 2D, bilinearly interpolated, then reshaped back.

        Args:
            weight_name: Weight name for loading built tensor
            runtime_height: Runtime pixel height
            runtime_width: Runtime pixel width
            traced_grid_h: Built grid height (from build time)
            traced_grid_w: Built grid width (from build time)
            embed_dim: Embedding dimension
            traced_data: Base64-encoded built tensor (if stored in spec)
            patch_size: Transformer patch size (default 2 for PixArt)

        Returns:
            Interpolated positional embeddings [1, seq_len, embed_dim] - an
            array when no interpolation is needed, else the engine's tensor
            (the caller places either in the engine's container)
        """

        # DATA-DRIVEN: Get vae_scale from handler
        vae_scale = None
        if self._component_handler is not None:
            vae_scale = self._component_handler.get_latent_scale()
        if vae_scale is None:
            # ZERO FALLBACK: Crash explicitly - don't guess
            raise RuntimeError(
                "ZERO FALLBACK: Cannot determine vae_scale for interpolate_learned_pos_embed. "
                "Ensure component_handler is set with valid profile.json containing "
                "'block_out_channels' or 'vae_scale_factor'."
            )

        # Calculate runtime grid size accounting for patch_size
        runtime_grid_h = runtime_height // vae_scale // patch_size
        runtime_grid_w = runtime_width // vae_scale // patch_size

        # Check if interpolation is needed
        built_seq = built_grid_h * built_grid_w
        runtime_seq = runtime_grid_h * runtime_grid_w

        if built_seq == runtime_seq:
            # No interpolation needed - load built tensor directly
            if weight_name in self._weights:
                return self._weights[weight_name]
            # Buffer not in safetensors (e.g., pos_embed.pos_embed is a computed buffer).
            # Decode from built_data stored in graph.json.
            if built_data is not None:
                import base64
                import numpy as np
                built_bytes = base64.b64decode(built_data)
                built_np = np.frombuffer(built_bytes, dtype=np.float32).reshape(1, built_seq, embed_dim)
                if np.any(built_np != 0):
                    return built_np.copy()
                # built_data is all zeros (VMM pool artifact) - recompute from sincos
                return self._compute_sincos_2d_pos_embed(
                    runtime_height=runtime_height,
                    runtime_width=runtime_width,
                    embed_dim=embed_dim,
                    base_size=built_grid_h,  # base_size = grid_size at build resolution
                    interpolation_scale=1.0,
                    vae_scale=vae_scale,
                    patch_size=patch_size,
                )

        # Get the built positional embedding
        built_embed = None

        # Try to load from built_data (base64 encoded)
        if built_data is not None:
            import base64
            import numpy as np
            built_bytes = base64.b64decode(built_data)
            built_np = np.frombuffer(built_bytes, dtype=np.float32).reshape(1, built_seq, embed_dim)
            if not np.any(built_np != 0):
                built_np = None  # VMM pool artifact - skip zero data
            else:
                built_embed = built_np

        # Try to load from weights file
        if built_embed is None and weight_name in self._weights:
            built_embed = self._weights[weight_name]

        if built_embed is None:
            raise RuntimeError(
                f"ZERO FALLBACK: Cannot interpolate {weight_name} - "
                f"no build-time tensor found. Need traced_data in spec or loaded weight."
            )

        # Reshape to 2D grid: [1, seq, dim] -> [1, dim, h, w]
        if self.mode in ("triton", "triton_sequential"):
            return self._triton_side().interpolate_pos_embed(
                self, built_embed, (built_grid_h, built_grid_w), (runtime_grid_h, runtime_grid_w), embed_dim, runtime_seq)
        return self._torch_side().interpolate_pos_embed(
            self, built_embed, (built_grid_h, built_grid_w), (runtime_grid_h, runtime_grid_w), embed_dim, runtime_seq)

    # =========================================================================
    # Graph Loading
    # =========================================================================

    def load_graph(self, graph_path: Union[str, Path]) -> None:
        """
        Load TensorDAG as-is. NO transformation.

        Supports symbolic shapes.

        Args:
            graph_path: Path to graph.json (TensorDAG format)

        Raises:
            GraphStructureError: If format is not tensor_dag v2.x or v3.x
        """
        with open(graph_path, encoding="utf-8") as f:
            self._dag = json.load(f)
        self._graph_dir = str(Path(graph_path).parent)     # where its constants file lives (`stored_constants`)

        # Architectural integer constants of this component (profile.json
        # `config`: num_attention_heads, attention_head_dim, patch_size, …).
        # The engine-side twin of the build toolchain's de-collision
        # "occupied set": a literal equal to one of them in a shape list IS
        # the constant, never a length - the seq-length promotion must leave
        # it alone (2026-09-02, Allegro-TI2V: the head count 24 = text_len
        # 23 + 1 was injected as `text_len + 1`).
        self._config_constants = self._read_config_constants(Path(graph_path).parent / "profile.json")

        self._init_from_dag()

    @staticmethod
    def _read_config_constants(profile_path) -> set:
        """Integer constants > 1 of a component's profile.json `config`."""
        try:
            profile_path = Path(profile_path)
            if not profile_path.exists():
                return set()
            with open(profile_path, encoding="utf-8") as _pf:
                _cfg = (json.load(_pf) or {}).get("config") or {}
            return {v for v in _cfg.values()
                    if isinstance(v, int) and not isinstance(v, bool) and v > 1}
        except Exception:
            return set()

    def _resolve_config_constants(self) -> set:
        """The component's architectural ints, resolved from the extracted
        container (`<cache>/components/<name>/profile.json`) when the graph
        arrived as a dict (the factory path), else from the graph-path load."""
        cached = getattr(self, "_config_constants", None)
        if cached:
            return cached
        cache_path = getattr(self, "_cache_path", None)
        comp = getattr(self, "_component_name", None)
        if cache_path and comp:
            found = self._read_config_constants(Path(cache_path) / "components" / comp / "profile.json")
            if found:
                self._config_constants = found
                return found
        return cached or set()

    def _init_from_dag(self) -> None:
        """Initialize executor from loaded DAG."""
        assert self._dag is not None
        # Validate format
        format_type = self._dag.get("format", "")
        version = self._dag.get("version", "")

        if format_type != "tensor_dag":
            raise GraphStructureError(
                f"Expected format 'tensor_dag', got '{format_type}'.\n"
                f"Model graph invalid. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
            )

        if version != "0.1":
            raise GraphStructureError(
                f"Unsupported container version '{version}'.\n"
                f"Expected: 0.1\n"
                f"Model graph invalid. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
            )
        # tensor_dag format uses symbolic shapes
        self._symbolic_shapes_enabled = True
        from .shape_resolver import SymbolicShapeResolver
        symbolic_context = self._dag.get("symbolic_context", {})
        self._shape_resolver = SymbolicShapeResolver(symbolic_context)

        self._component_name = self._dag.get("component_name")

        # The graph's dtype, for the ATen branch's DtypeEngine (parsed to a
        # torch dtype in that branch only - R33: the Triton branch reads the
        # name through its own parser).
        graph_dtype_str = self._dag.get("torch_dtype", "")
        self._graph_dtype = None

        # DtypeEngine: single entry point for all dtype decisions.
        # AMP (Automatic Mixed Precision) is DISABLED for diffusion components
        # (transformer, VAE) in image/video families. These pipelines are designed
        # for pure fp16/bf16 - AMP's fp32↔fp16 oscillation at every layer creates
        # spatially-structured quantization noise that CFG amplifies into grid lines.
        # Text encoders KEEP AMP: T5/Gemma have residual accumulation that overflows fp16.
        # LLM family keeps AMP everywhere: RMSNorm pow→mean→rsqrt overflows without it.

        if self.mode not in ("triton", "triton_sequential"):
            DtypeEngine = self._torch_side("core.dtype.engine").DtypeEngine
            self._graph_dtype = self._torch_side("core.dtype.config").parse_dtype(graph_dtype_str) if graph_dtype_str else None
            amp_enabled = self._should_enable_amp()
            compute_dtype = self._placement_torch_dtype()
            # A component PLACED ON THE HOST computes in fp32, whatever the
            # model's dtype. Half precision on CPU is not an optimisation
            # there - x86 has no native fp16 arithmetic, so PyTorch emulates
            # it. Measured 2026-09-04 on this host:
            #
            #     matmul  512x512   fp32   0.95 ms    fp16   178.73 ms   (188x)
            #     matmul 1024x1024  fp32   2.23 ms    fp16  3008.11 ms  (1349x)
            #
            # And coverage is thin on top of being slow: _weight_norm_interface,
            # reflection_pad1d and exp-on-ComplexHalf all raise "not implemented
            # for 'Half'" on CPU while working in fp16 on CUDA. PyTorch's own
            # CPU autocast uses bfloat16 for exactly this reason.
            #
            # So this is decided at PLAN time, where the placement is known,
            # rather than op by op - one decision, no per-call cost, and every
            # op covered at once instead of a list that grows by one failure at
            # a time. Reached by lazy_sequential / cpu_execution / cpu_streaming
            # and by zero3 offload.
            # The engine is built here, BEFORE the constants load (they are
            # converted through it) and before the graph-rewriting passes;
            # its precision contract is set AFTER those passes, on the graph
            # the engines execute (see the block below the passes).
            self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids = \
                False, frozenset(), frozenset()
            self._dtype_engine = DtypeEngine(compute_dtype, graph_dtype=self._graph_dtype,
                                             amp_enabled=amp_enabled,
                                             hardware=(self.vendor, self.arch), device=self.device)
        else:
            self._dtype_engine = None  # Triton uses TritonDtypeEngine in sequence.py

        # DAG loaded silently - stats available via _dag

        # Load constants embedded in graph (buffers like pos_embed)
        self._load_constants_from_graph()

        # Fix SDPA double-scaling from PyTorch's decomposition + pattern reassembly
        self._normalize_sdpa_scaling()

        # Record, per SDPA op, whether its K arrives already transposed.
        self._mark_sdpa_k_layout()

        # MoE Fusion Pass: detect and fuse MoE expert subgraphs BEFORE any execution.
        # CRITICAL: This runs for ALL modes (compiled, native, triton).
        # Without fusion, MoE models use hardcoded build-time routing indices → garbage output.
        from .graph.moe_choice_routing import run_moe_and_gdr_fusion
        self._dag = run_moe_and_gdr_fusion(self._dag, self.family, getattr(self, '_moe_norm_topk_prob', True), _branch_door.names('neurotax', '', 'moe_tokens')[0]())

        # ORDER MATTERS HERE. fusion_horizontal runs FIRST because it
        # REWRITES the graph, emitting one `aten::cat` of constant
        # weights per fused group. Those concats are computable from
        # parameters alone, which is exactly const_fold's definition of
        # foldable - so planning const_fold afterwards hoists every one
        # of them to bind time through machinery both engines already
        # have. Reversed, the concat would be paid on every forward on
        # weight-sized tensors and the fusion could cost more than it
        # saves.
        # fusion_horizontal (Phase 3, rung 2): OPT-IN
        # (NBX_OPTIM_FUSION_HORIZONTAL=1) until its full-zoo byte gate
        # passes. Planner only annotates; each mode lowers by
        # concatenating the group's constant weights once at bind and
        # reading column bands of one wider mm. Runs AFTER cse so the
        # sibling sources are already canonicalised.
        # fusion_vertical (Phase 3): OPT-IN (NBX_OPTIM_FUSION_VERTICAL=1)
        # until its full-zoo byte gate passes. Planner only annotates
        # (dag["_optim_fusion_vertical"]); the triton engine lowers at
        # compile Phase -0.28, the compiled engine ignores (D2-legit),
        # sequential paths are oracles and never lower annotations.
        # Planning vertical fusion here (before const_fold planning) is
        # free because neither planner reads the other's annotation
        # (const_fold.py does not read _optim_fusion_vertical and
        # plan_fusion_vertical does not read _optim_const_fold), and at
        # compile the triton emitter lowers on the live ops after the
        # const_fold partition is extracted.
        from neurobrix.core.fusion import FusionEngine
        _fp = FusionEngine().plan(self._dag)
        if _fp.applied_horizontal_removed or _fp.horizontal_groups or _fp.vertical_groups:
            _log.debug(f"[FusionEngine] h={_fp.horizontal_groups} removed={_fp.applied_horizontal_removed} v={_fp.vertical_groups} ({self._component_name})")

        # OptimizationEngine hook (Phase 2, scoping doc D1): THE choke
        # point where passes annotate the ONE in-memory graph all four
        # modes consume - after MoE fusion, before any engine-specific
        # state. const_fold is OPT-IN (NBX_OPTIM_CONST_FOLD=1) until its
        # full-zoo byte gate passes; the planner only annotates
        # (dag["_optim_const_fold"]) - each mode lowers at its own
        # compile/bind step.
        if os.environ.get("NBX_OPTIM_CONST_FOLD") == "1":
            from neurobrix.core.optim.passes.const_fold import (
                PLAN_KEY, plan_const_fold)
            _cf_plan = plan_const_fold(self._dag)
            if _cf_plan:
                self._dag[PLAN_KEY] = _cf_plan
                # Activation evidence for ON-vs-OFF gates: a gate run
                # must PROVE the ON arm was on, never assume it.
                _log.debug(f"[Optim] const_fold: {len(_cf_plan['op_uids'])} ops "
                           f"-> {len(_cf_plan['frontier_tids'])} bind-time "
                           f"constants ({self._component_name})")

        # State engine step 4: the inputs the container declares invariant for this component (topology.json `state`,
        # kind `invariant`), stamped on the dag for both engines' sequences to plan from at compile.
        self._stamp_invariant_inputs()

        # dead_code (Phase 3, rung 4): OPT-IN (NBX_OPTIM_DEAD_CODE=1).
        # The ENGINE-side counterpart of R19's build-side prune, and not
        # redundant with it: R19 has only been applied to six rebuilt
        # models, the loaded graph is post-MoE-fusion, and a build that
        # arrives from the hub cannot be rebuilt. Same contract as
        # R19 - side-effecting ops and random draws are ROOTS, because
        # tid-reachability is not liveness.
        if os.environ.get("NBX_OPTIM_DEAD_CODE") == "1":
            from neurobrix.core.optim.passes.dead_code import (
                PLAN_KEY as _DC_KEY, plan_dead_code)
            _dc_plan = plan_dead_code(self._dag)
            if _dc_plan:
                self._dag[_DC_KEY] = _dc_plan
                _dc_order = [u for u in self._dag.get("execution_order", [])
                             if u not in set(_dc_plan["dead_uids"])]
                self._dag["execution_order"] = _dc_order
                _log.debug(f"[Optim] dead_code: {_dc_plan['n_ops']} unreachable "
                           f"ops left the sequence, retained "
                           f"{_dc_plan['retained_writes']} in-place writes + "
                           f"{_dc_plan['retained_rng']} random draws "
                           f"({self._component_name})")

        # algebraic (Phase 3, rung 3): OPT-IN (NBX_OPTIM_ALGEBRAIC=1)
        # until its full-zoo byte gate passes. Removes operations whose
        # output IS their input - full-range slices, views/expands to
        # the shape the tensor already has. Emits the same alias-shaped
        # plan as cse so both share one lowering. Floating-point
        # "identities" (x*1, x/1, x+0) are counted and deliberately NOT
        # removed: they belong to `cancellation` under a drift gate.
        # Precision contract of THIS component - resolved AFTER every pass
        # that rewrites the graph (attention rescale normalisation, expert
        # fusion, horizontal fusion, dead code): the calibration record is
        # signed and its islands walked on the graph the engines execute,
        # not on the build as loaded (doctrine review 2026-09-05: a record
        # signed on the rewritten graph was refused at every later load).
        if self._dtype_engine is not None:
            self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids = \
                self._resolve_fp16_activation_policy(self._dtype_engine.compute_dtype)
            self._dtype_engine.set_precision_contract(
                self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids)

        if os.environ.get("NBX_OPTIM_ALGEBRAIC") == "1":
            from neurobrix.core.optim.passes.algebraic import (
                PLAN_KEY as _ALG_KEY, plan_algebraic)
            _alg_plan = plan_algebraic(self._dag)
            if _alg_plan:
                self._dag[_ALG_KEY] = _alg_plan
                _log.debug(f"[Optim] algebraic: {_alg_plan['n_ops']} identity "
                           f"ops aliased away, "
                           f"{_alg_plan['floating_identities_seen']} floating "
                           f"identities left to cancellation "
                           f"({self._component_name})")

        # cse (Phase 3): OPT-IN (NBX_OPTIM_CSE=1) until its full-zoo
        # byte gate passes. Planner only annotates (dag["_optim_cse"]);
        # each mode lowers by skipping the dropped ops and reading the
        # kept op's outputs in their place. Deferred until now for a
        # measured reason that EXPIRED: the per-op dispatch tax used to
        # drown the removed compute, and frozen-plan replay plus
        # per-bucket graph capture crushed that floor - a removed op is
        # now removed work AND one fewer captured node.
        if os.environ.get("NBX_OPTIM_CSE") == "1":
            from neurobrix.core.optim.passes.cse import (
                PLAN_KEY as _CSE_KEY, plan_cse)
            _cse_plan = plan_cse(self._dag)
            if _cse_plan:
                self._dag[_CSE_KEY] = _cse_plan
                _log.debug(f"[Optim] cse: {_cse_plan['n_ops']} redundant ops "
                           f"aliased onto their first computation, "
                           f"{_cse_plan['barriers']} mutation barriers "
                           f"({self._component_name})")

        self._apply_sequential_spatial_promotion()

        # Pre-compile dispatch table for Triton mode
        # Only needed for Triton mode - native mode bypasses classification entirely
        # _precompile_dispatch_table removed - old triton dispatch path eliminated

        # DtypeEngine handles mixed precision at the op level.
        # No DAG rewriting needed - graph annotations stay as-is (from build).
        # Weights loaded at Prism dtype. DtypeEngine wraps each op at compile time:
        # - Stability ops (softmax, rsqrt, layer_norm): upcast to fp32, recast after
        # - Compute ops (mm, bmm, conv): ensure inputs in compute_dtype
        # - All others: passthrough

        # COMPILED MODE: Lazy compile on first execution.
        # Interceptors (KV cache) and persistent tensors (hidden states) are registered
        # after __init__. Compiling here wastes time - it gets recompiled on interceptor
        # registration. Instead, _execute_compiled_graph() handles: _compiled_seq is None → compile.

    def _stamp_invariant_inputs(self) -> None:
        """dag[_state_invariant_inputs] = the input tensor ids the container declares invariant for this component
        (core/optim/passes/invariant.invariant_input_names over topology.json). Nothing when the executor knows no
        container (a synthetic graph) or the container declares none."""
        cache_path = getattr(self, "_cache_path", None)
        if not cache_path:
            return
        from pathlib import Path as _P
        from neurobrix.core.optim.passes.invariant import stamp_dag
        tp = _P(cache_path) / "topology.json"
        if not tp.is_file():
            return
        with open(tp, encoding="utf-8") as f:
            topo = json.load(f)
        stamp_dag(self._dag, topo, self._dag.get("component_name") or self._component_name)

    def release_invariant_state(self) -> None:
        """Drop the invariant state this component's sequence kept (the end of a request)."""
        for seq in (getattr(self, "_compiled_seq", None), getattr(self, "_triton_seq", None)):
            if seq is not None and hasattr(seq, "release_invariant_state"):
                seq.release_invariant_state()

    def _registry_model_name(self):
        """Registry key of this executor's model - see precision_contract."""
        from neurobrix.core.runtime.precision_contract import registry_model_name
        return registry_model_name(getattr(self, "_cache_path", None))

    def precision_contract(self, compute_dtype, supports_op_pins: bool = True, at_compile: bool = False,
                           measure: bool = False) -> tuple:
        """(activations_fp16_safe, fp32_op_uids, narrow_op_uids): a streamed piece's is its
        component's, resolved through its base on the whole graph at the caller's compute dtype
        (`_contract_from`); anything else resolves its own (`precision_contract.resolve`). The
        ONE entry every engine's resolve site goes through - compiled and sequential at graph
        load, triton and triton-sequential at compile.

        `at_compile` (the Triton sequence's compile): the contract its FIRST compile resolved is kept and served to
        every later one. The compile rewrites the graph in place (its fusions and eliminations, made idempotent over
        a recompile), so a component compiled again after its release resolved on the rewritten graph, whose
        signature no calibration record matches: the conservative contract, fp32 activations (DeepSeek-Coder-V2-Lite's
        second `run --turns` turn stopped on a certified-only miss, 2026-11-08). The plan's own pins, which may grow
        between two compiles, are merged after. `measure`: a component with no usable record is measured by this
        run (`precision_contract.resolve`)."""
        if self._contract_from is not None:
            safe, pins, narrow = self._contract_from.precision_contract(compute_dtype, supports_op_pins,
                                                                        measure=measure)
        else:
            from neurobrix.core.runtime.precision_contract import resolve
            kept = self.__dict__.setdefault("_contract_at_first_compile", {}) if at_compile else None
            key = (str(compute_dtype), bool(supports_op_pins))
            if kept is not None and key in kept:
                safe, pins, narrow = kept[key]
            else:
                safe, pins, narrow = resolve(getattr(self, "_cache_path", None), self._component_name,
                                             getattr(self, "_dag", None), compute_dtype=compute_dtype,
                                             supports_op_pins=supports_op_pins, measure=measure)
                if kept is not None:
                    kept[key] = (safe, pins, narrow)
        plan = self._plan_fp32_pins
        if not plan:
            return safe, pins, narrow
        return safe, frozenset(pins) | plan, frozenset(narrow) - plan

    def _resolve_fp16_activation_policy(self, compute_dtype) -> tuple:
        """(activations_fp16_safe, fp32_op_uids, narrow_op_uids) for the DtypeEngine - the
        shared resolver in core/runtime/precision_contract.py: the component's
        calibration record (islands measured on the conservative path) or the
        conservative default. This is the compiled / sequential consumer, with
        per-op islands. While a calibration runs, the component's census is
        bound to this graph so the record can be written at the end; a
        component with no usable record is measured by this run (`measure`)."""
        return self.precision_contract(compute_dtype, measure=getattr(self, "mode", None) in _branch_door.PYTORCH_MODES)

    def _placement_torch_dtype(self):
        """The dtype this component computes in and holds its data in, on the
        ATen branch: the plan's dtype on a card, fp32 on a host placement -
        one decision (`compute_dtype_for_placement`) read by the dtype engine,
        the weight loader, the resolver's leaf alignment, the input and
        constant conversions, and the compiled sequence alike, so a
        host-placed component never meets operands of two dtypes (the PyTorch branch's
        `placement_torch_dtype`)."""
        return self._torch_side().placement_torch_dtype(self)

    def _torch_side(self, path: str = "core.runtime.graph_executor_torch"):
        """The PyTorch branch's module `neurobrix.pytorch.<path>` for this executor's mode, through the branch door
        (by default the executor's own PyTorch half, `pytorch/core/runtime/graph_executor_torch`, whose functions
        take the executor as `self`). A Triton mode is refused by name: its path never reaches the PyTorch branch."""
        if self.mode not in _branch_door.PYTORCH_MODES:
            raise RuntimeError(f"ZERO FALLBACK: the executor's torch path ({path}) is the PyTorch branch's (modes "
                               f"{sorted(_branch_door.PYTORCH_MODES)}); mode {self.mode!r} runs the Triton branch")
        brick, _, sub = path.partition(".")
        return _branch_door.module(brick, sub, mode=self.mode)

    def _triton_side(self, path: str = "core.runtime.graph_executor_triton"):
        """The Triton branch's module `neurobrix.triton.<path>` for this executor's mode, through the branch door."""
        if self.mode not in _branch_door.TRITON_MODES:
            raise RuntimeError(f"ZERO FALLBACK: the executor's triton path ({path}) is the Triton branch's (modes "
                               f"{sorted(_branch_door.TRITON_MODES)}); mode {self.mode!r} runs the PyTorch branch")
        brick, _, sub = path.partition(".")
        return _branch_door.module(brick, sub, mode=self.mode)

    def _should_enable_amp(self) -> bool:
        """Determine whether AMP should be enabled for this component.

        AMP is required for precision: RMSNorm's pow→mean→rsqrt chain,
        group_norm accumulation, and softmax all need fp32 compute.

        MPS: AMP stays ON (same rules as CUDA). Mixed-dtype safety at op
        boundaries is handled by FP16 ops (_make_lower_precision_wrapper)
        which cast inputs to compute_dtype. fp32 only flows through
        single-input ops (pow, mean, rsqrt) where no dtype mismatch occurs.
        """
        # Diagnostic, read-only (default off): NBX_DISABLE_AMP=1 runs the
        # component in uniform compute_dtype (no AMP fp32 upcast) to mirror a
        # vendor pipeline executed with a plain torch_dtype=float16 forward.
        if os.environ.get("NBX_DISABLE_AMP") == "1":
            return False
        return True

    #: Ops that carry a tensor through without changing which axis is which.
    _SDPA_LAYOUT_PASSTHROUGH = frozenset({
        "aten::expand", "aten::clone", "aten::contiguous", "aten::_to_copy",
        "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::mul",
        "aten::div", "aten::to", "aten::detach",
    })

    _SDPA_OP_TYPES = (
        "aten::scaled_dot_product_attention",
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_cudnn_attention",
        "aten::_scaled_dot_product_attention_math",
    )

    def _sdpa_layout_kwargs(self, op_type: str, attrs: dict, func) -> dict:
        """The recorded K/V layout, for a callable that can receive it.

        Interceptors reached WITHOUT a compile step (the ATen sequential
        engine, the triton-sequential loop) get the layout here, because
        there is no `op.func` to bind it onto. A per-op_uid interceptor is
        usually a tiling hook with a fixed signature, so the parameter is
        offered only when the callable declares it or takes **kwargs - a
        layout nobody can receive is not worth a TypeError.
        """
        if op_type not in self._SDPA_OP_TYPES or "nbx_k_pre_transposed" not in (attrs or {}):
            return {}
        try:
            import inspect
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):                  # pragma: no cover
            return {}
        takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        out = {}
        if takes_any or "k_pre_transposed" in params:
            out["k_pre_transposed"] = bool(attrs["nbx_k_pre_transposed"])
        if takes_any or "v_pre_transposed" in params:
            out["v_pre_transposed"] = bool(attrs.get("nbx_v_pre_transposed", False))
        return out

    def _mark_sdpa_k_layout(self) -> None:
        """Record on every SDPA op whether its K input arrives transposed.

        PyTorch's SDPA math decomposition computes `Q @ K.transpose(-2,-1)`,
        so a built graph hands the attention op a K in (batch, heads,
        head_dim, seq) rather than (batch, heads, seq, head_dim). Every
        engine has to put it back - and until now each one recognised the
        situation by comparing shapes at run time:

            k.shape[-2] == q.shape[-1] and k.shape[-1] != q.shape[-1]

        That test is undecidable exactly when the sequence length equals the
        head dimension. TinyLlama's head_dim is 64, so at a prompt of 64
        tokens the correction silently did not fire, K stayed transposed,
        and the model answered a different question - measured 2026-09-07 on
        Apple: the last-position logits went to argmax 29892 at 6.41 against
        the float64 oracle's 3864 at 22.36, |delta| 23.27 across the vocabulary,
        while 63 and 65 tokens were exact to 0.02. Both branches carried it,
        because both were sniffing the same ambiguous shapes.

        The graph knows the answer without guessing: the transpose is IN it.
        This pass walks K's producer chain and counts the transposes of the
        last two axes; an odd count means K is pre-transposed. The built
        shapes cross-check the walk whenever the build itself is
        unambiguous, and a disagreement raises rather than picks a side.
        On a graph cut for layer_streaming, a seam ends the chain inside the
        piece: the walk then takes the layout the whole graph recorded
        (`core/runtime/graph/sdpa_layout.py`).
        """
        assert self._dag is not None
        mark_sdpa_layout(self._dag, self._SDPA_OP_TYPES, self._SDPA_LAYOUT_PASSTHROUGH)

    def _normalize_sdpa_scaling(self) -> None:
        """
        Fix SDPA double-scaling caused by PyTorch's SDPA math decomposition.

        PyTorch decomposes F.scaled_dot_product_attention(Q, K, V, scale=s) into:
          Q_scaled = Q * sqrt(s)    # Pre-scale Q for numerical stability
          K_scaled = K * sqrt(s)    # Pre-scale K
          scores = Q_scaled @ K_scaled^T  # Already scaled by s
          output = softmax(scores) @ V

        When the builder's pattern reassembly reconstructs SDPA, it may keep the
        pre-scaling mul ops AND set scale=s in the SDPA attributes. This causes
        double-scaling: total = sqrt(s)^2 * s = s^2 instead of s.

        Detection: For each SDPA op with scale=s, build Q and K inputs back through
        passthrough ops (expand, clone, _to_copy, transpose). If both arrive at mul
        ops with scalars whose product ≈ s, the pre-scaling is redundant.

        Fix: Set the pre-scaling mul scalars to 1.0 (neutralize them).
        """
        assert self._dag is not None
        dag_ops = self._dag.get("ops", {})

        # Build tensor_id → producer op_uid mapping
        tensor_to_producer: Dict[str, str] = {}
        for uid, op in dag_ops.items():
            for tid in op.get("output_tensor_ids", []):
                tensor_to_producer[tid] = uid

        # Ops that pass values through without changing them (for building)
        _PASSTHROUGH = frozenset({
            "aten::expand", "aten::clone", "aten::contiguous",
            "aten::_to_copy", "aten::view", "aten::_unsafe_view",
            "aten::unsqueeze", "aten::transpose",
        })

        def _trace_to_mul(tensor_id: str) -> Optional[str]:
            """Trace back through passthrough ops to find a producer mul op."""
            tid = tensor_id
            for _ in range(8):  # Max depth
                producer_uid = tensor_to_producer.get(tid)
                if producer_uid is None:
                    return None
                producer_op = dag_ops[producer_uid]
                if producer_op["op_type"] == "aten::mul":
                    return producer_uid
                if producer_op["op_type"] in _PASSTHROUGH:
                    in_tids = producer_op.get("input_tensor_ids", [])
                    if in_tids:
                        tid = in_tids[0]
                    else:
                        return None
                else:
                    return None
            return None

        def _get_mul_scalar(op: Dict[str, Any]) -> Optional[float]:
            """Extract the scalar value from a mul op's attributes."""
            for arg in op.get("attributes", {}).get("args", []):
                if arg.get("type") == "scalar" and isinstance(arg.get("value"), (int, float)):
                    return float(arg["value"])
            return None

        neutralized = 0
        for uid, op in dag_ops.items():
            if op["op_type"] != "aten::scaled_dot_product_attention":
                continue

            attrs = op.get("attributes", {})
            scale = attrs.get("kwargs", {}).get("scale") or attrs.get("scale")
            if not isinstance(scale, (int, float)) or scale <= 0:
                continue

            in_tids = op.get("input_tensor_ids", [])
            if len(in_tids) < 3:
                continue

            # Build Q (input[0]) and K (input[1]) back to their producer mul ops
            q_mul_uid = _trace_to_mul(in_tids[0])
            k_mul_uid = _trace_to_mul(in_tids[1])
            if q_mul_uid is None or k_mul_uid is None:
                continue

            q_scalar = _get_mul_scalar(dag_ops[q_mul_uid])
            k_scalar = _get_mul_scalar(dag_ops[k_mul_uid])
            if q_scalar is None or k_scalar is None:
                continue

            # Check if pre-scaling product ≈ SDPA scale (double-scaling pattern)
            product = q_scalar * k_scalar
            if abs(product - scale) / max(abs(scale), 1e-10) < 0.01:
                # Neutralize pre-scaling by setting mul scalars to 1.0
                for arg in dag_ops[q_mul_uid]["attributes"]["args"]:
                    if arg.get("type") == "scalar":
                        arg["value"] = 1.0
                for arg in dag_ops[k_mul_uid]["attributes"]["args"]:
                    if arg.get("type") == "scalar":
                        arg["value"] = 1.0
                neutralized += 1

        if neutralized > 0:
            logging.getLogger(__name__).debug(
                f"[GraphExecutor] Normalized SDPA scaling: neutralized {neutralized * 2} "
                f"pre-scaling mul ops across {neutralized} attention layers"
            )

    def _compile_execution_sequence(self) -> None:
        """Pre-compile the DAG into a CompiledSequence (the PyTorch branch's `compile_execution_sequence`)."""
        self._torch_side().compile_execution_sequence(self)

    def load_graph_from_dict(self, dag: Dict[str, Any]) -> None:
        """
        Load TensorDAG from dict (already parsed).

        Supports symbolic shapes.
        Useful when DAG is already loaded by caller.
        """
        self._dag = dag
        self._apply_sequential_spatial_promotion()
        self._init_from_dag()

    def _apply_sequential_spatial_promotion(self) -> None:
        """R30: give the pytorch op-by-op sequential dispatcher the same
        spatial-symbol promotion that CompiledSequence (compiled) and
        core/runtime/graph/promotion.py (triton / triton_sequential) already apply.

        Without it, view/reshape/expand/_unsafe_view shape args keep the FROZEN
        build spatial dims (e.g. the Mochi VAE unflatten target
        [1, T, 28, 44, 2048] where 28 = 2*s_height(14), 44 = 2*s_width(22)),
        so at any runtime resolution != build the op-by-op oracle crashes
        ("shape [1,9,28,44,-1] invalid for input of size ...") while the other
        three modes adapt. _spatial_promotion_pass rewrites those literals to
        the scaled height/width symbols, so the resolver substitutes the runtime
        value. Idempotent (skips args already carrying symbol refs) and inert on
        graphs with no height/width symbols (LLMs, audio), so it only changes
        multi-resolution diffusion sequential runs. Scoped to mode=="sequential":
        the compiled/triton paths run their own copy of the same single-source
        pass, kept untouched here for byte-identical anti-reg.
        """
        if self.mode != "sequential" or not isinstance(self._dag, dict):
            return
        from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass
        sc = self._dag.get("symbolic_context", {}) or {}
        _spatial_promotion_pass(
            self._dag,
            self._dag.get("tensors", {}),
            self._dag.get("ops", {}),
            sc.get("symbols", {}),
            set(), set(),
        )

    # =========================================================================
    # Weight Loading
    # =========================================================================

    def consumed_weight_names(self) -> Optional[set]:
        """The weight names some op in THIS graph actually reads.

        A BLOCK parameter that no op consumes cannot be read during execution
        - the engine replays `execution_order` and nothing else - so loading
        it is pure cost. (A non-block one can: the flow handler reads the
        token embedding, the head and the norms by name, outside the graph;
        `consumed_in_loader_space` keeps those whatever this set says.) Measured 2026-09-09 on DeepSeek-Coder-V2-Lite: 2169 of
        5371 parameters have no consumer, **11781 MB of 30638**, 38% of the
        component. They are MoE experts the build never routed to; the graph
        holds a `mm` per expert it did route to, and none for the rest.

        Computed from the FINAL dag, after any fusion pass, so a transform
        that rewrites which tensors an op reads is reflected rather than
        second-guessed.

        Returns None when the graph cannot answer - no dag, no tensors, or no
        parameter carries a `weight_name`. None means "load everything",
        which is what every caller did before this existed. That direction is
        the safe one: loading a weight that is never read costs memory, while
        skipping one that is read fails loudly at the first op that wants it.
        """
        if os.environ.get("NBX_LOAD_ALL_WEIGHTS") == "1":
            # Diagnostic escape: load every weight in the shards, as before
            # this existed. Its purpose is to make the change PROVABLE - run
            # the same prompt both ways and compare the bytes - not to give
            # anyone a way to avoid the question.
            return None
        dag = getattr(self, "_dag", None)
        if not isinstance(dag, dict):
            return None
        tensors = dag.get("tensors")
        ops = dag.get("ops")
        order = dag.get("execution_order")
        if not isinstance(tensors, dict) or not isinstance(ops, dict) or not order:
            return None

        consumed = set()
        for op_uid in order:
            op = ops.get(op_uid) or {}
            for tid in (op.get("input_tensor_ids") or []):
                t = tensors.get(tid)
                if t is not None and t.get("is_parameter"):
                    name = t.get("weight_name")
                    if name:
                        consumed.add(name)
        if not consumed:
            # A component with no parameters at all, or a graph that names
            # none of them: not a licence to skip everything.
            return None
        return consumed

    @staticmethod
    def consumed_in_loader_space(consumed, index_keys, graph_params, encodes=None,
                                 flow_reads=True):
        """The loader keys to load for a graph that consumes `consumed`.

        Three readers of the weight dict, three rules, all in the LOADER's
        key space (the index's names, not the graph's):

        * the graph - a loader key is wanted when the reconciliation the
          executor runs after loading (`bind_weight_keys`, the same
          function) binds it to a consumed name. `graph_params` is every
          parameter the graph names, consumed or not, because the
          reconcile's unique-suffix index is built over all of them;
        * the flow handler - it reads by name what the graph never
          consumes: the token embedding of a language model whose graph
          takes `inputs_embeds`, the head it projects logits with, a norm,
          an RNNT decoder's LSTM leaves. Every non-block key is loaded,
          whatever the graph says (blunt on purpose: a layer-streaming
          segment reloads the embedding and head with every segment). What the filter saves (MoE experts the
          build never routed to) lives inside blocks; what the flows read
          today carries no block segment - OBSERVED on the flows in the
          tree on 2026-09-13, not guaranteed by any gate: a flow that read
          a block weight by name outside the graph would meet None at its
          first read, loudly (ten triton cells of the suite that day:
          "requires embed_tokens weight");
        * the storage encoding - a consumed `X.weight` an int4 build stores
          as a triplet of keys the graph never names. The index says which
          dense name each encoded key `encodes`; `encodes` maps loader key
          to that name and the triplet is wanted through it (same day,
          `aten.mm::0` met None on the int4 builds).

        The reconcile after the load runs the same function over the
        loaded subset, in loader order. The property the tests pin is that
        every consumed name binds after the filtered load on the fixtures
        they carry; it is not proven for every index shape. Where the
        binding is ambiguous the safe direction is to load."""
        if consumed is None:
            return None
        from neurobrix.nbx.weight_presence import is_block_key   # torch-free
        encodes = encodes or {}
        probe = {wk: encodes.get(wk, wk) for wk in index_keys}
        probed = list(dict.fromkeys(probe.values()))          # index order, once
        binding = GraphExecutor.bind_weight_keys(set(graph_params), probed)
        if binding is None:
            # Every probed key is already a graph name, or no pass bound
            # anything: the reconcile leaves the dict alone, the binding is
            # the identity.
            binding = {k: k for k in probed}
        consumed_keys = {wk for name, wk in binding.items() if name in consumed}
        # A consumed name no pass binds is found at bind time by its longest
        # trailing suffix among the loaded keys (`_execute_compiled_graph`);
        # load that key. Wan2.1's text encoder names `encoder.token_embed.weight`
        # beside `token_embed.weight`, the only key: the reconcile is the
        # identity and a segment without flow reads loaded nothing for it.
        probed_set = set(probed)
        for name in consumed:
            if name not in binding and name not in probed_set:
                key = GraphExecutor.resolve_by_trailing_suffix(name, probed_set)
                if key is not None:
                    consumed_keys.add(key)
        wanted = set()
        for wk in index_keys:
            if probe[wk] in consumed_keys:
                wanted.add(wk)
            elif flow_reads and not is_block_key(wk):
                wanted.add(wk)
        return wanted

    @staticmethod
    def resolve_by_trailing_suffix(name, keys):
        """The key the executor binds graph name `name` to at bind time:
        `name` itself, else its longest proper trailing dotted suffix in
        `keys`; None when neither is there. One rule for the executor and
        for the loader filter that must load what it will look up."""
        if name in keys:
            return name
        parts = name.split('.')
        for i in range(1, len(parts)):
            cand = '.'.join(parts[i:])
            if cand in keys:
                return cand
        return None

    @staticmethod
    def binding_of_the_loaded(consumed, index_keys, graph_params, encodes=None,
                              flow_reads=True):
        """The binding the post-load reconcile must apply: name → loaded key,
        computed over the WHOLE index before the load. Recomputed over the
        filtered dict it would fail pass 0's coverage test (the unconsumed
        block params are gone on purpose) and fall to the suffix heuristics
        that mis-bind repeated layers - review of 2026-09-13. Keys the filter
        keeps but no pass binds stay under their own name."""
        encodes = encodes or {}
        probe = {wk: encodes.get(wk, wk) for wk in index_keys}
        probed = list(dict.fromkeys(probe.values()))
        binding = GraphExecutor.bind_weight_keys(set(graph_params), probed) \
            or {k: k for k in probed}
        wanted = GraphExecutor.consumed_in_loader_space(consumed, index_keys, graph_params, encodes,
                                                        flow_reads)
        loaded = {probe[wk] for wk in wanted}
        out = {name: wk for name, wk in binding.items() if wk in loaded}
        for wk in loaded:
            if wk not in out.values():
                out[wk] = wk
        return out

    def _consumed_in_loader_space(self, consumed, nbx_path, component):
        if consumed is None:
            return None
        index = os.path.join(str(nbx_path), "components", component, "weights_index.json")
        try:
            with open(index, encoding="utf-8") as f:
                tensors = json.load(f).get("tensors") or {}
        except (OSError, ValueError):
            # No index to read (an archive path, or a container without one):
            # the graph's names cannot be joined to the loader's, and handing
            # the graph-space set to a loader that filters by exact membership
            # is the Wan2.2 failure again. Load everything - the safe direction; both loaders
            # then refuse, by name, weight shards that come without their index.
            self._pending_weight_binding = None
            return None
        encodes = {k: v["encodes"] for k, v in tensors.items()
                   if isinstance(v, dict) and v.get("encodes")}
        keys = list(tensors.keys())
        # A piece binds over its COMPONENT's parameters, as the reconcile's suffix index requires
        # (`consumed_in_loader_space`). Over a piece's own set a lone `head.weight` the index lacks
        # (a tied head, put on the base by the flow) found the bare suffix `weight` unique and was
        # bound to the last key walked: canary-qwen streamed, a value projection as its head.
        src = self._component_from if self._component_from is not None else self
        params = src._graph_param_names()
        self._pending_weight_binding = self.binding_of_the_loaded(
            consumed, keys, params, encodes, self._flow_reads_weights)
        return self.consumed_in_loader_space(consumed, keys, params, encodes,
                                             self._flow_reads_weights)

    def load_flow_read_weights(self, nbx_path, component, keys=None) -> int:
        """Load the component's NON-BLOCK weights onto this executor, and nothing else.

        For a `layer_streaming` base executor: its pieces hold the weights their ops read, and
        the flow reads the token embedding (and, per flow, a head or a norm) BY NAME from this
        executor, outside the graph (`_get_embed_weight`, the audio-LLM stage, the triton
        session). The loader's rule for a whole component already keeps every non-block key for
        exactly that reader (`consumed_in_loader_space`); a weightless base broke it - the
        Mac's 30 "requires embed_tokens weight" refusals. `_load_args` is left unset on purpose,
        so a later rewrite (`set_moe_config`) does not load the whole component onto the base.
        Idempotent: a key already held is not loaded again. `keys`, when given, is the
        component's non-block set already read (`non_block_keys`). Returns the number loaded."""
        if keys is None:
            keys = self.non_block_keys(nbx_path, component)
        held = self._weights or {}
        keys = {k for k in keys if self._held_as(k, held, self.mode) is None}   # idempotent, encoded too
        if not keys:
            return 0
        if self.mode in ("triton", "triton_sequential"):
            self._load_weights_triton(nbx_path, component, None, only=keys)   # one device: no shard map
        else:
            self._load_weights_native(nbx_path, component, None, only=keys)
        return len(keys)

    @staticmethod
    def non_block_keys(nbx_path, component) -> set:
        """The component's non-block weight keys (`is_block_key`), read from its index. An
        unreadable index is refused: the base cannot be told what the flow reads."""
        from neurobrix.nbx.weight_presence import is_block_key   # torch-free
        index = os.path.join(str(nbx_path), "components", component, "weights_index.json")
        with open(index, encoding="utf-8") as f:
            return {k for k in (json.load(f).get("tensors") or {}) if not is_block_key(k)}

    @staticmethod
    def _held_as(key, weights, mode):
        """The name under which `weights` holds the loader key `key`, or None: the key itself,
        or - for an encoded build, which runs on the Triton engine only (`mode`) - the `<base>.weight`
        its storage leaf was assembled into (`assemble_quantized` folds `.qweight`/`.scales`/`.qmins`
        into one tensor). A PyTorch run asks the library nothing (red line 34)."""
        if key in weights and key != "_arenas":
            return key
        if mode not in ("triton", "triton_sequential"):
            return None
        return _branch_door.module("core", "runtime.graph_executor_triton", mode=mode).held_as_quantized(key, weights)

    def _borrow(self, only):
        """Split a load set: the keys this executor's lender already holds (taken by reference,
        under the name the lender holds them - an encoded triplet as its assembled tensor) and
        the rest (loaded). A piece and its base then hold ONE copy of a non-block weight."""
        lender = getattr(self._borrow_from, "_weights", None) if self._borrow_from is not None else None
        if not lender or only is None:
            return only, {}
        taken, keep = {}, set()
        for k in only:
            name = self._held_as(k, lender, self.mode)
            if name is None:
                keep.add(k)
            else:
                taken[name] = lender[name]
        # A parameter no loaded key fills, held by the lender under the graph's own name: what
        # the flow put on the base (a tied head, `audio_llm`), taken as the whole run reads it.
        bound = set(getattr(self, "_pending_weight_binding", None) or ())
        for tid in (getattr(self, "_dag", None) or {}).get("tensors", {}):
            name = tid[7:] if tid.startswith("param::") else None
            if name and name not in bound and name not in taken and name in lender:
                taken[name] = lender[name]
        return keep, taken

    def _krsc_loader_keys(self, loader_keys) -> Optional[set]:
        return self._triton_side().krsc_loader_keys(self, loader_keys)

    def _graph_param_names(self) -> set:
        """Every parameter and buffer the graph names - the set the
        reconciliation binds loader keys against."""
        names = set()
        for tid in (self._dag or {}).get("tensors", {}):
            if tid.startswith("param::"):
                names.add(tid[7:])
            elif tid.startswith("buffer::"):
                names.add(tid[8:])
        return names

    def load_weights(
        self,
        nbx_path: str,
        component: str,
        shard_map: Optional[Dict[str, str]] = None,
        host_held: Any = None,
    ) -> None:
        """
        Load weights from cache (extracted from NBX on first run). `host_held`: a streamed piece Prism holds in host RAM
        (the class attribute says how): its weights come from its host copy, read from the container at its first load.

        ARCHITECTURE (ZERO HARDCODE):
        - Weights stored as fp32 in cache (preserves precision)
        - self.dtype comes from Prism (embedded from hardware profile supports_dtypes)
        - Weights converted to self.dtype during load

        Uses shard_map from Prism for multi-GPU placement.
        Same lifecycle for both native and triton - only tensor FORMAT differs.
        """
        if self._component_from is not None:
            # A piece loads under its component's state AS IT IS NOW (`_component_from`).
            src = self._component_from
            self._runtime_height, self._runtime_width = src._runtime_height, src._runtime_width
            self._component_handler = src._component_handler
        if os.environ.get("NBX_WEIGHTS_LOAD_TRACE"):
            import traceback as _tb_wl
            _log.debug(f"[WEIGHTS_LOAD] component={component} mode={self.mode}")
            _tb_wl.print_stack()
        self._load_args = {"nbx_path": nbx_path, "component": component, "shard_map": shard_map}
        self.host_held = host_held if not shard_map else None
        if self.mode in ("triton", "triton_sequential"):
            self._load_weights_triton(nbx_path, component, shard_map)
        else:
            self._load_weights_native(nbx_path, component, shard_map)

        # Weights changed - force rebind on next _execute_compiled_graph
        self._weights_bound = False
        self._fp32_constants_bound = False

        # Reload graph-embedded constants (RoPE cos/sin, inv_freq, etc.)
        # These are NOT in safetensors - they exist only in graph.json as base64 data.
        # Must reload on every weight load since cleanup() clears _weights entirely.
        self._load_constants_from_graph()

        # Compute runtime-resolved buffers (sincos 2D pos_embed). These are marked
        # `is_computable=True` in graph.json - the safetensors shards do not contain them -
        # and are built in both modes from the graph's own spec. A stored positional table
        # (a learned one) is read by the graph symbolically and is NEVER resized at load:
        # the legacy load-time rescale (component handler `prepare_weights`) reshaped any
        # weight named `pos_embed` to the request's patch grid, in this mode only (R30), and
        # broke a graph that indexes the table itself (CogVideoX-5b-I2V, 2026-10-05).
        if hasattr(self, "_computable_specs") and self._computable_specs:
            self._compute_computable_buffers()

        # The loader owns the fact that it loaded. Before, `_weights_loaded`
        # was set by whichever caller happened to remember (factory.py:439,
        # executor.py:1237) - a truth only this method knows, maintained from
        # outside it. A caller that forgot left the flag False on a fully
        # loaded executor, and the next `_ensure_weights_loaded` would load
        # the whole component a second time.
        self._weights_loaded = True

    def _split_expert_files(self, load_set, only, nbx_path=None, component=None, compute_dtype=None):
        """(the keys to load, the routed expert keys to map from the files) for this load."""
        if only is not None:
            return load_set, set()
        from neurobrix.core.runtime.expert_files import resolved_cache_path, split_expert_files
        mode = getattr(self, "mode", None)
        dtype_reader = _branch_door.names("strategies", "expert_store", "expert_dtype_reader", mode=mode)[0]() if mode not in (None, "") else None
        load, mapped, homes = split_expert_files(
            getattr(self, "_dag", None), getattr(self, "_pending_weight_binding", None), load_set,
            resolved_cache_path(nbx_path, getattr(self, "_cache_path", None)),
            component or getattr(self, "_component_name", "?"),
            getattr(self, "_expert_files", False), getattr(self, "expert_host_pinned_mb", None),
            getattr(self, "expert_host_homes", None),
            compute_dtype=compute_dtype if compute_dtype is not None else getattr(self, "dtype", None),
            dtype_reader=dtype_reader)
        if homes is not None:
            self._expert_homes, self._expert_file_keys = homes, set(mapped)
        return load, mapped

    def _expert_file_views(self, nbx_path, component, keys, compute_dtype):
        """{loader key: a host view of its stored bytes} for the routed experts `keys`, in this
        engine's tensor type (`expert_files.bind_views`)."""
        from neurobrix.core.runtime.expert_files import build_expert_file_views
        view_builder_fn, = _branch_door.names("strategies", "expert_store", "expert_file_view_builder", mode=self.mode)
        view_builder, note_pages = view_builder_fn(compute_dtype)
        views, maps, spans, view_ids = build_expert_file_views(
            nbx_path, getattr(self, "_cache_path", None), component, keys, view_builder, note_pages=note_pages)
        self._expert_maps, self._expert_view_ids = maps, view_ids
        _log.debug(f"   [{'Triton' if self.mode.startswith('triton') else 'Compiled'}] '{component}': "
                   f"{len(views)} routed expert weights mapped from {len(maps)} shard(s), "
                   f"{sum(s.nbytes for s in spans.values()) / 2**20:.0f} MB left in the files")
        return views

    def _release_expert_pages(self, view) -> None:
        """A file-backed expert's bytes sit in a device slot: give the kernel back the pages of its
        span (the library's shard maps, `give_back`). Called by the torch store after each copy on a device
        without CUDA streams (a unified device: the pages a copy touched stay in the one pool)."""
        maps = getattr(self, "_expert_maps", None)
        if maps is None:
            raise RuntimeError("ZERO FALLBACK: the expert store copied a host tensor and this executor mapped no "
                               "expert file - nothing to give back, and nothing should have been copied from it")
        maps.give_back(view)

    def release_mapped_expert_pages(self, view) -> None:
        if id(view) in getattr(self, "_expert_view_ids", ()):
            self._release_expert_pages(view)

    def _note_loader_rate(self, engine: str, nbx_path, component: str, where: str, landed: int,
                          seconds: float) -> None:
        """The loader's own measurement of this load, handed to the active generated profile (`kept_launch_facts.
        note_weight_load`: the loader's rate, S2, which Prism's estimate reads from the next plan on, and the width the
        weight reader reached, row 167)."""
        kept_launch_facts = _branch_door.names("prism", "", "kept_launch_facts")[0]
        kept_launch_facts.note_weight_load(engine, nbx_path, component, where, landed, seconds)

    def _load_weights_native(self, nbx_path, component, shard_map, only=None):
        """Load weights as the PyTorch branch's tensors (compiled / sequential modes)."""
        # Capability gate (unsupported-path doctrine): encoded-weight
        # builds execute on the Triton engine only - the native path
        # has no dequant kernel family. REFUSE loudly, never a silent
        # fallback to a full-precision read that does not exist here.
        from pathlib import Path as _P
        from neurobrix.core.runtime.expert_files import resolved_cache_path
        nbx_path = resolved_cache_path(nbx_path, getattr(self, "_cache_path", None))
        _wi = _P(nbx_path) / "components" / component / "weights_index.json"
        if _wi.exists():
            _enc = json.loads(_wi.read_text(encoding="utf-8")).get("weight_encoding")
            if _enc:
                raise RuntimeError(
                    f"UNSUPPORTED PATH: component '{component}' stores its "
                    f"weights with encoding '{_enc}', which the compiled "
                    f"engine does not execute. Run this build with "
                    f"--triton, or use the full-precision build published "
                    f"next to this variant. (Chantier: compiled-mode "
                    f"encoded-weight execution.)")
        WeightLoader = self._torch_side("core.io.weight_loader").WeightLoader
        held_weights = self._torch_side("strategies.pinned_block").held_weights     # a piece Prism holds in host RAM
        # The weights arrive in the dtype the component COMPUTES in - fp32 on
        # a host placement, the plan's dtype on a card - so the engine's
        # compute dtype and its operands never disagree (see the function).
        torch_dtype = self._placement_torch_dtype()
        # Load what the plan budgeted: the weights the graph or the flow reads,
        # in the loader's key space - the same set, by the same function, as
        # the triton path below. Prism sizes a component on this set, and a
        # loader that read every key ran the plan under another memory model
        # (2026-09-13, four native MoE cells: planned 5-19 GB, loaded 30-57).
        _only = only if only is not None else self._consumed_in_loader_space(
            self.consumed_weight_names(), nbx_path, component)
        _only, _taken = self._borrow(_only) if only is None else (_only, {})
        _only, _mapped = self._split_expert_files(_only, only, nbx_path, component, torch_dtype)
        _t_load = time.perf_counter()
        def _read(device):          # the container's bytes on `device` (a piece held in host RAM: "cpu", once)
            with WeightLoader(nbx_path) as loader:
                return (loader.load_component_with_shard_map(component, shard_map, torch_dtype, only=_only)
                        if shard_map else loader.load_component(component, device, torch_dtype, only=_only))
        loaded = self._torch_side("core.dtype.quant_cache").load_native_or_quantized(self, _read, held_weights, nbx_path, component, shard_map, only, weight_loader_cls=WeightLoader, torch_dtype=torch_dtype, only_keys=_only)
        if only is None and self.host_held is None:
            # the loader measures itself (S2): the bytes it landed and the time, written into a generated profile
            from neurobrix.core.device_utils import device_sync as _device_sync_l
            for _d in sorted({str(self.device), *map(str, (shard_map or {}).values())}):
                if not _d.startswith("cpu"):
                    _device_sync_l(_d)             # the devices this load wrote, never the runtime's current one
            _on_host = str(self.device).startswith("cpu") or (bool(shard_map) and all(
                str(v).startswith("cpu") for v in shard_map.values()))
            self._note_loader_rate("compiled", nbx_path, component, "host" if _on_host else "device",
                                   sum(t.nbytes_total() if hasattr(t, "nbytes_total") else t.numel() * t.element_size() for t in loaded.values() if hasattr(t, "numel") or hasattr(t, "nbytes_total")),
                                   time.perf_counter() - _t_load)
        if _mapped:
            loaded.update(self._expert_file_views(nbx_path, component, _mapped, torch_dtype))
        if only is not None:
            self._weights.update(loaded)          # a rewrite added readers
        else:
            self._weights = loaded
            self._weights.update(_taken)          # borrowed, not loaded: the lender's copy
        if _taken:
            _log.debug(f"   [Compiled] '{component}': {len(_taken)} weights borrowed from the base, not loaded")
        if _only is not None:
            _log.debug(f"   [Compiled] '{component}': loading {len(_only)} weights "
                       f"the graph or the flow reads")
        _pt = self._torch_side()
        _log.debug(f"   [Compiled] '{component}': holds {_pt.held_line(loaded, self.device)}")
        _pt.reset_cuda_peak(self.device)        # the release line then says this component's own worst op

    def _load_weights_triton(self, nbx_path, component, shard_map, only=None):
        """Load weights as NBXTensor (triton mode). Zero torch."""
        return self._triton_side().load_weights_triton(self, nbx_path, component, shard_map, only=only)

    def _bind_fp32_constants(self, narrow=None, islands=None, names=None) -> None:
        if self.mode not in _branch_door.TRITON_MODES:
            return
        return self._triton_side().bind_fp32_constants(self, narrow=narrow, islands=islands, names=names)

    def _reconcile_weight_keys(self) -> None:
        """Reconcile weight dict keys with graph param names.

        Handles prefix hierarchy mismatches between built model structure
        and HF safetensors structure. For example:
          Build:  model.language_model.block.0.attn.key.weight
          Import: language_model.model.block.0.attn.key.weight

        Both are neurotaxed but the model wrapper hierarchy differs.
        This method remaps self._weights keys to match graph param:: IDs.
        Called once per component load - zero overhead during execution.

        The binding itself is `bind_weight_keys`, a pure function of the two
        key sets, so the consumed-weight filter can apply the SAME rule
        before the load (register entries 48 and 50: a filter that joined
        the two key spaces by a rule of its own dropped what the reconcile
        would have bound).
        """
        if not self._dag or not self._weights:
            return
        pending = getattr(self, "_pending_weight_binding", None)
        # Every run asks; the answer changes only with the weight dict's keys or the graph's tensors. A run whose
        # dict and graph are the ones a previous call left bound returns here (its walk was ~0.7 ms per decode token).
        tensors = self._dag.get("tensors", {})
        settled = (id(self._weights), tuple(self._weights), id(tensors), len(tensors))
        if not pending and settled == getattr(self, "_weights_settled", None):
            return
        if pending:
            # The load was filtered: apply the binding computed over the whole
            # index before it (see binding_of_the_loaded). A key the binding
            # does not name (a constant bound from the graph, a computed
            # buffer) keeps its own name.
            self._pending_weight_binding = None
            new = {name: self._weights[wk] for name, wk in pending.items()
                   if wk in self._weights}
            for wk, t in self._weights.items():
                if wk not in pending.values() and wk not in new:
                    new[wk] = t
            self._weights = new
            return
        graph_params = self._graph_param_names()
        weight_keys = list(self._weights.keys())
        binding = self.bind_weight_keys(graph_params, weight_keys)
        if binding is None:
            self._weights_settled = settled
            return
        new = {name: self._weights[wk] for name, wk in binding.items()}
        # A key the binding does not name keeps its own name - the same rule
        # as the filtered branch above. The bookkeeping entry `_arenas`
        # (the Triton loader's device blocks, which every weight tensor of
        # the component points INTO) was dropped here: the rebuilt dict was
        # the arenas' last reference, the blocks were freed, and the first
        # kernel to read a weight met a freed address - refused by the
        # launcher's ownership door (Ming-Lite-Omni triton, 2026-09-16,
        # `embedding_kernel` weight_ptr inside a 14 GB block freed at malloc
        # event 295 of 426; D-MING-UNTRACKED-ADDRESS-AT-EMBEDDING).
        for wk, t in self._weights.items():
            if wk not in binding.values() and wk not in new:
                new[wk] = t
        self._weights = new

    @staticmethod
    def bind_weight_keys(graph_params, weight_keys):
        """Map every name the weight dict will hold to the loader key that
        fills it, by the reconciliation's three passes. One loader key may
        fill several names (pass 0: the exact match of one graph name and
        the prefix-strip match of another). None means the dict is left as
        it is: every key is already a graph name, or no pass bound anything.

        Pass 0: exact match, else the unique loader key whose trailing dotted
        suffix equals the graph name (prefix strip) - accepted only when it
        covers EVERY graph param, and then loader keys bound to no graph
        name are DROPPED. Otherwise pass 1: a loader key one of whose
        suffixes is a suffix unique among the graph params; pass 2: prefix
        transformations for the ambiguous rest (A.B.rest → B.A.rest,
        model.A.rest, model.wk, strip A); a key neither pass binds keeps its
        own name. Keys are walked in the order given (the loader's), and a
        later key bound to the same name wins - the old body walked a set,
        so the winner of such a collision is now stable, and may differ
        from what a given old run picked."""
        graph_params = set(graph_params)
        weight_keys = list(weight_keys)
        key_set = set(weight_keys)
        if key_set <= graph_params:
            return None

        # Pass 0: EXACT direct + prefix-strip binding. Exact match cannot
        # mis-assign the way the ambiguous-suffix index below can: for a
        # component with many structurally-repeated layers (VibeVoice
        # acoustic/semantic tokenizers - upsample_layers.{i}.0.conv.conv.weight
        # collide on the trailing suffix), the legacy suffix index drops them as
        # ambiguous and the Pass-2 prefix heuristic mis-binds conv::0 to a convtr
        # weight. Extra weight keys are tolerated (the acoustic tokenizer ships
        # encoder weights unused by the decode-only graph) - they are simply not
        # bound. Accepted only when it covers EVERY graph param; otherwise fall
        # through to the legacy suffix passes.
        gp_to_wk: dict = {}
        for gp in graph_params:
            if gp in key_set:
                gp_to_wk[gp] = gp
        if set(gp_to_wk.keys()) < graph_params:
            suffix_index: dict = {}
            suffix_dupe: set = set()
            for wk in weight_keys:
                parts = wk.split('.')
                for i in range(1, len(parts)):
                    cand = '.'.join(parts[i:])
                    if cand in suffix_dupe:
                        continue
                    if cand in suffix_index:
                        del suffix_index[cand]
                        suffix_dupe.add(cand)
                    else:
                        suffix_index[cand] = wk
            for gp in graph_params:
                if gp in gp_to_wk:
                    continue
                if gp in suffix_index:
                    gp_to_wk[gp] = suffix_index[gp]
        if set(gp_to_wk.keys()) >= graph_params:
            return dict(gp_to_wk)

        # Build suffix index from graph params (unique suffixes only)
        suffix_to_param: dict = {}
        suffix_ambiguous: set = set()
        for param in graph_params:
            parts = param.split('.')
            for i in range(len(parts)):
                suffix = '.'.join(parts[i:])
                if suffix in suffix_ambiguous:
                    continue
                if suffix in suffix_to_param:
                    del suffix_to_param[suffix]
                    suffix_ambiguous.add(suffix)
                else:
                    suffix_to_param[suffix] = param

        # Pass 1: Match by unique suffix - `binding` is name → loader key
        binding: dict = {}
        unmatched_keys: list = []
        reconciled = 0
        for wk in weight_keys:
            if wk in graph_params:
                binding[wk] = wk
                continue
            parts = wk.split('.')
            matched_param = None
            for i in range(len(parts)):
                suffix = '.'.join(parts[i:])
                if suffix in suffix_to_param:
                    matched_param = suffix_to_param[suffix]
                    break
            if matched_param:
                binding[matched_param] = wk
                reconciled += 1
            else:
                unmatched_keys.append(wk)

        # Pass 2: Prefix transformations for ambiguous suffixes
        # Handles multimodal models where sub-models share block structure
        if unmatched_keys:
            remaining_params = graph_params - set(binding.keys())
            for wk in unmatched_keys:
                parts = wk.split('.')
                candidates = []
                if len(parts) >= 2:
                    # Try A.B.rest → B.A.rest (prefix swap)
                    swapped = f"{parts[1]}.{parts[0]}.{'.'.join(parts[2:])}"
                    if swapped in remaining_params:
                        candidates.append(swapped)
                    # Try A.B.rest → model.A.rest (prepend model, skip B)
                    prepended = f"model.{parts[0]}.{'.'.join(parts[2:])}"
                    if prepended in remaining_params:
                        candidates.append(prepended)
                if len(parts) >= 1:
                    # Try A.rest → model.A.rest (prepend model)
                    prepended_simple = f"model.{wk}"
                    if prepended_simple in remaining_params:
                        candidates.append(prepended_simple)
                    # Try A.rest → rest (strip first segment)
                    stripped = '.'.join(parts[1:])
                    if stripped in remaining_params:
                        candidates.append(stripped)

                if len(candidates) == 1:
                    binding[candidates[0]] = wk
                    remaining_params.discard(candidates[0])
                    reconciled += 1
                elif len(candidates) > 1:
                    # Multiple candidates - use the one with most segment overlap
                    best = max(candidates, key=lambda c: sum(
                        1 for s in c.split('.') if s in parts
                    ))
                    binding[best] = wk
                    remaining_params.discard(best)
                    reconciled += 1
                else:
                    binding[wk] = wk

        if reconciled == 0:
            return None
        return binding

    def _load_constants_from_graph(self) -> None:
        """
        Load the graph's constant tensors (buffers like positional embeddings): constant=True, their
        bytes keyed into the component's constants file, inline, or embedded (`stored_constants`).

        COMPUTABLE BUFFERS:
        If a tensor has is_computable=True, it needs runtime computation instead
        of loading the built constant. This is used for sincos pos_embed that
        needs to be recomputed at runtime resolution (not the build resolution).

        ZERO HARDCODE: dtype from graph tensor metadata (SOURCE OF TRUTH).
        ZERO FALLBACK: Error if constant marked but no data (unless computable).
        """
        assert self._dag is not None
        tensors = self._dag.get("tensors", {})

        for tid, tdata in tensors.items():
            # Check for computable buffers FIRST
            if tdata.get("is_computable"):
                weight_name = tdata.get("weight_name")
                computation_spec = tdata.get("computation_spec")

                if weight_name and computation_spec:
                    # Store the computation spec for later use in load_weights
                    # Actual computation happens in _compute_buffer_at_runtime
                    if not hasattr(self, "_computable_specs"):
                        self._computable_specs = {}
                    self._computable_specs[weight_name] = computation_spec
                continue  # Skip loading constant_data for computable buffers

            if tdata.get("constant"):
                refuse_unplaceable(tid, tdata)

        # The constants a load decodes (`host_held.decoded_constants_of`, the set Prism prices for a piece), each in
        # its stored form through the branch's own reader and loaders (`stored_constants.place_constants`)
        place_constants(self, self._weights, decoded_constants_of(self._dag),
                        self._triton_side() if self.mode in ("triton", "triton_sequential") else self._torch_side())

    def _triton_stores_fp64(self) -> bool:
        return self._triton_side().triton_stores_fp64(self)

    def _decode_constant_triton(self, b64_data: str, weight_name: str, tdata: dict):
        return self._triton_side().decode_constant_triton(self, b64_data, weight_name, tdata)

    # =========================================================================
    # Execution: run() and helpers
    # =========================================================================

    def run(
        self,
        inputs: Dict[str, Any],
        pre_op_callback: Optional[Callable[[int, Any], None]] = None,
        skip_kills: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Execute DAG mechanically.

        For triton mode with NBXTensor inputs, handles inputs directly. For
        native/compiled mode, runs the PyTorch branch's path
        (its `run`).

        Args:
            inputs: Named input tensors (model inputs): the mode's branch's tensors.
            pre_op_callback: Optional (op_idx, op) -> None hook forwarded
                to CompiledSequence.run() for the compiled path. Used by
                zero3 block-wise pipelining to swap block weights between
                CPU and GPU at block boundaries. Only the compiled+
                multi-device path honors it; triton and native paths
                ignore it (zero3 is PyTorch-only today).
            skip_kills: Optional explicit control of triton kill_slots
                processing. None (default) → kill_slots fire (safe,
                required for diffusion / prefill / any graph with distinct
                per-op output slots). True → kill_slots skipped (only
                legitimate for autoregressive decode steps that reuse
                the same arena slots every step - setting True anywhere
                else retains all intermediate tensors in arena and
                blows up VRAM). Caller flow handlers pass True
                explicitly; the triton path itself never infers it from
                input shapes. See PR "triton: explicit skip_kills flag"
                for the history - the prior shape-based heuristic
                mis-fired on diffusion `aspect_ratio` (B, 1) inputs,
                which are shape-indistinguishable from LLM decode
                `input_ids` (B, 1), so only the flow-handler-provided
                value is reliable.

        Returns:
            Output tensors
        """
        _save_inputs_if_asked(getattr(self, "_component_name", None) or "?", inputs, getattr(self, "mode", "?"))
        inputs = self._take_handed_inputs(inputs)
        self._take_the_component_moe_declaration()
        # Explicit per-call callback wins over the persistent one
        # (installed by zero3). _execute_compiled_graph consumes via
        # self._pre_op_callback - reset in finally so the instance
        # state is clean between calls.
        self._pre_op_callback = pre_op_callback or self._persistent_pre_op_callback

        try:
            # TRITON MODES: direct NBXTensor path - no torch wrapping
            if self.mode in ("triton", "triton_sequential"):
                return self._run_triton(inputs, skip_kills=skip_kills)

            # NATIVE/COMPILED MODE: the PyTorch branch's run (under its inference mode)
            return self._torch_side().run(self, inputs)
        finally:
            self._handed = None
            self._pre_op_callback = None
            # Post-run hook runs unconditionally (even on exception) so
            # zero3 can evict the current block back to CPU and leave
            # the arena in a clean state for the next call.
            if self._post_run_hook is not None:
                self._post_run_hook()

    def _take_handed_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """The run's own dict of `inputs`, the handed-over ones (`_consumed_input_tids`) taken out of the caller's:
        from here only this dict and the engine's binding hold them, and `_drop_handed_inputs` lets go of this dict's
        reference once they are bound, so each frees at its last use."""
        if not self._consumed_input_tids:
            return inputs
        own = dict(inputs)
        for tid in self._consumed_input_tids:
            inputs.pop(tid[len("input::"):], None)
        self._handed = own
        return own

    def _drop_handed_inputs(self, *bound: Dict[str, Any]) -> None:
        """Forget every reference the run holds to its handed-over inputs once they are bound: in its own dict and
        in each binding map given (keyed by tensor id or by input name)."""
        handed = getattr(self, "_handed", None)
        for tid in self._consumed_input_tids:
            name = tid[len("input::"):]
            if handed is not None:
                handed.pop(name, None)
            for m in bound:
                m.pop(tid, None)
                m.pop(name, None)

    def _parked_first_readers(self, tids, order, ops) -> Dict[str, List[str]]:
        """{op uid: [tensor id]}: where each parked input (`temporal_stream_runner.ParkedTensor`) comes back to the
        card - right before the first op of `order` that reads it, as the plan prices it (`deferred_inputs`)."""
        at: Dict[str, List[str]] = {}
        left = set(tids)
        for uid in order:
            if not left:
                break
            hit = left.intersection((ops.get(uid) or {}).get("input_tensor_ids") or ())
            for t in sorted(hit):
                at.setdefault(uid, []).append(t)
            left -= hit
        if left:
            raise KeyError(f"ZERO FALLBACK: no op of {self._component_name} reads its parked input {sorted(left)[0]!r}")
        return at

    def _graph_input_tids(self, tensors_meta: dict) -> list:
        """`input::` tensor ids of the current DAG, cached.

        The tensors dict spans the FULL stored graph (~70k entries on
        the 30B row) while the `input::` entries are a handful; walking
        the whole dict per execution cost ~140k `str.startswith` per
        decode token (2026-08-23 host profile). The DAG is immutable
        post-load (R18), so the list is cached keyed on dict identity -
        shared by the triton and compiled per-step input binds.
        """
        if getattr(self, '_input_tids_src', None) is not tensors_meta:
            self._input_tids = [t for t in tensors_meta
                                if t.startswith("input::")]
            self._input_tids_src = tensors_meta
        return self._input_tids

    def _run_triton(self, inputs: Dict[str, Any], skip_kills: bool = False) -> Dict[str, Any]:
        return self._triton_side().run_triton(self, inputs, skip_kills=skip_kills)

    def _run_triton_compiled(self, input_map: dict, device_idx: int, skip_kills: bool = False) -> Dict[str, Any]:
        return self._triton_side().run_triton_compiled(self, input_map, device_idx, skip_kills=skip_kills)

    def _run_triton_sequential(self, input_map: dict, device_idx: int, skip_kills: bool = False) -> Dict[str, Any]:
        return self._triton_side().run_triton_sequential(self, input_map, device_idx, skip_kills=skip_kills)

    def _run_triton_sequential_ops(self, dispatcher, input_map: dict, device_idx: int) -> Dict[str, Any]:
        return self._triton_side().run_triton_sequential_ops(self, dispatcher, input_map, device_idx)

    def _resolve_sequential_arg(self, arg, store, sym_resolver, dispatcher=None, slot=None):
        return self._triton_side().resolve_sequential_arg(self, arg, store, sym_resolver, dispatcher=dispatcher, slot=slot)

    def _execute_moe_fused_triton_sequential(self, attrs: dict, store: dict):
        return self._triton_side().execute_moe_fused_triton_sequential(self, attrs, store)

    def register_triton_interceptors(self, interceptors: Dict[str, Any]):
        """Store interceptors to apply when triton sequence is compiled."""
        if not hasattr(self, '_pending_triton_interceptors'):
            self._pending_triton_interceptors = {}
        self._pending_triton_interceptors.update(interceptors)
        # Apply immediately if already compiled
        if hasattr(self, '_triton_seq') and self._triton_seq is not None:
            for op_type, func in interceptors.items():
                self._triton_seq.register_op_interceptor(op_type, func)
        for follow in list(self._triton_followers.values()):
            follow(interceptors)

    def follow_interceptor_registrations(self, key: str, *, op_uid: Optional[Callable] = None,
                                         op: Optional[Callable] = None,
                                         triton: Optional[Callable] = None) -> None:
        """The explicit hook a strategy whose executors run this executor's ops subscribes to:
        `op_uid(interceptors, groups=, planned=)` after every later
        `register_op_uid_interceptors`, `op(interceptors)` after every later
        `register_op_interceptors` / `register_op_interceptor` (the compiled engine's KV cache,
        keyed by op type), `triton(interceptors)` after every later
        `register_triton_interceptors`, in subscription order. A follower is held under its
        `key`: subscribing again under the same key replaces it (a strategy re-installed on the
        same executor forwards once, to its current executors). Registrations made before the
        subscription are read by the follower itself (`_op_uid_interceptors`, `_op_interceptors`,
        `_pending_triton_interceptors`). `LayerStreamingStrategy` forwards all three to its pieces."""
        if op_uid is not None:
            self._op_uid_followers[key] = op_uid
        if op is not None:
            self._op_followers[key] = op
        if triton is not None:
            self._triton_followers[key] = triton

    def _triton_device_index(self) -> int:
        """The card index the Triton engine runs this executor's sequence on (its `device`)."""
        if isinstance(self.device, str):
            return int(self.device.split(':')[1]) if ':' in self.device else 0
        if hasattr(self.device, 'index') and isinstance(self.device.index, int):
            return self.device.index
        return 0

    def _ensure_triton_compiled(self, device_idx: int):
        return self._triton_side().ensure_triton_compiled(self, device_idx)

    def _bind_triton_uid_interceptors(self) -> None:
        """Every per-op_uid interceptor the executor holds (op-level tiling, a decoder's KV cache) bound on the Triton
        sequence just compiled, as the compiled sequence's rebuild does: a Triton sequence dropped and compiled again (a
        served model's weights reloaded) kept only the PENDING ones and lost the KV interceptor registered on its first
        build - Ming-Lite-Omni served by Triton prefilled request 2 into no cache and decoded garbage ("AADADA",
        2026-11-13)."""
        for op_uid, func in {**getattr(self, '_op_uid_interceptors', {}),
                             **getattr(self, '_pending_triton_uid_interceptors', {})}.items():
            self._triton_seq.register_op_uid_interceptor(op_uid, func)

    def _prepare_execution(self, inputs: Dict[str, Any]) -> ExecutionContext:
        """
        Prepare execution context for a run.

        Sets up:
        - Clear runtime state
        - Store inputs with dtype conversion
        - Bind symbolic shapes

        Args:
            inputs: Named input tensors

        Returns:
            ExecutionContext ready for execution
        """
        # Create context with immutable dag and settings
        assert self._dag is not None
        assert isinstance(self._component_name, str)
        ctx = ExecutionContext(
            dag=self._dag,
            device=self.device,
            dtype=self._placement_torch_dtype(),
            weights=self._weights,
            shape_resolver=self._shape_resolver,
            symbolic_shapes_enabled=self._symbolic_shapes_enabled,
            component_name=self._component_name,
        )

        # Store inputs by input_name (semantic)
        tensor_inputs = {}  # For symbolic shape binding

        # SPRINT 0 - R0.2: Single TensorResolver instance for dtype checking
        # Avoid creating new TensorResolver for each input (was O(N) allocations)
        dtype_resolver = self._torch_side().input_resolver(self, ctx)

        # Batch hint for rank alignment: the modal leading dim across the
        # component's tensor inputs (CFG batching doubles dim0 EVERYWHERE, so
        # any input whose alignment would break batch coherence is wrong).
        _dim0s = [int(v.shape[0]) for v in inputs.values()
                  if self._torch_side().is_torch_value(v) and v.ndim >= 1]
        _batch_hint = max(set(_dim0s), key=_dim0s.count) if _dim0s else None

        for input_name, val in inputs.items():
            if self._torch_side().is_torch_value(val):
                # Rank-align to the graph input contract. A custom component
                # class may take an input with an extra STRUCTURAL unit dim vs
                # the standard flow tensor (Allegro-TI2V caption_projection:
                # encoder_hidden_states is [B, 1, S, D]; the flow provides the
                # standard 3D [B, S, D]) - the vendor pipeline unsqueezes at
                # the boundary and so must we. Data-driven from graph.json,
                # zero model knowledge: insert a unit dim ONLY where the build
                # shape is concretely 1 AND no shape symbol sources from that
                # dim (symbol-sourced dims - batch, seq - legitimately vary
                # and are never insertion points). Ambiguity (≠1 candidate)
                # leaves the tensor untouched; the shape resolver then reports
                # as before.
                if self._dag is not None and val.ndim > 0:
                    _spec = self._dag.get("tensors", {}).get(f"input::{input_name}")
                    _sshape = _spec.get("shape") if isinstance(_spec, dict) else None
                    if (isinstance(_sshape, list)
                            and len(_sshape) == val.ndim + 1
                            and self._shape_resolver is not None):
                        _sym_dims = set()
                        for _si in getattr(self._shape_resolver, "_symbols", {}).values():
                            _src = _si.get("source", "")
                            if _src.startswith(f"input::{input_name}::dim_"):
                                try:
                                    _sym_dims.add(int(_src.rsplit("dim_", 1)[1]))
                                except ValueError:
                                    pass
                        _cands = []
                        for _pos, _d in enumerate(_sshape):
                            # A symbolized dim can still be a structural unit
                            # (the builder symbolizes build-value-1 dims too);
                            # candidacy is decided by the simulation checks
                            # below (concrete-unit facing + batch coherence),
                            # not by symbol presence alone.
                            if _d != 1:
                                continue
                            # Simulate the insertion and validate against the
                            # build shape: every spec dim that is CONCRETELY 1
                            # must face a runtime 1 - a structural unit dim
                            # never varies - EXCEPT position 0 (batch-first
                            # convention: a batch built at 1 legitimately
                            # becomes 2 under CFG batching). Symbolic/non-unit
                            # dims vary freely. Exactly one surviving
                            # candidate = unambiguous insertion.
                            _sim = list(val.shape[:_pos]) + [1] + list(val.shape[_pos:])
                            # Batch coherence: dim0 after insertion must match
                            # the component-wide batch (CFG batches ALL inputs).
                            if _batch_hint is not None and _sim[0] != _batch_hint:
                                continue
                            _ok = True
                            for _i, _sd in enumerate(_sshape):
                                if _i == _pos or _i in _sym_dims or _i == 0:
                                    continue
                                if _sd == 1 and _sim[_i] != 1:
                                    _ok = False
                                    break
                            if _ok:
                                _cands.append(_pos)
                        if len(_cands) == 1:
                            val = val.unsqueeze(_cands[0])
                # Convert to expected dtype from graph; a built float64 is held as this device
                # stores it (`DtypeEngine.storage_dtype`, the one owner of that narrowing)
                expected_dtype = dtype_resolver.get_input_dtype(input_name)
                if expected_dtype is not None and self._dtype_engine is not None and expected_dtype.is_floating_point:
                    expected_dtype = self._dtype_engine.storage_dtype(expected_dtype)
                if expected_dtype is not None and val.dtype != expected_dtype:
                    val = val.to(expected_dtype)
                ctx.inputs[input_name] = self._torch_side().on_card(self, val)
            elif isinstance(val, dict):
                # Handle dictionary inputs (e.g. added_cond_kwargs)
                ctx.inputs[input_name] = {
                    k: self._torch_side().on_card(self, v) if self._torch_side().is_torch_value(v) else v
                    for k, v in val.items()
                }
            else:
                ctx.inputs[input_name] = val

            # Collect tensors for symbolic shape binding (a parked input's shape binds as any other's)
            if self._torch_side().is_torch_value(val) or isinstance(val, ParkedTensor):
                tensor_inputs[input_name] = val
            elif isinstance(val, dict):
                tensor_inputs[input_name] = val

        # Bind symbolic shapes from actual inputs
        if self._symbolic_shapes_enabled and self._shape_resolver:
            assert self._dag is not None
            self._shape_resolver.bind_from_inputs(
                tensor_inputs,
                self._dag.get("tensors", {})
            )
            bound = self._shape_resolver.get_bound_symbols()

            # Register combined seq_len symbols (sums of pairs).
            # Compiled ops may reference _sum_sA_sB synthetic symbols
            # created by _promote_seq_len_scalars_to_symbolic.
            symbols = self._dag.get("symbolic_context", {}).get("symbols", {})
            seq_syms = []
            for sid, info in symbols.items():
                tv = info.get("trace_value")
                if info.get("name") == "seq_len" and tv is not None:
                    seq_syms.append((sid, int(tv)))
            for i, (sid_a, tv_a) in enumerate(seq_syms):
                for sid_b, tv_b in seq_syms[i+1:]:
                    if tv_a != tv_b:
                        sum_id = f"_sum_{sid_a}_{sid_b}"
                        val_a = bound.get(sid_a, tv_a)
                        val_b = bound.get(sid_b, tv_b)
                        self._shape_resolver._runtime_values[sum_id] = val_a + val_b

            if bound:
                self._last_symbols = bound  # Store for CFG batch inference

            # Sequential mode: adapt seq-dependent constant weights.
            # constant_T_* tensors (RoPE cos/sin) have build_seq_len in their shape.
            # Slice to match actual runtime seq_len to prevent index out of bounds.
            # Compiled mode does this in update_seq_dependent_constants().
            if self.mode in ("sequential", "triton_sequential"):
                # Sequential modes: patch ops that reference build_seq_len in shape args
                self._patch_seq_len_in_ops(bound)
                # Adapt constant_T_* RoPE cos/sin tables to runtime seq_len
                # (mirrors CompiledSequence.update_seq_dependent_constants).
                self._adapt_seq_dependent_weights(bound)

        return ctx

    def _patch_seq_len_in_ops(self, bound_symbols: Dict[str, int]) -> None:
        """Replace build-time seq_len values with runtime values in op attributes.

        The compiled path does this via _promote_seq_len_scalars_to_symbolic + ExprArg.
        For sequential mode, we patch from SAVED ORIGINALS each call (AR-safe).

        Targets: ones/zeros/full/new_zeros/new_ones (shape args),
                 expand (size arg), slice (end arg), arange (end arg).
        """
        import copy

        assert self._dag is not None
        symbolic_context = self._dag.get("symbolic_context", {})
        symbols = symbolic_context.get("symbols", {})

        # Build build_val → runtime_val map for seq_len symbols
        seq_build_vals = set()
        runtime_map = {}  # trace_value → runtime_value
        for sym_id, sym_info in symbols.items():
            if sym_info.get("name") != "seq_len":
                continue
            build_val = sym_info.get("trace_value")
            runtime_val = bound_symbols.get(sym_id)
            if build_val is not None and runtime_val is not None:
                seq_build_vals.add(build_val)
                runtime_map[build_val] = runtime_val

        if not seq_build_vals:
            return

        # Save original args on first call (AR loop will re-patch each step)
        if not hasattr(self, '_original_op_args'):
            self._original_op_args = {}
            ops = self._dag.get("ops", {})
            for op_uid, op_data in ops.items():
                attrs = op_data.get("attributes", {})
                args = attrs.get("args", [])
                if args:
                    self._original_op_args[op_uid] = copy.deepcopy(args)

        # Restore originals then apply current runtime values
        ops = self._dag.get("ops", {})
        for op_uid, op_data in ops.items():
            if op_uid not in self._original_op_args:
                continue

            op_type = op_data.get("op_type", "")
            attrs = op_data.get("attributes", {})

            # Restore from saved original
            original_args = copy.deepcopy(self._original_op_args[op_uid])
            attrs["args"] = original_args
            args = original_args
            bare = op_type.replace("aten::", "")

            def _replace_in_list(vals):
                for i, v in enumerate(vals):
                    if isinstance(v, int) and v in runtime_map:
                        vals[i] = runtime_map[v]

            # ones/zeros/full/new_zeros/new_ones
            if bare in ("ones", "zeros", "full", "new_zeros", "new_ones"):
                shape_idx = 1 if bare.startswith("new_") else 0
                if len(args) > shape_idx:
                    arg = args[shape_idx]
                    if isinstance(arg, dict) and arg.get("type") == "list":
                        _replace_in_list(arg.get("value", []))

            # expand
            elif bare == "expand" and len(args) >= 2:
                arg = args[1]
                if isinstance(arg, dict) and arg.get("type") == "list":
                    _replace_in_list(arg.get("value", []))

            # slice
            elif bare == "slice" and len(args) >= 4:
                # RoPE cache slice (cos_cached/sin_cached): replace `end` with
                # the FULL table dim, not runtime_seq_len, so absolute-position
                # indexing during decode still hits valid rows. Mirrors the
                # compiled-mode fix in
                # compiled_sequence._promote_seq_len_scalars_to_symbolic.
                input_tids = op_data.get("input_tensor_ids", [])
                first_input = input_tids[0] if input_tids else ""
                is_rope_cache = (
                    isinstance(first_input, str)
                    and first_input.startswith("param::")
                    and any(k in first_input for k in
                            ("cos_cached", "sin_cached", "cos_cache", "sin_cache"))
                )
                if is_rope_cache:
                    table_shape = (
                        self._dag.get("tensors", {})
                        .get(first_input, {})
                        .get("shape", [])
                    )
                    dim_arg = args[1]
                    dim_val = (
                        dim_arg if isinstance(dim_arg, int)
                        else dim_arg.get("value") if isinstance(dim_arg, dict)
                        else 0
                    )
                    if (isinstance(dim_val, int)
                            and 0 <= dim_val < len(table_shape)):
                        # Replace `end` with the full table size REGARDLESS of the
                        # original arg type (scalar OR symbol). A symbol-type end
                        # resolves to the runtime seq_len at op dispatch - which is
                        # 1 during autoregressive decode - narrowing the cos/sin
                        # table to [1, head_dim]; the absolute position_ids
                        # (=[[cache_len]]) then indexes out of bounds. Mirrors the
                        # compiled-mode fix in
                        # compiled_sequence._promote_seq_len_scalars_to_symbolic,
                        # which unconditionally rewrites args[3] to a scalar.
                        args[3] = {"type": "scalar", "value": table_shape[dim_val]}
                        continue
                arg = args[3]
                if isinstance(arg, dict) and arg.get("type") == "scalar":
                    v = arg.get("value")
                    if isinstance(v, int) and v in runtime_map:
                        arg["value"] = runtime_map[v]

            # arange
            elif bare == "arange":
                for idx in range(min(len(args), 2)):
                    arg = args[idx]
                    if isinstance(arg, dict):
                        for key in ("value", "trace_value"):
                            v = arg.get(key)
                            if isinstance(v, int) and v in runtime_map:
                                arg[key] = runtime_map[v]

    def _adapt_seq_dependent_weights(self, bound_symbols: Dict[str, int]) -> None:
        """Adapt constant_T_* weights to match runtime seq_len.

        RoPE cos/sin tables are captured at trace_seq_len. If runtime seq_len
        differs, narrow (runtime < build) or extend (runtime > build) the
        tables. Sequential-mode equivalent of
        `CompiledSequence.update_seq_dependent_constants()`.

        Extension recomputes via the model's inv_freq buffer when present
        (`param::rotary_embed.inv_freq` or any tensor matching the inv_freq
        naming convention). R34 generic - no model-specific hardcode.
        P-NATIVE-SEQUENTIAL-CPU-DEBUG / S2 2026-05-12.
        """
        assert self._dag is not None
        symbolic_context = self._dag.get("symbolic_context", {})
        symbols = symbolic_context.get("symbols", {})

        # Snapshot the original full-size constants on first call so repeated
        # decode-step invocations re-narrow / re-extend from the SAME basis
        # (mirrors CompiledSequence._seq_constant_originals).
        #
        # The AXIS is remembered with the original, and for the same reason.
        # It used to be rediscovered on every call by scanning the CURRENT
        # weight for a dim equal to build_seq_len - but the current weight is
        # the one the previous call narrowed, so from the second call on no
        # dim equalled build_seq_len any more, no axis matched, and the
        # constant stayed at the LENGTH OF THE PREVIOUS STEP while the graph
        # asked for this one. First forward right, every one after it stale:
        # the compiled arm resolves `(slot, axis, sym_id, build_val)` once at
        # plan time and never rediscovers it, which is why only this arm
        # carried the fault.
        if not hasattr(self, "_seq_constant_originals_native"):
            self._seq_constant_originals_native = {}
            self._seq_constant_axis_native = {}

        # Find seq_len symbol and its build/runtime values
        for sym_id, sym_info in symbols.items():
            if sym_info.get("name") != "seq_len":
                continue
            build_val = sym_info.get("trace_value")
            runtime_val = bound_symbols.get(sym_id)
            if build_val is None or runtime_val is None:
                continue

            # Scan weights for constant_T_* tensors with build_seq_len in shape
            for wname, weight in list(self._weights.items()):
                if not wname.startswith("constant_T_"):
                    continue
                memo = (sym_id, wname)
                if memo in self._seq_constant_originals_native:
                    original = self._seq_constant_originals_native[memo]
                    axis = self._seq_constant_axis_native[memo]
                else:
                    # First encounter: the weight IS the original, so its
                    # shape is the one to read the axis from.
                    axis = next((a for a, dim in enumerate(weight.shape)
                                 if dim == build_val), None)
                    if axis is None:
                        continue
                    original = weight
                    self._seq_constant_originals_native[memo] = original
                    self._seq_constant_axis_native[memo] = axis

                if runtime_val == original.shape[axis]:
                    # Restore original
                    self._weights[wname] = original
                elif runtime_val < original.shape[axis]:
                    # Narrow from the original - slice positions 0..N-1
                    slices = [slice(None)] * original.ndim
                    slices[axis] = slice(0, runtime_val)
                    self._weights[wname] = original[tuple(slices)]
                else:
                    # Extend: recompute cos/sin via inv_freq if available
                    extended = self._torch_side().recompute_rope_seq_dependent(
                        self, original, runtime_val, axis
                    )
                    if extended is not None:
                        self._weights[wname] = extended
                        # Update snapshot so subsequent calls don't
                        # try to re-extend from an extended basis.
                        self._seq_constant_originals_native[memo] = extended

    def _value_fingerprint(self, t):
        """Sample 5 values from a tensor (torch.Tensor or NBXTensor) at
        fixed flat positions [0, n//4, n//2, 3n//4, n-1] for sequential
        vs triton_sequential value diff. Returns a compact string. For
        large tensors, samples via per-scalar copy_d2h to avoid full
        tensor materialization on host. Tuple outputs sample first
        element only. Non-float dtypes return "ints".
        P-SANA-4KPX-RUNTIME 2026-05-07."""
        if t is None:
            return "None"
        if isinstance(t, tuple):
            t = t[0] if t else None
            if t is None:
                return "tuple_empty"
        if getattr(type(t), "__module__", "").split(".")[0] == "torch":
            res = _branch_door.module("core", "runtime.graph_executor_torch", mode="compiled").value_fingerprint(t)
            if res is not None:
                return res
        res = _branch_door.module("core", "runtime.graph_executor_triton", mode="triton").value_fingerprint(t)
        if res is not None:
            return res
        return f"unknown:{type(t).__name__}"

    def _execute_all_ops(self) -> None:
        """
        Execute all ops in execution order.

        Execution modes:
        - "compiled": Pre-compiled PyTorch execution sequence (DEFAULT)
        - "sequential": Pure PyTorch ATen op-by-op eager (debug)

        Note: "triton" and "triton_sequential" modes are handled by
        run() → _run_triton() and never reach this method.
        """
        # Precision calibration: the component's census, None outside a
        # calibration - one lookup per run, read per op in _store_op_outputs.
        from neurobrix.core.dtype import calibration as _cal_seq
        self._range_census = _cal_seq.active_census(self._component_name, getattr(self, "_cache_path", None))
        # COMPILED MODE (default): uses CompiledSequence with PyTorch ops
        if self.mode == "compiled":
            # A sequence compiled while a census observed it runs every op unfused: once the measurement ended (or
            # began) it is rebuilt as a run in that state compiles it.
            measured = self._range_census is not None
            if measured != self.__dict__.get("_compiled_measured", measured):
                self._interceptors_dirty = True
            self._compiled_measured = measured
            self._execute_compiled_graph()
            self._settle_census()
            return

        # Compute last use of each tensor for memory management
        last_use_tid = self._compute_last_use()

        assert self._ctx is not None
        execution_order = self._ctx.execution_order
        ops = self._ctx.ops_metadata

        total_ops = len(execution_order)

        # Sequential parity instrumentation - mirrors NBX_LIVE_DUMP_EVERY in
        # triton/sequence.py. Every N ops, log the allocator's live bytes
        # so a sequential vs triton_sequential bisection has comparable per-op
        # live-watermark builds. Cheap (env read once + memory_allocated call
        # every N ops). Disabled by default (env var unset).
        _native_per = int(os.environ.get("NBX_NATIVE_LIVE_DUMP_EVERY", "0") or "0")

        _parked = {n: v for n, v in self._ctx.inputs.items() if isinstance(v, ParkedTensor)}
        _parked_at = self._parked_first_readers([f"input::{n}" for n in _parked], execution_order, ops) if _parked else {}
        for i, op_uid in enumerate(execution_order):
            # Read op_data DIRECTLY - no transformation
            op_data = ops[op_uid]
            op_type = op_data["op_type"]
            for _ptid in _parked_at.get(op_uid, ()):     # a parked input comes back right before its first reader
                _pn = _ptid[len("input::"):]
                self._ctx.inputs[_pn] = self._native_entry(_pn, _parked.pop(_pn).upload())

            try:
                # Execute op on default stream
                exec_type = self._dispatch_op(op_uid, op_data, op_type)

                # NAN/INF guard for compute ops (the sequential dispatcher returns METADATA: exempt)
                self._torch_side().check_nan_inf(self, op_uid, op_type, exec_type)

                # Tensor-value fingerprint build BEFORE op_outputs[op_uid]
                # is deleted. Mirrors the [VALUE_TRACE] format in
                # _run_triton_sequential. Gated by NBX_VALUE_DUMP_EVERY=N.
                _vd_per = int(os.environ.get("NBX_VALUE_DUMP_EVERY",
                                                  "0") or "0")
                if _vd_per > 0 and i % _vd_per == 0:
                    try:
                        _vd_t = None
                        # op_outputs[op_uid] is a list of tensors (one per
                        # output tid). Grab first output for fingerprint.
                        _ol = self._ctx.op_outputs.get(op_uid)
                        if isinstance(_ol, list) and _ol:
                            _vd_t = _ol[0]
                        _fp = self._value_fingerprint(_vd_t)
                        _log.debug(f"[VALUE_TRACE path=native op_idx={i} "
                                   f"op_uid={op_uid} samp={_fp}]")
                    except Exception as _e_vd:
                        _log.debug(f"[VALUE_TRACE path=native op_idx={i} "
                                   f"op_uid={op_uid} ERR={_e_vd}]")

                # Clear op_outputs entry after nan/inf check (memory management)
                if op_uid in self._ctx.op_outputs:
                    del self._ctx.op_outputs[op_uid]

            except Exception as e:
                self._handle_op_error(i, total_ops, op_uid, op_type, op_data, e)

            # Memory management: Clean up finished tensors
            self._cleanup_finished_tensors(i, op_data, last_use_tid)

            if _native_per > 0 and i % _native_per == 0:
                # Sum live across all CUDA devices - Sana 4Kpx VAE runs on cuda:2 per Prism placement, but
                # other components may use other devices. Aggregate so the build matches the NBX
                # `_cuda_live_bytes` sum.
                self._torch_side().live_track(self, i, op_uid, op_data)

        # Precision calibration: one pass of this component is complete
        from neurobrix.core.dtype import calibration as _cal
        _census = _cal.active_census(self._component_name, getattr(self, "_cache_path", None))
        if _census is not None:
            _census.pass_done(decode=self.decode_step)
        self._settle_census()

    def _settle_census(self) -> None:
        """The end of one run of this component while its request measures: a decode step marks the request as
        decoding (`calibration.request_decodes`), and a census whose measurement may end on this run (a decode
        step that observed no op it had not seen, or a later pass of a component outside the decode step once
        its request decodes) is written now (`calibration.settle`); the rest of the request runs the conservative
        path as an unmeasured run does - the compiled sequence rebuilt from the next run on, so the fusion store
        and the captured decode step come back."""
        from neurobrix.core.dtype import calibration as _cal
        if not _cal.measuring():
            return
        container = getattr(self, "_cache_path", None)
        if self.decode_step:
            _cal.request_decodes(container)
        if getattr(self, "_range_census", None) is not None and _cal.settle(container, self._component_name, self.mode):
            self._range_census = None

    def _native_entry(self, input_name: str, value):
        """An input as the native engines take it at the component's entry (the PyTorch branch's `entry`)."""
        return self._torch_side().entry(self, input_name, value)

    def _execute_compiled_graph(self) -> None:
        """
        Execute via CompiledSequence (Zero-Overhead Mode).

        CompiledSequence uses pre-compiled closures for argument resolution:
        - Zero isinstance() checks in hot loop
        - Zero dict lookups (all slots are integers)
        - Zero string operations
        - Arena-based tensor storage with __slots__

        Performance gains vs standard native:
        - ~15-25ms per step → <1ms per step (95%+ reduction in Python overhead)
        - GPU-Util: 60-80% → 90-95% (GPU stays busy)

        THIS IS THE ZERO-OVERHEAD HOT PATH:
        1. Bind weights (once at load - cached after first call)
        2. Bind inputs (per inference)
        3. Run compiled closures (zero overhead)
        4. Gather outputs
        """
        if self._compiled_seq is None or self._interceptors_dirty:
            self._compile_execution_sequence()
            self._interceptors_dirty = False
            self._weights_bound = False  # Force rebind after recompile

        assert self._dag is not None
        tensors = self._dag.get("tensors", {})

        # Reconcile weight key names with graph param names.
        self._reconcile_weight_keys()
        # The reconciliation REBINDS `self._weights` to a new dict; the run context was built
        # on the one before it (`_prepare_execution`). One dict, or `unload_weights` clears the
        # new one and the context keeps every weight of the load alive (see unload_weights).
        if self._ctx is not None:
            self._ctx.weights = self._weights
        self._bind_fp32_constants()

        # Bind weights to arena slots (uses tensor IDs from DAG).
        # _reconcile_weight_keys remapped most names; a robust trailing-suffix
        # fallback covers any residual prefix mismatch it missed (e.g. a build
        # that stored `token_embed.weight` while the rest of the component carries
        # the `encoder.` prefix and the graph param is `encoder.token_embed.weight`
        # - surfaced by the Wan UMT5 text_encoder, whose embed left unbound
        # cascaded the whole encoder to None via NOP propagation). Match the graph
        # param by stripping its leading prefix segments, longest-suffix first; the
        # trailing suffix is unique per tensor so this cannot mis-bind.
        assert self._compiled_seq is not None
        weight_map, self._weight_map_held = graph_weight_map(
            self._weights, tensors, getattr(self, "_weight_map_held", None), GraphExecutor.resolve_by_trailing_suffix)
        self._compiled_seq.bind_weights(weight_map)

        # FGP: Derive per-op device from weight tensor placement
        # Only run once - device layout is static after load_weights.
        if not getattr(self, '_devices_computed', False):
            self._compiled_seq.compute_op_devices()
            self._devices_computed = True

        # Bind inputs to arena slots
        # Input tensor IDs use prefix: input::input_name
        # The ctx.inputs dict uses just the input_name as key
        # For nested dicts like added_cond_kwargs.resolution, navigate the path
        #
        # CRITICAL: Apply same dtype conversion as sequential mode (_prepare_execution)
        # Prism dtype (self.dtype) is source of truth for floating-point inputs
        input_map = {}
        parked: Dict[str, Any] = {}
        assert self._ctx is not None
        for tid in self._graph_input_tids(tensors):
            input_name = tid[7:]  # Strip "input::"
            value = None

            # Check flat key first (handles dotted names like ref_dict.prompt_token),
            # then try nested dict navigation for actual nested inputs
            if input_name in self._ctx.inputs:
                value = self._ctx.inputs[input_name]
            elif "." in input_name:
                # Handle dotted paths for nested dicts (e.g., "added_cond_kwargs.resolution")
                parts = input_name.split(".")
                value = self._ctx.inputs
                found = True
                for part in parts:
                    if isinstance(value, dict) and part in value:
                        value = value[part]
                    else:
                        found = False
                        break
                if not found:
                    value = None

            # The entry dtype is ONE rule, the resolver's (`tensor_resolver.get_input_dtype`, as the
            # op-by-op path applies it in `_prepare_execution`): an input built at or below the
            # compute width enters at the compute dtype, one built wider at its built width as
            # the device stores it, a SEAM in the dtype its producer gave it (None: no cast -
            # narrowed here, an fp32 island became bf16 at every piece entry and the compiled
            # pieces diverged 1.1 % from the whole component, PixArt T5, 2026-09-24). This site
            # used to narrow every float value to the compute dtype on its own, after the rule had
            # already been applied, and undid it (an fp32 timestep read back 2048 for 2049,
            # 2026-10-18).
            if isinstance(value, ParkedTensor):
                # bound at its first reader, through the same entry rule
                parked[tid] = (lambda v=value, n=input_name: self._native_entry(n, v.upload()))
            elif self._torch_side().is_torch_value(value):
                input_map[tid] = self._native_entry(input_name, value)

        assert self._compiled_seq is not None
        self._compiled_seq.bind_inputs(input_map)
        if parked:
            self._compiled_seq.defer_inputs(parked)
        value = parked = None           # the loop's last input, held by this frame otherwise
        self._drop_handed_inputs(input_map, self._ctx.inputs)

        # Bind symbolic shape resolver to CompiledSequence
        # This enables dynamic symbol resolution for ops like view([s0, dim])
        if self._symbolic_shapes_enabled and self._shape_resolver:
            self._compiled_seq.bind_symbols(self._shape_resolver)
            # Slice RoPE constants to match runtime seq_len
            self._compiled_seq.update_seq_dependent_constants()

        # ZERO-OVERHEAD HOT LOOP
        # The run() method uses pre-compiled closures:
        # - args_resolver: lambda arena: [arena[s1], arena[s2], ...]
        # - kwargs_resolver: lambda arena: {"k1": arena[s3], ...}
        # - func: direct function reference (no string dispatch)
        # - output_slots: tuple of integer indices
        assert self._compiled_seq is not None

        self._compiled_seq.run(pre_op_callback=self._pre_op_callback, decode_step=self.decode_step)

        self._compiled_exec_count += 1

        # Store outputs in context for _gather_outputs()
        assert self._ctx is not None
        graph_output_ids = self._ctx.output_tensor_ids
        outputs = self._compiled_seq.gather_outputs(graph_output_ids)
        for tid, tensor in outputs.items():
            self._ctx.tensor_store[tid] = tensor

        # Copy persistent tensors (e.g., hidden states for LLM) to tensor_store
        if self._persistent_tensor_ids:
            persistent_outputs = self._compiled_seq.gather_outputs(list(self._persistent_tensor_ids))
            for tid, tensor in persistent_outputs.items():
                self._ctx.tensor_store[tid] = tensor

    def _compute_last_use(self) -> Dict[str, int]:
        """
        Compute last use index for each tensor.

        When stride optimization is enabled, chain source tensors must live
        as long as their longest-lived view. This is because views created
        via as_strided() share the underlying storage with the chain source.

        Returns:
            Dict mapping tensor_id -> last execution_order index where used
        """
        last_use_tid = {}
        assert self._ctx is not None
        execution_order = self._ctx.execution_order
        ops = self._ctx.ops_metadata

        # Pass 1: Standard last use computation
        for i, op_uid in enumerate(execution_order):
            op_data = ops[op_uid]
            for tid in op_data.get("input_tensor_ids", []):
                last_use_tid[tid] = i

        # Pass 1b: Dead outputs - free immediately at the producing op.
        # Outputs never consumed as any op's input have no entry from pass 1
        # and were NEVER freed. R30 mirror of the triton-sequential liveness
        # (its Step 3): the CogVideoX VAE all-at-once decode captures a
        # never-consumed conv-cache clone per causal conv at full pixel
        # resolution - ~28 GB of dead tensors accumulated and OOM'd the f9
        # proof run; native_layer_norm mean/rstd are the same class.
        graph_outputs = set(self._ctx.output_tensor_ids or [])
        for i, op_uid in enumerate(execution_order):
            op_data = ops[op_uid]
            for out_tid in op_data.get("output_tensor_ids", []):
                if out_tid not in last_use_tid and out_tid not in graph_outputs:
                    last_use_tid[out_tid] = i

        # Pass 2: Extend chain source lifetime to cover all derived views
        # When stride skip is enabled, views share storage with chain source
        stride_skip_enabled = os.environ.get("NBX_STRIDE_SKIP", "0") == "1"
        if stride_skip_enabled and hasattr(self, '_stride_info') and self._stride_info is not None:  # type: ignore[attr-defined]
            # Build reverse mapping: source_tensor_id -> list of view tensor ids
            source_to_views: Dict[str, List[str]] = {}
            for view_tid, stride_info in self._stride_info.items():  # type: ignore[attr-defined]
                if stride_info.source_tensor_id:
                    source_tid = stride_info.source_tensor_id
                    if source_tid not in source_to_views:
                        source_to_views[source_tid] = []
                    source_to_views[source_tid].append(view_tid)

            # For each chain source, extend its lifetime to max of all views
            for source_tid, view_tids in source_to_views.items():
                max_view_last_use = 0
                for view_tid in view_tids:
                    view_last = last_use_tid.get(view_tid, 0)
                    max_view_last_use = max(max_view_last_use, view_last)

                # Extend source tensor's last use if views live longer
                current_last = last_use_tid.get(source_tid, 0)
                if max_view_last_use > current_last:
                    last_use_tid[source_tid] = max_view_last_use

        return last_use_tid

    def _dispatch_op(
        self,
        op_uid: str,
        op_data: Dict[str, Any],
        op_type: str
    ) -> OpExecution:
        """
        Dispatch op to appropriate handler.

        Args:
            op_uid: Operation UID
            op_data: Operation data from DAG
            op_type: Operation type string

        Returns:
            OpExecution type used
        """
        # SEQUENTIAL MODE: Run ALL ops through PyTorch ATen op-by-op
        # Return METADATA to skip nan/inf check - PyTorch handles this correctly
        # (e.g., T5 GELU pow(x,3) produces transient inf that gets masked by where())
        if self.mode == "sequential":
            self._torch_side().execute_native_op(self, op_uid, op_data, op_type)
            return OpExecution.METADATA

        # All other modes (compiled, triton) go through their own execution paths
        # and never reach _dispatch_op. If we get here with an unexpected mode, crash.
        raise RuntimeError(
            f"ZERO FALLBACK: _dispatch_op called with unexpected mode '{self.mode}'. "
            f"Expected 'sequential' (the eager-mode dispatcher sets mode='sequential' "
            f"temporarily; the historical name 'native' is deprecated)."
        )

    def _handle_op_error(
        self,
        op_idx: int,
        total_ops: int,
        op_uid: str,
        op_type: str,
        op_data: Dict[str, Any],
        error: Exception
    ) -> None:
        """Handle and re-raise op execution errors with context."""
        live = []
        for tid in op_data.get("input_tensor_ids", []):
            t = self._tensor_store.get(tid) if hasattr(self, "_tensor_store") else None
            live.append(f"{tid}={list(t.shape) if hasattr(t, 'shape') else '?'}")
        _log.debug(f"[OP-FAIL] {op_uid} ({op_type}) op {op_idx + 1}/{total_ops} "
                   f"trace_in={op_data.get('input_shapes')} live_in=[{', '.join(live)}]")
        raise error

    def _cleanup_finished_tensors(
        self,
        op_idx: int,
        op_data: Dict[str, Any],
        last_use_tid: Dict[str, int]
    ) -> None:
        """
        Clean up tensors that are no longer needed.

        When memory pooling is enabled (NBX_MEMORY_POOL=1), instead of deleting
        tensors, we release them to the pool for potential reuse.

        Args:
            op_idx: Current operation index
            op_data: Current operation data
            last_use_tid: Dict mapping tensor_id -> last use index
        """
        # Check inputs of current op - if this was their last use, delete them
        # (output_tensor_ids included: a dead output's last use IS its
        # producing op - see _compute_last_use pass 1b).
        assert self._ctx is not None
        for tid in (list(op_data.get("input_tensor_ids", []))
                    + list(op_data.get("output_tensor_ids", []))):
            if tid in last_use_tid and last_use_tid[tid] <= op_idx:
                # Check if this is NOT a model output and NOT persistent
                if tid in self._consumed_input_tids:
                    self._ctx.inputs.pop(tid[len("input::"):], None)
                if tid not in self._ctx.output_tensor_ids and tid not in self._persistent_tensor_ids:
                    self._ctx.delete_tensor(tid)

    def _store_op_outputs(
        self,
        op_uid: str,
        op_data: Dict[str, Any],
        result: Any
    ) -> None:
        """
        Store operation outputs in context. While a precision calibration
        runs, the component's census observes every result here (the
        sequential mirror of the compiled loop's observation).

        Args:
            op_uid: Operation UID
            op_data: Operation data from DAG
            result: Result from op execution
        """
        _census = getattr(self, "_range_census", None)
        if _census is not None:
            _census.observe(op_uid, result)
        output_tensor_ids = op_data.get("output_tensor_ids", [])

        if self._torch_side().is_torch_value(result):
            current_outputs = [result]
        elif isinstance(result, (tuple, list)):
            current_outputs = list(result)
        else:
            current_outputs = [result]

        if len(current_outputs) < len(output_tensor_ids):
            op_type = op_data.get("op_type", "unknown")
            raise RuntimeError(
                f"Operator '{op_type}' ({op_uid}) returned {len(current_outputs)} tensors, "
                f"but graph expects {len(output_tensor_ids)}."
            )

        assert self._ctx is not None
        for idx, tid in enumerate(output_tensor_ids):
            self._ctx.store_tensor(tid, current_outputs[idx])

        # Also store in op_outputs for stats and legacy code
        self._ctx.op_outputs[op_uid] = current_outputs

        # NBX_DUMP_TIDS (sequential path): the PyTorch branch's dumper (`dump_tids`)
        _dpath_ds = os.environ.get("NBX_DUMP_TIDS")
        if _dpath_ds:
            self._torch_side().dump_tids(self, op_uid, op_data, output_tensor_ids, current_outputs, _dpath_ds)

    # =========================================================================
    # Output Gathering
    # =========================================================================

    def _gather_outputs(self) -> Dict[str, Any]:
        """
        Gather final outputs using semantic resolution.

        Uses tensor IDs from graph.output_tensor_ids, resolves via TensorResolver.
        Prefers output_name if available for semantic keys.
        """
        assert self._ctx is not None
        assert self._resolver is not None
        output_ids = self._ctx.output_tensor_ids
        tensors_info = self._ctx.tensors_metadata
        outputs = {}

        for tid in output_ids:
            try:
                tensor = self._resolver.resolve(tid)
                # Use output_name as key if available, otherwise tensor_id
                outputs[output_key(tensors_info.get(tid), tid)] = tensor
            except RuntimeError as e:
                raise RuntimeError(f"Failed to gather output '{tid}': {e}")

        return outputs

    def enable_hidden_states_capture(self) -> Optional[str]:
        """
        Enable capture of hidden states for LLM models.

        Must be called BEFORE execute() to mark the hidden_states tensor as persistent.
        This prevents GC from deleting it during execution.

        For models where graph output IS hidden_states (no lm_head in graph,
        e.g. DeepSeek MoE), the graph output tensors are already persistent
        and no extra protection is needed - returns None gracefully.

        For models where graph includes lm_head (output is logits), finds
        the last mm op and protects its first input (hidden_states before projection).

        Returns:
            The tensor ID of the hidden states, or None if graph output is already hidden_states
        """
        if self._dag is None:
            return None

        # Check if graph output is already hidden_states (no lm_head in graph).
        # Graph outputs are always persistent, so no capture needed.
        output_tids = self._dag.get("output_tensor_ids", [])
        if output_tids:
            # Graph outputs are kept by default - no need to protect anything extra.
            # The caller (autoregressive flow) will use get_hidden_states() which
            # handles both cases: lm_head-in-graph and no-lm_head.
            pass

        # Find the last mm op in execution order (for lm_head-in-graph case)
        execution_order = self._dag.get("execution_order", [])
        for op_uid in reversed(execution_order):
            op_data = self._dag["ops"].get(op_uid, {})
            if op_data.get("op_type") in ("aten::mm", "mm"):
                input_ids = op_data.get("input_tensor_ids", [])
                if input_ids:
                    hidden_tid = input_ids[0]  # First input is hidden states
                    self._persistent_tensor_ids.add(hidden_tid)
                    # Forward to compiled sequence so it survives liveness GC
                    if self._compiled_seq is not None:
                        self._compiled_seq.protect_tensor(hidden_tid)
                    return hidden_tid
        return None

    def protect_tensor_id(self, tid: str) -> None:
        """Keep `tid` alive through this executor's run and readable after it, in every engine:
        the compiled sequence pins it (now if compiled, at compile otherwise), the triton
        sequence declares it an output at compile, the op-by-op engines skip it at eviction and
        capture it. The same protection `enable_hidden_states_capture` gives the pre-head
        tensor, for a tid chosen by the caller - a `layer_streaming` piece is told which of the
        tensors it produces its component's base protects."""
        self._persistent_tensor_ids.add(tid)
        if self._compiled_seq is not None:
            self._compiled_seq.protect_tensor(tid)

    def accumulation_dtype(self, dtype):
        """The dtype this executor's DtypeEngine sums the partials of a contraction in, for a
        partial of `dtype` (`accumulation_dtype` of the engine the mode runs: the ATen
        `DtypeEngine` in compiled and sequential, the `TritonDtypeEngine` in the Triton modes,
        torch-free there - R33). Asked by a stretch run in slices of a token axis
        (`pytorch/strategies/chunked_piece`) where it joins the slices of a contraction."""
        if self.mode in ("triton", "triton_sequential"):
            return self._triton_side().accumulation_dtype(self, dtype)
        if self._dtype_engine is None:
            raise RuntimeError(f"accumulation_dtype: the {self.mode} executor holds no DtypeEngine")
        return self._dtype_engine.accumulation_dtype(dtype)

    def pin_fp32_ops(self, uids) -> None:
        """From the next run on, the ops `uids` compute in fp32 and keep an fp32 output, in every
        mode - the precision contract's island semantics, set by a plan rather than a calibration
        record. Asked by a stretch run in slices (`pytorch/strategies/chunked_piece`): the partial of a
        contraction over the sliced axis is produced at the accumulator's width, so the slices are
        summed unrounded and the sum is stored once, as the whole op rounds once. Compiled and
        triton rebuild their sequence with the pins; triton-sequential resolves them at each run;
        sequential casts through the same DtypeEngine (`amp_cast_inputs` / `amp_cast_result`)."""
        new = frozenset(uids) - self._plan_fp32_pins
        if not new:
            return
        self._plan_fp32_pins = self._plan_fp32_pins | new
        if self._dtype_engine is not None:
            self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids = \
                self._resolve_fp16_activation_policy(self._dtype_engine.compute_dtype)
            self._dtype_engine.set_precision_contract(
                self._activations_fp16_safe, self._fp32_op_uids, self._narrow_op_uids)
            self._interceptors_dirty = True          # compiled: rebuilt with the pins
        if getattr(self, "_triton_seq", None) is not None:
            self._drop_triton_sequence()

    def tensors_of_last_run(self, tids) -> Dict[str, Any]:
        """The tensors named by `tids` as this executor's LAST run left them, read where its
        engine keeps them: the triton sequence's arena, the triton op-by-op capture, or the
        torch execution context. A tid the run did not keep is absent from the result. Read it
        before `unload_weights`, which drops all three. No torch here: the triton arms are
        NBXTensor end to end (R33)."""
        tids = list(tids)
        if not tids:
            return {}
        if self.mode in ("triton", "triton_sequential"):
            seq = getattr(self, "_triton_seq", None)
            if seq is not None:
                return seq.gather_outputs(tids)
            captured = getattr(self, "_tritonseq_captured", None) or {}
            return {t: captured[t] for t in tids if captured.get(t) is not None}
        store = self._ctx.tensor_store if self._ctx is not None else {}
        return {t: store[t] for t in tids if store.get(t) is not None}

    def get_hidden_states(
        self,
        expected_hidden_dim: int = 4096,
        expected_batch_size: Optional[int] = None
    ) -> Optional[Any]:
        """
        Extract hidden states from the last execution (for LLM models).

        Two strategies (family-aware):
        1. Graph output IS hidden_states (no lm_head in graph, e.g. DeepSeek MoE):
           → Use graph output tensor directly if last dim == expected_hidden_dim
        2. Graph includes lm_head (output is logits, e.g. Janus):
           → Find last mm, get its first input (hidden_states before projection)

        Args:
            expected_hidden_dim: Expected hidden dimension (e.g., 4096 for 7B, 2048 for MoE)
            expected_batch_size: Expected batch size (e.g., 2 for CFG). If None, inferred.

        Returns:
            Hidden states tensor [batch, seq_len, hidden_dim] or None
        """
        # Triton mode: tensor_store is not populated (execution lives in
        # the TritonSequence arena, not self._ctx). Read the persistent
        # tid's slot directly from the triton sequence's arena.
        if self.mode in ("triton", "triton_sequential"):
            return self._get_hidden_states_triton(
                expected_hidden_dim, expected_batch_size)

        # A streamed base reads what its pieces left (`_pieces_capture`); any
        # other executor reads its own last run.
        if self._pieces_capture is not None:
            store = self._pieces_capture
        elif self._ctx is not None:
            store = self._ctx.tensor_store
        else:
            return None

        # Strategy 1: Check graph output - if last dim matches hidden_dim,
        # the graph outputs hidden_states directly (no lm_head in graph).
        assert self._dag is not None
        for tid in _primary_output_tids(self._dag):
            tensor = store.get(tid)
            if tensor is not None and tensor.shape[-1] == expected_hidden_dim:
                result = self._reshape_hidden(tensor, expected_hidden_dim, expected_batch_size)
                if result is not None:
                    return result

        # Strategy 2: Find last mm op (lm_head projection), get its input.
        assert self._dag is not None
        execution_order = self._dag.get("execution_order", [])
        last_mm_uid = None
        for op_uid in reversed(execution_order):
            op_data = self._dag["ops"].get(op_uid, {})
            if op_data.get("op_type") in ("aten::mm", "mm"):
                last_mm_uid = op_uid
                break

        if not last_mm_uid:
            return None

        assert self._dag is not None
        op_data = self._dag["ops"][last_mm_uid]
        input_ids = op_data.get("input_tensor_ids", [])
        if len(input_ids) < 1:
            return None

        hidden_tid = input_ids[0]
        hidden_tensor = store.get(hidden_tid)
        if hidden_tensor is None:
            return None

        return self._reshape_hidden(hidden_tensor, expected_hidden_dim, expected_batch_size)

    def _get_hidden_states_triton(
        self,
        expected_hidden_dim: int,
        expected_batch_size: Optional[int],
    ) -> Optional[Any]:
        """Triton-mode hidden-states retrieval (both triton engines).

        Mirrors the two-strategy cascade of the native `get_hidden_states`
        but reads from the triton execution state: the TritonSequence arena
        in compiled mode, or the per-run capture dict populated by
        `_run_triton_sequential` in op-by-op mode (P-TRITON-IMAGE-AR - the
        former `_triton_seq`-only read returned None in triton_sequential,
        so the session's output-scan silently handed the text-vocab logits
        to the image strategy as "hidden states"). Returns an NBXTensor -
        callers on the triton path are already NBX-native (TritonLMSession).
        """
        assert self._dag is not None
        triton_seq = getattr(self, "_triton_seq", None)
        seq_captured = getattr(self, "_tritonseq_captured", None)
        pieces = self._pieces_capture
        if pieces is not None:
            # A streamed base: what its pieces left (see `_pieces_capture`).
            def _gather(tids):
                return {t: pieces.get(t) for t in tids}
        elif triton_seq is not None:
            def _gather(tids):
                return triton_seq.gather_outputs(list(tids))
        elif seq_captured is not None:
            def _gather(tids):
                return {t: seq_captured.get(t) for t in tids}
        else:
            return None

        # Strategy 1: declared graph output whose last dim matches hidden_dim
        for tid, tensor in _gather(_primary_output_tids(self._dag)).items():
            if tensor is not None and tensor.shape[-1] == expected_hidden_dim:
                return tensor

        # Strategy 2: pre-lm_head input (image-AR LLMs: graph output is
        # text-vocab logits, hidden states are the first input to the
        # last aten::mm). Requires that enable_hidden_states_capture()
        # added hidden_tid to _persistent_tensor_ids BEFORE the first run -
        # compiled mode threads it into the dag's declared outputs at
        # _ensure_triton_compiled so the arena slot survives liveness GC;
        # sequential mode protects the tid from eviction and captures it
        # per run.
        execution_order = self._dag.get("execution_order", [])
        last_mm_uid = None
        for op_uid in reversed(execution_order):
            op_data = self._dag["ops"].get(op_uid, {})
            if op_data.get("op_type") in ("aten::mm", "mm"):
                last_mm_uid = op_uid
                break
        if not last_mm_uid:
            return None
        op_data = self._dag["ops"][last_mm_uid]
        input_ids = op_data.get("input_tensor_ids", [])
        if not input_ids:
            return None
        hidden_tid = input_ids[0]
        hidden = _gather([hidden_tid]).get(hidden_tid)
        if hidden is None:
            return None
        # Contract guard (ZERO FALLBACK): for text LLMs whose lm_head lives
        # in a SEPARATE component, the last in-graph mm is an FFN projection
        # - its input width is the FFN intermediate size, not the model
        # width. Returning it would feed a mis-shaped tensor into the decode
        # loop; refuse instead, so the caller's output-scan stays
        # authoritative for those graphs.
        if hidden.shape[-1] != expected_hidden_dim:
            return None
        # Unflatten: the pre-lm_head tensor is the (B*S, D) view per the
        # built lm_head matmul. Restore (batch, seq, hidden) using the
        # caller-provided batch (CFG image-AR runs at batch=2).
        if hidden.ndim == 2:
            total = hidden.shape[0]
            bsz = expected_batch_size or 1
            if bsz > 1 and total % bsz == 0:
                return hidden.view(bsz, total // bsz, expected_hidden_dim)
            return hidden.unsqueeze(0)
        return hidden

    def _reshape_hidden(
        self,
        tensor: Any,
        expected_hidden_dim: int,
        expected_batch_size: Optional[int] = None
    ) -> Optional[Any]:
        """Reshape hidden states tensor to [batch, seq, hidden_dim]."""
        if tensor.dim() == 2:
            total_tokens, hidden_dim = tensor.shape
            if hidden_dim == expected_hidden_dim:
                if expected_batch_size is not None and expected_batch_size > 1:
                    batch_size = expected_batch_size
                else:
                    batch_size = self._last_symbols.get("s0", 1) if hasattr(self, "_last_symbols") else 1

                if batch_size > 1 and total_tokens % batch_size == 0:
                    seq_len = total_tokens // batch_size
                    return tensor.view(batch_size, seq_len, hidden_dim)
                else:
                    return tensor.unsqueeze(0)
        elif tensor.dim() == 3:
            if tensor.shape[-1] == expected_hidden_dim:
                return tensor
        return None

    # =========================================================================
    # Properties and Utilities
    # =========================================================================

    @property
    def op_count(self) -> int:
        """Total number of operations in graph."""
        if self._dag is None:
            return 0
        return len(self._dag.get("ops", {}))

    @property
    def dag(self) -> Optional[Dict[str, Any]]:
        """Get raw DAG dict (read-only access)."""
        return self._dag


    def get_embed_tokens(self) -> "Optional[Any]":
        """Get embedding weight tensor for token embedding (LLMs).

        NeuroTax standard names: token_embed.weight, embed.weight
        Some models prefix with 'model.': model.token_embed.weight
        """
        # Try exact NeuroTax names first
        for pattern in ("token_embed.weight", "model.token_embed.weight",
                        "embed.weight", "weight"):
            if pattern in self._weights:
                return self._weights[pattern]
        # Fallback: find any 2D weight with 'embed' in key (NeuroTax standard)
        for key, weight in self._weights.items():
            if "embed" in key and weight.dim() == 2:
                return weight
        return None

    get_embed_weight = get_embed_tokens

    def release_run_tensors(self) -> None:
        """Drop what the last run left in the arena - its inputs and its intermediates, outputs included - keeping
        the weights bound. A caller that has consumed a run's outputs and runs the executor again (a temporal
        stream's chunks) frees the run's memory here: an arena keeps its slots to the next run, and two chunk
        executors each kept a whole chunk's tensors (CogVideoX-5b-I2V's VAE: 8.3 GB held after its first chunk)."""
        if self._compiled_seq is not None:
            self._compiled_seq.drop_slots(weights=False)
        if self.mode in _branch_door.TRITON_MODES:
            self._triton_side().end_triton_run_tensors(self)
        # the run's context and its resolver hold the run's tensor store (its outputs included), and the Triton
        # sequential path its captured tensors
        self._ctx = None
        if hasattr(self, "_resolver"):
            self._resolver = None
        if hasattr(self, "_tritonseq_captured"):
            self._tritonseq_captured = {}

    def _drop_triton_sequence(self) -> None:
        """Release the compiled Triton sequence: its arena (NBXTensor slots) after a device sync,
        so `__del__` -> free_device cannot race an async kernel still reading the memory, and its
        recorded replay plans (slabs + captured graphs), which the weak registry does not. The
        next triton run compiles anew (`_ensure_triton_compiled`)."""
        self._triton_side().drop_triton_sequence(self)

    def unload_weights(self) -> None:
        """
        Unload all weights from GPU to free memory.

        Call this when the component is no longer needed (e.g., before VAE decode).
        Respects _persistent flag: when True, weights stay in VRAM (serving mode).

        CRITICAL: Must clear the compiled sequence arena BEFORE clearing weights
        dict, because the arena holds direct references to weight tensors in its
        slots. Without this, tensor refs survive in arena → GPU memory never
        freed. Applies to BOTH the native `_compiled_seq._arena` (torch.Tensor
        slots) and the triton `_triton_seq._arena` (NBXTensor slots). The
        `_triton_seq` attribute is created lazily in `_ensure_triton_compiled`,
        so guard with `hasattr`.
        """
        if self._persistent:
            return

        # Step 1a: Clear native compiled sequence arena (torch.Tensor refs).
        if self._compiled_seq is not None:
            assert hasattr(self._compiled_seq, '_arena')
            self._compiled_seq.drop_slots(weights=True)
            self._compiled_seq = None
        self._weight_map_held = None        # the weights the arena held (`graph_weight_map`) go with it

        # Step 1b: Clear triton sequence arena (NBXTensor refs).
        # Sync before releasing NBXTensor Python refs so __del__ → free_device
        # can't race an async kernel still reading the memory (UAF).
        if hasattr(self, '_triton_seq') and self._triton_seq is not None:
            self._drop_triton_sequence()

        # Step 1c: Drop the triton_sequential per-run capture (holds NBXTensor
        # refs to the last run's outputs + persistent tids - e.g. the image-AR
        # LM's text-vocab logits, ~250 MB - which would otherwise survive the
        # LM unload that precedes the VQ decoder).
        if hasattr(self, '_tritonseq_captured'):
            self._tritonseq_captured = {}
        # Same hazard on a streamed base: what its pieces left (`_pieces_capture`).
        if self._pieces_capture is not None:
            self._pieces_capture = {}

        # Step 2: Use centralized memory manager
        _released = len(self._weights or {})
        MemoryManager.cleanup_context(self._ctx)
        MemoryManager.unload_weights(self._weights)
        # The load says when a component arrives; the release says when it leaves - the two lines a
        # per-second memory build is aligned on to read which components a peak held (Apple silicon's unified
        # overruns peaked at a component load, 2026-10-14; nothing said whether the previous one had left).
        if _released:
            _log.debug(f"   [{'Triton' if str(self.mode).startswith('triton') else 'Compiled'}] "
                       f"'{getattr(self, '_component_name', '?')}': released {_released} weights"
                       f"{_cuda_peak_since_load(getattr(self, 'device', ''), self.mode, self.__dict__.pop('_held_window', None))}"
                       f"{_left_after_release(getattr(self, 'device', ''), self.mode)}")
        # Step 3: the last run's context goes with them. It holds the weight dict the run was
        # built on (`ExecutionContext.weights`), which `_reconcile_weight_keys` had replaced on
        # the executor by the time the step above cleared it - so every weight of the load
        # outlived the unload through `self._ctx` until the executor's NEXT run. Measured on
        # SANA-Video (CPU, 2026-10-05): at post_loop the transformer's `_weights` held 0 tensors
        # and its `_ctx.weights` 498 (7848 MB). On a 16 GB V100 that is the 14.40 GiB the VAE's
        # tiled decode met at aten.convolution::33; under layer_streaming every piece kept its
        # own, so "one resident at a time" held the whole component. No reader needs it after
        # an unload: the last run's tensors were cleared above, and every reader checks None.
        self._ctx = None
        self._resolver = None
        self._weights_loaded = self._weights_bound = self._fp32_constants_bound = False

    def cleanup(self) -> None:
        """
        Release per-request resources.

        Respects _persistent flag: when True, preserves weights in VRAM
        and keeps compiled sequence for reuse. Only clears per-request
        intermediates (arena slots, execution context).

        Mirrors the unload_weights arena-clear for BOTH native
        `_compiled_seq._arena` (torch.Tensor slots) and triton
        `_triton_seq._arena` (NBXTensor slots). Unlike unload_weights,
        cleanup preserves the sequence objects themselves so subsequent
        requests can rebind fresh weights into the same compiled slot
        mapping without recompiling the op graph.
        """
        # Both modes: the per-request state goes (the arena slots, the triton_sequential capture refs - the
        # unload_weights Step 1c retention hazard - and the execution context). The sequences themselves stay:
        # R2 rebinds fresh weights into the same slots (`_persistent_tensor_ids` remain valid).
        if self._compiled_seq is not None:
            assert hasattr(self._compiled_seq, '_arena')
            self._compiled_seq.drop_slots(weights=True)
        self._weight_map_held = None        # the weights the arena held (`graph_weight_map`) go with it
        if getattr(self, "_triton_seq", None) is not None:
            self._triton_side().release_triton_store(self)
        if hasattr(self, '_tritonseq_captured'):
            self._tritonseq_captured = {}
        if self._pieces_capture is not None:
            self._pieces_capture = {}
        MemoryManager.cleanup_context(self._ctx)
        if self._persistent:
            return      # persistent mode keeps the weights in VRAM and the compiled sequences (native and triton)

        # Standard mode: the weights go, the compiled op graph stays (MoE fusion, SymPromotion, DtypeEngine rules -
        # recompiling is expensive and produces identical results). The strategy installed on this executor
        # uninstalls FIRST, the order of `_unload_component_weights`: held pieces and a zero3 ratchet drop what they
        # hold into the base's arena before it is freed.
        getattr(self, "strategy_uninstall", lambda: None)()
        MemoryManager.unload_weights(self._weights)
        self._weights_loaded = False  # Allow re-loading on next use
        # The request's context and the host block go with the weights, as in `unload_weights` (its Step 3): the
        # context holds the weight dict the run was built on, so every weight outlived this cleanup until the NEXT
        # run rebuilt it - after that run's load. A cold-served daemon then held two copies at each load (Qwen3-Coder
        # 30B on lazy_sequential: 118 GB resident during request 2's load, 61 GB between requests; its tools request
        # died at 22:55-23:02 on a machine already busy, 2026-11-08). The pinned host block (`pinned_block`) is held by
        # the executor and by those views: both released here.
        self._ctx = None
        self.__dict__.pop("_pinned_host_block", None)
