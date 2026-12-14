"""
CompiledSequence - Zero-Overhead Pre-compiled Execution Sequence

Eliminates ALL Python overhead in the execution loop by:
1. Pre-resolving all tensor lookups to integer indices
2. Pre-binding function references (no string dispatch)
3. Using list-based arena with __slots__ instead of dict-based tensor_store
4. Pre-generating resolver CLOSURES that eliminate isinstance() at runtime

Performance gains vs legacy:
- Legacy: isinstance() check for EVERY arg at runtime (~100ns each)
- CompiledSequence: Pre-compiled closures, zero isinstance() in hot loop

Based on:
- CUDA Graphs (capture/replay pattern)
- JAX JIT (graph capture + compilation)
- TorchDynamo (graph mode)
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from neurobrix.core.module.temporal_stream_runner import STATE_OUT_PREFIX
from neurobrix.core.runtime.sequence_steps import SequenceSteps   # the steps both sequences share
import os
import torch

from neurobrix.pytorch.core.dtype.config import parse_dtype as _cfg_parse_dtype, DTYPE_MAP as _DTYPE_MAP
from neurobrix.core.runtime import symexpr as _symexpr, liveness as _liveness
from neurobrix.pytorch.core.runtime.card_handoff import to_card
from .compiled_ops import CompiledOpResolver
# R30: the same "what would have fit" sentence as the triton sequence. It fires on
# a DeviceOOMError, which this path raises wherever an NBXTensor allocation sits in
# it. A torch OOM passes through untouched, deliberately: torch's own message
# already carries the free and total figures, and re-deriving them from its prose
# is exactly the string-parsing this design exists to avoid.
from neurobrix.pytorch.device import set_torch_device as _set_torch_device
import logging
from neurobrix import branch_door as _branch_door
_log = logging.getLogger(__name__)


def _live_dump_on_oom(err, arena, tid_of_slot) -> None:
    """`NBX_LIVE_DUMP_ON_OOM=1`, the Triton engine's door (triton/sequence.py) on this engine: at a refused
    allocation, every CUDA tensor of 100 MB or more alive in the process - its arena tensor id when a slot holds it
    (else ORPHAN), shape, bytes, the storage it views and what refers to it. Off by default; diagnosis only."""
    if os.environ.get("NBX_LIVE_DUMP_ON_OOM") != "1" or "out of memory" not in str(err):
        return
    import gc
    slot_ptr = {}
    for s, t in enumerate(arena or ()):
        if isinstance(t, torch.Tensor) and t.is_cuda:
            slot_ptr.setdefault(t.untyped_storage().data_ptr(), []).append(tid_of_slot.get(s, f"slot{s}"))
    seen = 0
    for o in gc.get_objects():
        if not (isinstance(o, torch.Tensor) and o.is_cuda):
            continue
        st = o.untyped_storage()
        if st.nbytes() < 100 * 1024 * 1024:
            continue
        refs = [type(r).__name__ + (f"[len={len(r)}]" if hasattr(r, "__len__") else "") for r in gc.get_referrers(o)][:6]
        _log.debug(f"[LIVE_TORCH] {(slot_ptr.get(st.data_ptr()) or ['ORPHAN'])[0]} shape={tuple(o.shape)} "
                   f"storage={st.nbytes() / 2**20:.0f}MB ptr={st.data_ptr()} referrers={refs}")
        seen += 1
    _log.debug(f"[LIVE_TORCH] {seen} tensor(s) of 100 MB or more; allocated {torch.cuda.memory_allocated() / 2**20:.0f} MB")

# TEMP diagnostic state for _maybe_dump_tid_native (CompiledSequence has
# __slots__, so per-instance dump state lives in this module-level dict
# keyed by id(self)).
_DUMP_STATE_NATIVE: Dict[int, Dict[str, Any]] = {}

# ============================================================================
# DEBUG FLAGS - read once at import time, not per-step
# ============================================================================
_TRACE_NAN = os.environ.get("NBX_TRACE_NAN", "0") == "1"
_NAN_GUARD = os.environ.get("NBX_NAN_GUARD", "0") == "1"
_NAN_GUARD_VERBOSE = os.environ.get("NBX_NAN_GUARD_VERBOSE", "0") == "1"
_TRACE_ZEROS = os.environ.get("NBX_TRACE_ZEROS", "0") == "1"

#: what `CompiledSequence._call_op` returns for an op on a dead MoE path: its outputs are None and its dead slots freed
_NOP = object()


# ============================================================================
# ACCUMULATOR OPS - pass through base tensor when source args are None
# Used by NOP propagation for dynamic MoE routing (deactivated expert paths).
# These ops take (base_tensor, dim, indices, source) and accumulate into base.
# When an expert is deactivated, indices/source are None → pass through base.
# ============================================================================
_ACCUMULATOR_OPS = frozenset({
    "aten::scatter_reduce", "aten::scatter_add", "aten::index_add",
    "aten::scatter", "aten::index_put",
})

# ============================================================================
# TRANSFORMER BLOCK REGEX - used by get_op_blocks() introspection and shared
# with execution strategies (zero3 pipelining) that need to group weights or
# ops by transformer layer. Pattern extracts the integer block index from
# tensor/weight names following both NeuroTax (NeuroBrix standard, singular
# "block.N.") and HuggingFace / native conventions (plural "blocks.N.",
# "layers.N.", "model.layers.N.", etc.).
#   "block.0.attn.q"          → 0  (NeuroTax - the canonical form in NBX)
#   "blocks.0.attn.wq"        → 0  (vendor plural)
#   "model.layers.12.mlp.gate" → 12
#   "encoder.layers.5.norm"   → 5
# Non-block names (embeddings, final norms, lm_head) return no match - these
# are classified as block_idx = -1 by get_op_blocks().
# Single source of truth lives in neurobrix.nbx.weight_presence.
# ============================================================================
from neurobrix.nbx.weight_presence import BLOCK_RE


_BITS_OF_ITEMSIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _torch_same_bits(a, b) -> bool:
    """Bitwise equality (shape, dtype, device and every bit: -0.0 is not 0.0, a NaN equals its own bits) - the
    invariant state's reuse test (core/state/invariant.py)."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.is_complex():
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    if a.dtype != torch.bool:
        bits = _BITS_OF_ITEMSIZE[a.element_size()]
        a, b = a.contiguous().view(bits), b.contiguous().view(bits)
    return bool(torch.equal(a, b))


def _torch_keep(t):
    return t.clone()


def _torch_address(t) -> int:
    return t.untyped_storage().data_ptr() + t.storage_offset() * t.element_size()


def _torch_shares_storage(a, b) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _has_none_arg(args: tuple) -> bool:
    """Check if any arg is None, including inside list/tuple args.

    MoE routing produces dynamic-length unbind outputs. When fewer experts
    are active than at build time, excess slots are None. These None values
    can appear as top-level args OR inside list args (e.g. aten::index(t, [None])).
    """
    for a in args:
        if a is None:
            return True
        if isinstance(a, (list, tuple)):
            if any(item is None for item in a):
                return True
    return False


# ============================================================================
# ARGUMENT TYPES (compile-time only, never seen at runtime)
# ============================================================================

def _refuse_unbound(resolver, symbol_id, trace_value) -> None:
    """ZERO FALLBACK for a symbol the runtime did not bind (the ATen compiled path)."""
    from neurobrix.core.runtime.shape_resolver import ShapeResolutionError
    info = {}
    if resolver is not None:
        info = getattr(resolver, "_symbols", {}).get(symbol_id) or {}
    bound = sorted(resolver.get_bound_symbols()) if resolver is not None else "no resolver"
    raise ShapeResolutionError(
        f"ZERO FALLBACK: symbol '{symbol_id}' ({info.get('name')}, binds from "
        f"{info.get('source')}) is not bound at runtime; its build-time value {trace_value} is a "
        f"witnessed extent, not a value. Bound: {bound}.")


@dataclass(frozen=True)

class TensorSlot:
    """Reference to a tensor in the memory arena by index."""
    slot: int


@dataclass(frozen=True)
class ScalarArg:
    """Literal scalar value (int, float, bool, None)."""
    value: Any


@dataclass(frozen=True)
class ListArg:
    """List of values (may contain TensorSlots or ScalarArgs)."""
    items: Tuple[Any, ...]


@dataclass(frozen=True)
class DtypeArg:
    """Pre-resolved torch dtype."""
    dtype: torch.dtype


@dataclass(frozen=True)
class SymbolArg:
    """
    Reference to a symbolic dimension that must be resolved at runtime.

    Unlike ScalarArg which captures a static value at compile time,
    SymbolArg defers resolution until execution when actual input
    tensor shapes are known.

    Fields:
        symbol_id: Symbol identifier (e.g., "s0", "s1")
        trace_value: Value at build time (fallback for graphs without symbolic context)
        offset: Constant offset added to resolved value (for seq_len + 1 cases)
    """
    symbol_id: str
    trace_value: int
    offset: int = 0


@dataclass(frozen=True)
class ExprArg:
    """
    Symbolic expression that resolves at runtime via SymbolicShapeResolver.

    Handles any tree of the shared vocabulary (core/runtime/symexpr.py):
    - floordiv: (s1 + pad) // stride + 1
    - add/sub/mul/mod/neg: nested expressions
    - truediv/sqrt: real values at a scalar slot (a rotary linspace's bounds)

    Used for spatial dimensions in view/reshape ops that are derived from
    input spatial dims through conv chains, and for scalar arguments that
    follow the request. The slot (shape or scalar) is chosen where its
    resolver is built: a list element is a shape, a top-level argument a scalar.

    Fields:
        expr_dict: Raw expression dict from graph.json (evaluated recursively)
        trace_value: Value at build time (named in a refusal, never answered)
    """
    expr_dict: dict
    trace_value: Any            # int for an extent, float for a real bound


# The kinds of a compiled argument's part (`CompiledSequence._arg_part`): a constant, an arena slot, a closure of the arena
_CONST, _SLOT, _FN = object(), object(), object()
#: the step shapes (bindings of the shape symbols) a sequence keeps a resolved dispatch for (`CompiledSequence._dispatch`)
_DISPATCH_KEYS_KEPT = 16


def _join_list(parts) -> Callable[["TensorArena"], List[Any]]:
    """The closure that builds a list of its own at each call from `parts` ((kind, payload) of `_arg_part`): constants
    copied from one template, arena slots read straight from the arena's list, closures called."""
    tmpl = [v if kind is _CONST else None for kind, v in parts]
    slots = tuple((i, v) for i, (kind, v) in enumerate(parts) if kind is _SLOT)
    fns = tuple((i, v) for i, (kind, v) in enumerate(parts) if kind is _FN)
    if not slots and not fns:
        return lambda _arena: tmpl.copy()
    if not fns and len(slots) == len(tmpl):
        order = tuple(s for _, s in slots)
        if len(order) == 1:
            (s0,) = order
            return lambda arena: [arena._memory[s0]]
        if len(order) == 2:
            s0, s1 = order
            return lambda arena: [arena._memory[s0], arena._memory[s1]]
        return lambda arena: [arena._memory[s] for s in order]
    if not fns and len(slots) == 1:
        ((i0, s0),) = slots

        def one_slot(arena):
            out = tmpl.copy()
            out[i0] = arena._memory[s0]
            return out
        return one_slot

    def build(arena):
        out = tmpl.copy()
        if slots:
            mem = arena._memory
            for i, s in slots:
                out[i] = mem[s]
        for i, f in fns:
            out[i] = f(arena)
        return out
    return build


# ============================================================================
# TENSOR ARENA WITH __slots__ FOR MAXIMUM SPEED
# ============================================================================

class TensorArena:
    """
    Ultra-fast tensor storage using __slots__ for O(1) access.

    Slot ordering: [weights...][inputs...][intermediates...]
    This allows efficient clear_intermediates() by only clearing tail slots.
    """
    __slots__ = ('_memory', '_num_weights', '_num_inputs')

    def __init__(self, size: int, num_weights: int = 0, num_inputs: int = 0):
        self._memory: List[Optional[torch.Tensor]] = [None] * size
        self._num_weights = num_weights
        self._num_inputs = num_inputs

    def __getitem__(self, idx: int) -> Optional[torch.Tensor]:
        return self._memory[idx]

    def __setitem__(self, idx: int, value: Optional[torch.Tensor]) -> None:
        self._memory[idx] = value

    def __len__(self) -> int:
        return len(self._memory)

    def clear_intermediates(self) -> None:
        """Clear only intermediate tensors (keep weights and inputs)."""
        start = self._num_weights + self._num_inputs
        for i in range(start, len(self._memory)):
            self._memory[i] = None

    def clear_inputs(self) -> None:
        """Clear input tensors (for next inference)."""
        start = self._num_weights
        end = self._num_weights + self._num_inputs
        for i in range(start, end):
            self._memory[i] = None

    def clear_all(self) -> None:
        """Clear all tensors."""
        for i in range(len(self._memory)):
            self._memory[i] = None


# ============================================================================
# COMPILED OP WITH PRE-COMPILED RESOLVERS
# ============================================================================

@dataclass
class CompiledOp:
    """
    Pre-compiled operation with closure-based argument resolution.

    The resolvers are closures generated at compile time that capture
    slot indices. At runtime, zero isinstance() checks are needed.

    kill_slots: Tensor slots to free AFTER this op executes (liveness analysis).
    """
    op_uid: str                              # For debugging only
    op_type: str                             # For debugging only
    func: Callable                           # Direct function reference
    args_resolver: Callable[[TensorArena], List[Any]]   # Closure: arena -> [args]
    kwargs_resolver: Callable[[TensorArena], Dict[str, Any]]  # Closure: arena -> {kwargs}
    output_slots: Tuple[int, ...]            # Support multi-output ops (split, chunk)
    kill_slots: Tuple[int, ...] = ()         # Slots to free after execution (Dead Tensor Analysis)
    weight_input_slots: Tuple[int, ...] = () # Weight/buffer slots consumed by this op (for FGP device derivation)
    all_input_slots: Tuple[int, ...] = ()    # ALL input slots (weights + activations) for cross-device detection
    device: Optional[torch.device] = None     # torch.device derived from weight placement (set by compute_op_devices)
    needs_transfer: bool = False              # True only for ops at GPU boundary (set by compute_op_devices)
    arg_specs: Optional[Tuple[Any, ...]] = None              # the compiled args the resolvers were built from (None:
    kwarg_specs: Optional[Tuple[Tuple[str, Any], ...]] = None  # an op with resolvers of its own, the fused MoE)


# ============================================================================
# COMPILED SEQUENCE WITH CLOSURE-BASED RESOLUTION
# ============================================================================

def _placement_of(op, args, ops=()) -> str:
    """The placement facts of a failed multi-device op, for its error: the device its plan gave it, whether it was
    marked as a boundary, the device of each tensor input, and the op that produced each input slot with its planned
    device."""
    slots = list(getattr(op, 'all_input_slots', None) or ())
    devs = [f"{type(a).__name__}@{a.device}" for a in args if hasattr(a, 'device')]
    producers = []
    for s in slots:
        p = next((o for o in ops if s in (o.output_slots or ())), None)
        producers.append(f"{s}<-{p.op_uid}@{p.device}" if p is not None else f"{s}<-(weight or input)")
    return (f" - op device {op.device}, marked as a device boundary: {bool(op.needs_transfer)}, "
            f"tensor inputs on {devs}, produced by {producers}")



from neurobrix.pytorch.core.runtime.graph.moe_choice_routing import resolve_choice_routing_slot, route_choice_on_device  # noqa: E402


class CompiledSequence(SequenceSteps):
    """
    Pre-compiled execution sequence with zero runtime isinstance() checks.

    Key innovation: Instead of storing TensorSlot/ScalarArg objects and
    checking their type at runtime, we generate CLOSURES at compile time
    that directly access the arena or return constant values.

    Memory Arena Layout:
        [0..W-1]              : Weight tensors (persistent)
        [W..W+I-1]            : Input tensors (per-inference)
        [W+I..N-1]            : Intermediate tensors (cleared between steps)

    Usage:
        seq = CompiledSequence(dag, device, dtype)  # 100% autonomous
        seq.compile()

        # Once at load time
        seq.bind_weights(weights_dict)

        # Per inference
        seq.bind_inputs(inputs_dict)
        seq.run()  # ZERO overhead hot loop
        outputs = seq.gather_outputs()
    """

    __slots__ = (
        'dag', 'op_resolver', 'device', 'dtype',
        '_ops', '_arena', '_release_from',
        '_tensor_id_to_slot', '_slot_to_tensor_id',
        '_weight_tensor_ids', '_input_tensor_ids', '_output_tensor_ids',
        '_num_weights', '_num_inputs', '_num_intermediates',
        '_compiled', '_next_slot',
        '_shape_resolver',  # SymbolicShapeResolver for runtime symbol resolution
        '_is_multi_device',  # FGP: True when weights span multiple devices
        '_persistent_tensor_ids',  # Protected from liveness GC (e.g., hidden states for LLM)
        '_consumed_input_tids',  # inputs handed over to the run: freed at their last use, not protected
        '_deferred_at',  # {op index: [(tid, provider)]}: parked inputs bound right before their first reader
        '_config_constants',  # profile.json architectural ints, protected from value-matched shape rewrites
        '_op_interceptors',  # Op interceptors for KV cache (maps op_type -> interceptor)
        '_op_uid_interceptors',  # Fine-grained per-op_uid interceptors for op-level tiling
        '_sdpa_kv_layout',  # op_uid -> (k_pre_transposed, v_pre_transposed), read from the graph at compile
        '_seq_dependent_constants',  # Constants with build-time seq_len dim: [(slot, axis, sym_id, build_val)]
        '_seq_constant_originals',  # Original full-size constants: {slot: tensor} - never narrowed
        '_pretranspose_weights',  # Weight tensor IDs that need .t().contiguous() at bind time
        '_op_blocks_cache',  # Cache for get_op_blocks() - immutable post-compile
        '_const_fold_plan',  # dag["_optim_const_fold"] partition, executed once at bind (Phase 2)
        '_const_fold_sig',  # identity signature of the partition's external inputs at last fold
        '_loader_consumers',  # container weights an op reads -> first reader, checked at every bind
        '_expert_store',  # TorchExpertStore under the `expert_store` strategy (set by the zero3 ratchet), else None
        '_expert_cards',  # {layer key: (card, (gate, up, down))} held whole on other cards (S3), else None
        '_invariant',     # core/state/invariant.InvariantState of the declared invariant inputs (state engine step 4), else None
        '_inv_skip',      # its per-op skip flags, else None
        '_generic_dispatch',  # every op's compile-time (args, kwargs) resolvers, built at the first run (`_dispatch`)
        '_dispatch_seen',     # bindings of the shape symbols run once, kept to tell a repeated one (`_dispatch`)
        '_dispatch_plans',    # {binding: resolvers with its symbols as constants} of the repeated bindings
        '_command_graph',     # the DecodeCommandGraph of the decode steps (command_graph.py), built at the first
        '_weights_placed',    # the weights dict and slots the last bind placed, to skip an unchanged rebind
    )

    def __init__(
        self,
        dag: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        amp_enabled: bool = True,
        use_triton: bool = False,
        config_constants=None,
        activations_fp16_safe: bool = False,
        fp32_op_uids=None,
        narrow_op_uids=None,
        hardware=None,
        attention_budget=None,
    ):
        """
        Initialize CompiledSequence.

        NOTE: This is 100% AUTONOMOUS - no dependency on NativeATenDispatcher.
        All op resolution is handled by CompiledOpResolver.

        Args:
            dag: The TensorDAG dict from graph.json
            device: The target device (e.g., torch.device("cuda:0"))
            dtype: The target dtype (e.g., torch.float16)
            amp_enabled: Whether to apply AMP autocast rules.
            use_triton: Use Triton kernels instead of PyTorch native ops.
            activations_fp16_safe: the component's precision contract
                (DtypeEngine.activations_fp16_safe), resolved by the executor.
            fp32_op_uids: matmuls the vendor keeps in fp32 (DtypeEngine).
        """
        self.dag = dag
        self._expert_store = None
        self._expert_cards = None
        # Architectural integer constants (profile.json config) - protected
        # from every value-matched rewrite of a shape list (see the guards).
        self._config_constants: set = set(config_constants or ())
        self.device = device
        self.dtype = dtype
        # use_triton parameter kept for backward compat but triton mode uses triton/ package

        # Extract graph's built dtype for AMP policy decision
        graph_dtype_str = dag.get("torch_dtype", "")
        graph_dtype = _cfg_parse_dtype(graph_dtype_str) if graph_dtype_str else None

        # 100% Autonomous op resolution - no sequential_dispatcher dependency
        self.op_resolver = CompiledOpResolver(
            device, dtype, graph_dtype=graph_dtype, amp_enabled=amp_enabled, use_triton=use_triton,
            activations_fp16_safe=activations_fp16_safe, fp32_op_uids=fp32_op_uids,
            narrow_op_uids=narrow_op_uids, hardware=hardware, attention_budget=attention_budget)

        # The device allocator's retention (`memory.compiled_allocator_retention` of its vendor file): a tensor of at
        # least this many bytes holds a heap of its own that the allocator keeps cached once freed and reuses only for
        # a tensor that fits inside it (MPS's OVERSIZE heaps, MPSAllocator.h), so an op stream whose tensors grow
        # (a decoder's upsampling) holds every step's heap at once: Open-Sora-v2's VAE on MPS held 21.2 GB of driver
        # memory for 3.8 GB live (Apple silicon, 2026-10-23). The engine gives such a heap back when it frees such a
        # tensor - the device synchronised (its frees are still in flight until its queue has run) and its cache
        # emptied - so what the device holds is what the plan priced: the live set. None: an allocator that reuses
        # freed memory for any request (CUDA's), or no device named (the executor's tests).
        self._release_from: Optional[int] = None
        if hardware is not None and device.type != "cpu":
            vendor_memory_of = _branch_door.names("prism", "attention_scratch", "vendor_memory_of")[0]
            _mem = vendor_memory_of(*hardware)
            if "compiled_allocator_retention" not in _mem:
                raise KeyError(f"ZERO FALLBACK: {hardware[0]}/{hardware[1]}'s vendor file states no "
                               f"memory.compiled_allocator_retention - whether its allocator keeps the heaps it frees "
                               f"(null when it reuses freed memory for any request)")
            _ret = _mem["compiled_allocator_retention"]
            self._release_from = int(_ret["dedicated_heap_min_bytes"]) if _ret else None

        # Compilation outputs
        self._ops: List[CompiledOp] = []
        self._arena: Optional[TensorArena] = None

        # Mappings (built during compile)
        self._tensor_id_to_slot: Dict[str, int] = {}
        self._slot_to_tensor_id: Dict[int, str] = {}

        # Tensor categories
        self._weight_tensor_ids: List[str] = []
        # Container weights an op reads → its first reader (`loader_weight_consumers`, the
        # container layer's rule both sequences apply, R30), taken at compile before the elimination
        # passes; checked at every weight bind.
        self._loader_consumers: Optional[Dict[str, str]] = None
        self._input_tensor_ids: List[str] = []
        self._output_tensor_ids: List[str] = []

        # Slot counts for arena layout
        self._num_weights: int = 0
        self._num_inputs: int = 0
        self._num_intermediates: int = 0

        # State
        self._compiled: bool = False
        self._next_slot: int = 0

        # Symbolic shape resolver for runtime symbol resolution
        self._shape_resolver = None

        # FGP: Multi-device flag (set by compute_op_devices after bind_weights)
        self._is_multi_device = False

        # Persistent tensor IDs: protected from liveness GC (e.g., hidden states for LLM)
        self._persistent_tensor_ids: set = set()
        # Inputs the caller HANDS OVER (`GraphExecutor._consumed_input_tids`): their slots die at their last use
        # like an intermediate's, set before compile()
        self._consumed_input_tids: frozenset = frozenset()

        # Op interceptors for KV cache injection (maps op_type -> interceptor callable)
        self._op_interceptors: Dict[str, Callable] = {}
        # Fine-grained per-op_uid interceptors (op-level tiling: targets a single
        # op instance, e.g. only aten.convolution::62 for Sana 4Kpx fusion).
        # Checked BEFORE op_type interceptors so a per-uid hook wins.
        self._op_uid_interceptors: Dict[str, Callable] = {}
        self._deferred_at = None
        # The graph's recorded K/V layout per attention op (filled at compile;
        # see GraphExecutor._mark_sdpa_k_layout). It is a slot like every
        # other piece of per-instance state on this class - assigning an
        # attribute that is not one raises on a __slots__ class, which is
        # what an earlier version of this did, at compile time, on every
        # model whose sequence holds an SDPA op.
        self._sdpa_kv_layout: Dict[str, tuple] = {}
        self._invariant = None          # set at compile (_plan_invariant_state)
        self._inv_skip = None
        # The resolved dispatch per step shape (`_dispatch`): the compile-time resolvers, the bindings seen once,
        # the resolvers built for a binding seen again
        self._generic_dispatch = None
        self._dispatch_seen: Dict[tuple, None] = {}
        self._dispatch_plans: Dict[tuple, tuple] = {}
        # The decode step's device command graph (command_graph.DecodeCommandGraph), made at the first decode step
        self._command_graph = None
        # The last weight map bound and the (slot, tensor) it placed (`bind_weights`)
        self._weights_placed = None

        # Weight tensor IDs that need pre-transposition (set by _eliminate_weight_transpose_ops)
        self._pretranspose_weights: set = set()

        # get_op_blocks() cache - immutable after compile(), lazy populated
        self._op_blocks_cache: Optional[Dict[int, Dict[str, Any]]] = None

        # const_fold partition (optim Phase 2): set at compile from
        # dag["_optim_const_fold"], executed at bind_weights when the
        # partition's external inputs actually changed (identity sig).
        self._const_fold_plan: Optional[Dict[str, Any]] = None
        self._const_fold_sig: Optional[tuple] = None

        # Seq-dependent constants: RoPE cos/sin with build-time seq_len dimension.
        # Populated at compile time, sliced at runtime after symbol binding.
        # Each entry: (slot, axis, symbol_id, trace_value)
        self._seq_dependent_constants: List[Tuple[int, int, str, int]] = []

        # Original full-size constants for seq-dependent slots.
        # update_seq_dependent_constants() narrows arena tensors in-place,
        # so we must always narrow from the ORIGINAL, not the previously-narrowed view.
        self._seq_constant_originals: Dict[int, torch.Tensor] = {}

    def register_op_interceptor(self, op_type: str, interceptor: Callable) -> None:
        """
        Register an interceptor for a specific op type.

        Used for KV cache injection in LLM execution. When an interceptor is
        registered, the compiled op will call the interceptor instead of the
        native op function.

        Args:
            op_type: ATen op type (e.g., "aten::scaled_dot_product_attention")
            interceptor: Callable that receives the same args as the native op

        Note: Must be called BEFORE compile() for the interceptor to take effect.
              If called after compile(), call recompile() to pick up changes.
        """
        self._op_interceptors[op_type] = interceptor

    def update_op_interceptors(self, interceptors: Dict[str, Callable]) -> None:
        """
        Hot-swap interceptor functions in already-compiled ops.

        Avoids full recompilation when only the interceptor closures change
        (e.g., new KV cache wrapper on a new request). Walks compiled ops
        and patches func references for matching op_types.
        """
        self._op_interceptors.update(interceptors)
        if self._command_graph is not None:
            self._command_graph.interceptors_changed()
        if not self._ops:
            return
        patched = 0
        for op in self._ops:
            if op.op_type in interceptors:
                op.func = self._bind_sdpa_layout(op.op_uid, interceptors[op.op_type])
                patched += 1

    def register_op_uid_interceptor(self, op_uid: str, interceptor: Callable) -> None:
        """
        Register a fine-grained interceptor for ONE specific op instance by uid.

        Distinct from register_op_interceptor (op_type-wide): this targets a
        single op_uid (e.g. "aten.convolution::62"). Used by the op-level
        tiling engine to intercept exactly the ops Prism flagged as VRAM
        overflows, not every conv/upsample in the DAG.

        Must be called BEFORE compile() OR followed by update_op_uid_interceptors()
        for hot-swap on an already-compiled sequence.
        """
        self._op_uid_interceptors[op_uid] = interceptor

    def update_op_uid_interceptors(self, interceptors: Dict[str, Callable]) -> None:
        """
        Hot-swap per-op_uid interceptors on an already-compiled sequence.

        Same pattern as update_op_interceptors but matches by op_uid.
        """
        self._op_uid_interceptors.update(interceptors)
        if self._command_graph is not None:
            self._command_graph.interceptors_changed()
        if not self._ops:
            return
        for op in self._ops:
            if op.op_uid in interceptors:
                op.func = self._bind_sdpa_layout(op.op_uid, interceptors[op.op_uid])

    def _bind_sdpa_layout(self, op_uid: str, func):
        """Attach the graph's recorded K/V layout to an attention callable.

        The layout belongs to the OP (GraphExecutor._mark_sdpa_k_layout) and
        must survive every reassignment of `op.func` - including an
        interceptor hot-patched in after compile(), which used to replace the
        wrapper carrying it and leave the interceptor with only the shape to
        read, i.e. nothing at all when seq_len == head_dim.
        """
        pair = self._sdpa_kv_layout.get(op_uid)
        return func if pair is None else _with_kv_layout(func, pair[0], pair[1])

    def compile(self) -> None:
        """
        Compile the DAG into a sequence of CompiledOp with closure resolvers.

        This performs ALL lookups and type resolution once, generating closures
        that can execute without any isinstance() checks.
        """
        if self._compiled:
            return

        from neurobrix.nbx.weight_presence import loader_weight_consumers
        self._loader_consumers = loader_weight_consumers(self.dag)
        tensors = self.dag.get("tensors", {})
        ops_metadata = self.dag.get("ops", {})
        execution_order = self.dag.get("execution_order", [])

        # Phase -1: Eliminate aten::detach ops (identity at inference time - no autograd)
        # DeepSeek: 19,428 detach out of 44,634 total ops (43%)
        self._eliminate_detach_ops(tensors, ops_metadata, execution_order)

        # Phase -0.5: Eliminate aten::t on weight tensors (pre-transpose at bind time)
        # Removes ~5K ops/token for LLMs (weight.t() before every mm)
        self._eliminate_weight_transpose_ops(tensors, ops_metadata, execution_order,
            returned=set(self.dag.get("output_tensor_ids") or []))

        # Phase -0.4: const_fold partition (optim Phase 2). The shared
        # planner annotated dag["_optim_const_fold"] at the load hook;
        # here the partition leaves the hot sequence, and bind_weights()
        # executes it once through this engine's own op machinery.
        self._extract_const_fold_partition(tensors, execution_order)

        # Phase -0.38: cse (optim Phase 3). The shared planner annotated
        # dag["_optim_cse"]; here the redundant ops leave the hot
        # sequence and their outputs are re-pointed at the first
        # computation's outputs, so every consumer reads the value that
        # was already produced.
        self._apply_cse_plan(tensors, execution_order)

        # Phase -0.35: PyTorch Kernel Fusion Store (SwiGLU, GeGLU, residual+RMSNorm)
        from neurobrix.pytorch.kernels.ops.fusion_store_torch import apply_sequence_fusion_store
        apply_sequence_fusion_store(self.dag, tensors, ops_metadata, execution_order, self.op_resolver.dtype_engine.fp32_op_uids, self._op_uid_interceptors, self._op_interceptors)

        # Phase -0.25: (retired) Windowing symbolization - pad→view num_blocks
        # = ceil(seq/W) - is now emitted at build time, so the graph
        # arrives with symbolic windowing dims and no runtime pre-compilation
        # pass is needed.

        # Phase -0.1: (deleted 2026-10-04) the cross-branch compensation, which
        # re-keyed an expand/view/reshape literal equal to the build value of
        # the only expression of that value. Every graph the engine accepts is
        # at the build's re-propagation fixed point (the loader's door,
        # `nbx.fixed_point`), which carries each cross-branch dimension itself;
        # on such graphs the pass could only corrupt literals (Ming's GQA heads,
        # Sana-4K's VAE channels). The Triton branch never had it (R30).

        # Phase 0: Promote build-time seq_len constants to symbolic references
        # UNIVERSAL: Works for all LLMs, safe for diffusion models, collision-checked
        self._promote_seq_len_scalars_to_symbolic(tensors, ops_metadata)

        # Graph-declared outputs MUST be protected from liveness analysis
        graph_output_ids = set(self.dag.get("output_tensor_ids", []))

        # Phase 1: Categorize tensors and assign slots in order: weights, inputs, intermediates
        self._categorize_and_assign_slots(tensors, ops_metadata, graph_output_ids)

        # Phase 1b: Identify constant tensors with build-time seq_len dimensions
        # These need dynamic slicing at runtime (RoPE cos/sin from CPU-computed rotary_emb)
        self._identify_seq_dependent_constants(tensors)

        # Phase 2: LIVENESS ANALYSIS - Find when each slot becomes dead
        # This is O(N) where N = number of ops
        dead_at_op = self._compute_liveness(execution_order, ops_metadata)

        # Phase 3: Compile each op with closure resolvers and kill_slots
        for op_idx, op_uid in enumerate(execution_order):
            op_data = ops_metadata.get(op_uid)
            if op_data is None:
                raise RuntimeError(f"Op '{op_uid}' not found in ops metadata")

            # Get kill_slots for this op (slots to free AFTER this op executes)
            kill_slots = tuple(dead_at_op.get(op_idx, []))

            compiled_op = self._compile_op(op_uid, op_data, tensors, kill_slots)
            self._ops.append(compiled_op)

        # Phase 4: Allocate arena with proper layout
        total_slots = self._num_weights + self._num_inputs + self._num_intermediates
        self._arena = TensorArena(total_slots, self._num_weights, self._num_inputs)

        # State engine step 4: the ops of the declared invariant inputs run once per request
        self._plan_invariant_state()

        self._compiled = True
        self._dump_planned_ops()

    def _plan_invariant_state(self) -> None:
        """The invariant partition of this sequence (core/optim/passes/invariant.plan_for_sequence) and the state
        that keeps its frontier between runs (core/state/invariant.InvariantState, docs/design/state-engine.md §4.1).
        An intercepted op keeps per-run state of its own and a per-run constant (a rotary table sliced to the run's
        length) is not a weight here: both are excluded. The frontier slots leave every kill list - the state holds
        them between runs. NBX_DISABLE_STATE_INVARIANT=1 is the diagnostic gate (the swiglu/rope convention)."""
        self._invariant = None
        self._inv_skip = None
        if os.environ.get("NBX_DISABLE_STATE_INVARIANT") == "1":
            return
        from neurobrix.core.optim.passes.invariant import plan_for_sequence
        from neurobrix.core.state.invariant import InvariantState
        excluded_uids = set(self._op_uid_interceptors) | {
            op.op_uid for op in self._ops if op.op_type in self._op_interceptors}
        plan = plan_for_sequence(self.dag, self._ops, self._tensor_id_to_slot, self._num_weights,
                                 [c[0] for c in self._seq_dependent_constants], excluded_uids)
        if not plan:
            return
        frontier = set(plan["frontier_slots"])
        for op in self._ops:
            if any(k in frontier for k in op.kill_slots):
                op.kill_slots = tuple(k for k in op.kill_slots if k not in frontier)
        self._invariant = InvariantState(plan, _torch_same_bits, _torch_keep, _torch_shares_storage, _torch_address)
        self._inv_skip = self._invariant.skip_flags(len(self._ops))

    def release_invariant_state(self) -> None:
        """Drop the kept invariant state (the end of a request)."""
        if getattr(self, "_invariant", None) is not None:
            self._invariant.release()

    def _eliminate_detach_ops(
        self,
        tensors: Dict[str, Any],
        ops_metadata: Dict[str, Any],
        execution_order: List[str],
    ) -> None:
        """
        Remove aten::detach ops - identity at inference time (no autograd).

        Detach ops are captured by the builder for every parameter access.
        They produce a new tensor ID that aliases the input tensor. We rewire
        all references to the output tensor to point to the input tensor instead,
        then remove the op from execution_order.

        Impact: -43% ops for DeepSeek (19,428/44,634), -36% for T5 text encoders.
        """
        # Build rewire map: detach_output_tid -> detach_input_tid
        rewire: Dict[str, str] = {}
        detach_uids: set = set()

        for op_uid in execution_order:
            op_data = ops_metadata.get(op_uid)
            if op_data is None:
                continue
            if op_data.get("op_type") != "aten::detach":
                continue

            # Detach has exactly 1 input tensor and 1 output tensor
            attrs = op_data.get("attributes", {})
            args = attrs.get("args", [])
            in_tid = None
            for arg in args:
                if isinstance(arg, dict) and arg.get("type") == "tensor":
                    in_tid = arg.get("tensor_id")
                    break
            # Fallback to input_tensor_ids
            if in_tid is None:
                input_tids = op_data.get("input_tensor_ids", [])
                if input_tids:
                    in_tid = input_tids[0]

            out_tids = op_data.get("output_tensor_ids", [])
            if in_tid is None or not out_tids:
                continue

            out_tid = out_tids[0]

            # Chase rewire chains: if in_tid was itself rewired, follow to root
            while in_tid in rewire:
                in_tid = rewire[in_tid]

            rewire[out_tid] = in_tid
            detach_uids.add(op_uid)

        if not detach_uids:
            return

        # Apply rewire to all tensor references in remaining ops
        def _rewire_arg(arg: Any) -> Any:
            # The one argument walk (`pytorch/prism/layer_partition.rewire_arg`): a `tensor_id` of
            # any type, a `tensor_tuple`, a nested `list` - this private copy knew `tensor`,
            # `tensor_tuple` and `list` only.
            rewire_arg = _branch_door.names("prism", "layer_partition", "rewire_arg")[0]
            return rewire_arg(arg, rewire)

        for op_uid in execution_order:
            if op_uid in detach_uids:
                continue
            op_data = ops_metadata.get(op_uid)
            if op_data is None:
                continue

            attrs = op_data.get("attributes", {})

            # Rewire args
            args = attrs.get("args", [])
            new_args = [_rewire_arg(a) for a in args]
            if new_args != args:
                attrs["args"] = new_args

            # Rewire kwargs
            kwargs = attrs.get("kwargs", {})
            if kwargs:
                new_kwargs = {k: _rewire_arg(v) for k, v in kwargs.items()}
                if new_kwargs != kwargs:
                    attrs["kwargs"] = new_kwargs

            # Rewire input_tensor_ids
            input_tids = op_data.get("input_tensor_ids", [])
            if input_tids:
                new_input_tids = [rewire.get(t, t) for t in input_tids]
                if new_input_tids != input_tids:
                    op_data["input_tensor_ids"] = new_input_tids

        # Rewire output_tensor_ids of the DAG itself
        dag_outputs = self.dag.get("output_tensor_ids", [])
        if dag_outputs:
            new_dag_outputs = [rewire.get(t, t) for t in dag_outputs]
            if new_dag_outputs != dag_outputs:
                self.dag["output_tensor_ids"] = new_dag_outputs

        # Rewire tensor metadata: if output_tid had is_output=True, transfer to input_tid
        for out_tid, in_tid in rewire.items():
            out_meta = tensors.get(out_tid, {})
            if out_meta.get("is_output"):
                if in_tid in tensors:
                    tensors[in_tid]["is_output"] = True

        # Remove detach ops from execution_order
        new_order = [uid for uid in execution_order if uid not in detach_uids]
        execution_order.clear()
        execution_order.extend(new_order)

    def _apply_cse_plan(
        self,
        tensors: Dict[str, Any],
        execution_order: List[str],
    ) -> None:
        """Drop redundant ops and re-point their outputs at the original.

        The engine-neutral planner (core/optim/passes/cse.py) annotated
        dag["_optim_cse"] = {merges: [{keep, drop, alias}], ...} at the
        load hook, having already proven each `drop` recomputes what
        `keep` produced (equal op_type, input ids, attributes,
        dtype/device, with every mutating op treated as a full barrier
        and random draws never value-numbered).

        Lowering is a rename plus a deletion: every consumer that reads
        a dropped output is rewritten to read the kept output, then the
        dropped ops leave execution_order. Consumers are rewritten
        rather than slots aliased so the two engines share one
        mechanism - the triton mirror does exactly this.

        Idempotent on recompile: after the first pass no op references
        a dropped tid, so the rename finds nothing and the order filter
        removes nothing.
        """
        # One mechanism for every alias-shaped plan: cse merges a
        # recomputation onto its first computation, algebraic drops an
        # operation whose output IS its input. Both reduce to "this tid
        # is another name for that one, and this op leaves the
        # sequence", so they share this lowering rather than growing a
        # second copy of it.
        rename: Dict[str, str] = {}
        drop_uids: set = set()
        for key in ("_optim_cse", "_optim_algebraic"):
            plan = self.dag.get(key)
            if not plan:
                continue
            for m in plan["merges"]:
                for dropped, kept in m["alias"]:
                    rename[dropped] = kept
                drop_uids.add(m["drop"])
        if not rename:
            return
        # Chase alias chains: algebraic can rename A->B while another
        # entry renames B->C, and a consumer must land on C.
        for tid in list(rename):
            seen = {tid}
            tgt = rename[tid]
            while tgt in rename and tgt not in seen:
                seen.add(tgt)
                tgt = rename[tgt]
            rename[tid] = tgt

        from neurobrix.core.optim.passes.cse import rename_tensor_refs
        ops = self.dag.get("ops", {})
        for uid in execution_order:
            if uid in drop_uids:
                continue
            op = ops.get(uid)
            if op:
                rename_tensor_refs(op, rename)

        # Graph outputs are excluded by the planner, so no output id can
        # be renamed here; assert rather than trust.
        for tid in self.dag.get("output_tensor_ids") or []:
            if tid in rename:
                raise RuntimeError(
                    f"ZERO FALLBACK: cse plan would alias graph output "
                    f"{tid!r} - the positional output contract is frozen")

        new_order = [u for u in execution_order if u not in drop_uids]
        removed = len(execution_order) - len(new_order)
        execution_order.clear()
        execution_order.extend(new_order)
        if removed:
            _log.debug(f"[Optim] alias lowering (compiled): {removed} ops left "
                       f"the hot sequence")

    def _execute_const_fold(self, weights: Dict[str, torch.Tensor]) -> None:
        """Run the const_fold partition ONCE and fill the frontier slots.

        Byte-identity by construction: the partition executes through a
        nested CompiledSequence built with the SAME device/dtype/AMP
        configuration - the same op callables that computed these values
        per-forward before the fold. Called at the end of bind_weights,
        so cold-serving placements re-fold once per REQUEST (still once
        instead of once per forward step).
        """
        plan = self._const_fold_plan
        if not plan:
            return

        # External inputs of the partition (consumed but not produced
        # inside it) - resolved against the OUTER arena, already bound.
        produced: set = set()
        for u in plan["op_uids"]:
            produced.update(self.dag["ops"][u].get("output_tensor_ids") or [])
        ext_tids: list = []
        seen: set = set()
        ext_missing = []
        for u in plan["op_uids"]:
            for tid in self.dag["ops"][u].get("input_tensor_ids") or []:
                if tid in produced or tid in seen:
                    continue
                seen.add(tid)
                ext_tids.append(tid)
                s = self._tensor_id_to_slot.get(tid)
                if s is None or self._arena[s] is None:
                    ext_missing.append(tid)
        if ext_missing:
            # Streaming-placement guard (gardien M3): zero3/lazy
            # placements deliberately leave weight slots unprovided at
            # bind and stream via rebind_partial - the fold's
            # precondition (all partition params bound NOW) does not
            # hold there. Name the real cause.
            raise RuntimeError(
                f"const_fold: {len(ext_missing)} partition inputs unbound "
                f"at bind time (e.g. {ext_missing[:3]}) - streaming "
                f"placement (zero3/lazy) provides weights per block, which "
                f"this fold does not support yet. Run this placement with "
                f"NBX_OPTIM_CONST_FOLD=0 (named limitation, scoping doc).")

        # Fold-once idempotence: warm serving rebinds the SAME weight
        # objects every request - re-folding there charged ~0.2 s per
        # warm request for identical bytes (measured, sana_delta_warm).
        # Same objects ⇒ same bytes ⇒ the previous fold stands. A cold
        # rebind (reloaded tensors, new identities) re-folds.
        sig = tuple(id(self._arena[self._tensor_id_to_slot[t]])
                    for t in ext_tids)
        if sig == self._const_fold_sig:
            return

        frontier = set(plan["frontier_tids"])
        all_tensors = self.dag.get("tensors", {})
        # The nested sequence must COMPUTE the frontier, not wait for it
        # as a weight - present it a tensors view without the stamps.
        tensors_view = {
            tid: ({k: v for k, v in meta.items() if k != "folded_const"}
                  if tid in frontier and isinstance(meta, dict) else meta)
            for tid, meta in all_tensors.items()
        }
        sub_dag = {
            "ops": {u: self.dag["ops"][u] for u in plan["op_uids"]},
            "execution_order": list(plan["op_uids"]),
            "tensors": tensors_view,
            "output_tensor_ids": list(plan["frontier_tids"]),
            "torch_dtype": self.dag.get("torch_dtype", ""),
        }
        seq = CompiledSequence(
            sub_dag, self.device, self.dtype,
            amp_enabled=self.op_resolver.dtype_engine.amp_enabled,
            hardware=self.op_resolver.dtype_engine.hardware,
            attention_budget=self.op_resolver.attention_budget,
        )
        seq.compile()
        seq.bind_weights(weights)
        seq.run()
        folded = seq.gather_outputs(list(plan["frontier_tids"]))
        missing = [t for t in frontier if folded.get(t) is None]
        if missing:
            raise RuntimeError(
                f"ZERO FALLBACK: const_fold produced no value for "
                f"{len(missing)} frontier tensors (e.g. {missing[:3]}) - "
                f"plan/graph mismatch, refusing to serve garbage.")
        for tid, value in folded.items():
            slot = self._tensor_id_to_slot.get(tid)
            if slot is not None:
                self._arena[slot] = value
        self._const_fold_sig = sig

    def _eliminate_weight_transpose_ops(
        self,
        tensors: Dict[str, Any],
        ops_metadata: Dict[str, Any],
        execution_order: List[str],
        *, returned: set,
    ) -> None:
        """
        Remove aten::t ops on weight tensors by pre-transposing at bind time.

        Pattern: param::weight → aten::t → aten::mm
        After:   param::weight (pre-transposed) → aten::mm

        Same rewire logic as _eliminate_detach_ops. The weight tensor gets
        transposed in bind_weights() using self._pretranspose_weights set.

        Impact: Eliminates ~5K ops/token for LLMs (each weight.t() before mm).
        """
        rewire: Dict[str, str] = {}
        transpose_uids: set = set()
        pretranspose_tids: set = set()

        # The elimination MUTATES the shared in-memory DAG (t ops removed,
        # weight shapes swapped). A recompile over the already-mutated DAG
        # finds no aten::t and would lose the bind-time transpose contract
        # (second-request cold-serving lm_head crash: mm fed the raw
        # untransposed weight). The mutation therefore carries its own
        # contract: eliminated weights are stamped `pretransposed` in the
        # tensor metadata, and every compile seeds the set from the stamps.
        seeded: set = {
            tid for tid, meta in tensors.items()
            if isinstance(meta, dict) and meta.get("pretransposed")
        }

        # Collect expert weight IDs from moe_fused ops - must NOT be pre-transposed
        # because moe_fused_dispatch() calls .t() on them at runtime.
        moe_weight_ids: set = set()
        for op_data in ops_metadata.values():
            if op_data.get("op_type") == "custom::moe_fused":
                attrs = op_data.get("attributes", {})
                _st = (op_data.get("attributes") or {}).get("stacked_experts")
                if _st:
                    moe_weight_ids.add(_st["input_linear_tid"])
                    moe_weight_ids.add(_st["output_linear_tid"])
                for key in ("expert_gate_weight_ids", "expert_up_weight_ids", "expert_down_weight_ids"):
                    moe_weight_ids.update(attrs.get(key, []))

        for op_uid in execution_order:
            op_data = ops_metadata.get(op_uid)
            if op_data is None:
                continue
            if op_data.get("op_type") != "aten::t":
                continue

            # aten::t has exactly 1 input tensor and 1 output tensor
            attrs = op_data.get("attributes", {})
            args = attrs.get("args", [])
            in_tid = None
            for arg in args:
                if isinstance(arg, dict) and arg.get("type") == "tensor":
                    in_tid = arg.get("tensor_id")
                    break
            if in_tid is None:
                input_tids = op_data.get("input_tensor_ids", [])
                if input_tids:
                    in_tid = input_tids[0]

            out_tids = op_data.get("output_tensor_ids", [])
            if in_tid is None or not out_tids:
                continue

            # Only eliminate if input is a weight tensor (param:: or buffer::)
            # Chase rewire chains first
            root_tid = in_tid
            while root_tid in rewire:
                root_tid = rewire[root_tid]

            if not (root_tid.startswith("param::") or root_tid.startswith("buffer::")):
                continue

            # Skip MoE expert weights - moe_fused_dispatch() transposes them at runtime
            if root_tid in moe_weight_ids:
                continue

            # A transpose the graph RETURNS is kept: its output is a value the caller reads (a streamed piece's
            # seam), and the rewire would leave nothing under its id - the rule Prism prices by
            # (`profiler.weight_transposes_read_in_place`: "and that the graph does not return"). HAT-S at 2048 px
            # on 16 GB, its pieces cut between a linear's weight transpose and its matmul: the next piece found
            # no aten.t::0::out_0 (2026-10-22).
            if out_tids[0] in returned:
                continue

            out_tid = out_tids[0]
            rewire[out_tid] = root_tid
            transpose_uids.add(op_uid)
            pretranspose_tids.add(root_tid)

        if not transpose_uids:
            self._pretranspose_weights = seeded
            return

        # Store set of weight tensor IDs that need pre-transposition
        # (stamps from prior compiles over this DAG + newly eliminated)
        self._pretranspose_weights = seeded | pretranspose_tids

        # Update tensor metadata shape: consumers expect the transposed
        # shape. Newly eliminated tids only - the swap and the stamp
        # happen exactly once per DAG lifetime.
        for tid in pretranspose_tids:
            meta = tensors.setdefault(tid, {})
            # A recompile over the same DAG (a streamed piece compiled again for the next pass)
            # finds the same aten::t ops - they stay in ops_metadata, only their consumers are
            # rewired - so the swap must key on the stamp, not on the discovery. Swapping again
            # flipped the metadata back to the file's shape on every second compile (measured
            # 2026-09-26: PixArt's T5 streamed in 29 pieces, the census shadow then shaped the
            # weight from the flipped metadata and the bind's .t() handed mm (10240, 4096)).
            if meta.get("pretransposed"):
                continue
            meta["pretransposed"] = True
            shape = meta.get("shape", [])
            if len(shape) == 2:
                meta["shape"] = [shape[1], shape[0]]

        # Reuse the same rewire logic as detach elimination
        def _rewire_arg(arg: Any) -> Any:
            # The one argument walk (`pytorch/prism/layer_partition.rewire_arg`): a `tensor_id` of
            # any type, a `tensor_tuple`, a nested `list` - this private copy knew `tensor`,
            # `tensor_tuple` and `list` only.
            rewire_arg = _branch_door.names("prism", "layer_partition", "rewire_arg")[0]
            return rewire_arg(arg, rewire)

        for op_uid in execution_order:
            if op_uid in transpose_uids:
                continue
            op_data = ops_metadata.get(op_uid)
            if op_data is None:
                continue

            attrs = op_data.get("attributes", {})
            args = attrs.get("args", [])
            new_args = [_rewire_arg(a) for a in args]
            if new_args != args:
                attrs["args"] = new_args

            kwargs = attrs.get("kwargs", {})
            if kwargs:
                new_kwargs = {k: _rewire_arg(v) for k, v in kwargs.items()}
                if new_kwargs != kwargs:
                    attrs["kwargs"] = new_kwargs

            input_tids = op_data.get("input_tensor_ids", [])
            if input_tids:
                new_input_tids = [rewire.get(t, t) for t in input_tids]
                if new_input_tids != input_tids:
                    op_data["input_tensor_ids"] = new_input_tids

        # Remove transpose ops from execution_order
        new_order = [uid for uid in execution_order if uid not in transpose_uids]
        execution_order.clear()
        execution_order.extend(new_order)

    def _promote_seq_len_scalars_to_symbolic(
        self,
        tensors: Dict[str, Any],
        ops_metadata: Dict[str, Any],
    ) -> None:
        """
        Universal symbolic promotion for sequence-length-derived constants.

        When a graph is built with a specific seq_len (e.g., 96), ops like
        aten::slice capture the seq_len as a concrete scalar. At runtime with
        a different seq_len, these baked values cause shape mismatches.

        This method detects such constants and promotes them to symbolic
        references that resolve dynamically at runtime.

        Safety: Only promotes when the build seq_len is COLLISION-SAFE
        (doesn't appear in any model weight dimension). This prevents
        false positives where a model constant happens to equal trace_seq_len.

        Works for:
        - All LLMs (DeepSeek-V2, future models built with collision-safe seq_len)
        - Diffusion models: no seq_len symbols → no promotion → unchanged
        - Old LLMs (built with collision-prone seq_len): collision detected → skipped
        """
        symbolic_context = self.dag.get("symbolic_context", {})
        symbols = symbolic_context.get("symbols", {})

        # Find seq_len symbols and their build values
        seq_len_symbols: Dict[str, int] = {}
        for sym_id, sym_info in symbols.items():
            if sym_info.get("name") == "seq_len":
                build_val = sym_info.get("trace_value")
                if build_val is not None:
                    seq_len_symbols[sym_id] = build_val

        if not seq_len_symbols:
            # No seq_len symbols (diffusion models, audio): skip the LLM
            # path but STILL run spatial promotion below - image VAEs have
            # named "height"/"width" symbols that need rebinding when the
            # runtime spatial size differs from the build size (Sana 4Kpx).
            from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass
            _spatial_promotion_pass(self.dag, tensors, ops_metadata,
                                    symbols, set(), set())
            return

        # Collision check: if trace_value appears in any weight/buffer shape,
        # it could be a model constant (head_dim, hidden_size, etc.).
        # Only promote if collision-safe.
        # Exclude constant_T_* tensors - these are build-time computed buffers
        # (RoPE cos/sin, position embeddings) whose shapes inherently depend on
        # the build-time seq_len. Their dim matching the build value is expected,
        # not a collision with a real model dimension.
        weight_dims: set = set()
        for tid, tdata in tensors.items():
            if tid.startswith("param::") or tid.startswith("buffer::"):
                wname = tdata.get("weight_name", "")
                if wname.startswith("constant_T_"):
                    continue  # Skip build-time computed constants
                shape = tdata.get("shape", [])
                for d in shape:
                    if isinstance(d, int):
                        weight_dims.add(d)

        weight_dims |= set(getattr(self, "_config_constants", ()) or ())
        safe_symbols: Dict[str, int] = {}
        for sym_id, build_val in seq_len_symbols.items():
            if build_val not in weight_dims:
                safe_symbols[sym_id] = build_val

        # Skip promotion for build_values shared by multiple seq_len symbols.
        # When s1, s3, s6 all have trace_value=23 (e.g., built with build_seq_len=23
        # for all inputs), we can't determine which symbol a concrete "23" refers to.
        # Promoting to the wrong symbol causes runtime shape mismatches.
        build_val_counts: Dict[int, int] = {}
        for _sid, tv in safe_symbols.items():
            build_val_counts[tv] = build_val_counts.get(tv, 0) + 1
        ambiguous_vals = {tv for tv, count in build_val_counts.items() if count > 1}
        if ambiguous_vals:
            distinct_vals = set(safe_symbols.values())
            if len(distinct_vals) == 1:
                # Every seq_len symbol shares ONE build value → the component has a
                # single sequence length (Kokoro: the phoneme count flows through
                # bert→text_encoder→predictor; also plain LLMs). They all bind to the
                # same runtime length, so the "which symbol does this 23 mean" worry
                # is moot - collapse to one canonical symbol and promote. Models with
                # genuinely distinct lengths (FLUX img=256 + txt=512) have distinct
                # build values and fall through to the conservative skip below.
                canonical = next(iter(safe_symbols))
                safe_symbols = {canonical: next(iter(distinct_vals))}
            else:
                safe_symbols = {
                    sid: tv for sid, tv in safe_symbols.items()
                    if tv not in ambiguous_vals
                }

        # Also detect COMBINED seq_len values (sums of pairs).
        # FLUX-style models concatenate img+txt tokens, producing shapes like
        # 768 = 256(img) + 512(txt). The builder captures these as concrete values.
        seq_len_list = list(seq_len_symbols.items())
        for i, (sid_a, tv_a) in enumerate(seq_len_list):
            for sid_b, tv_b in seq_len_list[i+1:]:
                if tv_a != tv_b:
                    sum_build = tv_a + tv_b
                    if sum_build not in weight_dims:
                        sum_id = f"_sum_{sid_a}_{sid_b}"
                        safe_symbols[sum_id] = sum_build

        # Pre-computed RoPE table fix (runs regardless of safe_symbols).
        # TinyLlama-style models have cos_cached[2048,64] sliced to [build_seq_len, 64]
        # at build time. The slice end must be replaced with the full table size so the
        # table is always available for absolute position indexing during decode.
        for op_uid, op_data in ops_metadata.items():
            op_type = op_data.get("op_type", "")
            if op_type != "aten::slice":
                continue
            attrs = op_data.get("attributes", {})
            args = attrs.get("args", [])
            if len(args) < 4:
                continue
            input_tids = op_data.get("input_tensor_ids", [])
            if not input_tids:
                continue
            first_input = input_tids[0]
            if not isinstance(first_input, str) or not first_input.startswith("param::"):
                continue
            wname = first_input[7:]
            if not any(k in wname for k in ("cos_cached", "sin_cached", "cos_cache", "sin_cache")):
                continue
            # This is a RoPE table slice - replace end with full table size
            table_shape = tensors.get(first_input, {}).get("shape", [])
            dim_arg = args[1] if isinstance(args[1], int) else (
                args[1].get("value") if isinstance(args[1], dict) else 0
            )
            if isinstance(dim_arg, int) and dim_arg < len(table_shape):
                full_size = table_shape[dim_arg]
                args[3] = {"type": "scalar", "value": full_size}

        if not safe_symbols:
            # Every seq_len build value collides with a weight dim, so no seq_len scalar is
            # promoted - but the SPATIAL pass below is independent of seq_len and must still
            # run. Returning here skipped it: PixArt-XL-2-1024-MS (text length 120, also a weight
            # extent) and mochi-1-preview (256) lost their height/width rebinding and the
            # coincidence slice correction in --compiled only, and PixArt at 768x1024 died at
            # aten.addmm::0 on (2x160 @ 256x1152) while both Triton modes rendered (2026-09-26).
            from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass
            _spatial_promotion_pass(self.dag, tensors, ops_metadata,
                                    symbols, set(), set())
            return

        # Promote scalar args in shape-manipulating ops to symbolic references
        promoted = 0

        # Offset tolerance policy:
        # - Real builder symbols match with offset 0..1 (the +1 covers the
        #   `seq_len + 1` pattern in causal-mask / BOS slicing).
        # - Synthetic `_sum_sA_sB` symbols match EXACTLY (offset 0 only).
        #   The sum is itself a heuristic guess (no builder backing); stacking
        #   the +1 fuzz on top compounds two guesses and starts matching small
        #   structural constants. Concrete case: two seq_len symbols built at
        #   14 and 1 synthesize a sum of 15, whose +1 fuzz captured the
        #   rotate-half half-width constant 16 in per-axis RoPE slices -
        #   at runtime the slice end rebound to runtime_seq+1 and widened the
        #   rotated q/k chunk. Concatenated-sequence slicing (the reason sum
        #   symbols exist, e.g. img+txt = 256+512 = 768) matches the sum
        #   exactly. Exact matching also restores the weight-dims collision
        #   guard for sums: the candidate then equals the sum build value,
        #   which was collision-checked at synthesis.
        def _max_offset(sym_id: str) -> int:
            return 0 if sym_id.startswith("_sum_") else 1

        # Offset policy (2026-09-02, Allegro-TI2V): the +1 fuzz exists for the
        # `seq_len + 1` pattern of causal-mask / BOS SLICING (slice, narrow,
        # arange ends). A SIZE entry of an expand / view / creation op is
        # matched EXACTLY: a literal equal to seq_len + 1 there is an
        # architectural constant, not a length (the head count 24 = 23 + 1
        # was rewritten as `text_len + 1` and the cross-attention mask
        # expanded to [B, 78, 1, 77] at runtime). Shared via core/runtime/graph/promotion.py.
        def _try_promote_scalar(arg: dict, exact: bool = False) -> Optional[dict]:
            """Try to promote a scalar arg to a symbolic reference. Returns new arg or None."""
            if not isinstance(arg, dict) or arg.get("type") != "scalar":
                return None
            val = arg.get("value")
            if not isinstance(val, int):
                return None
            for sym_id, build_val in safe_symbols.items():
                offset = val - build_val
                if 0 <= offset <= (0 if exact else _max_offset(sym_id)):
                    return {
                        "type": "symbol",
                        "symbol_id": sym_id,
                        "trace_value": val,
                        "offset": offset,
                    }
            return None

        def _try_promote_raw_int(val, exact: bool = False) -> Optional[dict]:
            """Try to promote a raw int value (not wrapped in dict) to symbolic."""
            if not isinstance(val, int):
                return None
            for sym_id, build_val in safe_symbols.items():
                offset = val - build_val
                if 0 <= offset <= (0 if exact else _max_offset(sym_id)):
                    return {
                        "type": "symbol",
                        "symbol_id": sym_id,
                        "trace_value": val,
                        "offset": offset,
                    }
            return None

        for op_uid, op_data in ops_metadata.items():
            op_type = op_data.get("op_type", "")
            attrs = op_data.get("attributes", {})
            args = attrs.get("args", [])

            # aten::slice(tensor, dim, start, end) - promote end (index 3)
            # RoPE table slices already handled above (before safe_symbols check).
            # Only promote non-RoPE slices here.
            if op_type == "aten::slice" and len(args) >= 4:
                result = _try_promote_scalar(args[3])
                if result:
                    args[3] = result
                    promoted += 1

            # aten::narrow(tensor, dim, start, length) - promote length (index 3)
            elif op_type == "aten::narrow" and len(args) >= 4:
                result = _try_promote_scalar(args[3])
                if result:
                    args[3] = result
                    promoted += 1

            # aten::arange(end, ...) - promote end (index 0)
            # Used for RoPE freq computation, position indices
            elif op_type == "aten::arange" and len(args) >= 1:
                result = _try_promote_scalar(args[0])
                if result:
                    args[0] = result
                    promoted += 1

            # aten::full / aten::zeros / aten::ones / aten::new_zeros / aten::new_ones
            # Shape args contain seq_len - promote matching elements in shape list
            elif op_type in ("aten::full", "aten::zeros", "aten::ones",
                             "aten::new_zeros", "aten::new_ones"):
                # args[0] is shape (list of ints/scalars) for full/zeros/ones
                # For new_zeros/new_ones: args[0] is tensor, args[1] is shape
                shape_idx = 1 if op_type.startswith("aten::new_") else 0
                if len(args) > shape_idx:
                    shape_arg = args[shape_idx]
                    # The shape may be a raw list OR the wrapped
                    # {"type":"list","value":[...]} form - unwrap it (the wrapped
                    # form was silently skipped, leaving e.g. zeros([B, seq, H])
                    # frozen at the build seq_len → the x_pad/mask buffers in
                    # Kokoro's text_encoder failed at runtime).
                    sa_wrapped = isinstance(shape_arg, dict) and shape_arg.get("type") == "list"
                    shape_items = shape_arg.get("value", []) if sa_wrapped else shape_arg
                    if isinstance(shape_items, (list, tuple)):
                        shape_list = list(shape_items)
                        changed = False
                        for i, elem in enumerate(shape_list):
                            if isinstance(elem, dict):
                                result = _try_promote_scalar(elem, exact=True)
                                if result:
                                    shape_list[i] = result
                                    promoted += 1
                                    changed = True
                            elif isinstance(elem, int):
                                result = _try_promote_raw_int(elem, exact=True)
                                if result:
                                    shape_list[i] = result
                                    promoted += 1
                                    changed = True
                        if changed:
                            args[shape_idx] = ({"type": "list", "value": shape_list}
                                               if sa_wrapped else shape_list)

            # aten::expand(tensor, size) - promote seq_len in size list.
            # size may be a raw list OR the wrapped {"type":"list","value":[...]}
            # form (same as view/reshape below); unwrap it so a seq_len element
            # frozen in the size (e.g. RoPE position expand size [1,1,seq]) is
            # promoted. Without the unwrap the wrapped form was silently skipped,
            # leaving the build seq_len literal - at decode it broadcast the
            # single position to the build length (orpheus RoPE degeneracy).
            elif op_type == "aten::expand" and len(args) >= 2:
                size_arg = args[1]
                size_is_wrapped = isinstance(size_arg, dict) and size_arg.get("type") == "list"
                size_items = size_arg.get("value", []) if size_is_wrapped else size_arg
                if isinstance(size_items, (list, tuple)):
                    size_list = list(size_items)
                    changed = False
                    for i, elem in enumerate(size_list):
                        if isinstance(elem, dict):
                            result = _try_promote_scalar(elem, exact=True)
                            if result:
                                size_list[i] = result
                                promoted += 1
                                changed = True
                        elif isinstance(elem, int):
                            result = _try_promote_raw_int(elem, exact=True)
                            if result:
                                size_list[i] = result
                                promoted += 1
                                changed = True
                    if changed:
                        args[1] = {"type": "list", "value": size_list} if size_is_wrapped else size_list

            # aten::view / aten::reshape / aten::_unsafe_view
            # Shape args may contain seq_len - promote matching elements.
            # SKIP if the builder already did algebraic symbolization (shape list
            # has symbol refs). The builder's algebraic propagation is authoritative:
            # it derives symbolic dims from input shapes, so concrete values in the
            # shape list were intentionally left concrete (e.g., head_dim=128 that
            # happens to match build_seq_len=128 but is NOT dynamic).
            elif op_type in ("aten::view", "aten::reshape", "aten::_unsafe_view") and len(args) >= 2:
                shape_arg = args[1]
                is_wrapped = isinstance(shape_arg, dict) and shape_arg.get("type") == "list"
                shape_items = shape_arg.get("value", []) if is_wrapped else shape_arg
                if isinstance(shape_items, (list, tuple)):
                    # Check if builder already symbolized this op (has symbol refs)
                    has_builder_symbols = any(
                        isinstance(elem, dict) and elem.get("type") == "symbol"
                        for elem in shape_items
                    )
                    if has_builder_symbols:
                        pass  # Builder's algebraic symbolization is authoritative
                    else:
                        # Legacy graph without algebraic symbolization - fall back
                        # to brute-force promotion (collision check still applies)
                        shape_list = list(shape_items)
                        changed = False
                        for i, elem in enumerate(shape_list):
                            if isinstance(elem, dict):
                                result = _try_promote_scalar(elem, exact=True)
                                if result:
                                    shape_list[i] = result
                                    promoted += 1
                                    changed = True
                            elif isinstance(elem, int):
                                result = _try_promote_raw_int(elem, exact=True)
                                if result:
                                    shape_list[i] = result
                                    promoted += 1
                                    changed = True
                        if changed:
                            if is_wrapped:
                                args[1] = {"type": "list", "value": shape_list}
                            else:
                                args[1] = shape_list

        # Layer 8 - spatial-symbol promotion for diffusion VAEs.
        #
        # The seq_len pass above only promotes symbols named "seq_len" - by
        # design, that's the LLM contract. Image-diffusion graphs use named
        # symbols "height" and "width" (and occasionally "depth"); they
        # were left out. For Sana 1024 / PixArt 1024 the build size happens
        # to equal the runtime size, so missing rebind is a silent no-op.
        # For Sana 4Kpx (build 64×64 latent → runtime 128×128 latent) the
        # missing rebind surfaces as a literal `4096` (= build H*W) / `64`
        # (= build H or W) baked into `aten::expand` / `aten::view` shape
        # args that should have been `s_h * s_w` / `s_h` / `s_w`. This
        # pass walks view/expand/reshape/ones/zeros/full/new_zeros/new_ones
        # and promotes adjacent (H, W) pairs at any cascade scale plus
        # H*W flattened products. Bit-perfect on build == runtime models
        # (resolver substitutes the symbol with its own trace_value).
        # Same implementation as core/runtime/graph/promotion.py - single source of
        # truth, mirrored across the native CompiledSequence and the
        # triton sequential dispatcher.
        from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass
        _spatial_promotion_pass(self.dag, tensors, ops_metadata,
                                symbols, set(), set())

    def _identify_seq_dependent_constants(self, tensors: Dict[str, Any]) -> None:
        """
        Identify constant tensors whose shape contains the build-time seq_len.

        RoPE cos/sin embeddings are computed on CPU during building and captured
        as constant tensors with shape [1, trace_seq_len, head_dim]. At runtime,
        seq_len varies - these constants must be sliced to [1, runtime_seq_len, head_dim].

        This method tags such constants so they can be dynamically sliced at runtime
        after the symbolic shape resolver binds the actual seq_len value.
        """
        symbolic_context = self.dag.get("symbolic_context", {})
        symbols = symbolic_context.get("symbols", {})

        # Find seq_len symbols and their build values
        seq_len_info: Dict[str, int] = {}
        for sym_id, sym_info in symbols.items():
            if sym_info.get("name") == "seq_len":
                build_val = sym_info.get("trace_value")
                if build_val is not None:
                    seq_len_info[sym_id] = build_val

        if not seq_len_info:
            return

        # Use the first seq_len symbol (all share the same build value)
        sym_id, build_seq_len = next(iter(seq_len_info.items()))

        self._seq_dependent_constants = []

        for tid in self._weight_tensor_ids:
            tdata = tensors.get(tid, {})
            # `or ""`: op-output tensors carry an explicit weight_name=None,
            # and const_fold frontier tensors now live in the weight
            # category - .get()'s default only covers the ABSENT key.
            wname = tdata.get("weight_name") or ""
            if not wname.startswith("constant_T_"):
                continue
            shape = tdata.get("shape", [])
            for axis, dim in enumerate(shape):
                if dim == build_seq_len:
                    slot = self._tensor_id_to_slot.get(tid)
                    if slot is not None:
                        self._seq_dependent_constants.append((slot, axis, sym_id, build_seq_len))
                    break

    def update_seq_dependent_constants(self) -> None:
        """
        Adapt seq-dependent constants to match the runtime seq_len.

        Called after bind_symbols() populates the shape resolver with actual
        seq_len values. bind_weights() has already placed the full-size constants
        in the arena - this method narrows or extends them on the seq_len axis.

        CRITICAL: Always narrow from the ORIGINAL full-size constant stored in
        _seq_constant_originals, NOT from the arena (which may hold a previously
        narrowed view). Without this, repeated calls progressively shrink the
        constant - e.g., RoPE cos/sin degrades to position 0 after decode starts.

        For prefill (seq_len <= trace_seq_len): constant[:, :N, :] gives correct
        RoPE values because positions 0..N-1 are a prefix of the build-time table.

        For prefill (seq_len > trace_seq_len): recompute from inv_freq stored in
        the arena. RoPE cos/sin are deterministic functions of position and freq.
        """
        if not self._seq_dependent_constants or self._shape_resolver is None:
            return

        runtime_vals = self._shape_resolver.get_bound_symbols()
        arena = self._arena

        for slot, axis, sym_id, build_val in self._seq_dependent_constants:
            runtime_seq_len = runtime_vals.get(sym_id)
            if runtime_seq_len is None or runtime_seq_len == build_val:
                # Restore original if it was previously narrowed
                if slot in self._seq_constant_originals:
                    arena[slot] = self._seq_constant_originals[slot]
                continue

            # Save the original full-size constant on first encounter
            if slot not in self._seq_constant_originals:
                current = arena[slot]
                if current is not None:
                    self._seq_constant_originals[slot] = current

            # Always narrow from the ORIGINAL, never from a previously-narrowed view
            original = self._seq_constant_originals.get(slot)
            if original is None:
                continue

            if runtime_seq_len <= original.shape[axis]:
                # Slice: positions 0..N-1 are a prefix of the build-time table
                arena[slot] = original.narrow(axis, 0, runtime_seq_len)
            else:
                # Extend: recompute RoPE cos/sin from inv_freq for positions 0..N-1
                inv_freq = self._find_inv_freq_in_arena()
                if inv_freq is not None:
                    extended = self._recompute_rope_constant(
                        original, inv_freq, runtime_seq_len, axis
                    )
                    arena[slot] = extended
                    # Update original reference with extended version
                    self._seq_constant_originals[slot] = extended

    def _find_inv_freq_in_arena(self) -> Optional[torch.Tensor]:
        """Find rotary_embed.inv_freq in the arena by tensor_id."""
        tid = "param::rotary_embed.inv_freq"
        slot = self._tensor_id_to_slot.get(tid)
        if slot is not None and self._arena is not None:
            return self._arena[slot]
        return None

    def _recompute_rope_constant(
        self,
        original: torch.Tensor,
        inv_freq: torch.Tensor,
        seq_len: int,
        axis: int,
    ) -> torch.Tensor:
        """
        Recompute RoPE cos or sin for extended positions.

        Uses inv_freq to compute freqs for positions 0..seq_len-1,
        then applies cos or sin based on the original constant's values.

        RoPE formula: freqs = outer(positions, inv_freq)
                      emb = cat(freqs, freqs, dim=-1)
                      cos_table = cos(emb), sin_table = sin(emb)
        """
        positions = torch.arange(seq_len, device=inv_freq.device, dtype=inv_freq.dtype)
        # freqs: [seq_len, head_dim/2]
        freqs = torch.outer(positions, inv_freq)
        # emb: [seq_len, head_dim]
        emb = torch.cat([freqs, freqs], dim=-1)

        # Determine if this is cos or sin by checking position 0 values
        # cos(0) = 1.0, sin(0) = 0.0
        first_val = original.flatten()[0].item()
        if abs(first_val - 1.0) < 0.01:
            result = emb.cos()
        else:
            result = emb.sin()

        # Reshape to match original: [1, seq_len, head_dim]
        result = result.unsqueeze(0).to(original.dtype)
        return result

    def _categorize_and_assign_slots(
        self,
        tensors: Dict[str, Any],
        ops_metadata: Dict[str, Any],
        graph_output_ids: Optional[set] = None,
    ) -> None:
        """
        Categorize tensors and assign slots in optimal order.

        Slot layout: [weights...][inputs...][intermediates...]
        This enables efficient clear_intermediates() by only clearing tail slots.

        Tensor categorization is based on tensor_id prefix (NeuroBrix convention):
        - param:: → weight (model parameter)
        - buffer:: → weight (model buffer)
        - input:: → runtime input
        - Everything else → intermediate (computed during execution)
        """
        if graph_output_ids is None:
            graph_output_ids = set()

        # First pass: categorize all tensors by ID prefix
        weights = []
        inputs = []
        intermediates = []

        for tensor_id, tensor_data in tensors.items():
            # Categorize by tensor_id prefix (NeuroBrix convention).
            # folded_const tensors (const_fold frontier) lost their
            # producer - their value arrives at bind time like a weight.
            if tensor_id.startswith("param::") or tensor_id.startswith("buffer::") \
                    or tensor_data.get("folded_const"):
                weights.append(tensor_id)
            elif tensor_id.startswith("input::"):
                inputs.append(tensor_id)
            else:
                intermediates.append(tensor_id)

            # Check for outputs: both is_output flag AND graph-declared outputs
            if tensor_data.get("is_output") or tensor_id in graph_output_ids:
                if tensor_id not in self._output_tensor_ids:
                    self._output_tensor_ids.append(tensor_id)

        # Check ops for additional output tensors (may not be marked in tensors dict)
        for _, op_data in ops_metadata.items():
            for out_id in op_data.get("output_tensor_ids", []):
                if out_id not in tensors and out_id not in self._tensor_id_to_slot:
                    intermediates.append(out_id)
                # An op output that IS a graph output but is absent from the
                # `tensors` dict - e.g. a pattern-reassembled custom::rms_norm
                # whose output keeps the ORIGINAL `aten.mul::N::out_0` tid (the
                # tensors entry belongs to the eliminated mul) - never reached the
                # is_output/graph_output_ids branch above, so it was assigned a
                # slot but NOT registered as a protected output. Liveness GC then
                # frees its slot before gather_outputs (component output never
                # consumed by a downstream op). Register it here so its slot joins
                # protected_slots. Surfaced by Wan UMT5 text_encoder (final_norm
                # = custom.rms_norm::48 -> aten.mul::266::out_0).
                if out_id in graph_output_ids and out_id not in self._output_tensor_ids:
                    self._output_tensor_ids.append(out_id)

        # Assign slots in order: weights, inputs, intermediates
        slot = 0

        for tid in weights:
            self._tensor_id_to_slot[tid] = slot
            self._slot_to_tensor_id[slot] = tid
            self._weight_tensor_ids.append(tid)
            slot += 1
        self._num_weights = len(weights)

        for tid in inputs:
            self._tensor_id_to_slot[tid] = slot
            self._slot_to_tensor_id[slot] = tid
            self._input_tensor_ids.append(tid)
            slot += 1
        self._num_inputs = len(inputs)

        for tid in intermediates:
            if tid not in self._tensor_id_to_slot:  # Avoid duplicates
                self._tensor_id_to_slot[tid] = slot
                self._slot_to_tensor_id[slot] = tid
                slot += 1
        self._num_intermediates = slot - self._num_weights - self._num_inputs

        self._next_slot = slot

    def _extract_input_slots_from_dag(self, op_data: Dict[str, Any]) -> List[int]:
        """
        Extract input slots from DAG op data for liveness analysis.

        This analyzes the raw DAG structure to find which tensor slots
        are read by this operation. Used for dead tensor analysis.

        Returns list of slot indices that this op reads from.
        """
        slots = []
        attrs = op_data.get("attributes", {})

        def extract_from_arg(arg: Any) -> None:
            """Recursively extract tensor slots from argument structures."""
            if not isinstance(arg, dict):
                return

            arg_type = arg.get("type")
            if arg_type == "tensor":
                tid = arg.get("tensor_id")
                if tid is None:
                    return
                slot = self._tensor_id_to_slot.get(tid)
                if slot is not None:
                    slots.append(slot)
            elif arg_type == "tensor_tuple":
                for tid in arg.get("tensor_ids", []):
                    slot = self._tensor_id_to_slot.get(tid)
                    if slot is not None:
                        slots.append(slot)
            elif arg_type == "list":
                for item in arg.get("value", []):
                    extract_from_arg(item)

        # Process args
        for arg in attrs.get("args", []):
            extract_from_arg(arg)

        # Process kwargs
        for arg in attrs.get("kwargs", {}).values():
            extract_from_arg(arg)

        return slots

    def _compute_liveness(
        self,
        execution_order: List[str],
        ops_metadata: Dict[str, Any]
    ) -> Dict[int, List[int]]:
        """
        Compute liveness analysis to find when each tensor slot becomes dead.

        DEAD TENSOR ANALYSIS - O(N) Algorithm:
        1. Scan all ops to find the last op that uses each slot
        2. Identify protected slots (weights, inputs, outputs) - never freed
        3. Build dead_at_op mapping: op_idx → list of slots to free AFTER op executes

        Returns:
            Dict[int, List[int]]: op_idx → list of slots to free after this op
        """
        # Step 1: the graph's liveness (core/runtime/liveness.py - the rule Prism prices and the
        # Triton sequence frees by), mapped onto the arena's slots. Its dead-output rule frees a
        # never-read output at its producer: the CogVideoX VAE all-at-once decode captures a
        # never-consumed conv-cache clone per causal conv at full pixel resolution - ~28 GiB of
        # dead arena slots accumulated and OOM'd the compiled f9 decode without it.
        slot_last_use = _liveness.slot_last_uses(
            _liveness.last_uses(execution_order, ops_metadata), self._tensor_id_to_slot)

        # Step 2: Define protected slots (never freed)
        # - Weight slots: needed across executions
        # - Input slots: managed externally
        # - Output slots: must be returned to caller
        protected_slots = set()

        # Weights are slots 0..num_weights-1
        for i in range(self._num_weights):
            protected_slots.add(i)

        # Inputs are slots num_weights..num_weights+num_inputs-1 - except those handed over to the run
        input_start = self._num_weights
        handed = {self._tensor_id_to_slot.get(t) for t in self._consumed_input_tids}
        for i in range(self._num_inputs):
            if input_start + i not in handed:
                protected_slots.add(input_start + i)

        # Outputs (marked in DAG)
        for tensor_id in self._output_tensor_ids:
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is not None:
                protected_slots.add(slot)

        # Persistent tensors (e.g., hidden states for LLM extraction)
        for tensor_id in self._persistent_tensor_ids:
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is not None:
                protected_slots.add(slot)

        # Step 3: op_idx -> the slots that die after it
        return _liveness.dead_at_op(slot_last_use, protected_slots)

    def _compile_op(
        self,
        op_uid: str,
        op_data: Dict[str, Any],
        tensors: Dict[str, Any],
        kill_slots: Tuple[int, ...] = ()
    ) -> CompiledOp:
        """
        Compile a single operation with closure-based resolvers.

        100% AUTONOMOUS: Uses CompiledOpResolver, no dependency on NativeATenDispatcher.

        Args:
            kill_slots: Tensor slots to free AFTER this op executes (from liveness analysis)
        """
        op_type = op_data.get("op_type", "")
        attrs = op_data.get("attributes", {})
        output_tensor_ids = op_data.get("output_tensor_ids", [])

        # Include shapes and dtypes in attrs for ops that need them (e.g., lift_fresh, _to_copy)
        # These are at op_data level, not in attributes - mirror what sequential mode does
        if "input_shapes" in op_data:
            attrs = dict(attrs)  # Don't mutate original
            attrs["input_shapes"] = op_data["input_shapes"]
        if "output_shapes" in op_data:
            if not isinstance(attrs, dict) or "input_shapes" not in attrs:
                attrs = dict(attrs)
            attrs["output_shapes"] = op_data["output_shapes"]
        # CRITICAL: Include output_dtypes for _to_copy ops (Sana 1K dtype fix)
        # Graph captures dtype conversions but attrs is None - extract from output_dtypes
        if "output_dtypes" in op_data:
            if not isinstance(attrs, dict):
                attrs = dict(attrs) if attrs else {}
            attrs["output_dtypes"] = op_data["output_dtypes"]
        if "input_dtypes" in op_data:
            if not isinstance(attrs, dict):
                attrs = dict(attrs) if attrs else {}
            attrs["input_dtypes"] = op_data["input_dtypes"]

        # Strip aten:: prefix
        op_name = op_type[6:] if op_type.startswith("aten::") else op_type

        # ================================================================
        # FUSED MoE OP - Custom compilation path
        # ================================================================
        if op_type == "custom::moe_fused":
            return self._compile_moe_fused_op(op_uid, op_data, kill_slots)

        # Interceptor priority: op_uid (fine-grained, op-level tiling) > op_type
        # (broad, KV cache) > native op resolver. The per-uid hook wins so a
        # specific instance can be tiled while siblings of the same op_type
        # keep the native path.
        if op_uid in self._op_uid_interceptors:
            func = self._op_uid_interceptors[op_uid]
        elif op_type in self._op_interceptors:
            func = self._op_interceptors[op_type]
        else:
            # Get function from autonomous op resolver (100% independent from sequential_dispatcher)
            func = self.op_resolver.get_op_func(op_name, attrs, op_uid=op_uid)

        # An attention interceptor is bound by op_type and so never sees the
        # op's attributes - including the graph's recorded K/V layout. Bind it
        # here: the shape test the interceptor would otherwise fall back on
        # cannot decide the square case (seq_len == head_dim), and deciding it
        # wrongly runs attention with K's axes crossed
        # (GraphExecutor._mark_sdpa_k_layout).
        if op_type in _SDPA_OP_TYPES and "nbx_k_pre_transposed" in (attrs or {}):
            self._sdpa_kv_layout[op_uid] = (
                bool(attrs["nbx_k_pre_transposed"]),
                bool(attrs.get("nbx_v_pre_transposed", False)))
            if (op_uid in self._op_uid_interceptors
                    or op_type in self._op_interceptors):
                func = self._bind_sdpa_layout(op_uid, func)

        # Allocate slots for output tensors not yet assigned
        output_slots = []
        for out_id in output_tensor_ids:
            if out_id not in self._tensor_id_to_slot:
                slot = self._next_slot
                self._tensor_id_to_slot[out_id] = slot
                self._slot_to_tensor_id[slot] = out_id
                self._next_slot += 1
                self._num_intermediates += 1
            output_slots.append(self._tensor_id_to_slot[out_id])

        # Pre-compile args and kwargs to typed objects
        compiled_args = self._compile_args(attrs.get("args", []), tensors)
        compiled_kwargs = self._compile_kwargs(attrs.get("kwargs", {}), tensors)

        # Generate closure resolvers (KEY INNOVATION)
        args_resolver = self._make_args_resolver(compiled_args)
        kwargs_resolver = self._make_kwargs_resolver(compiled_kwargs)

        # Extract input slots for device derivation and cross-device detection
        all_input_slots = self._extract_input_slots_from_dag(op_data)
        weight_slots = []
        for slot_idx in all_input_slots:
            tid = self._slot_to_tensor_id.get(slot_idx)
            if tid and tid.startswith(("param::", "buffer::")) and not tensors.get(tid, {}).get("constant"):
                weight_slots.append(slot_idx)

        return CompiledOp(
            op_uid=op_uid,
            op_type=op_type,
            func=func,
            args_resolver=args_resolver,
            kwargs_resolver=kwargs_resolver,
            output_slots=tuple(output_slots),
            kill_slots=kill_slots,
            weight_input_slots=tuple(weight_slots),
            all_input_slots=tuple(all_input_slots),
            arg_specs=compiled_args,
            kwarg_specs=tuple(compiled_kwargs.items()),
        )

    # ========================================================================
    # FUSED MoE COMPILATION
    # ========================================================================

    def _compile_moe_fused_op(
        self,
        op_uid: str,
        op_data: Dict[str, Any],
        kill_slots: Tuple[int, ...],
    ) -> CompiledOp:
        """
        Compile a fused MoE dispatch op with custom arena-based weight access.

        The fused op replaces ~893 individual ops per MoE layer with a single
        function that performs dynamic routing + expert FFN + scatter-add.

        All parameters (num_experts, top_k, weight slots) are extracted from
        the DAG attributes set by moe_fusion.py - ZERO HARDCODE.

        TWO ROUTING BINDINGS (moe_fusion.py decides, this reads):
        - single gate: `gate_scores_tid` → topk + optional normalization here.
        - multi-gate blend: `topk_indices_tid` / `topk_weights_tid` → routing
          was computed in-graph by N gates plus a per-token mask blend; use it
          verbatim. Normalization already happened per gate in the graph, so
          `norm_topk_prob` is deliberately NOT applied in this mode.
        """
        import torch.nn.functional as F
        from neurobrix.pytorch.core.dtype.engine import routing_upcast_fp32

        attrs = op_data.get("attributes", {})
        output_tensor_ids = op_data.get("output_tensor_ids", [])

        # Extract parameters from fusion pass attributes
        gate_scores_tid = attrs["gate_scores_tid"]
        topk_indices_tid = attrs.get("topk_indices_tid")
        topk_weights_tid = attrs.get("topk_weights_tid")
        hidden_states_tid = attrs["hidden_states_tid"]
        gate_weight_ids = attrs["expert_gate_weight_ids"]
        up_weight_ids = attrs["expert_up_weight_ids"]
        down_weight_ids = attrs["expert_down_weight_ids"]
        top_k = attrs["top_k"]
        num_experts = attrs["num_experts"]
        norm_topk_prob = attrs.get("norm_topk_prob", True)
        choice_routing, choice_bias_slot = resolve_choice_routing_slot(attrs, self._tensor_id_to_slot)

        # Resolve tensor IDs to arena slots (compile-time)
        if topk_indices_tid is not None and topk_weights_tid is not None:
            gate_scores_slot = None
            topk_indices_slot = self._tensor_id_to_slot[topk_indices_tid]
            topk_weights_slot = self._tensor_id_to_slot[topk_weights_tid]
        else:
            gate_scores_slot = self._tensor_id_to_slot[gate_scores_tid]
            topk_indices_slot = None
            topk_weights_slot = None
        hidden_states_slot = self._tensor_id_to_slot[hidden_states_tid]

        # Resolve all expert weight slots (compile-time, zero-copy lists at runtime)
        stacked = attrs.get("stacked_experts")
        gate_w_slots = []
        up_w_slots = []
        down_w_slots = []
        all_weight_slots = []

        if stacked:
            # Stacked expert parameters (granite): two slots; the dispatch
            # builds per-expert views from the LIVE arena tensors.
            _in_slot = self._tensor_id_to_slot.get(stacked["input_linear_tid"])
            _out_slot = self._tensor_id_to_slot.get(stacked["output_linear_tid"])
            if _in_slot is None or _out_slot is None:
                raise RuntimeError(
                    f"[MoE Fusion] Missing stacked expert slot in {op_uid}: "
                    f"in={stacked['input_linear_tid']} "
                    f"out={stacked['output_linear_tid']}")
            all_weight_slots.extend([_in_slot, _out_slot])
        else:
            _in_slot = _out_slot = None
            for i in range(num_experts):
                gs = self._tensor_id_to_slot.get(gate_weight_ids[i])
                us = self._tensor_id_to_slot.get(up_weight_ids[i])
                ds = self._tensor_id_to_slot.get(down_weight_ids[i])
                if gs is None or us is None or ds is None:
                    raise RuntimeError(
                        f"[MoE Fusion] Missing weight slot for expert {i} in {op_uid}. "
                        f"gate={gate_weight_ids[i]} up={up_weight_ids[i]} down={down_weight_ids[i]}"
                    )
                gate_w_slots.append(gs)
                up_w_slots.append(us)
                down_w_slots.append(ds)
                all_weight_slots.extend([gs, us, ds])

        # Freeze slot lists for closure capture
        gate_w_slots = tuple(gate_w_slots)
        up_w_slots = tuple(up_w_slots)
        down_w_slots = tuple(down_w_slots)

        # TEMP DIAG: identify block.1 from the first gate weight id
        _moe_diag_block1 = ("block.1." in gate_weight_ids[0]
                            and not any(f"block.1{d}." in gate_weight_ids[0]
                                        for d in "0123456789"))

        # Allocate output slot
        output_slots = []
        for out_id in output_tensor_ids:
            if out_id not in self._tensor_id_to_slot:
                slot = self._next_slot
                self._tensor_id_to_slot[out_id] = slot
                self._slot_to_tensor_id[slot] = out_id
                self._next_slot += 1
                self._num_intermediates += 1
            output_slots.append(self._tensor_id_to_slot[out_id])

        # Build the fused dispatch function (closure captures all slots)
        _top_k = top_k
        _num_experts = num_experts
        _norm_topk_prob = norm_topk_prob
        _gate_scores_slot, _topk_indices_slot, _topk_weights_slot = gate_scores_slot, topk_indices_slot, topk_weights_slot
        _choice_routing, _choice_bias_slot, _hidden_states_slot = choice_routing, choice_bias_slot, hidden_states_slot
        _gate_w_slots = gate_w_slots
        _up_w_slots = up_w_slots
        _down_w_slots = down_w_slots
        _stacked_attrs = dict(attrs) if stacked else None
        _in_slot_c, _out_slot_c = _in_slot, _out_slot
        _cached_w_dtype = [None]  # Mutable container for closure - resolved once on first call
        # The layer's name for an expert store (`expert_residency.routed_layers`): its first gate
        # weight id, the string the triton and triton-sequential dispatchers pass too.
        _layer_key = None if stacked else gate_weight_ids[0]
        _seq = self

        def moe_fused_dispatch(arena):
            """
            Fused MoE dispatch: dynamic routing + expert FFN + scatter-add.

            Replaces ~893 ops with hardcoded slice boundaries.
            All routing computed dynamically from gate_scores.
            """
            _blended = _gate_scores_slot is None
            gate_scores, choice_bias = (None if _blended else arena[_gate_scores_slot]), (None if _choice_bias_slot is None else arena[_choice_bias_slot])
            pre_indices, pre_scores, hidden_states = (arena[_topk_indices_slot] if _blended else None), (arena[_topk_weights_slot] if _blended else None), arena[_hidden_states_slot]

            if hidden_states is None:
                raise RuntimeError(
                    f"MoE fused: hidden_states is None (slot {_hidden_states_slot}). "
                    f"routing={'None' if (gate_scores is None and pre_indices is None) else 'OK'}. "
                    f"Killed by liveness analysis before fused op."
                )
            if _blended and (pre_indices is None or pre_scores is None):
                raise RuntimeError(
                    f"MoE fused (multi-gate): blended routing is None "
                    f"(idx slot {_topk_indices_slot}, weight slot "
                    f"{_topk_weights_slot}). Killed by liveness analysis "
                    f"before fused op."
                )

            # Handle 3D tensors [batch, seq, dim] → flatten to 2D [batch*seq, dim]
            orig_shape = hidden_states.shape
            if hidden_states.dim() == 3:
                hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
            if gate_scores is not None and gate_scores.dim() == 3:
                gate_scores = gate_scores.reshape(-1, gate_scores.size(-1))
            if _blended:
                if pre_indices.dim() > 2:
                    pre_indices = pre_indices.reshape(-1, pre_indices.size(-1))
                if pre_scores.dim() > 2:
                    pre_scores = pre_scores.reshape(-1, pre_scores.size(-1))

            def _dnat(_label, _tensor): pass

            # Stacked expert parameters (granite): per-expert views from the
            # live arena tensors - metadata only, rebuilt each call so a
            # weight rebind is followed.
            if _stacked_attrs is not None:
                from neurobrix.core.runtime.graph.moe_fusion import expert_weight_lists as _ewl
                _st = _stacked_attrs["stacked_experts"]
                _lut = {_st["input_linear_tid"]: arena[_in_slot_c],
                        _st["output_linear_tid"]: arena[_out_slot_c]}
                _gv, _uv, _dv = _ewl(_stacked_attrs, _lut.get)
            else:
                _gv = _uv = _dv = None
            # A block whose experts another card holds whole (S3, `expert_store._hold_experts_on_cards`): its
            # experts are the card's resident lists, the hidden state and the routing cross to that card, and the
            # result comes back to the hidden state's device.
            _home = None
            _held = (_seq._expert_cards.get(_layer_key)
                     if _layer_key is not None and _seq._expert_cards else None)
            if _held is not None:
                _gv, _uv, _dv = _held[1]
                _card_dev = _gv[0].device
                if hidden_states.device != _card_dev:
                    _home = hidden_states.device
                    hidden_states = to_card(hidden_states, _card_dev)
                    gate_scores = to_card(gate_scores, _card_dev) if gate_scores is not None else None
                    choice_bias = to_card(choice_bias, _card_dev) if choice_bias is not None else None
                    if pre_indices is not None:
                        pre_indices = to_card(pre_indices, _card_dev)
                        pre_scores = to_card(pre_scores, _card_dev)

            # DTYPE CONTRACT: resolve weight dtype once, cache for all subsequent calls
            w_dtype = _cached_w_dtype[0]
            if w_dtype is None:
                w_dtype = (_gv[0] if _gv is not None
                           else arena[_gate_w_slots[0]]).dtype
                _cached_w_dtype[0] = w_dtype
            if hidden_states.dtype != w_dtype:
                hidden_states = hidden_states.to(w_dtype)

            _compute_dev = hidden_states.device

            if _blended:
                # Multi-gate: routing came from the graph (N gates blended by
                # per-token modality masks). Use it verbatim - re-running topk
                # here would silently discard the modality selection, and
                # re-normalizing would double-normalize the per-gate softmax.
                indices = pre_indices
                scores = routing_upcast_fp32(pre_scores)
                if indices.device != _compute_dev:
                    indices = to_card(indices, _compute_dev)
                if scores.device != _compute_dev:
                    scores = to_card(scores, _compute_dev)
                _dnat("blend_scores", scores)
                _dnat("blend_indices", indices)
            elif _choice_routing is not None:
                scores, indices = route_choice_on_device(gate_scores, choice_bias, _compute_dev, _top_k, _norm_topk_prob, _choice_routing, to_card, _dnat)
            else:
                # ROUTING IN FP32: precision-critical for expert selection. The
                # fp32-upcast policy is owned by the dtype engine (single source);
                # see routing_upcast_fp32 for the rationale (vLLM PR #14027).
                gate_scores = routing_upcast_fp32(gate_scores)

                # Ensure ALL routing tensors on hidden_states device
                if gate_scores.device != _compute_dev:
                    gate_scores = to_card(gate_scores, _compute_dev)

                # Dynamic routing in fp32 (replaces hardcoded topk+sort+bincount+slice)
                scores, indices = gate_scores.topk(_top_k, dim=-1)
                _dnat("topk_scores", scores)
                _dnat("topk_indices", indices)

                if _norm_topk_prob:
                    scores = scores / scores.sum(dim=-1, keepdim=True)
                    _dnat("scores_norm", scores)

            flat_indices = indices.flatten()
            _dnat("flat_scores", scores.flatten())
            sorted_expert_ids, perm = flat_indices.sort()
            token_ids = perm // _top_k

            counts = torch.bincount(sorted_expert_ids, minlength=_num_experts)
            boundaries = torch.cumsum(counts, dim=0)

            # CRITICAL: Transfer boundaries to CPU in ONE sync (not 128 .item() calls)
            # Before: 128 × .item() = 128 GPU syncs per layer × 48 layers = 6,144 syncs/token
            # After: 1 .tolist() = 1 GPU sync per layer × 48 layers = 48 syncs/token (128x fewer)
            boundaries_cpu = boundaries.tolist()

            # Expert store (strategy `expert_store`): the experts stay on the host and the store
            # copies the routed ones into its device slots on a side stream, one event per
            # expert, waited just before that expert computes. A call routing to more distinct
            # experts than the store holds acquires them in ascending runs of `n_slots` - the
            # loop below computes the experts in the same ascending order either way.
            _store = _seq._expert_store if _gv is None else None
            if _store is not None:
                _routed = [e for e in range(_num_experts)
                           if boundaries_cpu[e] != (boundaries_cpu[e - 1] if e else 0)]
                _store.note_routing(_layer_key, _routed)    # the FULL routed set, before the split
                # Off-card experts at decode: a call of at most `host_compute_max_tokens` tokens (the
                # system policy) computes each routed expert NOT in a slot on the host, from its pinned
                # host weights, and only the activations cross; slotted experts compute on the device
                # as before, every expert in ascending order into the same output.
                _cpu_set = set()
                if _store.host_compute_max_tokens and hidden_states.shape[0] <= _store.host_compute_max_tokens:
                    _cpu_set = {e for e in _routed if _store.residency.slot_of(_layer_key, e) is None}
                    _routed = [e for e in _routed if e not in _cpu_set]
                _n_slots = _store.residency.n_slots
                _runs = {r[0]: r for r in (_routed[i:i + _n_slots]
                                           for i in range(0, len(_routed), _n_slots))}

                def _host_expert(e):
                    return (arena[_gate_w_slots[e]], arena[_up_w_slots[e]], arena[_down_w_slots[e]])
                _store.hosts[_layer_key] = _host_expert     # the next layer's prefetch reads it (step 3)
            _on_card, _ready = {}, {}
            _hs_host = None

            output = torch.zeros_like(hidden_states)
            start = 0

            for expert_id in range(_num_experts):
                end = boundaries_cpu[expert_id]
                if start == end:
                    start = end
                    continue

                expert_token_ids = token_ids[start:end]
                expert_input = hidden_states[expert_token_ids]

                # SwiGLU FFN - weights accessed by slot index (O(1), zero copy)
                if _gv is not None:
                    gate_w = _gv[expert_id]
                    up_w = _uv[expert_id]
                    down_w = _dv[expert_id]
                elif _store is not None and expert_id in _cpu_set:
                    if _hs_host is None:
                        _hs_host = hidden_states.to("cpu")
                    _store.run_host_expert(_host_expert(expert_id), _hs_host, expert_token_ids,
                                           scores.flatten()[perm[start:end]].unsqueeze(-1), w_dtype, _compute_dev, output, to_card)
                    start = end
                    continue
                elif _store is not None:
                    if expert_id in _runs:
                        _on_card, _ready = _store.acquire(_layer_key, _runs[expert_id], _host_expert)
                    _ev = _ready.get(expert_id)
                    if _ev is not None:
                        _ev.wait()
                        _store.release_views(_host_expert(expert_id))
                    gate_w, up_w, down_w = _on_card[expert_id]
                else:
                    gate_w = arena[_gate_w_slots[expert_id]]
                    up_w = arena[_up_w_slots[expert_id]]
                    down_w = arena[_down_w_slots[expert_id]]

                # Multi-device alignment: move ALL operands to hidden_states device
                _dev = hidden_states.device
                if gate_w.device != _dev:
                    gate_w = to_card(gate_w, _dev)
                if up_w.device != _dev:
                    up_w = to_card(up_w, _dev)
                if down_w.device != _dev:
                    down_w = to_card(down_w, _dev)
                if expert_input.device != _dev:
                    expert_input = to_card(expert_input, _dev)
                if expert_token_ids.device != _dev:
                    expert_token_ids = to_card(expert_token_ids, _dev)

                gate = F.silu(expert_input @ gate_w.t())
                up = expert_input @ up_w.t()
                expert_out = (gate * up) @ down_w.t()

                # Weighted scatter-add (scores computed in fp32, cast to w_dtype for accumulation)
                expert_scores = scores.flatten()[perm[start:end]].unsqueeze(-1).to(w_dtype)
                output.index_add_(0, expert_token_ids, expert_out * expert_scores)

                start = end

            if _store is not None:
                # step 3: the compute of this layer is enqueued - copy ahead, beside it, the experts the
                # previous token routed to at the next layer (core/runtime/expert_residency.py)
                _store.prefetch_next(_layer_key, _routed)
            _dnat("result_final", output)
            if _home is not None:
                output = to_card(output, _home)
            # Restore original shape if input was 3D
            if len(orig_shape) == 3:
                output = output.reshape(orig_shape)

            return output

        # Custom args_resolver: passes the arena itself (the function reads slots directly)
        def args_resolver(arena):
            return [arena]

        def kwargs_resolver(_arena: TensorArena) -> Dict[str, Any]:
            return {}

        # All input slots: routing + hidden_states + all expert weights
        _routing_slots = ([topk_indices_slot, topk_weights_slot] if gate_scores_slot is None else [gate_scores_slot]) + ([choice_bias_slot] if choice_bias_slot is not None else [])
        moe_all_input_slots = _routing_slots + [_hidden_states_slot] + list(all_weight_slots)

        return CompiledOp(
            op_uid=op_uid,
            op_type="custom::moe_fused",
            func=moe_fused_dispatch,   # takes the arena itself
            args_resolver=args_resolver,
            kwargs_resolver=kwargs_resolver,
            output_slots=tuple(output_slots),
            kill_slots=kill_slots,
            weight_input_slots=tuple(all_weight_slots),
            all_input_slots=tuple(moe_all_input_slots),
        )

    # ========================================================================
    # CLOSURE GENERATORS - The key to zero-overhead execution
    # ========================================================================

    def _make_args_resolver(self, compiled_args: Tuple[Any, ...],
                            frozen=None) -> Callable[[TensorArena], List[Any]]:
        """
        Generate a closure that resolves args WITHOUT isinstance() at runtime.

        At compile time, we check types ONCE and generate closures that
        directly read slots or return constant values. `frozen`: a shape
        resolver whose bound values this resolver may answer once, here -
        a symbol or an expression it can evaluate becomes a constant (the
        dispatch of one step shape, `_dispatch`); None keeps every symbol
        resolved at each call.
        """
        return _join_list([self._arg_part(a, _symexpr.SCALAR, frozen) for a in compiled_args])

    def _make_kwargs_resolver(self, compiled_kwargs: Dict[str, Any],
                              frozen=None) -> Callable[[TensorArena], Dict[str, Any]]:
        """
        Generate a closure that resolves kwargs WITHOUT isinstance() at runtime (`frozen`: as `_make_args_resolver`).
        Every call returns a dict of its own (a caller may set an entry, the multi-device path's `device`).
        """
        if not compiled_kwargs:
            return lambda _arena: {}
        keys = tuple(compiled_kwargs.keys())
        parts = [self._arg_part(compiled_kwargs[k], _symexpr.SCALAR, frozen) for k in keys]
        if all(kind is _CONST for kind, _ in parts):
            fixed = {k: v for k, (_, v) in zip(keys, parts)}
            return lambda _arena: dict(fixed)
        values = _join_list(parts)
        return lambda arena: dict(zip(keys, values(arena)))

    def _arg_part(self, arg: Any, slot: str, frozen) -> Tuple[object, Any]:
        """One compiled argument as (kind, payload): a constant, an arena slot, or a closure of the arena. A list is
        always a closure (each call builds a list of its own); `slot` is where an expression evaluates (SCALAR for a
        top-level argument, SHAPE for a list element)."""
        if isinstance(arg, TensorSlot):
            return _SLOT, arg.slot
        if isinstance(arg, ScalarArg):
            return _CONST, arg.value
        if isinstance(arg, DtypeArg):
            return _CONST, arg.dtype
        if isinstance(arg, SymbolArg):
            if frozen is not None:
                value = frozen.bound(arg.symbol_id)
                if value is not None:
                    return _CONST, value + arg.offset
            return _FN, self._make_symbol_resolver(arg.symbol_id, arg.trace_value, arg.offset)
        if isinstance(arg, ExprArg):
            if frozen is not None:
                try:
                    return _CONST, frozen._resolve_symint_dict(arg.expr_dict, slot)
                except Exception:
                    pass        # a refusal stays where the generic path raises it: at its op
            return _FN, self._make_expr_resolver(arg.expr_dict, arg.trace_value, slot)
        if isinstance(arg, ListArg):
            return _FN, _join_list([self._arg_part(item, _symexpr.SHAPE, frozen) for item in arg.items])
        return _CONST, arg

    def _dispatch(self) -> Tuple[Tuple[Callable, Callable], ...]:
        """The (args, kwargs) resolver of every op for this run. The first run of a binding of the shape symbols reads
        the compile-time resolvers (a symbol resolved at each call); a binding seen again gets resolvers built once for
        it, where every symbol and expression it binds is a constant and only the arena's slots are read per call - a
        decode step repeats one binding token after token. A binding that never repeats (each prefill length) pays
        nothing. Same values, same calls: only where they are computed moves."""
        if self._generic_dispatch is None:
            self._generic_dispatch = tuple((op.args_resolver, op.kwargs_resolver) for op in self._ops)
        r = self._shape_resolver
        if r is None:
            return self._generic_dispatch
        key = r.binding_key()
        plan = self._dispatch_plans.get(key)
        if plan is not None:
            return plan
        if key not in self._dispatch_seen:
            if len(self._dispatch_seen) >= _DISPATCH_KEYS_KEPT:
                self._dispatch_seen.pop(next(iter(self._dispatch_seen)))
            self._dispatch_seen[key] = None
            return self._generic_dispatch
        plan = tuple(
            (self._make_args_resolver(op.arg_specs, r), self._make_kwargs_resolver(dict(op.kwarg_specs), r))
            if op.arg_specs is not None else (op.args_resolver, op.kwargs_resolver)
            for op in self._ops)
        if len(self._dispatch_plans) >= _DISPATCH_KEYS_KEPT:
            self._dispatch_plans.pop(next(iter(self._dispatch_plans)))
        self._dispatch_plans[key] = plan
        return plan

    def _make_symbol_resolver(self, symbol_id: str, trace_value: int, offset: int = 0) -> Callable[[TensorArena], int]:
        """
        Generate closure for dynamic symbol resolution.

        At compile time, we capture the symbol_id, trace_value, and optional offset.
        At runtime, the closure queries the shape resolver for the actual value.

        Args:
            symbol_id: Symbol identifier (e.g., "s0")
            trace_value: Fallback value for graphs without resolver
            offset: Constant added to resolved value (e.g., 1 for seq_len + 1)

        Returns:
            Closure that resolves symbol at runtime
        """
        def resolve_symbol(_arena: TensorArena) -> int:
            # A bound symbol answers (0 included); an unbound one refuses by name - the
            # build value is a witnessed extent of one stimulus, never a value.
            r = self._shape_resolver
            if r is not None:
                value = r.bound(symbol_id)      # read in place: a copy of the bound set per call was a dict per op
                if value is not None:
                    return value + offset
            _refuse_unbound(r, symbol_id, trace_value)
        return resolve_symbol

    def _make_expr_resolver(self, expr_dict: dict, trace_value: int,
                            slot: str = _symexpr.SHAPE) -> Callable[[TensorArena], Any]:
        """
        Generate closure for dynamic expression resolution.

        Evaluates any tree of the shared vocabulary (core/runtime/symexpr.py) through
        SymbolicShapeResolver._resolve_symint_dict() at runtime, in `slot`: SHAPE for a size
        (an int, a real refused by name), SCALAR for an op's scalar argument (int or float).

        Used for spatial dimensions derived from conv chains:
        e.g., (s1 + 2*pad - dilation*(k-1) - 1) // stride + 1, and for real bounds
        such as a rotary linspace's +-(h * sqrt(area / (h * w))) / 2.

        Args:
            expr_dict: Expression dict from graph.json
            trace_value: the witnessed build value, named in a refusal (never answered)
            slot: symexpr.SHAPE or symexpr.SCALAR

        Returns:
            Closure that evaluates expression at runtime
        """
        def resolve_expr(_arena: TensorArena) -> Any:
            r = self._shape_resolver
            if r is None:
                _refuse_unbound(None, str(expr_dict)[:80], trace_value)
            # the ONE evaluator (core/runtime/symexpr.py); an unbound symbol refuses by name inside
            return r._resolve_symint_dict(expr_dict, slot)
        return resolve_expr

    # ========================================================================
    # ARG COMPILATION (compile time only)
    # ========================================================================

    def _compile_args(self, args: List[Any], tensors: Dict[str, Any]) -> Tuple[Any, ...]:
        """Pre-compile positional arguments to typed objects."""
        return tuple(self._compile_arg(arg, tensors) for arg in args)

    def _compile_arg(self, arg: Any, tensors: Dict[str, Any]) -> Any:
        """Pre-compile a single argument to a typed object."""
        if arg is None:
            return ScalarArg(None)

        if isinstance(arg, dict):
            arg_type = arg.get("type")

            # Handle tensor references
            if arg_type in ("tensor", "tensor_ref"):
                tensor_id = arg.get("tensor_id")
                if tensor_id in self._tensor_id_to_slot:
                    return TensorSlot(self._tensor_id_to_slot[tensor_id])
                return arg

            if arg_type == "tensor_tuple":
                # Bundle of tensors for ops like cat, stack, etc.
                tensor_ids = arg.get("tensor_ids", [])
                slots = []
                for tid in tensor_ids:
                    if tid not in self._tensor_id_to_slot:
                        # It happened: a streamed piece's list named a seam by its raw id (Flex
                        # joint attention, df2588e7) and the id went to the kernel as a string.
                        raise RuntimeError(
                            f"ZERO FALLBACK: a tensor list argument names {tid!r}, which no slot "
                            f"of this sequence holds (a seam not aliased, or a producer that never "
                            f"ran) - refused rather than passing its name as a tensor")
                    slots.append(TensorSlot(self._tensor_id_to_slot[tid]))
                return ListArg(tuple(slots))

            if arg_type == "dtype":
                dtype_str = arg.get("value")
                if dtype_str is None:
                    raise ValueError(f"ZERO FALLBACK: dtype arg missing 'value': {arg!r}")
                return DtypeArg(self._parse_dtype(dtype_str))

            if arg_type == "device":
                return ScalarArg(self.device)

            if arg_type == "list":
                items = arg.get("value", [])
                compiled_items = tuple(self._compile_arg(item, tensors) for item in items)
                return ListArg(compiled_items)

            if arg_type == "scalar":
                return ScalarArg(arg.get("value"))

            if arg_type == "symbol":
                # Dynamic resolution: return SymbolArg for runtime resolution
                symbol_id = arg.get("symbol_id") or arg.get("id") or arg.get("name")
                if symbol_id is None:
                    raise ValueError(f"ZERO FALLBACK: symbol arg missing 'symbol_id'/'id'/'name': {arg}")
                trace_value = arg.get("trace_value", 0)
                offset = arg.get("offset", 0)
                return SymbolArg(symbol_id=symbol_id, trace_value=trace_value, offset=offset)

            # An expression of the shared vocabulary (core/runtime/symexpr.py): integer
            # extents from SymInt.to_json(), and the real bounds the container builder's extent provenance
            # records (truediv, sqrt). Evaluated at run time in the slot it is resolved for.
            if _symexpr.is_expression(arg):
                built = arg.get("trace", arg.get("trace_value", 0))
                return ExprArg(expr_dict=arg, trace_value=built)

            if arg_type in ("int", "float", "bool", "none"):
                return ScalarArg(arg.get("value"))

            if arg_type == "memory_format":
                return ScalarArg(self._parse_memory_format(arg.get("value")))

            if arg_type == "layout":
                return ScalarArg(self._parse_layout(arg.get("value")))

            if arg_type == "unknown":
                # Unknown type - try to parse value content
                value = arg.get("value")
                if isinstance(value, str):
                    # Memory format strings
                    if value in ("torch.contiguous_format", "torch.channels_last",
                                 "torch.channels_last_3d", "torch.preserve_format"):
                        return ScalarArg(self._parse_memory_format(value))
                    # Layout strings
                    if value in ("torch.strided", "torch.sparse_coo"):
                        return ScalarArg(self._parse_layout(value))
                    # Dtype strings
                    if value.startswith("torch."):
                        return DtypeArg(self._parse_dtype(value.replace("torch.", "")))
                    # Complex number literals (e.g., "1j", "0.5j", "-1j")
                    if value.endswith("j"):
                        try:
                            return ScalarArg(complex(value))
                        except ValueError:
                            pass
                # Fall through to return as scalar
                return ScalarArg(value)

            return arg

        if isinstance(arg, (int, float, bool)):
            return ScalarArg(arg)

        if isinstance(arg, str):
            if arg in self._tensor_id_to_slot:
                return TensorSlot(self._tensor_id_to_slot[arg])
            return ScalarArg(arg)

        if isinstance(arg, (list, tuple)):
            compiled_items = tuple(self._compile_arg(item, tensors) for item in arg)
            return ListArg(compiled_items)

        return arg

    def _parse_dtype(self, dtype_str: str) -> torch.dtype:
        """Parse dtype string to torch.dtype with Prism remap.

        Delegates to neurobrix.pytorch.core.dtype.config.parse_dtype (single source of truth).
        Handles "torch." prefix and bf16↔fp16 remap automatically.
        """
        return _cfg_parse_dtype(dtype_str, compute_dtype=self.dtype)

    def _parse_memory_format(self, fmt_str: Optional[str]) -> Any:
        """Parse memory format string to torch memory format."""
        if fmt_str is None:
            return torch.contiguous_format
        fmt_map = {
            "torch.contiguous_format": torch.contiguous_format,
            "torch.channels_last": torch.channels_last,
            "torch.channels_last_3d": torch.channels_last_3d,
            "torch.preserve_format": torch.preserve_format,
        }
        return fmt_map.get(fmt_str, torch.contiguous_format)

    def _parse_layout(self, layout_str: Optional[str]) -> Any:
        """Parse layout string to torch layout."""
        if layout_str is None:
            return torch.strided
        layout_map = {
            "torch.strided": torch.strided,
            "torch.sparse_coo": torch.sparse_coo,
        }
        return layout_map.get(layout_str, torch.strided)

    # ========================================================================
    # RUNTIME METHODS
    # ========================================================================

    def bind_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """Bind weight tensors to arena slots, including constant tensors."""
        assert self._arena is not None, "compile() must be called before bind_weights()"
        # The same map bound again over slots that still hold what its last bind placed (a decode step binds the same
        # map every token): nothing to place. A slot any other writer changed binds the whole map again.
        placed = self._weights_placed
        if placed is not None and placed[0] is weights:
            mem = self._arena._memory
            if all(mem[s] is t for s, t in placed[1]):
                return
        # A fresh weight bind invalidates every cached seq-dependent-constant
        # original: they are references into the PREVIOUS bind's tensors.
        # On streaming placements (weights reload per request) the old
        # storage is gone - re-narrowing from a stale original reads freed
        # memory (triton) or hoards dead storages (torch refcount).
        self._seq_constant_originals.clear()
        for tensor_id, tensor in weights.items():
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is not None:
                # Pre-transpose weights that had their aten::t ops eliminated.
                # Use .t() view (no copy) - BLAS handles transposed strides natively.
                if tensor_id in self._pretranspose_weights and tensor.ndim == 2:
                    tensor = tensor.with_pretransposed(True) if hasattr(tensor, "with_pretransposed") else tensor.t()
                self._arena[slot] = tensor

        # Pre-populate constant weight slots NOT provided by the weight
        # loader. These are build-time orphan constants (e.g. the Python
        # scalar `cnt` from a `mask[slice] = cnt` loop captured as
        # `param::constant_T_*` with no constant_data, or KV-cache init
        # tensors with shape [0]). Without this, their arena slot stays
        # None and the consuming op (e.g. aten::fill) receives None →
        # crash. Mirrors the working sequential path in
        # tensor_resolver.py step 4 (`torch.empty(shape)` with a 0-dim
        # default). Only constant_*/shape-[0]/missing-norm slots are
        # touched - regular weight slots left unprovided by zero3
        # block-by-block streaming are intentionally NOT allocated.
        # A container weight an op reads and the weights do not hold is refused here, by
        # name, before any op runs - never left None for its first reader, and never filled
        # in by the defaults below (R30 mirror of TritonSequence.bind_weights, which has no
        # such defaults; Allegro, 2026-10-04). Checked BEFORE the defaults: a `.norm.` weight
        # the container lacks would otherwise run as ones here and be refused under --triton.
        tensors_meta = self.dag.get("tensors", {})
        from neurobrix.nbx.weight_presence import (
            loader_weight_consumers, refuse_unbound_weights)
        if self._loader_consumers is None:
            self._loader_consumers = loader_weight_consumers(self.dag)
        unbound = [(tid, uid) for tid, uid in self._loader_consumers.items()
                   if tid in self._tensor_id_to_slot
                   and self._arena[self._tensor_id_to_slot[tid]] is None]
        refuse_unbound_weights(self.dag.get("component_name") or "?", unbound, tensors_meta)

        for tensor_id in self._weight_tensor_ids:
            slot = self._tensor_id_to_slot[tensor_id]
            if self._arena[slot] is not None:
                continue
            meta = tensors_meta.get(tensor_id, {})
            # 0-dim scalar default (matches the build shape `[]` for
            # orphan scalars and tensor_resolver.py). A 1-dim `[0]`
            # default produced an ndim-1 tensor that broke aten::fill,
            # which requires a 0-dim value.
            shape = meta.get("shape", [])
            dtype_str = meta.get("dtype", "float32")
            t_dtype = _DTYPE_MAP.get(dtype_str, torch.float32)
            if shape == [0] or "constant_" in tensor_id:
                self._arena[slot] = torch.empty(shape, dtype=t_dtype, device=self.device)
            elif not meta.get("weight_key") and ".norm." in tensor_id:
                resolved_shape = [s if isinstance(s, int) else s.get("trace_value", 1)
                                  for s in shape] if isinstance(shape, list) else shape
                if tensor_id.endswith(".weight"):
                    self._arena[slot] = torch.ones(resolved_shape, dtype=t_dtype, device=self.device)
                elif tensor_id.endswith(".bias"):
                    self._arena[slot] = torch.zeros(resolved_shape, dtype=t_dtype, device=self.device)

        # const_fold partition (optim Phase 2): compute the frontier
        # constants once with this bind's weights - fills the
        # folded_const weight slots left None above.
        self._execute_const_fold(weights)
        # what this bind placed, the seq-dependent constants aside (each run narrows them from their originals)
        narrowed = {c[0] for c in self._seq_dependent_constants}
        self._weights_placed = (weights, tuple(
            (slot, self._arena[slot]) for slot in (self._tensor_id_to_slot.get(tid) for tid in weights)
            if slot is not None and slot not in narrowed))

    def rebind_partial(self, partial_map: Dict[str, torch.Tensor]) -> List[int]:
        """Replace a subset of weights in the arena without touching the rest.

        Zero3 block-wise pipelining calls this to swap a block's weights
        between CPU (pinned, inert) and GPU (hot, used by compute) during
        a single component run. Unlike bind_weights(), this method is
        designed for the hot path - it only touches the arena slots for
        the provided tensor_ids and returns the list of modified slot
        indices so the caller can pass them to
        recompute_op_devices_for_slots() without rescanning the full op
        list.

        The same _pretranspose_weights contract as bind_weights() applies:
        2-D weights whose aten::t op was eliminated at compile time get a
        .t() view here too - otherwise a rebind to the transposed GPU
        tensor would break matmul shapes on the second block onwards.

        Args:
            partial_map: tensor_id → tensor. Tensor IDs not in
                self._tensor_id_to_slot are silently skipped (e.g. the
                caller may supply the full block weight list even when
                some names weren't in the graph).

        Returns:
            List of slot indices that were modified. Order is insertion
            order of partial_map but with unresolved tensor_ids skipped.
        """
        assert self._arena is not None, "compile() must be called before rebind_partial()"
        modified: List[int] = []
        for tensor_id, tensor in partial_map.items():
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is None:
                continue
            if tensor_id in self._pretranspose_weights and tensor.ndim == 2:
                tensor = tensor.with_pretransposed(True) if hasattr(tensor, "with_pretransposed") else tensor.t()
            self._arena[slot] = tensor
            modified.append(slot)
        return modified

    def compute_op_devices(self) -> None:
        """
        Derive per-op device from weight tensor placement in the arena.

        Called AFTER bind_weights() to inspect actual tensor devices.
        For FGP components, weights span multiple GPUs - this method sets
        each op's device based on its weight inputs, enabling cross-device
        activation transfer at block boundaries.

        OPTIMIZATION: Pre-computes needs_transfer flag per op. Only ops at
        GPU boundaries (where input device != op device) need the expensive
        device alignment path. For Qwen3-30B (115K ops, 4 GPUs), this reduces
        device checks from 115K to ~100 per decode step.

        Single-device components: all weights on same device → _is_multi_device=False → zero overhead.
        """
        assert self._arena is not None, "compile() must be called before compute_op_devices()"
        arena = self._arena
        devices_seen = set()

        # Phase 1: Assign device to weighted ops from weight placement.
        # Scan ALL weight slots (NOT just the first): an op can consume weights
        # on DIFFERENT devices under weight_sharding - e.g. a Linear whose weight
        # matrix is on cuda:3 (round-robin shard) while its bias landed on cuda:2.
        # Stopping at the first slot recorded only one device and could pick the
        # small bias, so the op's device and the multi-device detection were
        # wrong → the cross-device activation transfer never fired and the op
        # crashed (addmm: mat2 on cuda:3 vs input on cuda:2). The op must run on
        # its LARGEST weight's device (the compute-dominant matrix, not the bias)
        # and every weight device must be seen so _is_multi_device is correct.
        for op in self._ops:
            if not op.weight_input_slots:
                continue
            best_dev = None
            best_numel = -1
            for ws in op.weight_input_slots:
                tensor = arena[ws]
                if tensor is not None and hasattr(tensor, 'device'):
                    devices_seen.add(str(tensor.device))
                    _numel = tensor.numel() if hasattr(tensor, 'numel') else 0
                    if _numel > best_numel:
                        best_numel = _numel
                        best_dev = tensor.device
            if best_dev is not None:
                op.device = best_dev

        # Multi-device if weights span >1 device, OR if any weight is on a
        # different device than the executor (e.g., weights on CPU, compute on CUDA)
        if self.device is not None:
            devices_seen.add(str(self.device))
        self._is_multi_device = len(devices_seen) > 1

        if not self._is_multi_device:
            return

        # Phase 2: Propagate device through the graph and mark boundary ops.
        # Build slot→device map: track which device each output slot lives on.
        # An op needs_transfer only when its inputs come from a different device.
        slot_device: dict = {}  # slot_idx → torch.device

        # Seed slot_device from all pre-bound weight/buffer/constant tensors in arena
        # so ops consuming an unsharded graph constant on another card get needs_transfer=True
        # rather than pulling the layer back to the primary card.
        for ws in range(self._num_weights):
            tensor = arena[ws]
            if tensor is not None and hasattr(tensor, 'device'):
                slot_device[ws] = tensor.device

        # Also seed from input tensors (bound later, but we know input slots)
        # Input slots will be set at runtime - skip for now, handle in phase 3

        # Phase 3: Forward pass - propagate device and detect boundaries
        for op in self._ops:
            # Determine this op's target device
            target = op.device  # From weights (phase 1)

            if target is None:
                # Weightless op: inherits device from its input data
                # Check weight_input_slots first, then scan all input slots
                # from the args resolver is impractical, so use slot_device
                # from predecessor ops via output_slots
                continue  # No device = no transfer needed

            # Check if any input slot comes from a different device
            # We only need to check weight_input_slots predecessors
            # The actual boundary detection happens for ops WITH weights
            # whose predecessors produced output on a different GPU
            for ws in op.weight_input_slots:
                if ws in slot_device and slot_device[ws] != target:
                    op.needs_transfer = True
                    break

            # Record this op's output device for downstream ops
            for s in op.output_slots:
                slot_device[s] = target

        # Phase 4: Comprehensive cross-device detection using all_input_slots.
        # Track which device each slot's tensor lives on, then mark ANY op
        # (weighted or weightless) that has inputs from multiple devices.
        # This catches residual connections that cross device boundaries.
        #
        # Runtime-bound INPUT slots (flow globals: timestep, hidden_states,
        # encoder_hidden_states…) occupy the contiguous slot range
        # [num_weights, num_weights + num_inputs). Their device is unknowable
        # at compile time - the flow creates them wherever the previous
        # component ran - so any op consuming one must take the slow path
        # (per-op device alignment) in a multi-device sequence. Without this,
        # a prologue op whose op.device came from a shard placed off the
        # primary device (pipeline_parallel non-block fill) fast-paths a
        # cross-device compute and crashes (Wan2.2 dual-denoiser 14B expert:
        # cond_embed.timesteps_proj mul(timestep@cuda:0, freq@cuda:3) - the
        # DETTE D1 op-input co-location gap, first real trigger 2026-07-03).
        # Single-device sequences never reach Phase 4; same-device .to() in
        # the slow path is the identity, so already-closed multi-GPU models
        # are numerically untouched.
        input_slot_lo = self._num_weights
        input_slot_hi = self._num_weights + self._num_inputs
        current_activation_device = None
        for op in self._ops:
            if op.device is not None:
                if current_activation_device is None:
                    op.needs_transfer = True
                elif op.device != current_activation_device:
                    op.needs_transfer = True
                current_activation_device = op.device
            else:
                # Weightless op: inherit current activation device
                op.device = current_activation_device

            # Check ALL input slots for cross-device inputs (catches residuals
            # and runtime-bound flow globals)
            if op.all_input_slots:
                for s in op.all_input_slots:
                    if input_slot_lo <= s < input_slot_hi:
                        op.needs_transfer = True
                        break
                    if current_activation_device is not None:
                        src_dev = slot_device.get(s)
                        if src_dev is not None and src_dev != current_activation_device:
                            op.needs_transfer = True
                            break

            # Record output device for downstream ops.
            # Tensor-creation ops (arange, scalar_tensor) may run before any
            # weighted op sets current_activation_device. Default to self.device
            # so downstream cross-device detection catches mismatches.
            out_dev = op.device or current_activation_device or self.device
            if out_dev is not None:
                for s in op.output_slots:
                    slot_device[s] = out_dev

    def recompute_op_devices_for_slots(self, modified_slots: List[int]) -> None:
        """Patch per-op device flags after a partial arena rebind.

        Called by zero3 block-wise pipelining: after rebind_partial()
        swaps a block's weights between CPU and GPU, the ops that read
        those weight slots need their op.device and op.needs_transfer
        flags re-derived from the new arena contents. The global
        activation-device graph built by compute_op_devices() stays
        valid (graph topology is immutable), so we only revisit the ops
        whose weight inputs intersect modified_slots.

        Contract - matches the semantics of Phase 1 + the zero3 slow
        path rule (CUDA always wins over CPU, so needs_transfer is True
        iff op.device differs from self.device). The priming flip
        (mark_cpu_weighted_ops_for_transfer) is the other writer and sets
        op.device = the EXECUTION device with needs_transfer True for a
        host-weighted op; this function re-derives only the ops of the
        slots a block swap touched:

            op.device        = device of first weight tensor currently in arena
            op.needs_transfer = (op.device != self.device)

        For weightless ops we skip - they inherit their activation
        device from the surrounding graph, which is unchanged.

        Args:
            modified_slots: output of rebind_partial(). Empty list is
                valid (no-op). Duplicates are tolerated.
        """
        assert self._arena is not None, "compile() must be called before recompute_op_devices_for_slots()"
        if not modified_slots:
            return
        arena = self._arena
        touched = set(modified_slots)
        exec_dev = self.device
        for op in self._ops:
            if not op.weight_input_slots:
                continue
            if not any(ws in touched for ws in op.weight_input_slots):
                continue
            # Re-derive op.device from the first non-None weight tensor.
            new_dev = None
            for ws in op.weight_input_slots:
                tensor = arena[ws]
                if tensor is not None and hasattr(tensor, 'device'):
                    new_dev = tensor.device
                    break
            if new_dev is not None:
                op.device = new_dev
                op.needs_transfer = (exec_dev is not None and new_dev != exec_dev)

    def mark_cpu_weighted_ops_for_transfer(self, exec_device: torch.device) -> int:
        """Zero3 correctness: flag every CPU-weighted op to go slow-path.

        compute_op_devices() sets op.needs_transfer=True only for the
        FIRST weighted op in Phase 4's device-transition scan. For
        zero3 that's wrong: every CPU-weighted op needs the slow path
        because its weight is on CPU while activations are on GPU. The
        slow path in _run_inner_multi_device moves args to op.device
        per-op, so op.device is the EXECUTION device and the host weight
        travels as a per-op scratch copy - VRAM stays bounded to one op's
        working set at a time. Same as the Triton mirror
        (`op.device_idx = exec_device_idx`).

        op.device used to be the weight's own device (CPU), leaving the
        slow path to find the compute device among the op's OTHER tensor
        arguments. An op whose only tensor is the weight has none: SANA-
        Video's `unsqueeze(param::scale_shift)` ran on the host and its
        view met the time embedding on the card at `aten.add::352`
        ("cuda:0 and cpu", lazy_sequential+zero3 on a 32 GB V100,
        2026-09-27).

        Idempotent. Returns the number of ops whose flag was flipped,
        for diagnostic logging at install time.
        """
        assert self._arena is not None, (
            "compile() must be called before mark_cpu_weighted_ops_for_transfer()")
        flipped = 0
        for op in self._ops:
            if not op.weight_input_slots:
                continue
            for ws in op.weight_input_slots:
                t = self._arena[ws]
                if t is not None and hasattr(t, 'device') and t.device.type == "cpu":
                    op.device = exec_device
                    op.needs_transfer = True
                    flipped += 1
                    break
        return flipped

    def materialize_slots_depending_on(self, weight_slot_ids) -> int:
        """Materialize every intermediate slot whose tensor aliases one of
        the given weight slots, so evicting those weights is safe.

        Mirror of TritonSequence.materialize_slots_depending_on.

        Under zero3 pipelining, a block's weights may be referenced by
        arena intermediates through torch's view semantics (shared storage
        via `_base`). Dropping the weight tensor while dependents still
        reference its storage would leave stale pointers. Calling this
        primitive before the evict breaks the alias by copying each
        dependent intermediate into fresh storage via `.contiguous()`,
        then replacing the slot.

        Intended to be called rarely - under a correctly-fused MoE graph
        (see moe_fusion.py Pass 2 output-sweep), dead views never land in
        the arena so this typically returns 0 on zero3.

        Args:
            weight_slot_ids: iterable of slot indices whose tensors are
                about to be freed.

        Returns:
            Count of slots that were materialized.
        """
        assert self._arena is not None, (
            "compile() must be called before materialize_slots_depending_on()")
        weight_slots = set(weight_slot_ids)
        if not weight_slots:
            return 0
        arena = self._arena

        # Collect the storage identities of weights being evicted. Views
        # in PyTorch share a `Storage` object with their base - the storage
        # address is the canonical identity.
        forbidden_storage_ids = set()
        for ws in weight_slots:
            t = arena[ws]
            if t is None or not hasattr(t, 'untyped_storage'):
                continue
            try:
                forbidden_storage_ids.add(
                    t.untyped_storage().data_ptr())
            except Exception:
                continue

        if not forbidden_storage_ids:
            return 0

        materialized = 0
        for slot_idx in range(len(arena)):
            if slot_idx in weight_slots:
                continue
            t = arena[slot_idx]
            if t is None or not hasattr(t, 'untyped_storage'):
                continue
            try:
                storage_ptr = t.untyped_storage().data_ptr()
            except Exception:
                continue
            if storage_ptr not in forbidden_storage_ids:
                continue
            # Materialize: fresh storage, break the alias.
            try:
                arena[slot_idx] = t.contiguous().clone()
            except Exception:
                arena[slot_idx] = None
            materialized += 1
        return materialized

    def override_weightless_op_devices(self, device: torch.device) -> None:
        """Force op.device = device for every op without weight inputs.

        compute_op_devices() derives each op's device from its weight
        inputs, and weightless ops (arange, scalar_tensor, full, casts
        on activation-only tensors) inherit device from the preceding
        weighted op. For zero3 that inheritance is WRONG: the weighted
        op is on CPU (weights CPU-offloaded) while the actual compute
        must happen on the GPU execution device. Tensor-creation ops
        then allocate on CPU (via kwargs['device'] = op.device patched
        in _run_inner_multi_device) and downstream SDPA crashes with
        "attn_bias on cpu".

        Zero3Strategy calls this once per component, right after
        compute_op_devices has run, to override the inherited device
        for every weightless op. Weighted ops stay untouched - their
        op.device still reflects weight placement and the normal rebind
        flow (rebind_partial + recompute_op_devices_for_slots) keeps
        them in sync as blocks swap in and out.
        """
        assert self._arena is not None, (
            "compile() must be called before override_weightless_op_devices()")
        for op in self._ops:
            if not op.weight_input_slots:
                op.device = device
                op.needs_transfer = False

    def get_op_blocks(self) -> Dict[int, Dict[str, Any]]:
        """Group the compiled op list by transformer block for pipelining.

        Each block is identified by an integer index extracted from the
        weight tensor names via BLOCK_RE (e.g. "blocks.3.attn.wq" → 3).
        Weights that don't match the regex (embeddings, final norm,
        lm_head) go into block -1 - these are "non-block" weights that
        zero3 keeps GPU-resident for the whole component run.

        Ops without weight_input_slots inherit the block assignment of
        their predecessor in topological order. This keeps weightless
        ops (add/norm/activation) in the same boundary group as the
        weighted op they feed, so rebinding happens at the right moment.

        The result is cached on self._op_blocks_cache - safe because the
        compiled op list and slot↔tensor_id mapping are immutable after
        compile().

        Returns:
            Dict[int, Dict[str, Any]]:
                block_idx → {
                    'first_op': int,          # first op_idx in block (inclusive)
                    'last_op':  int,          # last op_idx in block (inclusive)
                    'weight_tensor_ids': List[str],  # tensor_ids in this block
                }
        """
        if self._op_blocks_cache is not None:
            return self._op_blocks_cache

        blocks: Dict[int, Dict[str, Any]] = {}
        last_assigned: int = -1
        for op_idx, op in enumerate(self._ops):
            block_idx: Optional[int] = None
            op_weight_tids: List[str] = []
            for ws in op.weight_input_slots:
                tid = self._slot_to_tensor_id.get(ws)
                if not tid:
                    continue
                op_weight_tids.append(tid)
                if block_idx is None:
                    # Strip "param::"/"buffer::" prefix before regex match.
                    if tid.startswith("param::"):
                        name = tid[7:]
                    elif tid.startswith("buffer::"):
                        name = tid[8:]
                    else:
                        name = tid
                    m = BLOCK_RE.search(name)
                    block_idx = int(m.group(1)) if m else -1

            if block_idx is None:
                # Weightless op - inherit predecessor's block.
                block_idx = last_assigned

            last_assigned = block_idx
            entry = blocks.get(block_idx)
            if entry is None:
                entry = {
                    'first_op': op_idx,
                    'last_op': op_idx,
                    'weight_tensor_ids': [],
                }
                blocks[block_idx] = entry
            else:
                entry['last_op'] = op_idx
            if op_weight_tids:
                entry['weight_tensor_ids'].extend(op_weight_tids)

        # Dedupe weight_tensor_ids per block (preserve first-seen order).
        for entry in blocks.values():
            seen: Dict[str, None] = {}
            for tid in entry['weight_tensor_ids']:
                seen.setdefault(tid, None)
            entry['weight_tensor_ids'] = list(seen.keys())

        self._op_blocks_cache = blocks
        return blocks

    def bind_inputs(self, inputs: Dict[str, torch.Tensor]) -> None:
        """Bind input tensors to arena slots."""
        assert self._arena is not None, "compile() must be called before bind_inputs()"
        for tensor_id, tensor in inputs.items():
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is not None:
                self._arena[slot] = tensor

    def bind_tensor(self, tensor_id: str, tensor: torch.Tensor) -> None:
        """Bind a single tensor by ID."""
        assert self._arena is not None, "compile() must be called before bind_tensor()"
        slot = self._tensor_id_to_slot.get(tensor_id)
        if slot is not None:
            self._arena[slot] = tensor

    def defer_inputs(self, providers) -> None:
        """Bind each input of `providers` ({tensor id: () -> tensor}) only right before the FIRST op that reads it, for
        the next run alone. A temporal stream's carried states, parked on the host between two chunks, come back to the
        device one at a time at their reader instead of all at the chunk's start (`core/module/temporal_stream_runner`
        ParkedTensor; mochi-1-preview's VAE carried ~5 GB of them through every chunk, 2026-10-27). An input no op reads,
        or one this graph does not hold, is refused by name."""
        at = {}
        for tid, provide in providers.items():
            slot = self._tensor_id_to_slot.get(tid)
            if slot is None:
                raise KeyError(f"ZERO FALLBACK: defer_inputs: {tid!r} is not a tensor of this graph")
            first = next((i for i, op in enumerate(self._ops) if slot in (op.all_input_slots or ())), None)
            if first is None:
                raise KeyError(f"ZERO FALLBACK: defer_inputs: no op reads {tid!r}")
            at.setdefault(first, []).append((tid, provide))
        self._deferred_at = at

    def _bind_deferred(self, op_idx: int) -> None:
        for tid, provide in self._deferred_at.pop(op_idx, ()):
            self.bind_tensor(tid, provide())

    def bind_symbols(self, resolver) -> None:
        """
        Bind the symbolic shape resolver for runtime symbol resolution.

        This must be called AFTER bind_inputs() but BEFORE run() when
        the graph uses symbolic dimensions (V3+ format).

        The resolver should have been populated via bind_from_inputs()
        with actual input tensor shapes.

        Args:
            resolver: SymbolicShapeResolver with bound _runtime_values
        """
        self._shape_resolver = resolver

    def run(
        self,
        debug: bool = False,
        pre_op_callback: Optional[Callable[[int, "CompiledOp"], None]] = None,
        decode_step: bool = False,
    ) -> None:
        """
        Execute the compiled sequence.

        THIS IS THE HOT LOOP - ZERO OVERHEAD:
        - No isinstance() checks
        - No dict lookups
        - No string operations
        - Just: resolve args, call func, store result

        Args:
            debug: If True, enable verbose error handling (slower)
            pre_op_callback: Optional (op_idx, op) -> None hook fired
                before each op dispatch. Used by zero3 pipelining to
                rebind/evict block weights at block boundaries. Default
                None → no overhead. Only honored by the multi-device
                path; single-device runs ignore it (zero3 is always
                multi-device-classified because weights on CPU differ
                from the CUDA executor device).
            decode_step: the run is one decode step of an autoregressive
                flow: its device command graph replays it where it can
                (command_graph.DecodeCommandGraph), the eager loop runs it
                otherwise.
        """
        arena = self._arena

        # Use inference_mode to disable autograd and reduce memory usage
        with torch.inference_mode():
            import os as _os_dp
            if _os_dp.environ.get("NBX_DUMP_TIDS"):
                # NBX_DUMP_TIDS_PASS: per-run pass counter for the per-op dump
                # (pass 0 = the first run of this sequence; a decode step k
                # of an autoregressive flow is pass k).
                global _DUMP_STATE_NATIVE
                _st = _DUMP_STATE_NATIVE.setdefault(id(self),
                    {"seen": set(), "records": [],
                     "slot_to_tid": {s_: t_ for t_, s_ in self._tensor_id_to_slot.items()}})
                _st["pass"] = _st.get("pass", -1) + 1
            # Precision calibration: the component's census, None outside a
            # calibration - one lookup per run, nothing per op.
            from neurobrix.core.dtype import calibration as _cal
            census = _cal.active_census(self.dag.get("component_name"))
            # The invariant state (state engine step 4): a run whose invariant inputs are bit-identical to the kept
            # ones skips their ops; any other run evaluates them and keeps the frontier. A calibration observes every
            # op, so it evaluates.
            inv = getattr(self, "_invariant", None)
            if inv is not None and census is not None:
                inv.release()
                inv = None
            skip = self._inv_skip if inv is not None and inv.begin(arena) else None
            try:
                if not (decode_step and self._decode_command_graph().step(arena, pre_op_callback, census, inv)):
                    self._run_inner(arena, debug, pre_op_callback, census, skip)
            except BaseException:
                if inv is not None:
                    inv.release()
                raise
            finally:
                self._deferred_at = None    # a parked input not bound by this run is never bound by the next
            if inv is not None and skip is None:
                inv.end(arena)
            if census is not None:
                census.pass_done()

    def _dump_planned_ops(self) -> None:
        """Write the ops this sequence will ACTUALLY run to `NBX_DUMP_PLANNED_OPS`.

        The observability gate needs to tell two things apart, and the container
        cannot: an op a pre-execution pass legitimately removed, and a site
        something replaced without preserving its observability. Both look the
        same when the only reference is `graph.json`'s built `execution_order`
        - and this repository already knows that graph.json is not the executed
        order - so the 233 gaps found across PixArt and Kokoro are today an
        upper bound containing an unknown number of honest removals.

        This is the missing reference: the op list AFTER the passes have run. A
        gap against THIS list is a blinded site and nothing else.

        Diagnostic, default off, appended as JSONL so several components and
        several sequences merge naturally into one file.
        """
        dump = os.environ.get("NBX_DUMP_PLANNED_OPS")
        if not dump:
            return
        try:
            import json as _json_p
            comp = self.dag.get("component_name", "?")
            with open(dump, "a", encoding="utf-8") as f:
                for op in self._ops:
                    _json_p.dump({"component": comp,
                                  "op_uid": getattr(op, "op_uid", None),
                                  "op_type": getattr(op, "op_type", None)}, f)
                    f.write("\n")
        except Exception as exc:                # a diagnostic never breaks a run
            _log.debug(f"[planned-ops] not dumped ({type(exc).__name__}: {exc})")

    def _maybe_dump_tid_native(self, op, out_slot: int, tensor) -> None:
        """TEMP diagnostic: mirror of TritonSequence._maybe_dump_tid.
        Gated by NBX_DUMP_TIDS=/path and NBX_DUMP_TIDS_FILTER=sub1,sub2.
        Uses module-level state (CompiledSequence has __slots__).
        """
        import os as _os_d
        import json as _json_d
        global _DUMP_STATE_NATIVE
        try:
            _DUMP_STATE_NATIVE
        except NameError:
            return
        dump_path = _os_d.environ.get("NBX_DUMP_TIDS")
        if not dump_path:
            return
        state = _DUMP_STATE_NATIVE.setdefault(id(self),
            {"seen": set(), "records": [],
             "slot_to_tid": {s: t for t, s in self._tensor_id_to_slot.items()}})
        tid = state["slot_to_tid"].get(out_slot, f"slot::{out_slot}")
        filters = [f for f in _os_d.environ.get(
            "NBX_DUMP_TIDS_FILTER", "").split(",") if f]
        # Match filter against tid OR op_uid (op_uid lets us select by op,
        # e.g. all custom.rms_norm outputs across the network).
        if filters and not any(f in tid or f in op.op_uid for f in filters):
            return
        # NBX_DUMP_TIDS_PASS=<k>: dump ONLY during pass k of this sequence
        # (every op once in that pass) - the per-step differential for a
        # decode divergence located at step k. Without it: first pass only.
        _pass_sel = _os_d.environ.get("NBX_DUMP_TIDS_PASS")
        if _pass_sel not in (None, "all") and state.get("pass", 0) != int(_pass_sel):
            return
        # Dedup by op_uid, NOT tid: CompiledSequence reuses arena slots, so many
        # distinct ops share one slot → one tid. Keying by tid silently dropped
        # every reused-slot op (the whole patch-embed/modulation/RoPE chain),
        # making cross-engine diffs blind. op_uid is unique per op.
        _key = (state.get("pass", 0), op.op_uid) if _pass_sel is not None else op.op_uid
        if _key in state["seen"]:
            return
        state["seen"].add(_key)
        try:
            if not isinstance(tensor, torch.Tensor):
                # THE RULE: a brick that replaces a call site preserves that
                # site's observability. Anything standing in for an op - a
                # fusion proxy, an interceptor's sentinel - reports what the op
                # would have reported, and the recorder takes it. Without this
                # the type guard below silently drops a REPLACED site exactly
                # as it drops a legitimately tuple-returning one, and the two
                # are indistinguishable from the outside.
                summary = getattr(tensor, "nbx_observable_summary", None)
                if callable(summary):
                    try:
                        rec = dict(summary())
                    except Exception as _exc:
                        # A swallowed failure here would leave the site silent
                        # again, which is the exact defect this branch exists to
                        # end. Say it, then leave the record absent honestly.
                        _log.debug(f"[observability] {op.op_uid}: the replacement could "
                                   f"not report itself ({type(_exc).__name__}: {_exc})")
                        return
                    rec.update({"component": self.dag.get("component_name", "?"),
                                "pass": state.get("pass", 0), "tid": tid, "op_uid": op.op_uid,
                                "op_type": op.op_type})
                    state["records"].append(rec)
                    # The append above is in-memory only; the JSONL write is
                    # what any reader consumes. Recording into a list nothing
                    # flushes is the same silence in a smaller room.
                    with open(dump_path, "a", encoding="utf-8") as f:
                        _json_d.dump({"engine": "compiled", "record": rec}, f)
                        f.write("\n")
                return
            # Complex tensors: read via the real view ([...,2] re/im) so head
            # casting to float succeeds and the l2 covers BOTH components. Mirrors
            # the triton dump convention so engine-vs-engine complex diffs align;
            # without this, `flat[:10].float()` throws on complex and the whole
            # record is silently skipped (compiled was missing every complex
            # transformer op - RoPE q/k - making cross-engine RoPE diffs blind).
            src = torch.view_as_real(tensor) if tensor.is_complex() else tensor
            # Memory-safe: avoid `tensor.detach().float()` which
            # would materialize a 2× fp32 copy of large bf16/fp16
            # tensors (would OOM on 16g for [1,128,4096,4096]
            # = 4 GiB bf16 → 8 GiB fp32). Sample head in-place,
            # compute L2 norm with fp32 accumulator without
            # casting the full tensor.
            flat = src.detach().reshape(-1)
            head = flat[:10].float().cpu().tolist()
            # Last-position window (D-TSEQ-ORPHEUS-STEP110, 2026-09-03): the
            # first ten elements of the LAST index along the sequence axis
            # - axis 1 (batch 0) for rank >= 3, axis 0 for rank 2, absent
            # below rank 2. A position-local divergence (the last logits
            # row at context 128) is invisible to head10, which samples
            # position 0. Same field in the sequential and triton dumpers.
            last = None
            if src.dim() >= 3:
                last = src[0, -1].detach().reshape(-1)[:10].float().cpu().tolist()
            elif src.dim() == 2:
                last = src[-1].detach().reshape(-1)[:10].float().cpu().tolist()
            try:
                norm = float(torch.linalg.vector_norm(
                    flat, dtype=torch.float32).item())
            except Exception:
                # Fallback for older torch / unsupported dtype.
                norm = float(flat[:1024].float().norm().item())
            _bn = None
            if src.dim() >= 2 and src.shape[0] in (2, 3):
                try:
                    _bn = [float(torch.linalg.vector_norm(
                        src[bi].detach().reshape(-1), dtype=torch.float32).item())
                        for bi in range(src.shape[0])]
                except Exception:
                    _bn = None
            new_record = {
                "component": self.dag.get("component_name", "?"), "pass": state.get("pass", 0),
                "tid": tid, "op_uid": op.op_uid, "op_type": op.op_type,
                "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "head10": head, "last_pos10": last, "l2_norm": norm,
                "batch_norms": _bn,
            }
            state["records"].append(new_record)
            # JSONL append-mode write - O(1) IO per call vs the
            # earlier O(N²) read-then-append. Each record is one JSON
            # line. Bit-diff readers must use the `.jsonl` extension
            # to consume line-by-line. Cross-instance merge happens
            # naturally because every CompiledSequence appends to the
            # same file.
            with open(dump_path, "a", encoding="utf-8") as f:
                _json_d.dump({"engine": "compiled",
                              "record": new_record}, f)
                f.write("\n")
        except Exception as e:
            _log.debug(f"[NBX_DUMP_TIDS compiled] failed on {tid}: {e}")

    def _store_result(self, arena, op: "CompiledOp", op_idx: int, result, args, nan_guard: bool = False,
                      nan_guard_verbose: bool = False, nan_guard_triggers=None, dump_tids: bool = False):
        """An op's result into its output slots (a one-slot op's 1-tuple unwrapped, a multi-output op's missing items
        None), under the run's NaN guard and tid dump when they are on; the result as stored is returned."""
        slots = op.output_slots
        if len(slots) == 1:
            # ================================================================
            # NaN-GUARD for single tensor output (handled above)
            # ================================================================
            # A multi-output op (split / chunk / unbind) can return a
            # 1-element tuple when a data-dependent split yields a single
            # chunk at the runtime resolution (e.g. HunyuanVAE
            # chunk_nearest_interpolate -> n_chunks == 1 -> torch.chunk
            # returns `(x,)`). The build recorded one output slot, so the
            # tuple must be unwrapped to the tensor - single-tensor ops never
            # return a tuple/list, so this is unambiguous. Reassign `result`
            # so the downstream NaN/range trace sees the real tensor.
            if isinstance(result, (tuple, list)):
                result = result[0] if len(result) >= 1 else None
            arena[slots[0]] = result
            # === TEMP TID DUMP: compare native vs triton per-op output ===
            if dump_tids:
                self._maybe_dump_tid_native(op, slots[0], result)
            # ==============================================================
        elif len(slots) > 1:
            # ================================================================
            # NaN-GUARD for TUPLE outputs (split, chunk, attention, etc.)
            # Dynamic output: result may have fewer elements than slots
            # (e.g., MoE unbind with variable expert activation counts)
            # ================================================================
            result_len = len(result) if isinstance(result, (tuple, list)) else 0
            for i, s in enumerate(slots):
                if i >= result_len:
                    arena[s] = None  # Dynamic: fewer outputs than build-time
                    continue
                item = result[i]
                if nan_guard and isinstance(item, torch.Tensor) and item.is_floating_point():
                    if torch.isnan(item).any().item():
                        nan_count = torch.isnan(item).sum().item()

                        # Check if this op CREATED the NaN
                        inputs_had_nan = any(
                            isinstance(a, torch.Tensor) and a.is_floating_point() and torch.isnan(a).any().item()
                            for a in args
                        )
                        is_creator = not inputs_had_nan

                        # Replace NaN
                        item = torch.nan_to_num(item, nan=0.0)

                        if nan_guard_verbose:
                            marker = "★ CREATOR" if is_creator else "propagator"
                            _log.debug(f"[NaN-GUARD TUPLE] Op {op_idx}/{len(self._ops)}: {op.op_type} output[{i}] [{marker}]")
                            _log.debug(f"  UID: {op.op_uid}")
                            _log.debug(f"  Output[{i}]: shape={list(item.shape)}, dtype={item.dtype}, NaN={nan_count}")
                            # Show input info
                            for j, a in enumerate(args):
                                if isinstance(a, torch.Tensor) and a.is_floating_point():
                                    _log.debug(f"  Input[{j}]: shape={list(a.shape)}, "
                                               f"range=[{a.min().item():.4g}, {a.max().item():.4g}], "
                                               f"nan={torch.isnan(a).any().item()}, inf={torch.isinf(a).any().item()}")

                        if nan_guard_triggers is not None:
                            nan_guard_triggers.append({
                                'op_idx': op_idx,
                                'op_type': f"{op.op_type}[{i}]",
                                'op_uid': op.op_uid,
                                'nan_count': nan_count,
                                'is_creator': is_creator,
                            })

                arena[s] = item
        return result

    def _step_op(self, arena, op_idx: int, dispatch) -> None:
        """One op as the run loop runs it outside its per-op diagnostics: resolved by `dispatch`, called, stored, its
        dead slots freed (a decode step's command graph runs its eager ops through this)."""
        op = self._ops[op_idx]
        args_of, kwargs_of = dispatch[op_idx]
        args = args_of(arena)
        result = self._call_op(arena, op, args, kwargs_of(arena))
        if result is not _NOP:
            self._store_result(arena, op, op_idx, result, args)
            self._kill(arena, op.kill_slots, op.op_uid)

    @staticmethod
    def per_op_diagnostic() -> str:
        """The per-op diagnostic switch on for this run, or '' (a replayed command graph runs no op one at a time)."""
        for name, on in (("NBX_NAN_GUARD", _NAN_GUARD), ("NBX_TRACE_NAN", _TRACE_NAN),
                         ("NBX_TRACE_ZEROS", _TRACE_ZEROS)):
            if on:
                return name
        for name in ("NBX_OPLOG", "NBX_DUMP_TIDS"):
            if os.environ.get(name):
                return name
        return ""

    def _decode_command_graph(self):
        """The command graph of this sequence's decode steps (command_graph.DecodeCommandGraph), made once."""
        if self._command_graph is None:
            from neurobrix.pytorch.core.runtime.graph.command_graph import DecodeCommandGraph
            self._command_graph = DecodeCommandGraph(self)
        return self._command_graph

    def _call_op(self, arena, op: "CompiledOp", args, kwargs) -> Any:
        """One op's call on its resolved arguments: its result, or `_NOP` when a dead MoE path set its outputs to None
        and freed its dead slots (`_recover_op`). A failure is raised with the op's name."""
        try:
            return op.func(*args, **kwargs)
        except Exception as e:
            return self._recover_op(arena, op, args, e)

    def _recover_op(self, arena, op: "CompiledOp", args, e: Exception) -> Any:
        """An op's call raised `e`: the result a dead MoE path propagates (its base tensor for an accumulator, else
        `_NOP` after its outputs were set to None and its dead slots freed), or `e` raised with the op's name."""
        # DEBUG: catch CPU tensor errors in triton mode
        if "cpu tensor" in str(e).lower() or "Pointer argument" in str(e):
            _log.debug(f"[TRITON-DEBUG] CPU tensor at op {op.op_uid} ({op.op_type})")
            for ai, a in enumerate(args):
                if isinstance(a, torch.Tensor):
                    _log.debug(f"  arg[{ai}]: device={a.device} dtype={a.dtype} shape={list(a.shape)}")
            raise e
        # ============================================================
        # NOP PROPAGATION for dynamic MoE routing
        # When an expert is deactivated, unbind produces fewer outputs
        # → downstream ops receive None → crash. Detect and propagate.
        # CRITICAL: Only when args[0] is None (primary operand = dead path).
        # None in non-primary args (attn_bias=None) is legitimate.
        # ============================================================
        if args and args[0] is None:
            if op.op_type in _ACCUMULATOR_OPS:
                return args[0]
            for s in op.output_slots:
                arena[s] = None
            self._kill(arena, op.kill_slots, op.op_uid)
            return _NOP
        elif _has_none_arg(args):
            # None inside list args (e.g. index(t, [None])) - MoE-related
            has_none_in_list = any(
                isinstance(a, (list, tuple)) and any(item is None for item in a)
                for a in args
            )
            if has_none_in_list:
                if op.op_type in _ACCUMULATOR_OPS and args[0] is not None:
                    return args[0]
                for s in op.output_slots:
                    arena[s] = None
                self._kill(arena, op.kill_slots, op.op_uid)
                return _NOP
            else:
                _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
                raise RuntimeError(
                f"Failed at op {op.op_uid} ({op.op_type}): {e}") from e
        else:
            import os as _os_fe
            if _os_fe.environ.get("NBX_DEBUG") == "1":
                _rb = (self._shape_resolver.get_bound_symbols()
                       if self._shape_resolver is not None else None)
                try:
                    _ra = op.args_resolver(arena)
                    # Shape AND dtype. A shape-only context cannot
                    # diagnose a dispatch failure, which is what
                    # "Undefined type <T>" is: torch has no kernel for
                    # that op at that scalar type, and the type is the
                    # whole question. Measured 2026-09-09 on
                    # Kokoro-82M, `aten.mul::218` -> "Undefined type
                    # BComplex32", where the shapes said nothing.
                    _ras = [((tuple(a.shape), str(a.dtype))
                             if hasattr(a, "shape") and hasattr(a, "dtype")
                             else (tuple(a.shape) if hasattr(a, "shape") else a))
                            for a in _ra]
                except Exception as _e_ra:
                    _ras = f"<resolver raised {_e_ra}>"
                _log.debug(f"[FAIL-CTX] op={op.op_uid} resolver_bound={_rb} "
                           f"resolver_is={id(self._shape_resolver)} "
                           f"re-resolved_args={_ras}")
            _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
            raise RuntimeError(
                f"Failed at op {op.op_uid} ({op.op_type}): {e}") from e

    def _run_inner(
        self,
        arena,
        debug: bool = False,
        pre_op_callback: Optional[Callable[[int, "CompiledOp"], None]] = None,
        census=None,
        skip=None,
        start: int = 0,
    ) -> None:
        """Inner loop extracted for inference_mode wrapping. ``census`` is the
        precision-calibration observer (core/dtype/calibration.RangeCensus)
        while a calibration runs, None otherwise. ``start``: the first op this
        call runs (a decode step's command graph hands the rest of a step back
        to this loop, `command_graph.DecodeCommandGraph`)."""
        trace_nan = _TRACE_NAN
        # Diagnostic switches read ONCE per run, not once per op: two
        # os.environ lookups per op were 7,800 reads on a warm whisper
        # request (2026-09-05 profile).
        oplog_path = os.environ.get("NBX_OPLOG")
        dump_tids = bool(os.environ.get("NBX_DUMP_TIDS"))
        nan_guard = _NAN_GUARD
        nan_guard_verbose = _NAN_GUARD_VERBOSE
        trace_zeros = _TRACE_ZEROS
        # Set CUDA device to match component placement
        if self._is_multi_device:
            self._run_inner_multi_device(arena, debug, pre_op_callback, census, skip)
            return

        # NaN-guard counters for summary (only if verbose)
        nan_guard_triggers = [] if nan_guard_verbose else None

        _defer = getattr(self, "_deferred_at", None)
        dispatch = self._dispatch()
        ops = self._ops
        mem = arena._memory
        for op_idx in range(start, len(ops)):
            op = ops[op_idx]
            if _defer and op_idx in _defer:
                self._bind_deferred(op_idx)     # a parked input comes back right before its first reader
            if skip is not None and skip[op_idx]:
                continue                    # an invariant op: its outputs are the kept state's
            # Resolve args via pre-compiled closures (no isinstance!)
            args_of, kwargs_of = dispatch[op_idx]
            args = args_of(arena)
            kwargs = kwargs_of(arena)
            try:
                result = op.func(*args, **kwargs)
            except Exception as e:
                result = self._recover_op(arena, op, args, e)
                if result is _NOP:
                    continue

            # ================================================================
            # NaN/Inf-GUARD (OFF by default - engine.py inf-fix handles overflow)
            # Enable with NBX_NAN_GUARD=1 for debugging (2.5x slower)
            # Use NBX_NAN_GUARD_VERBOSE=1 for detailed diagnostics
            # ================================================================
            if nan_guard and isinstance(result, torch.Tensor) and result.is_floating_point():
                has_nan = torch.isnan(result).any().item()
                has_inf = torch.isinf(result).any().item()
                if has_nan or has_inf:
                    # Count NaN/Inf before replacement
                    nan_count = torch.isnan(result).sum().item()
                    inf_count = torch.isinf(result).sum().item()
                    out_shape = list(result.shape)
                    out_dtype = str(result.dtype)

                    # Analyze inputs to determine if this op CREATED or PROPAGATED NaN
                    def analyze_input(x: Any, depth: int = 0) -> Optional[Union[Dict[str, Any], List[Any]]]:
                        if isinstance(x, torch.Tensor) and x.is_floating_point():
                            has_nan = torch.isnan(x).any().item()
                            has_inf = torch.isinf(x).any().item()
                            return {
                                'shape': list(x.shape),
                                'dtype': str(x.dtype),
                                'min': float(x.min().item()) if x.numel() > 0 else 0,
                                'max': float(x.max().item()) if x.numel() > 0 else 0,
                                'has_nan': has_nan,
                                'has_inf': has_inf,
                            }
                        elif isinstance(x, (list, tuple)) and depth < 1:
                            return [analyze_input(item, depth+1) for item in x[:3]]
                        return None

                    input_infos = [analyze_input(a) for a in args]
                    # Check if inputs had NaN or Inf (both can propagate to NaN)
                    inputs_had_bad = any(
                        (info and (info.get('has_nan') or info.get('has_inf'))) if isinstance(info, dict)
                        else any(i and (i.get('has_nan') or i.get('has_inf')) for i in info if isinstance(i, dict))
                        if isinstance(info, list) else False
                        for info in input_infos
                    )

                    is_creator = not inputs_had_bad

                    # Replace NaN→0 and Inf→max (preserves sign)
                    result = torch.nan_to_num(result, nan=0.0, posinf=65504.0, neginf=-65504.0)

                    # ALWAYS log when verbose mode is on
                    if nan_guard_verbose:
                        marker = "★ CREATOR" if is_creator else "propagator"
                        issue = []
                        if nan_count > 0:
                            issue.append(f"NaN={nan_count}")
                        if inf_count > 0:
                            issue.append(f"Inf={inf_count}")
                        _log.debug(f"[NaN/Inf-GUARD] Op {op_idx}/{len(self._ops)}: {op.op_type} [{marker}]")
                        _log.debug(f"  UID: {op.op_uid}")
                        _log.debug(f"  Output: shape={out_shape}, dtype={out_dtype}, {', '.join(issue)}")
                        for i, info in enumerate(input_infos):
                            if info is None:
                                continue
                            if isinstance(info, dict):
                                _log.debug(f"  Input[{i}]: shape={info['shape']}, dtype={info['dtype']}, "
                                           f"range=[{info['min']:.4g}, {info['max']:.4g}], "
                                           f"nan={info['has_nan']}, inf={info['has_inf']}")
                            elif isinstance(info, list):
                                _log.debug(f"  Input[{i}]: list of {len(info)} tensors")
                                for j, sub in enumerate(info[:2]):
                                    if isinstance(sub, dict):
                                        _log.debug(f"    [{j}]: shape={sub['shape']}, range=[{sub['min']:.4g}, {sub['max']:.4g}], "
                                                   f"nan={sub['has_nan']}, inf={sub['has_inf']}")

                    # Track for summary
                    if nan_guard_triggers is not None:
                        nan_guard_triggers.append({
                            'op_idx': op_idx,
                            'op_type': op.op_type,
                            'op_uid': op.op_uid,
                            'nan_count': nan_count,
                            'inf_count': inf_count,
                            'is_creator': is_creator,
                        })

            # Store output(s)
            # === NBX_OPLOG: every-op execution log (None vs l2) - covers the
            # tid-dump's blind spots (NOP'd ops, aliases). Gated, append-only.
            _olp1 = oplog_path
            if _olp1:
                try:
                    if result is None:
                        _ols1 = "None"
                    elif isinstance(result, torch.Tensor):
                        _ols1 = (f"l2={float(torch.linalg.vector_norm(result.detach().reshape(-1), dtype=torch.float32)):.4f}"
                                 if result.is_floating_point() else f"dtype={result.dtype}")
                    else:
                        _ols1 = type(result).__name__
                    with open(_olp1, "a", encoding="utf-8") as _olf1:
                        _olf1.write(f"{op.op_uid}\t{op.op_type}\t{_ols1}\n")
                except Exception:
                    pass
            # ============================================================
            slots = op.output_slots
            if len(slots) == 1 and not dump_tids and not isinstance(result, (tuple, list)):
                mem[slots[0]] = result          # the common case of `_store_result`, without its call
            else:
                result = self._store_result(arena, op, op_idx, result, args, nan_guard, nan_guard_verbose,
                                            nan_guard_triggers, dump_tids)

            # Precision calibration census: the final result of this op
            if census is not None:
                census.observe(op.op_uid, result)

            # NaN/Inf TRACING: Find ALL CREATORS of NaN or Inf (NBX_TRACE_NAN=1)
            # This is diagnostic-only, doesn't modify values
            if trace_nan and isinstance(result, torch.Tensor) and result.is_floating_point():
                has_nan = torch.isnan(result).any()
                has_inf = torch.isinf(result).any()

                if has_nan or has_inf:
                    # Check if ANY input (including in lists) has NaN or Inf
                    def has_bad_recursive(x):
                        if isinstance(x, torch.Tensor) and x.is_floating_point():
                            return (torch.isnan(x).any().item() or torch.isinf(x).any().item())
                        if isinstance(x, (list, tuple)):
                            return any(has_bad_recursive(item) for item in x)
                        return False

                    inputs_have_bad = any(has_bad_recursive(a) for a in args)

                    if not inputs_have_bad:
                        # This op CREATED NaN/Inf from clean inputs!
                        issue = "NaN" if has_nan else "Inf"
                        _log.debug(f"[{issue} SOURCE] Op {op_idx}/{len(self._ops)}: {op.op_type}")
                        _log.debug(f"  UID: {op.op_uid}")
                        _log.debug(f"  Output: shape={list(result.shape)}, dtype={result.dtype}")
                        if has_nan:
                            nan_count = torch.isnan(result).sum().item()
                            _log.debug(f"  NaN: {nan_count}/{result.numel()} ({100*nan_count/result.numel():.1f}%)")
                        if has_inf:
                            inf_count = torch.isinf(result).sum().item()
                            _log.debug(f"  Inf: {inf_count}/{result.numel()} ({100*inf_count/result.numel():.1f}%)")
                        # Show input info
                        def describe_arg(a, depth=0):
                            if isinstance(a, torch.Tensor):
                                if a.is_floating_point():
                                    a_inf = torch.isinf(a).any().item()
                                    return f"Tensor{list(a.shape)} {a.dtype}, inf={a_inf}, range=[{a.min().item():.4g}, {a.max().item():.4g}]"
                                return f"Tensor{list(a.shape)} {a.dtype}"
                            if isinstance(a, (list, tuple)) and depth < 2:
                                inner = [describe_arg(x, depth+1) for x in a[:3]]
                                if len(a) > 3:
                                    inner.append(f"...+{len(a)-3} more")
                                return f"[{', '.join(inner)}]"
                            return f"{type(a).__name__}"
                        for i, arg in enumerate(args):
                            _log.debug(f"  Input[{i}]: {describe_arg(arg)}")

            # ZERO-TRACE: Find first op that produces all-zero from non-zero input
            # Enable with NBX_TRACE_ZEROS=1 (one-time diagnostic, expensive)
            if trace_zeros and isinstance(result, torch.Tensor) and result.is_floating_point():
                if result.numel() > 0 and (result == 0).all().item():
                    # Output is zero - check if any tensor input was non-zero
                    has_nonzero_input = False
                    for a in args:
                        if isinstance(a, torch.Tensor) and a.is_floating_point() and a.numel() > 0:
                            if not (a == 0).all().item():
                                has_nonzero_input = True
                                break
                    if has_nonzero_input:
                        _log.debug(f"[ZERO-SOURCE] Op {op_idx}/{len(self._ops)}: {op.op_type} ({op.op_uid})")
                        _log.debug(f"  Output: shape={list(result.shape)}, dtype={result.dtype} → ALL ZERO")
                        for i, a in enumerate(args):
                            if isinstance(a, torch.Tensor):
                                _log.debug(f"  Input[{i}]: shape={list(a.shape)}, dtype={a.dtype}, "
                                           f"mean={a.float().mean().item():.6f}, range=[{a.min().item():.6g}, {a.max().item():.6g}]")
                            else:
                                _log.debug(f"  Input[{i}]: {type(a).__name__} = {a}")
                        trace_zeros = False  # Only report first occurrence
                # Also check for ops that produce non-finite values (may cause downstream zeros)
                elif result.numel() > 0 and (torch.isinf(result).any().item() or torch.isnan(result).any().item()):
                    nan_ct = torch.isnan(result).sum().item()
                    inf_ct = torch.isinf(result).sum().item()
                    if nan_ct > 0 or inf_ct > result.numel() * 0.5:
                        _log.debug(f"[ZERO-TRACE-WARN] Op {op_idx}: {op.op_type} ({op.op_uid}) "
                                   f"output NaN={nan_ct}, Inf={inf_ct}, numel={result.numel()}")

            # FREE DEAD TENSORS - Critical for memory management
            # These slots are no longer needed after this op
            # Setting to None allows Python GC to release GPU memory
            if op.kill_slots:
                self._kill(arena, op.kill_slots, op.op_uid)

        # NaN-guard summary at end of execution (verbose mode only)
        if nan_guard_triggers:
            from collections import Counter
            creators = [t for t in nan_guard_triggers if t.get('is_creator')]
            propagators = [t for t in nan_guard_triggers if not t.get('is_creator')]

            _log.debug(f"{'='*60}")
            _log.debug("[NaN-GUARD SUMMARY]")
            _log.debug(f"  Total ops with NaN: {len(nan_guard_triggers)}")
            _log.debug(f"  ★ CREATORS (from clean inputs): {len(creators)}")
            _log.debug(f"  Propagators: {len(propagators)}")

            if creators:
                creator_types = Counter(t['op_type'] for t in creators)
                _log.debug("  CREATOR OPS (these are the culprits!):")
                for c in creators[:10]:
                    _log.debug(f"    Op {c['op_idx']}: {c['op_type']} ({c['op_uid']}) → {c.get('nan_count', '?')} NaN")
                _log.debug(f"  Creator op types: {dict(creator_types)}")

            total_nans = sum(t.get('nan_count', 0) for t in nan_guard_triggers)
            _log.debug(f"  Total NaN values replaced: {total_nans}")
            _log.debug(f"{'='*60}")

    def _run_inner_multi_device(
        self,
        arena,
        _debug: bool = False,  # noqa: ARG002
        pre_op_callback: Optional[Callable[[int, "CompiledOp"], None]] = None,
        census=None,
        skip=None,
    ) -> None:
        """
        FGP multi-device hot loop with cross-device activation transfer.

        OPTIMIZATION: Only ops marked needs_transfer=True at compile time
        go through the expensive device alignment path. For Qwen3-30B with
        115K ops across 4 GPUs, only ~100 ops at block boundaries need
        transfers - the other 99.9% use the fast single-device path.

        Cross-device .to() queues the copy on the source stream, but the
        target stream doesn't implicitly wait. We use CUDA events for
        fine-grained sync: record on source, wait on target.

        pre_op_callback is invoked with (op_idx, op) BEFORE each op's
        args are resolved. Used by zero3 pipelining: the callback checks
        whether op_idx crosses a block boundary, and if so it synchronizes
        the transfer stream, rebinds the next block's weights via
        rebind_partial + recompute_op_devices_for_slots, and kicks off
        the prefetch of the block after that. The callback is skipped
        entirely (no branch cost beyond the None check) when None.
        """
        _current_device_idx = self.device.index if self.device.index is not None else 0
        # Routed by declared backend capability in `neurobrix.pytorch.device.set_torch_device`:
        # on a single-device backend there is no selection to make, and asking
        # torch for one it was not built with raises.
        _set_torch_device(_current_device_idx)
        _defer = getattr(self, "_deferred_at", None)
        for op_idx, op in enumerate(self._ops):
            if _defer and op_idx in _defer:
                self._bind_deferred(op_idx)     # a parked input comes back right before its first reader
            if pre_op_callback is not None:
                pre_op_callback(op_idx, op)
            if skip is not None and skip[op_idx]:
                continue                    # an invariant op: its outputs are the kept state's
            args = op.args_resolver(arena)
            kwargs = op.kwargs_resolver(arena)

            # Fix device kwargs for multi-device execution.
            # _compile_arg bakes in self.device for ALL device kwargs, but in
            # FGP mode tensor-creation ops (arange, scalar_tensor, full) must
            # create tensors on op.device (from compute_op_devices placement).
            if kwargs and 'device' in kwargs and op.device is not None:
                kwargs['device'] = op.device

            # NOP propagation for deactivated MoE expert paths
            if args and args[0] is None:
                for s in op.output_slots:
                    arena[s] = None
                self._kill(arena, op.kill_slots, op.op_uid)
                continue

            # ── FAST PATH: No device transfer needed (99%+ of ops) ──
            if not op.needs_transfer:
                # Still need to set CUDA device context for ops that allocate
                # `type == "cuda"` was a vendor test guarding a vendor call.
                # Both go: the index is what matters, and whether selecting it
                # means anything is the backend's declared capability.
                if op.device is not None and op.device.index is not None \
                        and op.device.index != _current_device_idx:
                    _set_torch_device(op.device)
                    _current_device_idx = op.device.index
                    # Triton mode: also set CUDA runtime device (Triton uses runtime, not PyTorch)
                try:
                    result = op.func(*args, **kwargs)
                except Exception as e:
                    if args and args[0] is None:
                        if op.op_type in _ACCUMULATOR_OPS:
                            result = args[0]
                        else:
                            for s in op.output_slots:
                                arena[s] = None
                            self._kill(arena, op.kill_slots, op.op_uid)
                            continue
                    elif _has_none_arg(args):
                        has_none_in_list = any(
                            isinstance(a, (list, tuple)) and any(item is None for item in a)
                            for a in args
                        )
                        if has_none_in_list:
                            if op.op_type in _ACCUMULATOR_OPS and args and args[0] is not None:
                                result = args[0]
                            else:
                                for s in op.output_slots:
                                    arena[s] = None
                                self._kill(arena, op.kill_slots, op.op_uid)
                                continue
                        else:
                            _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
                            raise RuntimeError(
                        f"Failed at op {op.op_uid} ({op.op_type}): {e}{_placement_of(op, args, self._ops)}") from e
                    else:
                        _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
                        raise RuntimeError(
                        f"Failed at op {op.op_uid} ({op.op_type}): {e}{_placement_of(op, args, self._ops)}") from e
            else:
                # ── SLOW PATH: GPU boundary - device alignment needed ──
                # Rule: CUDA always wins over CPU - compute happens on GPU
                target = op.device
                if target is not None and target.type == "cpu":
                    # Weight on CPU (zero3 sub-component) - find CUDA arg for compute
                    for a in args:
                        if isinstance(a, torch.Tensor) and a.device.type == "cuda":
                            target = a.device
                            break
                elif target is None:
                    for a in args:
                        if isinstance(a, torch.Tensor):
                            target = a.device
                            break
                        elif isinstance(a, (list, tuple)):
                            for item in a:
                                if isinstance(item, torch.Tensor):
                                    target = item.device
                                    break
                            if target is not None:
                                break

                if target is not None:
                    new_args = []
                    for a in args:
                        if isinstance(a, torch.Tensor) and a.device != target:
                            # Pinned CPU→GPU: use non_blocking DMA (~2x faster)
                            nb = a.is_pinned() and target.type == "cuda"
                            new_args.append(to_card(a, target, nb))
                        elif isinstance(a, (list, tuple)):
                            moved = []
                            any_moved = False
                            for item in a:
                                if isinstance(item, torch.Tensor) and item.device != target:
                                    nb = item.is_pinned() and target.type == "cuda"
                                    moved.append(to_card(item, target, nb))
                                    any_moved = True
                                else:
                                    moved.append(item)
                            new_args.append(type(a)(moved) if any_moved else a)
                        else:
                            new_args.append(a)
                    args = new_args
                    if kwargs:
                        new_kwargs = {}
                        for k, v in kwargs.items():
                            if isinstance(v, torch.Tensor) and v.device != target:
                                nb = v.is_pinned() and target.type == "cuda"
                                new_kwargs[k] = to_card(v, target, nb)
                            elif isinstance(v, (list, tuple)):
                                moved = []
                                any_moved = False
                                for item in v:
                                    if isinstance(item, torch.Tensor) and item.device != target:
                                        nb = item.is_pinned() and target.type == "cuda"
                                        moved.append(to_card(item, target, nb))
                                        any_moved = True
                                    else:
                                        moved.append(item)
                                new_kwargs[k] = type(v)(moved) if any_moved else v
                            else:
                                new_kwargs[k] = v
                        kwargs = new_kwargs

                if target is not None and target.index is not None \
                        and target.index != _current_device_idx:
                    _set_torch_device(target)
                    _current_device_idx = target.index

                try:
                    result = op.func(*args, **kwargs)
                except Exception as e:
                    if args and args[0] is None:
                        if op.op_type in _ACCUMULATOR_OPS:
                            result = args[0]
                        else:
                            for s in op.output_slots:
                                arena[s] = None
                            self._kill(arena, op.kill_slots, op.op_uid)
                            continue
                    elif _has_none_arg(args):
                        has_none_in_list = any(
                            isinstance(a, (list, tuple)) and any(item is None for item in a)
                            for a in args
                        )
                        if has_none_in_list:
                            if op.op_type in _ACCUMULATOR_OPS and args and args[0] is not None:
                                result = args[0]
                            else:
                                for s in op.output_slots:
                                    arena[s] = None
                                self._kill(arena, op.kill_slots, op.op_uid)
                                continue
                        else:
                            _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
                            raise RuntimeError(
                        f"Failed at op {op.op_uid} ({op.op_type}): {e}") from e
                    else:
                        _live_dump_on_oom(e, locals().get('arena'), getattr(self, '_tid_of_slot', None) or {})
                        raise RuntimeError(
                        f"Failed at op {op.op_uid} ({op.op_type}): {e}") from e
                # A boundary op's outputs live on the device the plan gave it - the device the forward
                # propagation of compute_op_devices recorded for its output slots, so the ops after it take the
                # fast path. An op that reads the arena itself (the fused MoE, its experts held on another card)
                # is handed no moved arguments and returns on the card its input came from: brought to `target`.
                if target is not None:
                    if isinstance(result, torch.Tensor):
                        if result.device != target:
                            result = to_card(result, target)
                    elif isinstance(result, (list, tuple)) and any(
                            isinstance(r, torch.Tensor) and r.device != target for r in result):
                        result = type(result)(to_card(r, target) if isinstance(r, torch.Tensor) else r for r in result)

            slots = op.output_slots
            # === NBX_OPLOG: every-op execution log (None vs l2) - covers the
            # tid-dump's blind spots (NOP'd ops, aliases). Gated, append-only.
            import os as _os_ol
            _olp = _os_ol.environ.get("NBX_OPLOG")
            if _olp:
                try:
                    if result is None:
                        _ols = "None"
                    elif isinstance(result, torch.Tensor):
                        _ols = (f"l2={float(torch.linalg.vector_norm(result.detach().reshape(-1), dtype=torch.float32)):.4f}"
                                if result.is_floating_point() else f"dtype={result.dtype}")
                    else:
                        _ols = type(result).__name__
                    with open(_olp, "a", encoding="utf-8") as _olf:
                        _olf.write(f"{op.op_uid}\t{op.op_type}\t{_ols}\n")
                except Exception:
                    pass
            # ============================================================
            # Precision calibration census: the final result of this op
            if census is not None:
                census.observe(op.op_uid, result)
            if len(slots) == 1:
                # Single-chunk multi-output op (split/chunk/unbind) returns a
                # 1-element tuple for one built slot - unwrap (see single-device
                # branch above). Multi-device mirror.
                if isinstance(result, (tuple, list)):
                    result = result[0] if len(result) >= 1 else None
                arena[slots[0]] = result
                # === TEMP TID DUMP (multi-device branch) ===
                import os as _os_d2
                if _os_d2.environ.get("NBX_DUMP_TIDS"):
                    self._maybe_dump_tid_native(op, slots[0], result)
                # ============================================
            elif len(slots) > 1:
                result_len = len(result) if isinstance(result, (tuple, list)) else 0
                for i, s in enumerate(slots):
                    if i < result_len:
                        arena[s] = result[i]
                    else:
                        arena[s] = None

            self._kill(arena, op.kill_slots, op.op_uid)

    def _kill(self, arena, slots, op_uid: Optional[str] = None) -> None:
        """Free an op's dead tensors; where the device's allocator keeps the heaps it frees (`self._release_from`), a
        freed tensor that held a heap of its own gives it back to the device - and so does a temporal stream's own
        boundary (a state output, `temporal_stream_runner.STATE_OUT_PREFIX`), whatever the size of what died: the
        stream frees many mid-size slices whose heaps the allocator keeps part-occupied, under the dedicated-heap
        size. mochi-1-preview's VAE on MPS held 19.8 GB of driver memory for 7.0 GB live at its 32nd stream boundary
        (Apple silicon, 2026-10-23 20:17)."""
        release = False
        if self._release_from is not None and op_uid is not None and op_uid.startswith(STATE_OUT_PREFIX):
            release = True
        if self._release_from is not None and not release:
            for s in slots:
                t = arena[s]
                if isinstance(t, torch.Tensor) and t.untyped_storage().nbytes() >= self._release_from:
                    release = True
                    break
        for s in slots:
            arena[s] = None
        if release:
            from neurobrix.core.device_utils import device_sync, device_empty_cache
            device_sync(str(self.device))
            device_empty_cache(str(self.device))

    def gather_outputs(self, output_ids: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        """Gather output tensors from the arena."""
        assert self._arena is not None, "compile() must be called before gather_outputs()"
        ids_to_gather = output_ids or self._output_tensor_ids
        outputs = {}
        for tensor_id in ids_to_gather:
            slot = self._tensor_id_to_slot.get(tensor_id)
            if slot is not None and self._arena[slot] is not None:
                outputs[tensor_id] = self._arena[slot]
        return outputs

    def protect_tensor(self, tensor_id: str) -> bool:
        """
        Protect a tensor from liveness GC (post-compile).

        Removes the tensor's slot from any op's kill_slots so it survives execution.
        Also protects the storage chain - view/slice/reshape ops share underlying
        storage with their source tensor. If the source is freed, the view's data
        is invalidated even though the view's slot is preserved.

        Must be called BEFORE run().

        Args:
            tensor_id: The tensor ID to protect

        Returns:
            True if the tensor was found and protected
        """
        slot = self._tensor_id_to_slot.get(tensor_id)
        if slot is None:
            return False

        self._persistent_tensor_ids.add(tensor_id)

        # Remove this slot from any op's kill_slots
        self._remove_slot_from_kill_slots(slot)

        # Protect storage chain: trace back through view-like ops to protect
        # source tensors that share the same underlying storage.
        self._protect_storage_chain(tensor_id)

        return True

    # View-like ATen ops that share storage with their first input
    _VIEW_OPS = frozenset({
        "aten::view", "aten::_unsafe_view", "aten::reshape",
        "aten::slice", "aten::select", "aten::narrow",
        "aten::permute", "aten::transpose", "aten::t",
        "aten::expand", "aten::unsqueeze", "aten::squeeze",
        "aten::contiguous", "aten::as_strided",
    })

    def _remove_slot_from_kill_slots(self, slot: int) -> None:
        """Remove a slot from all ops' kill_slots."""
        from dataclasses import replace
        for i, op in enumerate(self._ops):
            if slot in op.kill_slots:
                new_kills = tuple(s for s in op.kill_slots if s != slot)
                self._ops[i] = replace(op, kill_slots=new_kills)

    def _protect_storage_chain(self, tensor_id: str) -> None:
        """
        Build back through view-like ops to protect source tensors that
        share the same underlying PyTorch storage.

        View ops (view, slice, reshape, transpose, etc.) return tensors that
        alias the source tensor's memory. If liveness GC frees the source,
        the view's data becomes invalid. This method protects all tensors
        in the view chain up to the first non-view (allocating) op.
        """
        ops_metadata = self.dag.get("ops", {})

        # Find which op produces this tensor
        for op_uid, op_data in ops_metadata.items():
            output_ids = op_data.get("output_tensor_ids", [])
            if tensor_id not in output_ids:
                continue

            op_type = op_data.get("op_type", "")
            if op_type not in self._VIEW_OPS:
                return  # Hit a non-view op - storage is owned here, stop
            if op_uid in self._op_uid_interceptors:
                # An intercepted op returns what its interceptor returns, never a view the graph can see: a temporal
                # stream's state is a slice COPIED where it is produced (`temporal_stream_runner.materialize_state`).
                # Pinning its source here kept every causal site's input alive to the end of the chunk (Wan's VAE:
                # a 2-frame chunk peaked at 17.3 GB where the same graph without its states peaks at 2.9 GB).
                return

            # This op is a view - its first input shares storage
            input_tids = op_data.get("input_tensor_ids", [])
            if not input_tids:
                return

            source_tid = input_tids[0]
            source_slot = self._tensor_id_to_slot.get(source_tid)
            if source_slot is not None:
                self._remove_slot_from_kill_slots(source_slot)
                # Recurse up the chain
                self._protect_storage_chain(source_tid)
            return

    def drop_slots(self, weights: bool) -> None:
        """A request's slots dropped (its inputs and intermediates), or every slot with the weights too; torch frees
        what no other holder keeps. Nothing held before compile."""
        if self._arena is not None:
            self._arena.clear_all() if weights else (self._arena.clear_intermediates(), self._arena.clear_inputs())
        if weights:
            self._weights_placed = None         # it holds what the last bind placed
            if self._command_graph is not None:
                self._command_graph.release()   # its graphs read the weights where they were

    @property
    def arena(self) -> TensorArena:
        """Direct access to arena for advanced use cases."""
        assert self._arena is not None, "compile() must be called before accessing arena"
        return self._arena


_SDPA_OP_TYPES = frozenset({
    "aten::scaled_dot_product_attention",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_cudnn_attention",
    "aten::_scaled_dot_product_attention_math",
})


def _with_kv_layout(func, k_pre_transposed: bool, v_pre_transposed: bool):
    """Bind the graph's recorded K/V layout onto an attention interceptor."""
    def attention_with_kv_layout(*args, **kwargs):
        kwargs.setdefault("k_pre_transposed", k_pre_transposed)
        kwargs.setdefault("v_pre_transposed", v_pre_transposed)
        return func(*args, **kwargs)
    return attention_with_kv_layout
