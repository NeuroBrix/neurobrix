"""
Base Execution Strategy

Abstract base class for all execution strategies.
Strategies handle HOW components execute - device placement, tensor transfers, etc.
Prism decides WHAT strategy to use, strategies execute it.

ZERO SEMANTIC: Strategies know nothing about model domains (image, audio, llm).
They only know tensors, devices, and execution flow.

The Triton branch's twin of `pytorch/strategies/base.py`, Torch-free (RED_LINES.md lines 16-19): the same
`StrategyContext` and `ExecutionStrategy`, whose transfers move NBXTensors only, PLUS `TritonStrategy` (formerly this
file alone), the base of every Triton strategy: a device name is read and a tensor moved or a device waited for by
nbxtensor (`backend.device_names.to_named_device` / `synchronize_named`), R33: no `torch.*` on the triton path.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, TYPE_CHECKING

from nbxtensor.device import device_names as _device_names
_dn = _device_names()
to_named_device = _dn.to_named_device
synchronize_named = _dn.synchronize_named
from nbxtensor import memory as _nbx_memory
from neurobrix.core.device_utils import device_sync

if TYPE_CHECKING:
    from neurobrix.core.runtime.graph_executor import GraphExecutor


@dataclass
class StrategyContext:
    """
    Shared context passed to strategy from executor.

    Contains everything strategy needs to execute components.
    Data-driven: all info comes from Prism plan and NBX container.
    """

    # From Prism execution plan
    strategy_name: str
    allocations: Dict[str, tuple]  # component_name -> (device, shard_map)

    # Component executors (GraphExecutor instances)
    component_executors: Dict[str, "GraphExecutor"] = field(default_factory=dict)

    # Variable resolver for inputs/outputs
    variable_resolver: Any = None

    # Topology for synthesis rules
    topology: Dict[str, Any] = field(default_factory=dict)

    # Runtime package
    runtime_package: Any = None

    # Loading mode from Prism plan: "lazy" (load/unload per component) or "eager" (keep all in memory)
    # Note: "persistent" is an alias for "eager" for backward compatibility
    loading_mode: str = "lazy"

    # Components Prism classified as TRANSIENT - used once per request rather
    # than re-entered every step. Empty for every strategy but the lifecycle
    # one, whose acceptance budget is `persistent weights + one transient at a
    # time`. An eager strategy releases these after use and keeps the rest;
    # without this list "eager" means "release nothing", and the budget the
    # plan was accepted under is not the budget it runs under.
    transient_components: frozenset = frozenset()

    # component -> [[first_op_uid, last_op_uid], ...] for a component Prism
    # decided to stream at layer granularity. Empty for every other plan.
    # These are the segments the budget was ACCEPTED under, so the strategy
    # executes them rather than deriving its own and hoping they match.
    layer_segments: Dict[str, Any] = field(default_factory=dict)
    # component -> fingerprint of the graph those segments were cut on (`graph_fingerprint`);
    # `layer_streaming` refuses to cut a different one.
    layer_graphs: Dict[str, str] = field(default_factory=dict)
    # component -> norm_topk_prob for a streamed MoE LM the plan declared (`layer_stream_moe`).
    layer_moe: Dict[str, bool] = field(default_factory=dict)
    # component -> the stretches Prism planned in slices of a token axis (`Partition.chunks`):
    # [{"first_op", "last_op", "symbol", "slice", "count", "passes", "peak_bytes"}, ...]. Each is
    # one of `layer_segments`' pieces, run by `ChunkedPiece`. Empty for every other plan.
    layer_chunks: Dict[str, Any] = field(default_factory=dict)
    # component -> host-staged slice stretches (rung 3, HostStagedPiece). Empty unless requested by plan.
    layer_host_staged: Dict[str, Any] = field(default_factory=dict)
    # Streamed components whose values between pieces wait on the host (Prism `layer_stream_swapped`).
    layer_swapped: Any = frozenset()
    # component -> whether swapped inter-piece values use pinned host memory (default True when absent).
    layer_swapped_pinned: Dict[str, bool] = field(default_factory=dict)
    # component -> indices of its pieces held loaded between the component's runs (Prism `layer_stream_resident`).
    layer_resident: Dict[str, Any] = field(default_factory=dict)
    layer_prefetch: Dict[str, int] = field(default_factory=dict)
    # component -> its streamed pieces held in HOST memory between its runs (Prism `layer_stream_host_held`: "pieces",
    # "pinned" ...), read from the container once (`layer_streaming._host_tier`); and the plan's host RAM, whose
    # pinned-memory cap bounds the page-locked ones (`cpu_config.pinned_cap_mb`).
    layer_host_held: Dict[str, Any] = field(default_factory=dict)
    cpu_ram_mb: int = 0
    # True in a serving daemon: those host-held pieces stay between requests, whatever the card keeps (warm or cold);
    # given back at the model's unload, the daemon's stop or a re-plan (`RuntimeExecutor.release_host_tiers`).
    # False (a one-shot run): given back with the component (`uninstall_for_executor`).
    keep_host_tier: bool = False
    disk_stream_tensors: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    kv_quant: str = "none"
    chunked_prefill_tokens: int = 0

    # Execution mode: "triton" | "triton_sequential" on this branch (`get_strategy` refuses another by name).
    mode: str = "triton"

    # Prism 4-tier residency plan (ResidencyPlan or dict, None for legacy plans).
    residency_plan: Any = None

    # Active component tracking (for lazy loading)
    _active_component: Optional[str] = None

    def get_device(self, component_name: str) -> str:
        """Get device for component from Prism allocation."""
        if component_name not in self.allocations:
            raise RuntimeError(
                f"ZERO FALLBACK: No allocation for component '{component_name}'. "
                f"Available: {list(self.allocations.keys())}"
            )
        alloc = self.allocations[component_name]
        # Handle both dict format (new) and tuple format (legacy)
        if isinstance(alloc, dict):
            device = alloc.get('device')
            assert device is not None, f"Allocation dict missing 'device' key for {component_name}"
            return device
        else:
            # Type narrowing: if not dict, must be tuple
            assert isinstance(alloc, tuple), f"Allocation must be dict or tuple, got {type(alloc)}"
            return alloc[0]

    def get_all_devices(self) -> List[str]:
        """Get all unique devices used in allocations."""
        devices = []
        for alloc in self.allocations.values():
            # Handle both dict format (new) and tuple format (legacy)
            if isinstance(alloc, dict):
                device = alloc.get('device')
                assert device is not None, "Allocation dict missing 'device' key"
                devices.append(device)
            else:
                # Type narrowing: if not dict, must be tuple
                assert isinstance(alloc, tuple), f"Allocation must be dict or tuple, got {type(alloc)}"
                devices.append(alloc[0])
        return list(set(devices))


_ACCELERATOR_PREFIXES = frozenset({"cuda", "hip", "xpu", "mps", "tt"})


class ExecutionStrategy(ABC):
    """
    Abstract base class for execution strategies.

    Strategies handle:
    1. Component execution on assigned device
    2. Tensor transfers between devices (for pipeline)
    3. Memory management (lazy loading, cleanup)

    Strategies do NOT handle:
    - Device placement decisions (that's Prism's job)
    - Model-specific logic (ZERO SEMANTIC)
    - Input/output binding (that's variable resolver's job)
    """

    #: Does this strategy decide FOR ITSELF where its weights live at each
    #: moment - pinning them, streaming them, releasing them - rather than
    #: letting the runtime load a component once and leave it resident?
    #:
    #: The runtime asks this to know whether a component must be driven
    #: through `execute_component` and offered `install_for_executor`. It
    #: used to ask "is this zero3", which is a NAME, and a name cannot be
    #: extended: the second strategy to manage its own residency had no way
    #: to say so. This is the same shape of question as the vendor prefixes
    #: this engine stopped hard-coding - ask the thing, not its label.
    #:
    #: False by default: a strategy that does not say it manages residency
    #: is loaded and left resident, which is what every strategy but zero3
    #: did before this existed.
    manages_weight_residency: bool = False

    #: Does this strategy load its component's weights ITSELF, rather than relying on the
    #: runtime's whole-component load? NARROWER than the flag above and deliberately
    #: separate: zero3 manages its own residency THROUGH the loader (it partitions blocks
    #: onto pinned host inside `load_component_weights`), so it needs that load to happen.
    #: layer_streaming loads per segment instead, so for it the whole-component load is not
    #: merely redundant - it is fatal, and was.
    loads_own_weights: bool = False

    def __init__(self, context: StrategyContext, strategy_name: str):
        """
        Initialize strategy with context.

        Args:
            context: Shared execution context
            strategy_name: Name of this strategy (for logging)
        """
        self.context = context
        self.strategy_name = strategy_name

    @abstractmethod
    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Execute a component.

        Args:
            component_name: Name of component to execute
            phase: Execution phase (pre_loop, loop, post_loop)
            inputs: Optional input overrides

        Returns:
            Component outputs or None
        """
        pass

    @abstractmethod
    def prepare_inputs(
        self,
        component_name: str,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Prepare inputs for component execution.

        Handles device transfers if needed.

        Args:
            component_name: Target component
            inputs: Input tensors

        Returns:
            Inputs on correct device
        """
        pass


    # Attribute names under which a runtime package may carry its artefact
    # path. Measured 2026-09-09: the executor's package carries `root_path`,
    # NBXContainer carries `cache_path`, and `nbx_path` - the ONLY name five
    # strategies used to read - exists on neither.
    _ARTIFACT_PATH_ATTRS = ('nbx_path', 'root_path', 'cache_path', 'path')

    def resolve_artifact_path(self, component_name: str) -> str:
        """Artefact path for `component_name`, or raise saying why not.

        This is the single place a strategy asks where the weights live.
        It never returns None: a strategy that cannot find the artefact
        cannot load the weights, and a component with no weights is not a
        lighter component, it is a wrong answer.
        """
        package = getattr(self.context, 'runtime_package', None)
        if package is None:
            raise RuntimeError(
                f"ZERO FALLBACK: '{component_name}' needs its weights loaded "
                f"but the strategy context ({type(self.context).__name__}) "
                f"carries no runtime package to load them from. Loading "
                f"nothing is not a way to continue.")

        for attr in self._ARTIFACT_PATH_ATTRS:
            value = getattr(package, attr, None)
            if value:
                return str(value)

        raise RuntimeError(
            f"ZERO FALLBACK: '{component_name}' needs its weights loaded but "
            f"the runtime package ({type(package).__name__}) names no artefact "
            f"path - tried {', '.join(self._ARTIFACT_PATH_ATTRS)}. It carries "
            f"{sorted(a for a in dir(package) if 'path' in a.lower())}.")

    def load_weights(self, component_name: str) -> None:
        """Load weights for component (lazy loading)."""
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(
                f"ZERO FALLBACK: No executor for component '{component_name}'"
            )

        # Already loaded - the runtime usually gets there first
        # (`_ensure_weights_loaded`), and re-loading would be waste, not a
        # correction. This is the ONLY case where doing nothing is right.
        weights_loaded = bool(getattr(executor, '_weights_loaded', False)) or (hasattr(executor, '_weights') and bool(executor._weights))
        if weights_loaded:
            return

        # THREE SILENT SKIPS USED TO LIVE HERE, nested:
        #
        #     if hasattr(self.context, 'runtime_package') and ...:
        #         nbx_path = getattr(..., 'nbx_path', None)
        #         if nbx_path:
        #             executor.load_weights(...)
        #
        # and the middle one read a name that exists on NOTHING. Measured
        # 2026-09-09: the executor's package carries `root_path`, the
        # container carries `cache_path`, and `nbx_path` is absent from both.
        # So this method loaded nothing, ever, and said nothing about it -
        # six strategies call it.
        #
        # It happened to be harmless only because the runtime loads the
        # weights first, which is luck, not design: the one situation this
        # method exists for - weights NOT loaded - was also the one it
        # silently declined to handle.
        nbx_path = self.resolve_artifact_path(component_name)

        executor.load_weights(nbx_path, component_name)
        cb = getattr(executor, "user_lora_on_load", None)
        if cb is not None:
            cb()
        self.context._active_component = component_name

    def install_piece(self, component_name: str, kind: str, executor: Any) -> None:
        """Hook called when `component_name` runs through a piece (`kind`) of its own, an executor that borrows the
        component's loaded weights. A strategy that leaves the weights where they were loaded has nothing to do."""

    def uninstall_piece(self, component_name: str, kind: str) -> None:
        """Hook called before the piece `kind` of `component_name` gives its weights back."""

    def weights_replaced(self, component_name: str) -> None:
        """Hook called when a component weight dict entry is replaced in place (e.g. User LoRA)."""

    def unload_weights(self, component_name: str) -> None:
        """Unload weights for component (memory cleanup)."""
        executor = self.context.component_executors.get(component_name)
        if executor is not None:
            # Check if weights loaded
            weights_loaded = bool(getattr(executor, '_weights_loaded', False)) or (hasattr(executor, '_weights') and bool(executor._weights))
            if weights_loaded:
                executor.unload_weights()
                executor.__dict__.pop("_pinned_host_block", None)   # the registered block goes with its weights
                if self.context._active_component == component_name:
                    self.context._active_component = None

    def transfer_tensor(
        self,
        tensor: Any,
        target_device: str,
        async_transfer: bool = False,
    ) -> Any:
        """
        Transfer tensor to target device.

        Tensor → Tensor.to_device(dev_idx) / Tensor.to_host() (zero torch, uses
        DeviceAllocator under the hood); a value of another type is
        returned unchanged.

        Args:
            tensor: Tensor to transfer (nbxtensor.Tensor)
            target_device: Target device string (e.g., "cuda:0")
            async_transfer: Use non-blocking transfer. Tensor.to_device(...)
                transfers synchronously.

        Returns:
            Tensor on target device (same type as input).
        """
        # Duck-type detection: nbxtensor.Tensor exposes to_device/to_host.
        if hasattr(tensor, 'to_device') and hasattr(tensor, 'to_host'):
            prefix, _, _idx = str(target_device).partition(":")
            if prefix in _ACCELERATOR_PREFIXES:
                dev_idx = int(_idx) if _idx.isdigit() else 0
            elif prefix == "cpu":
                return tensor.to_host()
            else:
                raise ValueError(
                    f"transfer_tensor: {target_device!r} names neither the host "
                    f"nor a known accelerator "
                    f"({', '.join(sorted(_ACCELERATOR_PREFIXES))})")
            return tensor.to_device(dev_idx)

        # Unknown tensor type - return unchanged.
        return tensor

    def transfer_dict(
        self,
        tensors: Dict[str, Any],
        target_device: str,
        async_transfer: bool = False,
    ) -> Dict[str, Any]:
        """
        Transfer all tensors in dict to target device.

        Args:
            tensors: Dict of tensors
            target_device: Target device
            async_transfer: Use non-blocking transfer

        Returns:
            Dict with tensors on target device
        """
        result = {}
        for key, value in tensors.items():
            # Library Tensor (duck-typed: exposes to_device + to_host). For single-GPU
            # (target == current device) transfer_tensor is a no-op
            # (Tensor.to_device returns self when already on device).
            if hasattr(value, 'to_device') and hasattr(value, 'to_host'):
                result[key] = self.transfer_tensor(value, target_device, async_transfer)
            elif isinstance(value, dict):
                result[key] = self.transfer_dict(value, target_device, async_transfer)
            else:
                result[key] = value
        return result

    def _release_device_cache(self, device: str) -> None:
        from neurobrix.core.device_utils import device_empty_cache
        device_empty_cache(device)

    def synchronize_device(self, device: str) -> None:
        """Synchronize device (wait for async operations)."""
        device_sync(device)


class TritonStrategy(ExecutionStrategy):
    """ExecutionStrategy whose tensor transfers + device sync are
    NBXTensor-native (no torch). Subclass for each placement strategy on
    the triton path."""

    def transfer_tensor(self, tensor: Any, target_device: str, async_transfer: bool = False) -> Any:
        """A library Tensor (or a quantized one: what moves itself) on `target_device`; anything else (a python scalar carried
        in an input dict) unchanged."""
        return to_named_device(tensor, target_device) if hasattr(tensor, "to_device") and getattr(getattr(tensor, "device", None), "kind", None) is not None \
            else tensor

    def transfer_model_output(self, model_output: Any, state_tensor: Any) -> Any:
        """A component's output on the card of the loop's state, which stays where the loop began: the same tensor where
        it is there already."""
        return self.transfer_tensor(model_output, str(state_tensor.device))

    def transfer_dict(
        self,
        tensors: Dict[str, Any],
        target_device: str,
        async_transfer: bool = False,
    ) -> Dict[str, Any]:
        """Recursively move NBXTensor values in a dict to `target_device`.
        Same shape as `ExecutionStrategy.transfer_dict` above, through `to_named_device`."""
        result: Dict[str, Any] = {}
        for key, value in tensors.items():
            if isinstance(value, dict):
                result[key] = self.transfer_dict(value, target_device, async_transfer)
            else:
                result[key] = self.transfer_tensor(value, target_device, async_transfer)
        return result

    def _release_device_cache(self, device: str) -> None:
        _nbx_memory.release_cached()

    # wait for `device` (the current one when it names no accelerator), the current device restored after
    synchronize_device = staticmethod(synchronize_named)
