"""
Lazy Sequential Strategy - One Component at a Time

Loads one component to GPU, executes, unloads, then next.
Peak GPU memory = max(single component), not sum(all).

When a component within lazy_sequential has zero3 sub-strategy
(from Prism recursive cascade), weights stay on CPU and execute
via CompiledSequence multi-device path.

ZERO HARDCODE: Loading mode from Prism plan.
"""

import logging
import torch
from neurobrix.core.device_utils import device_empty_cache
from typing import Dict, Optional, Any, Set

from .base import ExecutionStrategy, StrategyContext
from neurobrix.pytorch.strategies.shared_steps import LazySequentialSteps   # the steps both branches share

logger = logging.getLogger(__name__)


class LazySequentialStrategy(LazySequentialSteps, ExecutionStrategy):
    """
    Sequential component execution with lazy weight loading.

    Each component loads weights, executes, then unloads to make room
    for the next. Handles mixed per-component strategies: if Prism's
    recursive cascade assigns zero3 to a component, its weights stay
    on CPU with pinned memory.

    Peak GPU = max(single component weight + activation), not sum(all).
    """

    def execute_component(
        self,
        component_name: str,
        phase: str = "loop",
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Execute one component, managing memory for sequential use."""
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(
                f"ZERO FALLBACK: No executor for '{component_name}'"
            )

        # Load weights if not loaded
        if component_name not in self._loaded_components:
            if not self._load_component_via_cascade(component_name):
                self.load_weights(component_name)
            self._loaded_components.add(component_name)

        # If this component has zero3 sub-strategy, pin CPU weights
        comp_strategy = self._get_component_strategy(component_name)
        if comp_strategy in ("zero3", "expert_store") and component_name not in self._pinned_components:
            if comp_strategy == "expert_store":
                from .expert_store import pin_with_stacked_experts
                pin_with_stacked_experts(executor, lambda: self._pin_cpu_weights(component_name, executor))
            else:
                self._pin_cpu_weights(component_name, executor)
            self._pinned_components.add(component_name)

        # Prepare inputs on correct device - required for hybrid CPU+GPU
        # placement where a CPU component consumes the output of a GPU
        # producer (or vice versa). transfer_dict is a no-op when source
        # and target are already the same device.
        if inputs:
            device = self._get_component_device(component_name)
            inputs = self.transfer_dict(inputs, device)

        import os as _os_d
        if _os_d.environ.get("NBX_ZERO3_DIAG") == "1":
            logger.debug(f"[Z3DIAG] lazy.pre-run({component_name}) "
                         f"exec_id={id(executor) & 0xffffff:06x} cb="
                         f"{getattr(executor, '_persistent_pre_op_callback', None) is not None}")
        self._prefetch_next_component(component_name)
        return executor.run(inputs or {})

    def install_for_executor(self, component_name: str, executor) -> None:
        """Engage the FULL zero3 machinery (pinning + block ratchet +
        prefetch hooks) for a zero3-mapped sub-component.

        RuntimeExecutor._ensure_weights_loaded calls this for any component
        whose allocation is zero3 (per-component predicate) - flow handlers
        that drive executor.run directly (LLM prefill) depend on it. Without
        it, the compiled/triton hot loops execute weighted ops against
        CPU-pinned pointers and crash on the first mm (DETTE D1 zero3
        facet - first triggered by Qwen3-Coder-30B under lazy_sequential).
        Delegates to the Zero3Strategy brick: same StrategyContext, and its
        device derivation already understands both allocation formats.
        Idempotent (the brick tracks installed components)."""
        if self._get_component_strategy(component_name) not in ("zero3", "expert_store"):
            return
        if getattr(self, "_zero3_brick", None) is None:
            from .zero3 import Zero3Strategy
            self._zero3_brick = Zero3Strategy(
                self.context, strategy_name="lazy_sequential+zero3")
        self._zero3_brick.install_for_executor(component_name, executor)

    def install_piece(self, component_name: str, kind: str, executor: Any) -> None:
        """A piece of a zero3-mapped component runs under the brick `install_for_executor` gave the component."""
        if self._get_component_strategy(component_name) in ("zero3", "expert_store"):
            self._zero3_brick.install_piece(component_name, kind, executor)

    def uninstall_piece(self, component_name: str, kind: str) -> None:
        if self._get_component_strategy(component_name) in ("zero3", "expert_store"):
            self._zero3_brick.uninstall_piece(component_name, kind)

    def uninstall_for_executor(self, component_name: str, executor: Any = None) -> None:
        """Lifecycle mirror of install_for_executor: tear down the zero3 ratchet and
        release its ExpertStore before executor.unload_weights()."""
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.uninstall_for_executor(component_name, executor)
        self._loaded_components.discard(component_name)
        self._pinned_components.discard(component_name)


    def _pin_cpu_weights(self, component_name: str, executor: Any) -> None:
        """Pin CPU weights for zero3 sub-components - never a unified expert store's experts, which
        are views of the container's files (`expert_store.holds_expert_files`)."""
        weights = getattr(executor, '_weights', None)
        if not weights:
            return
        from .expert_store import holds_expert_files
        if holds_expert_files(self.context.allocations, component_name):
            return

        from .pinned_block import page_locks
        from .zero3 import Zero3Strategy
        brick = getattr(self, "_zero3_brick", None)       # its device derivation reads both allocation forms
        device = brick.exec_device if brick is not None else self._get_component_device(component_name).removeprefix(
            "zero3:")
        block = (Zero3Strategy._pin_host_weights(weights, getattr(executor, "_expert_file_keys", None) or ())
                 if page_locks(device) else None)
        if block is not None:
            executor._pinned_host_block = block
        pinned = int(block is not None and block.pinned)
        total_mb = block.nbytes / 2**20 if pinned else 0.0

        if pinned > 0:
            logger.debug(
                f"[LazySeq] {component_name}: pinned {pinned} CPU weights "
                f"({total_mb:.0f}MB)"
            )

    def prepare_inputs(
        self,
        component_name: str,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Transfer inputs to component's device."""
        device = self._get_component_device(component_name)
        return self.transfer_dict(inputs, device)


    def cleanup(self) -> None:
        """Release all resources (brick teardown first - its ratchet
        holds executor callbacks, gpu_cache and triton streams)."""
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.cleanup()
        self._loaded_components.clear()
        self._pinned_components.clear()
        device_empty_cache(self.exec_device)
