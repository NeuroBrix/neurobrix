"""
Single GPU Execution Strategy

All components execute on a single GPU.

Loading modes (from Prism plan.loading_mode):
- "lazy": Load component weights, execute, unload (one component in memory at a time)
- "eager": Load all components upfront, keep in memory (faster when GPU has headroom)

No tensor transfers needed (all on same device).
This is the fastest strategy when model fits on one GPU.
"""

from typing import Dict, Any, Optional, Set

from .base import ExecutionStrategy, StrategyContext
from neurobrix.pytorch.strategies.shared_steps import SingleGPUSteps   # the steps both branches share


class SingleGPUStrategy(SingleGPUSteps, ExecutionStrategy):
    """
    Single GPU execution with configurable loading mode.

    All components are assigned to the same GPU by Prism.

    Loading modes (DATA-DRIVEN from Prism plan.loading_mode):
    - "lazy": Load/unload per component (default, saves memory)
    - "eager": Load all weights upfront, keep in memory (faster, uses more memory)
    """

    def __init__(self, context: StrategyContext, strategy_name: str = "single_gpu"):
        super().__init__(context, strategy_name)

        # Validate: all components should be on same device
        devices = context.get_all_devices()
        if not devices:
            raise RuntimeError("ZERO FALLBACK: No devices assigned by Prism")
        self.device = devices[0]

        # Loading mode from Prism plan (DATA-DRIVEN)
        # "eager" = load all weights upfront and keep in memory
        self._eager = context.loading_mode == "eager"
        # Eagerness is PER COMPONENT, not global. `single_gpu_lifecycle` is
        # accepted on a budget of `persistent weights + one transient at a
        # time`, and Prism ships the classification on the plan. A transient
        # is released after it has run even in eager mode; without that, the
        # budget the plan was accepted under is not the one it runs under, and
        # the strategy over-plans by exactly the transients it promised to
        # swap. Empty for every other strategy, so their behaviour is
        # unchanged.
        self._transient: frozenset = getattr(context, "transient_components", frozenset()) or frozenset()
        self._loaded_components: Set[str] = set()

    def _keeps(self, component_name: str) -> bool:
        """True when this component stays resident once loaded (plain single_gpu eager keeps all)."""
        if not self._eager or component_name in self._transient:
            return False
        if self.strategy_name == "single_gpu_lifecycle" and self._should_demote_after_phase(component_name):
            return False
        return True

    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Execute component on single GPU.

        Respects loading_mode:
        - "lazy": Load weights, execute (unload handled by flow handler)
        - "persistent": Load once, keep in memory for subsequent calls

        No tensor transfers needed (all on same device).
        """
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(
                f"ZERO FALLBACK: No executor for '{component_name}'"
            )

        # Load weights if not already loaded
        # In eager mode, track what's loaded to avoid redundant loads
        if component_name not in self._loaded_components:
            if not self._load_component_via_cascade(component_name, device=self.device):
                self.load_weights(component_name)
            if self._keeps(component_name):
                self._loaded_components.add(component_name)

        # Prepare inputs (ensure on correct device)
        if inputs:
            inputs = self.prepare_inputs(component_name, inputs)

        # Prefetch next phase/component SSD->RAM while GPU computes current component
        self._prefetch_next_component(component_name, device=self.device)

        # Execute
        outputs = executor.run(inputs or {})

        return outputs

    def unload_weights(self, component_name: str) -> None:
        """
        Unload weights for component.

        In eager mode, skip unloading (keep weights in memory) - EXCEPT for a
        component Prism classified transient, which the lifecycle budget
        assumes is released after use.
        In lazy mode, delegate to base class to actually unload.
        """
        if self._keeps(component_name):
            # Persistent under an eager plan: keep it
            return
        self._loaded_components.discard(component_name)

        # Lazy or transient/mono-phase: release VRAM first, then host RAM
        super().unload_weights(component_name)
        self._demote_component_ram(component_name)


