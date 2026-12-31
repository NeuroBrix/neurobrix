"""Single GPU Execution Strategy - triton path (NBXTensor, zero torch).

Behavioural duplicate of `pytorch/strategies/single_gpu.py`, rebased on
`TritonStrategy` so transfers/sync are NBXTensor-native. The logic is
identical (all components on one GPU, lazy/eager/lifecycle loading from the
Prism plan, NeuroTax mono-phase demotion and SSD->RAM cascade); only the
transfer base differs (two-modes doctrine).
"""

from typing import Dict, Any, Optional, Set

from .base import StrategyContext
from .base import TritonStrategy
from .shared_steps import SingleGPUSteps   # the Triton twin of the PyTorch steps


class SingleGPUStrategy(SingleGPUSteps, TritonStrategy):
    """Single GPU execution with configurable loading mode (triton path)."""

    def __init__(self, context: StrategyContext, strategy_name: str = "single_gpu"):
        super().__init__(context, strategy_name)

        devices = context.get_all_devices()
        if not devices:
            raise RuntimeError("ZERO FALLBACK: No devices assigned by Prism")
        self.device = devices[0]

        # Loading mode from Prism plan (DATA-DRIVEN). "eager" keeps persistent
        # weights resident; "lazy" or transient/mono-phase releases after use.
        self._eager = context.loading_mode == "eager"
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
        """Execute component on single GPU with cascade SSD->RAM prefetch for the next phase."""
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for '{component_name}'")

        if component_name not in self._loaded_components:
            if not self._load_component_via_cascade(component_name, device=self.device):
                self.load_weights(component_name)
            if self._keeps(component_name):
                self._loaded_components.add(component_name)

        if inputs:
            inputs = self.prepare_inputs(component_name, inputs)

        self._prefetch_next_component(component_name, device=self.device)
        return executor.run(inputs or {})

    def unload_weights(self, component_name: str) -> None:
        """Lazy or transient/mono-phase releases VRAM first, then host RAM; persistent stays resident."""
        if self._keeps(component_name):
            return
        self._loaded_components.discard(component_name)
        super().unload_weights(component_name)
        self._demote_component_ram(component_name)
