"""Pipeline Parallel Execution Strategy — triton path (NBXTensor, zero the vendor reference).

Behavioural duplicate of pytorch/strategies/pipeline_parallel.py. Layers are
distributed sequentially across GPUs (greedy fill) via the Prism shard_map;
the NBX weight loader places each layer-range on its device and the triton
sequence crosses GPU boundaries only at the split points. Source-device
detection uses NBXTensor `_device_idx` (no external tensor library `.device`).
"""

from typing import Dict, Any, Optional, List, Set

from .base import StrategyContext
from .base import TritonStrategy
from .block_scatter import _nbx_device_str
from .shared_steps import PipelineParallelSteps   # the Triton twin of the PyTorch steps


class PipelineParallelStrategy(PipelineParallelSteps, TritonStrategy):
    """Pipeline parallel execution across multiple GPUs (triton path)."""


    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for '{component_name}'")

        is_pp = self.is_pp_component(component_name)

        if component_name not in self._loaded_components:
            self._load_pp_weights(component_name)
            self._loaded_components.add(component_name)

        if is_pp and hasattr(executor, '_is_fgp_mode'):
            executor._is_fgp_mode = True

        if inputs:
            inputs = self.prepare_inputs(component_name, inputs)

        return executor.run(inputs or {})

