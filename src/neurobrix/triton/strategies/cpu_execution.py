"""CPU Execution Strategy — triton path (NBXTensor, zero torch).

Behavioural duplicate of pytorch/strategies/cpu_execution.py. All components
on host. NOTE: NBX Triton kernels are GPU-only; a true Triton-CPU compute
backend is a separate workstream. This class preserves the strategy contract
(device routing to "cpu") torch-free so the triton branch is complete; the
runtime surfaces a clear error if GPU-less NBX compute is actually invoked.
"""

from typing import Dict, Any, Optional, Set

from .base import StrategyContext
from .base import TritonStrategy
from .shared_steps import CPUExecutionSteps, execute_whole_component   # the Triton twin of the PyTorch steps


class CPUExecutionStrategy(CPUExecutionSteps, TritonStrategy):
    """All components execute on the host (triton-path contract mirror)."""

    execute_component = execute_whole_component


