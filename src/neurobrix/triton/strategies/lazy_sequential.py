"""Lazy Sequential Strategy - triton path (NBXTensor, zero torch).

Behavioural duplicate of pytorch/strategies/lazy_sequential.py. One component
resident at a time; peak GPU = max(single component), not sum(all). The
zero3 sub-strategy CPU-pinning is handled by the NBX weight loader (host
allocation via cudaMallocHost at load time), so the strategy-level pin is a
no-op here - unlike the torch path which pins via torch.Tensor.pin_memory().
"""

import logging
from typing import Dict, Optional, Any, Set

from .base import StrategyContext
from nbxtensor.device import device_names as _device_names
ACCELERATOR_PREFIXES = _device_names().ACCELERATOR_PREFIXES

from .base import TritonStrategy
from .shared_steps import LazySequentialSteps   # the Triton twin of the PyTorch steps
from nbxtensor import memory as _nbx_memory


def _names_accelerator(device: str) -> bool:
    """True when this device string names a GPU with an index.

    The rule this encodes is the docstring of `_execution_device`: the plan
    device rules when it names a GPU, and a CPU-staged component's plan device
    is a weight-STAGING location. Written as `startswith("cuda")` it excluded
    every non-NVIDIA accelerator -- Prism emits `hip:0` for AMD and `mps:0`
    for Apple -- so on those machines the plan device was rejected, the
    executor's device (which keeps the plan's prefix) was rejected too, and
    the strategy raised ZERO FALLBACK on hardware that has a GPU.
    """
    prefix, _, idx = str(device).partition(":")
    return prefix in ACCELERATOR_PREFIXES and idx.isdigit()

logger = logging.getLogger(__name__)


class LazySequentialStrategy(LazySequentialSteps, TritonStrategy):
    """Sequential component execution with lazy weight loading (triton path)."""

    def execute_component(
        self,
        component_name: str,
        phase: str = "loop",
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for '{component_name}'")

        if component_name not in self._loaded_components:
            if not self._load_component_via_cascade(component_name):
                self.load_weights(component_name)
            self._loaded_components.add(component_name)

        # zero3 sub-strategy: NBX weight loader already allocates host
        # weights in pinned memory (cudaMallocHost) for fast DMA - no
        # torch.pin_memory() needed. Mark as handled.
        comp_strategy = self._get_component_strategy(component_name)
        if comp_strategy in ("zero3", "expert_store"):
            if comp_strategy == "expert_store" and component_name not in self._pinned_components:
                from .expert_store import pin_with_stacked_experts
                pin_with_stacked_experts(executor, lambda: None)
            self._pinned_components.add(component_name)

        # Ensure inputs on the component's EXECUTION device (no-op when
        # already there) - see _execution_device for the CPU-staged rule.
        if inputs:
            inputs = self.transfer_dict(
                inputs, self._execution_device(component_name))

        self._prefetch_next_component(component_name)
        return executor.run(inputs or {})

    def _execution_device(self, component_name: str) -> str:
        """Execution device for a component. The plan device rules when
        it names a GPU; for a CPU-staged lazy component the plan device
        ('cpu', no GPU index) is a WEIGHT-STAGING location, never an
        execution device - NBX kernels are GPU-only, so the triton
        weight loader resolved the actual GPU at load time and persisted
        it on the executor (graph_executor CPU-staged branch). Inputs
        follow the executor, not the staging plan: transferring them to
        'cpu' handed the Wan VAE a host tensor at aten.convolution::0
        (P-WARM-TRITON-VIDEO, 2026-08-15)."""
        device = str(self._get_component_device(component_name))
        if _names_accelerator(device):
            return device
        ex = self.context.component_executors.get(component_name)
        ex_device = str(getattr(ex, "device", ""))
        if _names_accelerator(ex_device):
            return ex_device
        raise RuntimeError(
            f"ZERO FALLBACK: '{component_name}' resolved no GPU execution "
            f"device (plan device {device!r} carries no GPU index and "
            f"executor.device={ex_device!r}) - NBX kernels are GPU-only; "
            f"the weight loader must resolve the GPU before inputs can "
            f"be placed.")


    def prepare_inputs(
        self,
        component_name: str,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self.transfer_dict(
            inputs, self._execution_device(component_name))


    def install_for_executor(self, component_name: str, executor) -> None:
        """Engage the FULL zero3 machinery for a zero3-mapped
        sub-component - R30 mirror of the compiled LazySequential
        wiring. Without it, the triton multi-device path grinds every
        CPU-weighted mm through host contiguous materializations
        instead of the block ratchet (measured: the qwen3vl pinned
        triton cell crawled for 3 h inside _contiguous_cpu under
        wrappers.mm - the 2026-08-18 SIGABRT stack). The Zero3Strategy
        brick already carries the triton leg (NBX pinning is loader-
        side; ratchet/prefetch/flip all have is_triton branches -
        proven on Qwen3-Coder-30B under lazy_sequential)."""
        if self._get_component_strategy(component_name) not in ("zero3", "expert_store"):
            return
        if getattr(self, "_zero3_brick", None) is None:
            from .zero3 import Zero3Strategy
            self._zero3_brick = Zero3Strategy(
                self.context, strategy_name="triton_lazy_sequential+zero3")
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
        release its ExpertStore BEFORE executor.unload_weights() unmaps shard files."""
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.uninstall_for_executor(component_name, executor)
        self._loaded_components.discard(component_name)
        self._pinned_components.discard(component_name)


    def cleanup(self) -> None:
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.cleanup()
        self._loaded_components.clear()
        self._pinned_components.clear()
        _nbx_memory.release_cached()
