"""Component Placement Execution Strategy — triton path (NBXTensor, zero the vendor reference).

Behavioural duplicate of pytorch/strategies/component_placement.py, rebased on
TritonStrategy. Whole components are distributed across GPUs; activations
move across devices at component boundaries through NBXTensor.to_cuda
(via the TritonStrategy transfer helpers). Two-modes doctrine: same
contract as the pytorch strategy, NBXTensor compute path.
"""

from typing import Dict, Any, Optional

from .base import StrategyContext
from .base import TritonStrategy
from .shared_steps import ComponentPlacementLazySteps, ComponentPlacementSteps   # the Triton twin of the PyTorch steps


class ComponentPlacementStrategy(ComponentPlacementSteps, TritonStrategy):
    """Component placement across multiple GPUs (triton path)."""


    def transfer_model_output(self, model_output: Any, state_tensor: Any) -> Any:
        """Move the model output (NBXTensor) to the state tensor's device for
        the diffusion loop's residual update. NBXTensor device identity is
        carried by `_device_idx` (no external tensor library `.device`)."""
        src_dev = getattr(model_output, "device", None)
        dst_dev = getattr(state_tensor, "device", None)
        src_idx = src_dev.index if src_dev is not None and src_dev.index is not None else 0
        dst_idx = dst_dev.index if dst_dev is not None and dst_dev.index is not None else 0
        if src_idx == dst_idx:
            return model_output
        target_device = f"cuda:{dst_idx}"
        transferred = self.transfer_tensor(model_output, target_device, self.use_async)
        if self.use_async:
            self.synchronize_device(target_device)
        return transferred


class ComponentPlacementLazyStrategy(ComponentPlacementLazySteps, ComponentPlacementStrategy):
    """Component placement with lazy weight swapping between phases (triton)."""
