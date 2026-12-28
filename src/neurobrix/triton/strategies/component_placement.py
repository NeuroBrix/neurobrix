"""Component Placement Execution Strategy - triton path (NBXTensor, zero torch).

Behavioural duplicate of pytorch/strategies/component_placement.py, rebased on
TritonStrategy. Whole components are distributed across GPUs; activations
move across devices at component boundaries through NBXTensor.to_device
(via the TritonStrategy transfer helpers). Two-modes doctrine: same
contract as the pytorch strategy, NBXTensor compute path.
"""

from .base import TritonStrategy
from .shared_steps import ComponentPlacementLazySteps, ComponentPlacementSteps   # the Triton twin of the PyTorch steps


class ComponentPlacementStrategy(ComponentPlacementSteps, TritonStrategy):
    """Component placement across multiple GPUs (triton path)."""


class ComponentPlacementLazyStrategy(ComponentPlacementLazySteps, ComponentPlacementStrategy):
    """Component placement with lazy weight swapping between phases (triton)."""
