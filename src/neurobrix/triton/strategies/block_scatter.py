"""Block Scatter Execution Strategy — triton path (NBXTensor, zero the vendor reference).

Behavioural duplicate of pytorch/strategies/block_scatter.py. Blocks within a
component are distributed across GPUs (best-fit-decreasing) via the Prism
shard_map; the NBX weight loader places each block's weights on its device
and the triton sequence aligns ops at block boundaries. Source-device
detection uses NBXTensor `_device_idx` (no external tensor library `.device`).
"""

from typing import Dict, Any, Optional, List, Set

from .base import StrategyContext
from .base import TritonStrategy
from .shared_steps import BlockScatterSteps   # the Triton twin of the PyTorch steps


def _nbx_device_str(tensor: Any) -> Optional[str]:
    """cuda:N string for an nbxtensor.Tensor, else None. Zero the vendor reference."""
    dev = getattr(tensor, "device", None)
    if dev is not None and hasattr(dev, "kind"):
        if dev.kind == "cpu":
            return "cpu"
        idx = dev.index if dev.index is not None else 0
        return f"{dev.kind}:{idx}"
    return None


class BlockScatterStrategy(BlockScatterSteps, TritonStrategy):
    """Block scatter execution across multiple GPUs (triton path)."""

