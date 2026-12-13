"""The PyTorch branch's first-block cache host: torch's ops lent to the shared run.

One responsibility: `FirstBlockHostTorch`, a mixin of `CompiledSequence` (the referee branch), whose
`arm_first_block(cache)` plans the shared `FirstBlockRun` (core/flow/first_block_run.py) over the compiled sequence
with torch's tensor operations. Refuses by name a component spread over several devices and a graph with no repeated
block stack. The caller keeps the armed run in `_first_block` (a slot of `CompiledSequence`).
"""
from __future__ import annotations

from typing import Optional

import torch

from neurobrix.core.flow.first_block_cache import FirstBlockCache
from neurobrix.core.flow.first_block_run import TensorFns, plan_first_block_run


def _rel_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L1 distance of two same-shape tensors, the sums taken in fp32."""
    a32, b32 = a.float(), b.float()
    return float((a32 - b32).abs().sum().item()) / (float(b32.abs().sum().item()) or 1.0)


FNS = TensorFns(_rel_l1, torch.add, torch.sub)


class FirstBlockHostTorch:
    def arm_first_block(self, cache: Optional[FirstBlockCache]) -> None:
        """`None` disarms."""
        if cache is not None and self._is_multi_device:
            raise RuntimeError("ZERO FALLBACK: the first-block cache runs on one device; this component is spread "
                               "over several")
        self._first_block = None if cache is None else plan_first_block_run(cache, self.dag, self._ops,
                                                                            self._tensor_id_to_slot, FNS)
