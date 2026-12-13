"""The Triton branch's first-block cache host: nbxtensor's public ops lent to the shared run.

One responsibility: `FirstBlockHost`, a mixin of `TritonSequence`, whose `arm_first_block(cache)` plans the shared
`FirstBlockRun` (core/flow/first_block_run.py) over the compiled sequence with the library's tensor operations.
Refuses by name a sequence spread over several devices and a graph with no repeated block stack.
"""
from __future__ import annotations

from typing import Optional

import nbxtensor as _nbx

from neurobrix.core.flow.first_block_cache import FirstBlockCache
from neurobrix.core.flow.first_block_run import FirstBlockRun, TensorFns, plan_first_block_run


def _rel_l1(a, b) -> float:
    """Relative L1 distance of two same-shape tensors, the sums taken in fp32."""
    a32, b32 = a.float(), b.float()
    den = float(_nbx.sum(_nbx.abs(b32)).item()) or 1.0
    return float(_nbx.sum(_nbx.abs(_nbx.sub(a32, b32))).item()) / den


FNS = TensorFns(_rel_l1, lambda a, b: _nbx.add(a, b), lambda a, b: _nbx.sub(a, b))


class FirstBlockHost:
    """Mixin of `TritonSequence`."""

    _first_block: Optional[FirstBlockRun] = None

    def arm_first_block(self, cache: Optional[FirstBlockCache]) -> None:
        """`None` disarms."""
        if cache is not None and self._is_multi_device:
            raise RuntimeError("ZERO FALLBACK: the first-block cache runs on one device; this component is spread "
                               "over several")
        self._first_block = None if cache is None else plan_first_block_run(cache, self.dag, self._ops,
                                                                            self._tid_to_slot, FNS)
