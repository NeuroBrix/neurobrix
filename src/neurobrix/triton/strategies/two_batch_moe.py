"""Two-batch MoE overlap runner and ExpertLoadTracker for Triton strategies (zero torch)."""
from __future__ import annotations

from typing import Callable, Iterable, List, Sequence, Tuple, TypeVar

from neurobrix.triton.flow.batch_overlap import OneBatchAheadPipeline

B = TypeVar("B")
P = TypeVar("P")
R = TypeVar("R")


class ExpertLoadTracker:
    """Tracks per-expert token dispatch counts and routing skew across MoE layers."""

    def __init__(self, num_experts: int):
        if num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {num_experts}")
        self.num_experts = int(num_experts)
        self.counts: List[int] = [0] * self.num_experts

    def record(self, expert_ids: Iterable[int]) -> None:
        """Record dispatched expert indices."""
        for eid in expert_ids:
            idx = int(eid)
            if not (0 <= idx < self.num_experts):
                raise ValueError(f"expert_id {idx} out of range [0, {self.num_experts})")
            self.counts[idx] += 1

    def skew_ratio(self) -> float:
        """Return max/mean dispatch ratio (1.0 when perfectly balanced, 0.0 when empty)."""
        total = sum(self.counts)
        if total == 0:
            return 0.0
        mean = total / float(self.num_experts)
        return max(self.counts) / mean

    def hot_experts(self, top_k: int) -> List[int]:
        """Return the `top_k` most frequently routed expert IDs."""
        return [idx for idx, _c in sorted(enumerate(self.counts), key=lambda kv: (-kv[1], kv[0]))[: max(0, top_k)]]


class TwoBatchMoeRunner:
    """Splits token batches into two microbatches and overlaps preparation with execution."""

    def __init__(self, prepare_fn: Callable[[Sequence[B]], P], execute_fn: Callable[[P], R]):
        self._pipeline = OneBatchAheadPipeline(prepare_fn, execute_fn)

    def run_microbatches(self, batches: Sequence[Sequence[B]]) -> List[R]:
        """Run pre-split microbatches through `OneBatchAheadPipeline`."""
        return self._pipeline.run(batches)

    def run_two_batch(self, items: Sequence[B]) -> Tuple[R, ...]:
        """Split `items` into up to two halves and run via `OneBatchAheadPipeline`."""
        if not items:
            return ()
        if len(items) == 1:
            return tuple(self._pipeline.run([items]))
        mid = len(items) // 2
        return tuple(self._pipeline.run([items[:mid], items[mid:]]))
