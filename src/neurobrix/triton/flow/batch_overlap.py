"""OneBatchAheadPipeline overlapping prepare_fn(t+1) with execute_fn(t) for Triton flows (zero torch)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Sequence, TypeVar

B = TypeVar("B")
P = TypeVar("P")
R = TypeVar("R")


class OneBatchAheadPipeline:
    """Overlaps preparation of batch `t+1` with execution of batch `t`."""

    def __init__(self, prepare_fn: Callable[[B], P], execute_fn: Callable[[P], R]):
        self.prepare_fn = prepare_fn
        self.execute_fn = execute_fn

    def run(self, batches: Sequence[B]) -> List[R]:
        """Execute all `batches` in order with 1-batch-ahead preparation overlap."""
        if not batches:
            return []
        results: List[R] = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            cur_future = pool.submit(self.prepare_fn, batches[0])
            for idx in range(len(batches)):
                prepared = cur_future.result()
                next_future = pool.submit(self.prepare_fn, batches[idx + 1]) if idx + 1 < len(batches) else None
                results.append(self.execute_fn(prepared))
                cur_future = next_future
        return results
