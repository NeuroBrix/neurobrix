"""Token-budget ChunkedPrefillPlanner for Triton flows (zero torch)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class PrefillChunk:
    """Single bounded prefill chunk `[start:end]` of token IDs."""

    start: int
    end: int
    token_ids: Tuple[int, ...]
    is_last: bool


class ChunkedPrefillPlanner:
    """Splits uncached prompt tokens into bounded chunks for memory-safe prefill."""

    def __init__(self, chunk_size: int = 512):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        self.chunk_size = int(chunk_size)

    def plan(self, token_ids: Sequence[int], cached_prefix_len: int = 0) -> List[PrefillChunk]:
        """Return ordered `PrefillChunk` slices covering `token_ids[cached_prefix_len:]`."""
        if cached_prefix_len < 0 or cached_prefix_len > len(token_ids):
            raise ValueError(f"Invalid cached_prefix_len={cached_prefix_len} for len={len(token_ids)}")
        total = len(token_ids)
        if cached_prefix_len == total:
            return []
        chunks: List[PrefillChunk] = []
        pos = cached_prefix_len
        while pos < total:
            end = min(total, pos + self.chunk_size)
            chunks.append(
                PrefillChunk(
                    start=pos,
                    end=end,
                    token_ids=tuple(int(t) for t in token_ids[pos:end]),
                    is_last=(end == total),
                )
            )
            pos = end
        return chunks

    def run_chunked(
        self,
        token_ids: Sequence[int],
        step_chunk_fn: Callable[[PrefillChunk, T], T],
        initial_state: T,
        *,
        cached_prefix_len: int = 0,
    ) -> Tuple[T, int]:
        """Execute `step_chunk_fn(chunk, state)` sequentially over planned chunks."""
        state = initial_state
        chunks = self.plan(token_ids, cached_prefix_len=cached_prefix_len)
        for chunk in chunks:
            state = step_chunk_fn(chunk, state)
        return state, len(chunks)
