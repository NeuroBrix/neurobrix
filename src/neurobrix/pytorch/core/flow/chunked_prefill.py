"""vLLM V1-style token-budget ChunkedPrefillPlanner (PyTorch branch, torch-free).

Splits long prefill prompts into bounded chunks (`max_num_batched_tokens`) interleaved with
active decode tokens so activation peaks remain bounded and decode requests never stall.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class PrefillDecodeRequest:
    """Mutable scheduling state for one sequence in prefill or decode."""

    request_id: str
    total_prompt_tokens: int
    prefilled_tokens: int = 0
    pending_decode_tokens: int = 0

    def __post_init__(self) -> None:
        if self.total_prompt_tokens < 0:
            raise ValueError(
                f"ZERO FALLBACK: total_prompt_tokens must be >= 0, got {self.total_prompt_tokens}"
            )
        if self.prefilled_tokens < 0 or self.prefilled_tokens > self.total_prompt_tokens:
            raise ValueError(
                f"ZERO FALLBACK: invalid prefilled_tokens={self.prefilled_tokens} "
                f"for total_prompt_tokens={self.total_prompt_tokens}"
            )
        if self.pending_decode_tokens < 0:
            raise ValueError(
                f"ZERO FALLBACK: pending_decode_tokens must be >= 0, got {self.pending_decode_tokens}"
            )

    @property
    def remaining_prefill(self) -> int:
        return self.total_prompt_tokens - self.prefilled_tokens

    @property
    def is_prefill_complete(self) -> bool:
        return self.remaining_prefill == 0


@dataclass(frozen=True)
class ScheduledSlice:
    """One scheduled prefill chunk or decode step inside a planner batch."""

    request_id: str
    kind: str  # "decode" | "prefill"
    start_pos: int
    num_tokens: int
    is_last_prefill_chunk: bool = False


@dataclass(frozen=True)
class SchedulerStep:
    """One token-budgeted batch emitted by `ChunkedPrefillPlanner`."""

    slices: Tuple[ScheduledSlice, ...]
    total_tokens: int
    decode_tokens: int
    prefill_tokens: int


class ChunkedPrefillPlanner:
    """Token-budget scheduler enforcing `total_tokens <= max_num_batched_tokens` per step."""

    def __init__(self, max_num_batched_tokens: int, *, decode_priority: bool = True) -> None:
        if int(max_num_batched_tokens) < 1:
            raise ValueError(
                f"ZERO FALLBACK: max_num_batched_tokens must be >= 1, got {max_num_batched_tokens}"
            )
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.decode_priority = bool(decode_priority)

    @staticmethod
    def _schedule_decode(
        requests: Sequence[PrefillDecodeRequest],
        budget: int,
        slices: List[ScheduledSlice],
        *,
        commit: bool,
    ) -> Tuple[int, int]:
        decode_tokens = 0
        for req in requests:
            if budget <= 0:
                break
            if not (req.is_prefill_complete and req.pending_decode_tokens > 0):
                continue
            take = min(req.pending_decode_tokens, budget)
            slices.append(ScheduledSlice(req.request_id, "decode", req.prefilled_tokens, take))
            if commit:
                req.pending_decode_tokens -= take
            budget -= take
            decode_tokens += take
        return budget, decode_tokens

    @staticmethod
    def _schedule_prefill(
        requests: Sequence[PrefillDecodeRequest],
        budget: int,
        slices: List[ScheduledSlice],
        *,
        commit: bool,
    ) -> Tuple[int, int]:
        prefill_tokens = 0
        for req in requests:
            if budget <= 0:
                break
            rem = req.remaining_prefill
            if rem <= 0:
                continue
            chunk = min(rem, budget)
            slices.append(
                ScheduledSlice(req.request_id, "prefill", req.prefilled_tokens, chunk, chunk == rem)
            )
            if commit:
                req.prefilled_tokens += chunk
            budget -= chunk
            prefill_tokens += chunk
        return budget, prefill_tokens

    def schedule_step(
        self,
        requests: Sequence[PrefillDecodeRequest],
        *,
        commit: bool = True,
    ) -> SchedulerStep:
        """Build one batch within `max_num_batched_tokens`, prioritizing decode tokens by default."""
        budget = self.max_num_batched_tokens
        slices: List[ScheduledSlice] = []
        if self.decode_priority:
            budget, decode_tokens = self._schedule_decode(requests, budget, slices, commit=commit)
            budget, prefill_tokens = self._schedule_prefill(requests, budget, slices, commit=commit)
        else:
            budget, prefill_tokens = self._schedule_prefill(requests, budget, slices, commit=commit)
            budget, decode_tokens = self._schedule_decode(requests, budget, slices, commit=commit)
        return SchedulerStep(
            slices=tuple(slices),
            total_tokens=decode_tokens + prefill_tokens,
            decode_tokens=decode_tokens,
            prefill_tokens=prefill_tokens,
        )
