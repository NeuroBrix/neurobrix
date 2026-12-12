"""Unified ContinuousBatchScheduler (PyTorch branch) matching CANONICAL_081_TWIN_CONTRACT."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from neurobrix.core.state.chunked_prefill import (
    ChunkedPrefillPlanner,
    PrefillDecodeRequest,
    SchedulerStep,
)
from neurobrix.core.state.radix_prefix_cache import RadixNode, RadixPrefixCache


@dataclass
class QueuedRequest:
    """Scheduled or waiting inference request tracked by `ContinuousBatchScheduler`."""

    request_id: str
    prompt_tokens: Sequence[int]
    max_new_tokens: int = 16
    eos_token_id: Optional[int] = None
    priority: int = 0
    arrival_order: int = 0
    generated_tokens: int = 0
    cached_prefix_tokens: int = 0
    preemptions: int = 0
    hit_eos: bool = False

    def __post_init__(self) -> None:
        self.prompt_tokens = tuple(int(t) for t in self.prompt_tokens)
        self.state = PrefillDecodeRequest(
            request_id=self.request_id,
            total_prompt_tokens=len(self.prompt_tokens),
        )

    @property
    def kv_tokens_used(self) -> int:
        return self.state.prefilled_tokens + self.generated_tokens

    @property
    def is_finished(self) -> bool:
        if self.max_new_tokens <= 0:
            return True
        return self.state.is_prefill_complete and (
            self.hit_eos or self.generated_tokens >= self.max_new_tokens
        )


class ContinuousBatchScheduler:
    """Unified token-budget continuous batching scheduler with cache-aware routing."""

    def __init__(
        self,
        max_num_batched_tokens: int,
        max_active_kv_tokens: int,
        *,
        radix_cache: Optional[RadixPrefixCache] = None,
        hicache: Optional[Any] = None,
    ) -> None:
        if int(max_num_batched_tokens) < 1:
            raise ValueError(f"ZERO FALLBACK: max_num_batched_tokens must be >= 1, got {max_num_batched_tokens}")
        if int(max_active_kv_tokens) < 1:
            raise ValueError(f"ZERO FALLBACK: max_active_kv_tokens must be >= 1, got {max_active_kv_tokens}")
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.max_active_kv_tokens = int(max_active_kv_tokens)
        self.planner = ChunkedPrefillPlanner(self.max_num_batched_tokens, decode_priority=True)
        self.radix_cache = radix_cache
        self.hicache = hicache
        self._waiting: List[QueuedRequest] = []
        self._running: Dict[str, QueuedRequest] = {}
        self._seq = 0
        self.last_finished: List[str] = []
        self.last_preempted: List[str] = []
        self.pinned_nodes: Dict[str, RadixNode] = {}

    def waiting_count(self) -> int:
        return len(self._waiting)

    def running_count(self) -> int:
        return len(self._running)

    def active_kv_tokens(self) -> int:
        return sum(r.kv_tokens_used for r in self._running.values())

    def submit(
        self,
        request_id: str,
        prompt_ids: Sequence[int],
        *,
        eos_token_id: Optional[int] = None,
        priority: int = 0,
        max_new_tokens: int = 16,
    ) -> QueuedRequest:
        if not prompt_ids:
            raise ValueError("ZERO FALLBACK: prompt_ids must be non-empty")
        if int(max_new_tokens) < 0:
            raise ValueError(f"ZERO FALLBACK: max_new_tokens must be >= 0, got {max_new_tokens}")
        self._seq += 1
        req = QueuedRequest(
            request_id=str(request_id),
            prompt_tokens=tuple(int(t) for t in prompt_ids),
            max_new_tokens=int(max_new_tokens),
            eos_token_id=(int(eos_token_id) if eos_token_id is not None else None),
            priority=int(priority),
            arrival_order=self._seq,
        )
        if req.max_new_tokens > 0:
            self._waiting.append(req)
        else:
            self.last_finished.append(req.request_id)
        return req

    def prioritize_waiting(self) -> List[QueuedRequest]:
        """Sort waiting requests by priority, longest `RadixPrefixCache` hit, then arrival order."""
        if self.radix_cache is not None:
            for req in self._waiting:
                _, matched_len = self.radix_cache.match_prefix(req.prompt_tokens)
                req.cached_prefix_tokens = matched_len
        self._waiting.sort(key=lambda r: (-r.priority, -r.cached_prefix_tokens, r.arrival_order))
        return list(self._waiting)

    def _admit_waiting(self) -> None:
        if not self._waiting:
            return
        self.prioritize_waiting()
        still_waiting: List[QueuedRequest] = []
        reserved_kv = sum(len(r.prompt_tokens) + r.generated_tokens for r in self._running.values())
        for req in self._waiting:
            usable_cached = min(req.cached_prefix_tokens, max(0, len(req.prompt_tokens) - 1))
            req_kv = len(req.prompt_tokens)
            if not self._running or reserved_kv + req_kv <= self.max_active_kv_tokens:
                reserved_kv += req_kv
                req.state.prefilled_tokens = usable_cached
                if self.radix_cache is not None:
                    matched_slots, matched_len = self.radix_cache.match_prefix(req.prompt_tokens)
                    if matched_len > 0:
                        matched_node = self.radix_cache.insert(req.prompt_tokens[:matched_len], matched_slots)
                        self.radix_cache.pin(matched_node)
                        self.pinned_nodes[req.request_id] = matched_node
                self._running[req.request_id] = req
            else:
                still_waiting.append(req)
        self._waiting = still_waiting

    def preempt_if_over_budget(self) -> Optional[QueuedRequest]:
        """Preempt lowest-priority running request back to waiting if KV budget is exceeded."""
        if self.active_kv_tokens() <= self.max_active_kv_tokens or len(self._running) <= 1:
            return None
        victim = sorted(self._running.values(), key=lambda r: (r.priority, -r.arrival_order))[0]
        del self._running[victim.request_id]
        victim.state.prefilled_tokens = 0
        victim.state.pending_decode_tokens = 0
        victim.generated_tokens = 0
        victim.preemptions += 1
        self.last_preempted.append(victim.request_id)
        node = self.pinned_nodes.pop(victim.request_id, None)
        if node is not None and self.radix_cache is not None:
            self.radix_cache.unpin(node)
        self._waiting.append(victim)
        return victim

    def step(
        self,
        prefill_chunk_fn: Callable[[str, int], Any],
        decode_step_fn: Optional[Callable[[str], Any]],
    ) -> SchedulerStep:
        """Admit cache-prioritized requests, enforce KV budget, and execute one scheduled step."""
        self.last_finished = []
        self.last_preempted = []
        self._admit_waiting()
        while self.preempt_if_over_budget() is not None:
            pass
        for req in self._running.values():
            if req.state.is_prefill_complete and not req.is_finished:
                req.state.pending_decode_tokens = 1
        sched = self.planner.schedule_step([r.state for r in self._running.values()], commit=True)
        for sl in sched.slices:
            if sl.kind == "prefill":
                prefill_chunk_fn(sl.request_id, sl.num_tokens)
            elif sl.kind == "decode":
                if decode_step_fn is None:
                    self.mark_decoded(sl.request_id, token_id=None)
                else:
                    emitted = decode_step_fn(sl.request_id)
                    if not isinstance(emitted, int) or isinstance(emitted, bool):
                        raise TypeError(
                            f"ZERO FALLBACK: decode_step_fn must return int token_id, got {type(emitted).__name__}"
                        )
                    self.mark_decoded(sl.request_id, token_id=emitted)
        return sched

    def mark_decoded(self, request_id: str, token_id: Optional[int] = None) -> None:
        """Advance generated count for `request_id` and retire it on EOS or max_new_tokens."""
        rid = str(request_id)
        req = self._running.get(rid)
        if req is None:
            return
        req.generated_tokens += 1
        if token_id is not None and req.eos_token_id is not None and int(token_id) == req.eos_token_id:
            req.hit_eos = True
        if req.is_finished:
            del self._running[rid]
            self.last_finished.append(rid)
            node = self.pinned_nodes.pop(rid, None)
            if node is not None and self.radix_cache is not None:
                self.radix_cache.unpin(node)

