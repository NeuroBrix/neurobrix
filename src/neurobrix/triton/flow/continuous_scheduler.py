"""Triton ContinuousBatchScheduler combining ChunkedPrefill, RadixPrefixCache, and HiCache (zero torch)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from neurobrix.triton.flow.chunked_prefill import ChunkedPrefillPlanner, PrefillChunk
from neurobrix.triton.flow.hicache import HiCacheManager
from neurobrix.triton.flow.radix_prefix_cache import RadixNode, RadixPrefixCache


@dataclass
class SchedulerRequest:
    """Single request tracked by `ContinuousBatchScheduler`."""

    request_id: str
    prompt_ids: List[int]
    max_new_tokens: int
    eos_token_id: Optional[int] = None
    priority: int = 0
    arrival_seq: int = 0
    matched_prefix_len: int = 0
    prefill_chunks: List[PrefillChunk] = field(default_factory=list)
    prefill_idx: int = 0
    generated: List[int] = field(default_factory=list)
    decoded_count: int = 0
    pinned_node: Optional[RadixNode] = None
    kv_tokens: int = 0
    preemptions: int = 0
    finished: bool = False


class ContinuousBatchScheduler:
    """Longest-prefix-first scheduler with chunked prefill, zero HOL decode blocking, and KV preemption."""

    def __init__(
        self,
        *,
        max_batch_size: int = 8,
        kv_budget_tokens: int = 2048,
        chunk_size: int = 128,
        radix_cache: Optional[RadixPrefixCache] = None,
        hicache: Optional[HiCacheManager] = None,
    ):
        if max_batch_size <= 0 or kv_budget_tokens <= 0:
            raise ValueError("max_batch_size and kv_budget_tokens must be > 0")
        self.max_batch_size = int(max_batch_size)
        self.kv_budget_tokens = int(kv_budget_tokens)
        self.chunk_planner = ChunkedPrefillPlanner(chunk_size=chunk_size)
        self.radix = radix_cache if radix_cache is not None else RadixPrefixCache(max_entries=1024)
        self.hicache = hicache
        self._arrival_counter = 0
        self.waiting: List[SchedulerRequest] = []
        self.active: List[SchedulerRequest] = []
        self.completed: Dict[str, SchedulerRequest] = {}
        self.active_pins: int = 0

    def submit(
        self,
        request_id: str,
        prompt_ids: Sequence[int],
        *,
        eos_token_id: int = 2,
        priority: int = 0,
        max_new_tokens: int = 16,
    ) -> SchedulerRequest:
        """Register a request, probe Radix prefix, and plan chunked prefill."""
        tokens = [int(t) for t in prompt_ids]
        _slots, matched_len = self.radix.match_prefix(tokens)
        chunks = self.chunk_planner.plan(tokens, cached_prefix_len=matched_len)
        req = SchedulerRequest(
            request_id=request_id,
            prompt_ids=tokens,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_token_id,
            priority=int(priority),
            arrival_seq=self._arrival_counter,
            matched_prefix_len=matched_len,
            prefill_chunks=chunks,
        )
        self._arrival_counter += 1
        self.waiting.append(req)
        return req

    def waiting_count(self) -> int:
        """Return number of waiting requests."""
        return len(self.waiting)

    def running_count(self) -> int:
        """Return number of active requests."""
        return len(self.active)

    def active_kv_tokens(self) -> int:
        """Return total active KV tokens."""
        return self._used_kv_tokens()

    def prioritize_waiting(self) -> List[SchedulerRequest]:
        """Sort waiting queue by longest matched prefix, priority, and arrival order."""
        self.waiting.sort(key=lambda r: (-r.matched_prefix_len, -r.priority, r.arrival_seq))
        return list(self.waiting)

    def preempt_if_over_budget(self) -> bool:
        """Preempt lowest-priority active request when KV budget is exceeded."""
        if self._used_kv_tokens() > self.kv_budget_tokens:
            return self._preempt_one()
        return False

    def mark_decoded(self, request_id: str, token_id: Optional[int] = None) -> None:
        """Record one decoded token (`token_id=None` counts a token without EOS check) and retire when complete."""
        for i, req in enumerate(self.active):
            if req.request_id == request_id:
                if token_id is not None:
                    req.generated.append(int(token_id))
                    hit_eos = req.eos_token_id is not None and int(token_id) == req.eos_token_id
                else:
                    hit_eos = False
                req.decoded_count += 1
                req.kv_tokens += 1
                if req.decoded_count >= req.max_new_tokens or hit_eos:
                    req.finished = True
                    self._unpin_request(req)
                    self.radix.insert(req.prompt_ids + req.generated, [req.arrival_seq])
                    if self.hicache is not None:
                        self.hicache.put(req.request_id, np.zeros((1, max(1, req.kv_tokens)), dtype=np.float32))
                    self.active.pop(i)
                    self.completed[req.request_id] = req
                return

    def _used_kv_tokens(self) -> int:
        return sum(r.kv_tokens for r in self.active)

    def _pin_request(self, req: SchedulerRequest) -> None:
        seq_toks = req.prompt_ids + req.generated
        node = self.radix.insert(seq_toks, [req.arrival_seq])
        self.radix.pin(node)
        req.pinned_node = node
        self.active_pins += 1

    def _unpin_request(self, req: SchedulerRequest) -> None:
        if req.pinned_node is not None:
            self.radix.unpin(req.pinned_node)
            req.pinned_node = None
            self.active_pins = max(0, self.active_pins - 1)

    def _preempt_one(self) -> bool:
        if len(self.active) <= 1:
            return False
        victim = self.active.pop()
        self._unpin_request(victim)
        if self.hicache is not None and victim.kv_tokens > 0:
            self.hicache.put(victim.request_id, np.zeros((1, max(1, victim.kv_tokens)), dtype=np.float32))
        victim.kv_tokens = 0
        victim.prefill_idx = 0
        victim.prefill_chunks = self.chunk_planner.plan(victim.prompt_ids + victim.generated, cached_prefix_len=0)
        victim.preemptions += 1
        self.waiting.append(victim)
        return True

    def _admit_waiting(self) -> None:
        if not self.waiting:
            return
        self.prioritize_waiting()
        still_waiting: List[SchedulerRequest] = []
        for req in self.waiting:
            if len(self.active) < self.max_batch_size and self._used_kv_tokens() + len(req.prompt_ids) <= self.kv_budget_tokens:
                self._pin_request(req)
                req.kv_tokens = max(req.kv_tokens, len(req.prompt_ids) - sum(c.end - c.start for c in req.prefill_chunks[req.prefill_idx:]))
                self.active.append(req)
            else:
                still_waiting.append(req)
        self.waiting = still_waiting

    def step(
        self,
        prefill_chunk_fn: Callable[[SchedulerRequest, PrefillChunk], None],
        decode_step_fn: Callable[[SchedulerRequest, Sequence[int]], int],
    ) -> int:
        """Execute one scheduler tick: decode ready requests first (zero HOL blocking), then prefill 1 chunk."""
        self.preempt_if_over_budget()
        self._admit_waiting()
        progressed = 0
        # 1. Decode phase first so prefill never blocks active decode tokens.
        for req in list(self.active):
            if req.prefill_idx < len(req.prefill_chunks) or req.finished:
                continue
            if req.max_new_tokens <= 0:
                req.finished = True
                self._unpin_request(req)
                self.active.remove(req)
                self.completed[req.request_id] = req
                progressed += 1
                continue
            if self._used_kv_tokens() + 1 > self.kv_budget_tokens:
                if not self._preempt_one():
                    break
                if req not in self.active:
                    continue
            tok = int(decode_step_fn(req, req.prompt_ids + req.generated))
            self.mark_decoded(req.request_id, tok)
            progressed += 1

        # 2. Prefill at most 1 chunk per prefilling request.
        for req in list(self.active):
            if req.prefill_idx < len(req.prefill_chunks):
                chunk = req.prefill_chunks[req.prefill_idx]
                prefill_chunk_fn(req, chunk)
                req.prefill_idx += 1
                req.kv_tokens += chunk.end - chunk.start
                progressed += 1
        return progressed
