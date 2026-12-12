"""Triton ContinuousBatchScheduler combining chunked prefill, radix prefix affinity, and L3 spill hooks (zero torch)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PrefillChunk:
    """Contiguous prompt slice scheduled as one prefill step."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def plan_prefill_chunks(
    prompt_len: int,
    *,
    cached_prefix_len: int = 0,
    chunk_size: int = 128,
) -> List[PrefillChunk]:
    """Split the uncached prompt suffix `[cached_prefix_len, prompt_len)` into fixed-size chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    start = max(0, min(int(cached_prefix_len), int(prompt_len)))
    total = int(prompt_len)
    if start >= total:
        return []
    return [PrefillChunk(pos, min(total, pos + chunk_size)) for pos in range(start, total, chunk_size)]


class RadixTrieNode:
    """Single node in `RadixPrefixTrie` with pin refcounting."""

    __slots__ = ("children", "slot_ids", "pin_count")

    def __init__(self) -> None:
        self.children: Dict[int, "RadixTrieNode"] = {}
        self.slot_ids: List[int] = []
        self.pin_count: int = 0


class RadixPrefixTrie:
    """In-memory radix prefix trie tracking cached token prefixes and active request pins."""

    def __init__(self, max_entries: int = 1024) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self.max_entries = int(max_entries)
        self.root = RadixTrieNode()
        self._node_count = 0

    def match_prefix(self, tokens: Sequence[int]) -> Tuple[List[int], int]:
        """Return `(slot_ids, matched_len)` for the longest cached prefix of `tokens`."""
        node = self.root
        matched = 0
        best_slots: List[int] = []
        for tok in tokens:
            nxt = node.children.get(int(tok))
            if nxt is None:
                break
            node = nxt
            matched += 1
            if node.slot_ids:
                best_slots = list(node.slot_ids)
        return best_slots, matched

    def insert(self, tokens: Sequence[int], slot_ids: Sequence[int]) -> RadixTrieNode:
        """Insert `tokens` into the trie and attach `slot_ids` at the terminal node."""
        node = self.root
        for tok in tokens:
            key = int(tok)
            child = node.children.get(key)
            if child is None:
                child = RadixTrieNode()
                node.children[key] = child
                self._node_count += 1
            node = child
        node.slot_ids = [int(s) for s in slot_ids]
        return node

    def pin(self, node: RadixTrieNode) -> None:
        node.pin_count += 1

    def unpin(self, node: RadixTrieNode) -> None:
        if node.pin_count > 0:
            node.pin_count -= 1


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
    pinned_node: Optional[RadixTrieNode] = None
    kv_tokens: int = 0
    preemptions: int = 0
    skips: int = 0
    finished: bool = False


class ContinuousBatchScheduler:
    """Longest-prefix-first scheduler with chunked prefill, starvation guard, and KV preemption."""

    def __init__(
        self,
        *,
        max_batch_size: int = 8,
        kv_budget_tokens: int = 2048,
        chunk_size: int = 128,
        max_skips: int = 4,
        radix_cache: Optional[RadixPrefixTrie] = None,
        on_kv_evict: Optional[Callable[[SchedulerRequest], None]] = None,
    ) -> None:
        if max_batch_size <= 0 or kv_budget_tokens <= 0:
            raise ValueError("max_batch_size and kv_budget_tokens must be > 0")
        self.max_batch_size = int(max_batch_size)
        self.kv_budget_tokens = int(kv_budget_tokens)
        self.chunk_size = int(chunk_size)
        self.max_skips = max(1, int(max_skips))
        self.radix = radix_cache if radix_cache is not None else RadixPrefixTrie(max_entries=1024)
        self._on_kv_evict = on_kv_evict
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
        eos_token_id: Optional[int] = 2,
        priority: int = 0,
        max_new_tokens: int = 16,
    ) -> SchedulerRequest:
        """Register a request, probe Radix prefix, and plan chunked prefill."""
        tokens = [int(t) for t in prompt_ids]
        _slots, matched_len = self.radix.match_prefix(tokens)
        chunks = plan_prefill_chunks(len(tokens), cached_prefix_len=matched_len, chunk_size=self.chunk_size)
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
        return len(self.waiting)

    def running_count(self) -> int:
        return len(self.active)

    def active_kv_tokens(self) -> int:
        return sum(r.kv_tokens for r in self.active)

    def prioritize_waiting(self) -> List[SchedulerRequest]:
        """Sort waiting queue by starvation-safe longest matched prefix, priority, and arrival."""
        if not self.waiting:
            return []
        oldest = min(self.waiting, key=lambda r: r.arrival_seq)
        if oldest.skips >= self.max_skips:
            rest = [r for r in self.waiting if r is not oldest]
            rest.sort(key=lambda r: (-r.matched_prefix_len, -r.priority, r.arrival_seq))
            self.waiting = [oldest] + rest
        else:
            self.waiting.sort(key=lambda r: (-r.matched_prefix_len, -r.priority, r.arrival_seq))
        return list(self.waiting)

    def preempt_if_over_budget(self) -> bool:
        """Preempt lowest-priority active request when KV budget is exceeded."""
        if self.active_kv_tokens() > self.kv_budget_tokens:
            return self._preempt_one()
        return False

    def mark_decoded(self, request_id: str, token_id: Optional[int] = None) -> None:
        """Record one decoded token and retire the request when complete."""
        for i, req in enumerate(self.active):
            if req.request_id != request_id:
                continue
            hit_eos = False
            if token_id is not None:
                req.generated.append(int(token_id))
                hit_eos = req.eos_token_id is not None and int(token_id) == req.eos_token_id
            req.decoded_count += 1
            req.kv_tokens += 1
            if req.decoded_count >= req.max_new_tokens or hit_eos:
                req.finished = True
                self._unpin_request(req)
                self.radix.insert(req.prompt_ids + req.generated, [req.arrival_seq])
                self.active.pop(i)
                self.completed[req.request_id] = req
            return

    def _pin_request(self, req: SchedulerRequest) -> None:
        node = self.radix.insert(req.prompt_ids + req.generated, [req.arrival_seq])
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
        if self._on_kv_evict is not None and victim.kv_tokens > 0:
            self._on_kv_evict(victim)
        victim.kv_tokens = 0
        victim.prefill_idx = 0
        victim.prefill_chunks = plan_prefill_chunks(
            len(victim.prompt_ids) + len(victim.generated),
            cached_prefix_len=0,
            chunk_size=self.chunk_size,
        )
        victim.preemptions += 1
        self.waiting.append(victim)
        return True

    def _admit_waiting(self) -> None:
        if not self.waiting:
            return
        self.prioritize_waiting()
        while self.waiting and len(self.active) < self.max_batch_size:
            head_arrival = min(r.arrival_seq for r in self.waiting)
            candidate = self.waiting[0]
            if candidate.kv_tokens == 0:
                _, matched = self.radix.match_prefix(candidate.prompt_ids)
                candidate.matched_prefix_len = matched
                candidate.prefill_chunks = plan_prefill_chunks(
                    len(candidate.prompt_ids) + len(candidate.generated),
                    cached_prefix_len=matched,
                    chunk_size=self.chunk_size,
                )
                candidate.kv_tokens = matched
            if self.active and self.active_kv_tokens() + max(1, candidate.kv_tokens) > self.kv_budget_tokens:
                break
            self.waiting.pop(0)
            for other in self.waiting:
                if other.arrival_seq < candidate.arrival_seq or other.arrival_seq == head_arrival:
                    other.skips += 1
            self._pin_request(candidate)
            self.active.append(candidate)

    def step(
        self,
        prefill_chunk_fn: Callable[[SchedulerRequest, PrefillChunk], Any],
        decode_token_fn: Callable[[SchedulerRequest, List[int]], int],
    ) -> int:
        """Advance decode for ready requests and one prefill chunk for prefilling requests (zero HOL blocking)."""
        self.preempt_if_over_budget()
        self._admit_waiting()
        progressed = 0
        for req in list(self.active):
            if req.prefill_idx >= len(req.prefill_chunks):
                tok = int(decode_token_fn(req, req.prompt_ids + req.generated))
                self.mark_decoded(req.request_id, tok)
                progressed += 1
            else:
                chunk = req.prefill_chunks[req.prefill_idx]
                prefill_chunk_fn(req, chunk)
                req.prefill_idx += 1
                req.kv_tokens += chunk.length
                progressed += 1
        return progressed
