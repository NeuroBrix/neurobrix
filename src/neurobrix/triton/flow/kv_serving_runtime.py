"""Opt-in Triton KV-cache & continuous-batching serving runtime (zero torch).

Wires `RadixPrefixCache`, `HiCacheManager`, `KVQuantAdapter`, `ChunkedPrefillPlanner`, and
`ContinuousBatchScheduler` into a single cohesive runtime controller used by `serve`, `run`,
and `TritonLMSession` when any of `--kv-quant`, `--hicache-l2-mb`, `--hicache-l3-dir`, or
`--chunked-prefill-tokens` is enabled. Leaves the default path (`none` / `0`) untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.triton.flow.chunked_prefill import ChunkedPrefillPlanner, PrefillChunk
from neurobrix.triton.flow.continuous_scheduler import ContinuousBatchScheduler, SchedulerRequest
from neurobrix.triton.flow.hicache import HiCacheManager
from neurobrix.triton.flow.kv_quant import ALLOWED_KV_QUANT_MODES, KVQuantAdapter
from neurobrix.triton.flow.radix_prefix_cache import RadixPrefixCache


@dataclass(frozen=True)
class TritonKVServingConfig:
    """Validated opt-in KV-cache & serving options from CLI."""

    kv_quant: str = "none"
    hicache_l2_mb: int = 0
    hicache_l3_dir: Optional[str] = None
    chunked_prefill_tokens: int = 0

    @property
    def enabled(self) -> bool:
        return (
            self.kv_quant != "none"
            or self.hicache_l2_mb > 0
            or bool(self.hicache_l3_dir)
            or self.chunked_prefill_tokens > 0
        )


def validate_kv_serving_config(
    *,
    kv_quant: str = "none",
    hicache_l2_mb: int = 0,
    hicache_l3_dir: Optional[str] = None,
    chunked_prefill_tokens: int = 0,
) -> TritonKVServingConfig:
    """Validate opt-in KV/HiCache/chunked-prefill options; refuses 2-bit and negative bounds."""
    mode = str(kv_quant or "none")
    if mode in ("int2", "2-bit", "2bit"):
        raise ValueError("ZERO FALLBACK: 2-bit / int2 KV quantization is refused")
    if mode not in ALLOWED_KV_QUANT_MODES:
        raise ValueError(f"Unsupported --kv-quant mode {mode!r}; expected one of {ALLOWED_KV_QUANT_MODES}")
    l2_mb = int(hicache_l2_mb or 0)
    if l2_mb < 0:
        raise ValueError(f"ZERO FALLBACK: --hicache-l2-mb must be >= 0, got {l2_mb}")
    chunk_toks = int(chunked_prefill_tokens or 0)
    if chunk_toks < 0:
        raise ValueError(f"ZERO FALLBACK: --chunked-prefill-tokens must be >= 0, got {chunk_toks}")
    return TritonKVServingConfig(
        kv_quant=mode,
        hicache_l2_mb=l2_mb,
        hicache_l3_dir=(str(hicache_l3_dir) if hicache_l3_dir else None),
        chunked_prefill_tokens=chunk_toks,
    )


class TritonKVServingRuntime:
    """Cohesive runtime owning RadixPrefixCache, HiCacheManager, KVQuantAdapter, ChunkedPrefillPlanner, and ContinuousBatchScheduler."""

    def __init__(self, config: TritonKVServingConfig, *, max_batch_size: int = 8):
        self.config = config
        self.kv_quant = KVQuantAdapter(mode=config.kv_quant)
        self.radix = RadixPrefixCache()
        self.hicache = HiCacheManager(
            l3_dir=config.hicache_l3_dir,
            l2_capacity_bytes=max(0, config.hicache_l2_mb) * 1024 * 1024,
        )
        self.prefill_planner = (
            ChunkedPrefillPlanner(chunk_size=config.chunked_prefill_tokens)
            if config.chunked_prefill_tokens > 0
            else None
        )
        self.scheduler = ContinuousBatchScheduler(
            max_batch_size=max_batch_size,
            chunk_size=config.chunked_prefill_tokens or 512,
            radix_cache=self.radix,
            hicache=self.hicache,
        )

    def match_prefix(self, token_ids: Sequence[int]) -> Tuple[int, Optional[Any]]:
        """Look up longest cached prefix in RadixPrefixCache + HiCacheManager."""
        slot_ids, matched_len = self.radix.match_prefix(token_ids)
        if matched_len <= 0 or not slot_ids:
            return 0, None
        payload = self.hicache.get(str(slot_ids[0]))
        return (matched_len, payload) if payload is not None else (0, None)

    def store_prefix(self, token_ids: Sequence[int], slot_id: int, arr: np.ndarray) -> None:
        """Insert `arr` into HiCacheManager under `slot_id` and register `token_ids` in RadixPrefixCache."""
        self.hicache.put(str(slot_id), arr)
        self.radix.insert(token_ids, [int(slot_id)])

    def plan_prefill_chunks(self, token_ids: Sequence[int], cached_prefix_len: int = 0) -> List[PrefillChunk]:
        """Split uncached prompt tokens into bounded chunks when `--chunked-prefill-tokens` is active."""
        if self.prefill_planner is None:
            return [PrefillChunk(start=cached_prefix_len, end=len(token_ids), token_ids=tuple(int(t) for t in token_ids[cached_prefix_len:]), is_last=True)]
        return self.prefill_planner.plan(token_ids, cached_prefix_len=cached_prefix_len)

    def enqueue_sequence(self, seq_id: str, prompt_tokens: Sequence[int], max_new_tokens: int) -> SchedulerRequest:
        """Submit a sequence to ContinuousBatchScheduler."""
        return self.scheduler.submit(seq_id, prompt_tokens, max_new_tokens=max_new_tokens)


def build_kv_serving_runtime_from_args(args: Any) -> Optional[TritonKVServingRuntime]:
    """Validate CLI args and return `TritonKVServingRuntime` if any opt-in flag is active, else `None`."""
    cfg = validate_kv_serving_config(
        kv_quant=getattr(args, "kv_quant", "none"),
        hicache_l2_mb=getattr(args, "hicache_l2_mb", 0),
        hicache_l3_dir=getattr(args, "hicache_l3_dir", None),
        chunked_prefill_tokens=getattr(args, "chunked_prefill_tokens", 0),
    )
    return TritonKVServingRuntime(cfg) if cfg.enabled else None
