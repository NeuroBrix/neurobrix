"""Unified opt-in serving KV runtime coordinator (PyTorch branch).

Wires `RadixPrefixCache`, `HiCacheManager`, `KVQuantAdapter`, `ChunkedPrefillPlanner`,
and `ContinuousBatchScheduler` behind explicit opt-in CLI/engine configuration while
leaving the default (`kv_quant=none`, `hicache_l2_mb=0`, `hicache_l3_dir=None`,
`chunked_prefill_tokens=0`) path untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

from neurobrix.pytorch.core.flow.chunked_prefill import ChunkedPrefillPlanner, PrefillDecodeRequest
from neurobrix.pytorch.core.flow.continuous_scheduler import ContinuousBatchScheduler, QueuedRequest
from neurobrix.pytorch.core.flow.hicache import HiCacheConfig, HiCacheManager
from neurobrix.pytorch.core.flow.kv_quant import ALLOWED_KV_QUANT_MODES, KVQuantAdapter
from neurobrix.pytorch.core.flow.radix_prefix_cache import RadixPrefixCache


@dataclass(frozen=True)
class ServingKVConfig:
    """Validated configuration for opt-in serving KV prefix cache, quantization, and scheduling."""

    kv_quant: str = "none"
    hicache_l2_mb: int = 0
    hicache_l3_dir: Optional[str] = None
    chunked_prefill_tokens: int = 0

    def __post_init__(self) -> None:
        norm = str(self.kv_quant or "none").strip().lower()
        if "2" in norm and ("bit" in norm or norm == "int2"):
            raise ValueError(f"ZERO FALLBACK: 2-bit/int2 kv_quant mode {self.kv_quant!r} is refused")
        if norm not in ALLOWED_KV_QUANT_MODES:
            raise ValueError(
                f"ZERO FALLBACK: unsupported --kv-quant {self.kv_quant!r}; allowed={ALLOWED_KV_QUANT_MODES}"
            )
        object.__setattr__(self, "kv_quant", norm)
        l2_mb = int(self.hicache_l2_mb or 0)
        if l2_mb < 0:
            raise ValueError(f"ZERO FALLBACK: --hicache-l2-mb must be >= 0, got {l2_mb}")
        object.__setattr__(self, "hicache_l2_mb", l2_mb)
        chunk_tok = int(self.chunked_prefill_tokens or 0)
        if chunk_tok < 0:
            raise ValueError(f"ZERO FALLBACK: --chunked-prefill-tokens must be >= 0, got {chunk_tok}")
        object.__setattr__(self, "chunked_prefill_tokens", chunk_tok)
        if self.hicache_l3_dir is not None:
            l3 = str(self.hicache_l3_dir).strip()
            object.__setattr__(self, "hicache_l3_dir", l3 or None)

    @property
    def is_active(self) -> bool:
        return (
            self.kv_quant != "none"
            or self.hicache_l2_mb > 0
            or self.hicache_l3_dir is not None
            or self.chunked_prefill_tokens > 0
        )


class ServingKVRuntime:
    """Coordinates Radix prefix reuse, HiCache L1/L2/L3 tiers, KV quant, chunked prefill, and batch scheduling."""

    def __init__(self, config: ServingKVConfig) -> None:
        self.config = config
        self.quant_adapter = KVQuantAdapter(mode=config.kv_quant)
        self.radix_cache = RadixPrefixCache(max_tokens=131072)
        l2_bytes = int(config.hicache_l2_mb) * 1024 * 1024
        l3_dir = config.hicache_l3_dir
        self.hicache: Optional[HiCacheManager] = (
            HiCacheManager(
                HiCacheConfig(
                    l1_capacity_bytes=max(l2_bytes, 64 * 1024 * 1024),
                    l2_capacity_bytes=l2_bytes,
                    l3_dir=l3_dir,
                )
            )
            if (l2_bytes > 0 or l3_dir is not None)
            else None
        )
        self.scheduler = ContinuousBatchScheduler(
            max_num_batched_tokens=max(1, int(config.chunked_prefill_tokens or 512)),
            max_active_kv_tokens=131072,
            radix_cache=self.radix_cache,
            hicache=self.hicache,
        )
        self.prefill_planner = (
            ChunkedPrefillPlanner(max_num_batched_tokens=config.chunked_prefill_tokens)
            if config.chunked_prefill_tokens > 0
            else None
        )
        self._quant_payloads: Dict[int, Dict[str, Any]] = {}
        self._next_handle = 1

    def prepare_request(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int = 16,
        prefill_chunk_fn: Optional[Callable[[str, int], Any]] = None,
        decode_step_fn: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Admit `request_id`, match any cached KV prefix, and plan prefill chunking."""
        tokens = list(int(t) for t in token_ids)
        slot_ids, matched_len = self.radix_cache.match_prefix(tokens)
        kv_handle = slot_ids[0] if slot_ids else None
        self.scheduler.submit(
            request_id,
            tokens,
            max_new_tokens=max(1, int(max_new_tokens)),
        )
        sched_step = self.scheduler.step(
            prefill_chunk_fn or (lambda _rid, _n: None),
            decode_step_fn,
        )
        prefill_plan = None
        if self.prefill_planner is not None:
            req = PrefillDecodeRequest(
                request_id=request_id,
                total_prompt_tokens=len(tokens),
                prefilled_tokens=int(matched_len),
            )
            prefill_plan = self.prefill_planner.schedule_step([req])
        return {
            "request_id": request_id,
            "scheduler_step": sched_step,
            "matched_prefix_len": int(matched_len),
            "kv_handle": kv_handle,
            "prefill_step": prefill_plan,
            "chunk_tokens": self.config.chunked_prefill_tokens or None,
        }

    def store_kv_prefix(
        self,
        token_ids: Sequence[int],
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> int:
        """Quantize `(k, v)` via `KVQuantAdapter`, store in `HiCacheManager`, and register in `RadixPrefixCache`."""
        handle = self._next_handle
        self._next_handle += 1
        payload = self.quant_adapter.quantize(k, v)
        self._quant_payloads[handle] = payload
        if self.hicache is not None:
            k_obj, v_obj = payload["k"], payload["v"]
            if isinstance(k_obj, torch.Tensor):
                self.hicache.put(f"prefix:{handle}:k", k_obj)
            elif hasattr(k_obj, "data") and isinstance(k_obj.data, torch.Tensor):
                self.hicache.put(f"prefix:{handle}:k", k_obj.data)
            if isinstance(v_obj, torch.Tensor):
                self.hicache.put(f"prefix:{handle}:v", v_obj)
            elif hasattr(v_obj, "data") and isinstance(v_obj.data, torch.Tensor):
                self.hicache.put(f"prefix:{handle}:v", v_obj.data)
        tokens = list(int(t) for t in token_ids)
        self.radix_cache.insert(tokens, [handle] * len(tokens))
        return handle

    def restore_kv_prefix(
        self,
        kv_handle: int,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Restore `(k, v)` for `kv_handle` from `HiCacheManager` and dequantize via `KVQuantAdapter`."""
        payload = self._quant_payloads.get(kv_handle)
        if payload is None:
            return None
        if self.hicache is not None and payload.get("mode") == "none":
            k_t = self.hicache.get(f"prefix:{kv_handle}:k")
            v_t = self.hicache.get(f"prefix:{kv_handle}:v")
            if k_t is not None and v_t is not None:
                return self.quant_adapter.dequantize({"mode": "none", "k": k_t, "v": v_t}, out_dtype=out_dtype)
        return self.quant_adapter.dequantize(payload, out_dtype=out_dtype)

    def complete_request(self, request_id: str, token_id: Optional[int] = None) -> None:
        self.scheduler.mark_decoded(request_id, token_id=token_id)

    def close(self) -> None:
        self._quant_payloads.clear()
        if self.hicache is not None:
            self.hicache.close()
