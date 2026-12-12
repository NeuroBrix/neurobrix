"""CPU unit tests for ChunkedPrefillPlanner and HiCacheManager (L1 -> L2 -> L3)."""
from __future__ import annotations

import pytest

from neurobrix.pytorch.core.flow.chunked_prefill import (
    ChunkedPrefillPlanner,
    PrefillDecodeRequest,
)
from neurobrix.pytorch.core.flow.radix_prefix_cache import RadixPrefixCache


def test_chunked_prefill_token_budget_and_decode_interleaving():
    planner = ChunkedPrefillPlanner(max_num_batched_tokens=64, decode_priority=True)
    long_prompt = PrefillDecodeRequest(request_id="req_long", total_prompt_tokens=150)
    active_decode = PrefillDecodeRequest(
        request_id="req_dec", total_prompt_tokens=20, prefilled_tokens=20, pending_decode_tokens=1
    )

    # Step 1: 1 decode token + 63 prefill tokens = 64
    s1 = planner.schedule_step([long_prompt, active_decode])
    assert s1.total_tokens == 64
    assert s1.decode_tokens == 1
    assert s1.prefill_tokens == 63
    assert s1.slices[0].kind == "decode"
    assert s1.slices[1].start_pos == 0 and s1.slices[1].num_tokens == 63
    assert s1.slices[1].is_last_prefill_chunk is False

    # Step 2: another decode token arrives -> 1 decode + 63 prefill = 64
    active_decode.pending_decode_tokens = 1
    s2 = planner.schedule_step([long_prompt, active_decode])
    assert s2.total_tokens == 64
    assert s2.slices[1].start_pos == 63 and s2.slices[1].num_tokens == 63
    assert s2.slices[1].is_last_prefill_chunk is False

    # Step 3: final 24 prefill tokens complete the prompt contiguously (63 + 63 + 24 == 150)
    s3 = planner.schedule_step([long_prompt, active_decode])
    assert s3.total_tokens == 24
    assert s3.slices[0].start_pos == 126 and s3.slices[0].num_tokens == 24
    assert s3.slices[0].is_last_prefill_chunk is True
    assert long_prompt.is_prefill_complete is True

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ChunkedPrefillPlanner(max_num_batched_tokens=0)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        PrefillDecodeRequest(request_id="bad", total_prompt_tokens=10, prefilled_tokens=11)


def test_hicache_l1_l2_l3_demote_promote_exact_fidelity_and_radix_prefetch(tmp_path):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.hicache import HiCacheConfig, HiCacheManager

    torch.manual_seed(99)
    # Each tensor is (4, 16) float32 = 256 bytes.
    # L1 holds 1 tensor (256 B), L2 holds 1 tensor (256 B), L3 spills to disk.
    radix = RadixPrefixCache(max_tokens=32)
    cfg = HiCacheConfig(
        l1_capacity_bytes=256,
        l2_capacity_bytes=256,
        l3_dir=str(tmp_path / "l3_nvme"),
        l1_device="cpu",
    )
    mgr = HiCacheManager(cfg, radix_cache=radix)

    t0 = torch.randn(4, 16, dtype=torch.float32)
    t1 = torch.randn(4, 16, dtype=torch.bfloat16)
    t1_bytes = t1.numel() * t1.element_size()  # 128 B
    t2 = torch.randn(4, 16, dtype=torch.float32)

    mgr.put("0", t0)
    radix.insert([101, 102], [0, 0])
    assert mgr.tier_of("0") == "L1"

    # Put t2 (256 B) -> demotes t0 to L2
    mgr.put("2", t2)
    assert mgr.tier_of("2") == "L1"
    assert mgr.tier_of("0") == "L2"

    # Put t1 (128 B) while L1=256 B -> demotes t2 (256 B) to L2, which demotes t0 to L3!
    mgr.put("1", t1)
    assert t1_bytes == 128
    assert mgr.tier_of("1") == "L1"
    assert mgr.tier_of("2") == "L2"
    assert mgr.tier_of("0") == "L3"
    assert mgr.stats.demotions_l1_l2 == 2
    assert mgr.stats.demotions_l2_l3 == 1

    # Direct get promotes slot 0 from L3 back to L1 with bit-exact equality!
    restored_t0 = mgr.get("0")
    assert mgr.tier_of("0") == "L1"
    assert torch.equal(restored_t0, t0)

    # Retrieve bfloat16 slot 1 (which may have been demoted to L2/L3) bit-exact
    restored_t1 = mgr.get("1")
    assert restored_t1.dtype == torch.bfloat16
    assert torch.equal(restored_t1, t1)

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        HiCacheConfig(l1_capacity_bytes=0, l2_capacity_bytes=256)
