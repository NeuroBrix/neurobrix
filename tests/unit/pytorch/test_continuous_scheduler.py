"""CPU unit tests for ContinuousBatchScheduler and cache-aware request routing."""
from __future__ import annotations

import pytest

from neurobrix.pytorch.core.flow.continuous_scheduler import ContinuousBatchScheduler
from neurobrix.pytorch.core.flow.radix_prefix_cache import RadixPrefixCache


def test_continuous_scheduler_zero_hol_blocking_and_cache_aware_routing():
    radix = RadixPrefixCache(max_tokens=1024)
    # Seed a 10-token shared prefix (e.g. NBX Code system/repo context)
    shared = list(range(100, 110))
    radix.insert(shared, list(range(10)))

    sched = ContinuousBatchScheduler(
        max_num_batched_tokens=16,
        max_active_kv_tokens=200,
        radix_cache=radix,
    )

    # Admit a short request that completes prefill in step 1 and enters decode
    sched.submit("short_dec", [1, 2, 3, 4], max_new_tokens=3)
    s1 = sched.step(lambda _r, _n: None, lambda _r: 0)
    assert s1.prefill_tokens == 4

    # Now enqueue a huge 64-token prompt AND a cache-hitting request
    sched.submit("huge_32k_like", list(range(500, 564)), max_new_tokens=2)
    sched.submit("nbx_code_hit", shared + [200, 201], max_new_tokens=2)

    # Prioritization puts nbx_code_hit (10 cached tokens) ahead of uncached requests
    ordered = sched.prioritize_waiting()
    assert ordered[0].request_id == "nbx_code_hit"
    assert ordered[0].cached_prefix_tokens == 10

    # Step 2: short_dec MUST get its decode token immediately (zero head-of-line blocking!)
    s2 = sched.step(lambda _r, _n: None, lambda _r: 0)
    assert s2.total_tokens <= 16
    assert s2.decode_tokens == 1
    assert s2.slices[0].request_id == "short_dec" and s2.slices[0].kind == "decode"
    sched.mark_decoded(s2)

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ContinuousBatchScheduler(0, 10)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        sched.submit("empty", [], max_new_tokens=1)


def test_continuous_scheduler_preemption_under_tight_kv_budget():
    sched = ContinuousBatchScheduler(max_num_batched_tokens=8, max_active_kv_tokens=12)
    sched.submit("r1", list(range(10)), max_new_tokens=2)
    sched.submit("r2", list(range(20, 30)), max_new_tokens=2)

    # r1 admitted (max_active_kv_tokens=12 allows r1's 1st chunk; r2 stays waiting until room)
    s1 = sched.step(lambda _r, _n: None, lambda _r: 0)
    assert s1.prefill_tokens == 8
    assert sched.running_count() == 1
    assert sched.waiting_count() == 1

    # Force over-budget state on r1 + r2 and verify preemption recovers cleanly
    sched._running["r2"] = sched._waiting.pop(0)
    sched._running["r2"].state.prefilled_tokens = 6
    victim = sched.preempt_if_over_budget()
    assert victim is not None and victim.request_id == "r2"
    assert victim.preemptions == 1
    assert victim.state.prefilled_tokens == 0
    assert sched.waiting_count() == 1


def test_continuous_scheduler_priority_ordering_in_step() -> None:
    sched = ContinuousBatchScheduler(max_num_batched_tokens=4, max_active_kv_tokens=16)
    sched.submit("low", [1, 2, 3, 4], priority=0, max_new_tokens=1)
    sched.submit("high", [5, 6, 7, 8], priority=10, max_new_tokens=1)
    seen = []
    sched.step(lambda rid, _n: seen.append(rid), lambda _r: 0)
    assert seen[0] == "high"
