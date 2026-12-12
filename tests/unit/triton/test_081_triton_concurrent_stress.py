"""16-request concurrent stress and parity tests for Triton ContinuousBatchScheduler (zero torch)."""
from __future__ import annotations

import sys
import tempfile

import numpy as np

from neurobrix.triton.flow.continuous_scheduler import ContinuousBatchScheduler, RadixPrefixTrie
from neurobrix.triton.kv_host_tier import L3PageStore


def _greedy_oracle(prompt, max_new_tokens, eos_token_id=99):
    seq = list(prompt)
    out = []
    for _ in range(max_new_tokens):
        tok = eos_token_id if len(seq) >= 24 else ((seq[-1] * 3 + len(seq)) % 17) + 1
        out.append(tok)
        seq.append(tok)
        if tok == eos_token_id:
            break
    return out


def test_081_triton_16_request_concurrent_stress_and_parity():
    radix = RadixPrefixTrie(max_entries=64)
    evicted = []
    with tempfile.TemporaryDirectory() as td:
        l3 = L3PageStore(td)

        def on_evict(req):
            payload = np.full((1, max(1, req.kv_tokens)), len(req.generated), dtype=np.float32)
            l3.put(req.prompt_ids + req.generated, payload)
            evicted.append(req.request_id)

        sched = ContinuousBatchScheduler(
            max_batch_size=4,
            kv_budget_tokens=20,
            chunk_size=4,
            max_skips=4,
            radix_cache=radix,
            on_kv_evict=on_evict,
        )
        prompts = {}
        for i in range(16):
            shared = [1, 2, 3, 4] if i % 2 == 0 else [5, 6, 7, 8]
            p = shared + [10 + (i % 5), 20 + i]
            prompts[f"req_{i}"] = p
            sched.submit(f"req_{i}", p, max_new_tokens=10, eos_token_id=99, priority=i % 3)

        prefill_calls = []

        def prefill_fn(req, chunk):
            prefill_calls.append((req.request_id, chunk.start, chunk.end))

        def decode_fn(_req, seq):
            return 99 if len(seq) >= 24 else ((seq[-1] * 3 + len(seq)) % 17) + 1

        for _ in range(10000):
            if not (sched.waiting or sched.active):
                break
            sched.step(prefill_fn, decode_fn)

        results = {rid: list(req.generated) for rid, req in sched.completed.items()}
        assert len(results) == 16
        assert sched.active_pins == 0
        assert not sched.waiting and not sched.active
        assert prefill_calls
        for rid, gen in results.items():
            assert gen == _greedy_oracle(prompts[rid], max_new_tokens=10, eos_token_id=99)
        l3.close()
    assert "torch" not in sys.modules


def test_continuous_scheduler_prefix_affinity_and_starvation_guard():
    radix = RadixPrefixTrie(max_entries=32)
    radix.insert([1, 2, 3, 4], [0])
    sched = ContinuousBatchScheduler(max_batch_size=1, kv_budget_tokens=64, chunk_size=4, max_skips=2, radix_cache=radix)

    sched.submit("other_first", [9, 8, 7, 6], max_new_tokens=1)
    sched.submit("hit_1", [1, 2, 3, 4, 10], max_new_tokens=1)
    sched.submit("hit_2", [1, 2, 3, 4, 11], max_new_tokens=1)
    sched.submit("hit_3", [1, 2, 3, 4, 12], max_new_tokens=1)

    order = []

    def prefill_fn(req, _chunk):
        order.append(req.request_id)

    def decode_fn(req, _seq):
        if req.request_id not in order:
            order.append(req.request_id)
        return 7

    for _ in range(64):
        if not (sched.waiting or sched.active):
            break
        sched.step(prefill_fn, decode_fn)

    assert len(sched.completed) == 4
    # hit_1/hit_2 match the cached prefix first, then other_first is protected by max_skips=2 before hit_3
    assert order[:2] == ["hit_1", "hit_2"]
    assert order.index("other_first") < order.index("hit_3")
    assert sched.active_pins == 0
