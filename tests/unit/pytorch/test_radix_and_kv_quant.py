"""CPU unit tests for Brick 3a RadixPrefixCache and Brick 3b INT8 KV cache quantization."""
from __future__ import annotations

import pytest

from neurobrix.pytorch.core.flow.radix_prefix_cache import RadixPrefixCache


def test_radix_longest_prefix_split_pin_and_lru_eviction():
    cache = RadixPrefixCache(max_tokens=10)

    # Insert [1,2,3,4] -> slots [10,11,12,13]
    cache.insert([1, 2, 3, 4], [10, 11, 12, 13])
    assert cache.total_tokens() == 4
    s, l = cache.match_prefix([1, 2, 3, 4, 5])
    assert l == 4
    assert s == [10, 11, 12, 13]

    # Insert diverging branch [1,2,9,8] -> splits edge at [1,2]
    n2 = cache.insert([1, 2, 9, 8], [10, 11, 20, 21])
    assert cache.total_tokens() == 6  # [1,2] + [3,4] + [9,8]
    assert cache.match_prefix([1, 2, 3])[0] == [10, 11, 12]
    assert tuple(cache.match_prefix([1, 2, 9, 8])[0]) == (10, 11, 20, 21)

    # Touch n1 so n2 becomes LRU, then pin n2 so n1 must be evicted instead
    cache.match_prefix([1, 2, 3, 4])
    cache.pin(n2)

    # Inserting 6 new tokens forces eviction of >=2 tokens; n2 is pinned so n1 ([3,4]) is evicted
    n3 = cache.insert([50, 51, 52, 53, 54, 55], [30, 31, 32, 33, 34, 35])
    assert cache.total_tokens() <= 10
    assert cache.match_prefix([1, 2, 9, 8])[1] == 4
    assert cache.match_prefix([1, 2, 3, 4])[1] == 2  # [3,4] evicted

    # Unpin n2 and verify explicit LRU eviction order
    cache.unpin(n2)
    freed = cache.evict(2)
    assert freed >= 2
    assert n3.key[0] == 50

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        RadixPrefixCache(max_tokens=0)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        cache.insert([1, 2], [1])
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        cache.unpin(n2)


def test_int8_kv_quant_cosine_similarity_and_memory_reduction():
    import torch
    import torch.nn.functional as F
    from neurobrix.pytorch.core.flow.kv_quant import (
        KVQuantAdapter,
        dequantize_kv_int8,
        quantize_kv_int8,
    )

    torch.manual_seed(123)
    # Realistic KV shape: (batch=1, heads=8, seq=64, head_dim=128) in FP16
    k = torch.randn(1, 8, 64, 128, dtype=torch.float16)
    v = torch.randn(1, 8, 64, 128, dtype=torch.float16)

    adapter_none = KVQuantAdapter(mode="none")
    p_none = adapter_none.quantize(k, v)
    kn, vn = adapter_none.dequantize(p_none)
    assert kn is k and vn is v
    kn, vn = adapter_none.dequantize(p_none)
    assert torch.equal(kn, k) and torch.equal(vn, v)

    adapter_int8 = KVQuantAdapter(mode="int8")
    p_q = adapter_int8.quantize(k, v)
    raw_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()
    quant_bytes = p_q["k"].nbytes + p_q["v"].nbytes
    # ~50% memory reduction (int8 + 1 fp32 scale per 128-dim head = ~51.6% of fp16)
    assert quant_bytes < raw_bytes * 0.55

    k_rec, v_rec = adapter_int8.dequantize(p_q, out_dtype=torch.float32)
    assert k_rec.dtype == torch.float32 and v_rec.dtype == torch.float32

    cos_k = F.cosine_similarity(k_rec.reshape(-1), k.float().reshape(-1), dim=0).item()
    cos_v = F.cosine_similarity(v_rec.reshape(-1), v.float().reshape(-1), dim=0).item()
    assert cos_k > 0.999
    assert cos_v > 0.999

    # Zero-tensor edge case
    zeros = torch.zeros(1, 4, 8, 32, dtype=torch.float32)
    z_rec = dequantize_kv_int8(quantize_kv_int8(zeros))
    assert torch.equal(z_rec, zeros)

    # Zero 2-bit / invalid mode guard (TG-45782012)
    for bad in ("int2", "2bit", "fp4", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            KVQuantAdapter(mode=bad)



def test_kv_quant_fp8_and_serving_kv_runtime_e2e_cli_wiring(tmp_path):
    from types import SimpleNamespace
    import torch
    import pytest
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_serving_kv_runtime
    from neurobrix.pytorch.core.flow.kv_quant import KVQuantAdapter
    from neurobrix.pytorch.core.flow.serving_kv_runtime import ServingKVConfig, ServingKVRuntime

    # 1. FP8 support + 2-bit refusal
    k = torch.randn(1, 4, 8, 16, dtype=torch.float32)
    v = torch.randn(1, 4, 8, 16, dtype=torch.float32)
    fp8_adapter = KVQuantAdapter(mode="fp8")
    q_payload = fp8_adapter.quantize(k, v)
    k_rec, v_rec = fp8_adapter.dequantize(q_payload, out_dtype=torch.float32)
    assert torch.allclose(k_rec, k, atol=0.35, rtol=0.2)
    assert torch.allclose(v_rec, v, atol=0.35, rtol=0.2)

    for bad in ("int2", "2-bit", "2bit"):
        with pytest.raises(ValueError, match="2-bit|int2|unsupported"):
            ServingKVConfig(kv_quant=bad)

    # 2. CLI parser parity across run, serve, chat
    parser = create_parser()
    for sub in ("run", "serve", "chat"):
        parsed = parser.parse_args([
            sub, "--model", "dummy",
            "--kv-quant", "int8",
            "--hicache-l2-mb", "4",
            "--hicache-l3-dir", str(tmp_path),
            "--chunked-prefill-tokens", "64",
        ])
        assert parsed.kv_quant == "int8"
        assert parsed.hicache_l2_mb == 4
        assert parsed.hicache_l3_dir == str(tmp_path)
        assert parsed.chunked_prefill_tokens == 64

    # 3. Runtime attachment via CLI helper + prefix cache/HiCache/scheduler/prefill E2E
    exec_stub = SimpleNamespace()
    _attach_serving_kv_runtime(exec_stub, parsed, "compiled")
    rt: ServingKVRuntime = exec_stub.serving_kv_runtime
    try:
        handle = rt.store_kv_prefix([10, 20, 30, 40], k, v)
        prep = rt.prepare_request("req-1", [10, 20, 30, 40, 50], max_new_tokens=8)
        assert prep["matched_prefix_len"] == 4
        assert prep["kv_handle"] == handle
        assert prep["chunk_tokens"] == 64
        assert prep["prefill_step"] is not None
        restored = rt.restore_kv_prefix(handle, out_dtype=torch.float32)
        assert restored is not None
        assert torch.allclose(restored[0], k, atol=0.1, rtol=0.1)
        rt.complete_request("req-1", token_id=99)
    finally:
        rt.close()
