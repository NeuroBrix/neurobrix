"""Unit tests for Triton Brick 3a/3b (RadixPrefixCache + INT8 KV) and Brick 5 (ChunkedPrefill + HiCache)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

import nbxtensor
from neurobrix.triton.flow.chunked_prefill import ChunkedPrefillPlanner
from neurobrix.triton.flow.hicache import HiCacheManager
from neurobrix.triton.flow.kv_quant import KVQuantAdapter
from neurobrix.triton.flow.radix_prefix_cache import RadixPrefixCache


def test_radix_prefix_cache_split_pin_and_lru_eviction():
    cache = RadixPrefixCache(max_entries=2)
    cache.insert([1, 2, 3, 4], [1])
    cache.insert([1, 2, 5, 6], [2])
    slots1, mlen1 = cache.match_prefix([1, 2, 3, 4, 99])
    assert mlen1 == 4 and slots1 == [1]
    cache.insert([9, 10], [3])
    assert cache.total_tokens() > 0
    evicted = cache.evict(2)
    assert evicted >= 2


def test_kv_quant_adapter_int8_roundtrip_and_refuses_2bit():
    with pytest.raises(ValueError):
        KVQuantAdapter(mode="int2")

    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((4, 16), dtype=np.float32)
    x_t = nbxtensor.from_numpy(x_np, device="cpu")

    none_ad = KVQuantAdapter(mode="none")
    p_none = none_ad.quantize(x_t, x_t)
    k_none, _ = none_ad.dequantize(p_none)
    np.testing.assert_array_equal(k_none.numpy(), x_np)

    int8_ad = KVQuantAdapter(mode="int8")
    p_int8 = int8_ad.quantize(x_t, x_t)
    assert p_int8["k"].numpy().dtype == np.int8
    assert p_int8["k_scale"].dtype == np.float32
    rec_k, _ = int8_ad.dequantize(p_int8, out_dtype="float32")
    np.testing.assert_allclose(rec_k.numpy(), x_np, atol=0.04)


def test_chunked_prefill_and_hicache_l1_l2_l3_roundtrip():
    planner = ChunkedPrefillPlanner(chunk_size=3)
    chunks = planner.plan([10, 20, 30, 40, 50, 60, 70], cached_prefix_len=2)
    assert [(c.start, c.end, c.is_last) for c in chunks] == [
        (2, 5, False),
        (5, 7, True),
    ]
    seen, n_chunks = planner.run_chunked(
        [10, 20, 30, 40, 50, 60, 70],
        lambda ch, acc: acc + list(ch.token_ids),
        [],
        cached_prefix_len=2,
    )
    assert n_chunks == 2
    assert seen == [30, 40, 50, 60, 70]

    with tempfile.TemporaryDirectory() as td:
        hc = HiCacheManager(l3_dir=td, l1_capacity=1, l2_capacity=1)
        try:
            a1 = np.arange(16, dtype=np.float32).reshape(2, 8)
            a2 = np.arange(16, 32, dtype=np.float32).reshape(2, 8)
            a3 = np.arange(32, 48, dtype=np.float32).reshape(2, 8)
            hc.put("s1", a1)
            hc.put("s2", a2)
            hc.put("s3", a3)

            assert hc.tier_of("s1") == "l3"
            got = hc.get("s1")
            np.testing.assert_array_equal(got, a1)
            assert hc.tier_of("s1") == "l1"
        finally:
            hc.close()

def test_pr2_cli_flags_fp8_and_end_to_end_runtime(tmp_path: Path):
    from types import SimpleNamespace
    from neurobrix.cli import create_parser
    from neurobrix.triton.flow.kv_serving_runtime import build_kv_serving_runtime_from_args
    from neurobrix.triton.flow.kv_quant import KVQuantAdapter
    import nbxtensor

    parser = create_parser()
    for sub in (["run", "--model", "m"], ["serve", "--model", "m"], ["chat"]):
        ns = parser.parse_args(sub)
        assert ns.kv_quant == "none"
        assert ns.hicache_l2_mb == 0
        assert ns.hicache_l3_dir is None
        assert ns.chunked_prefill_tokens == 0
        ns_set = parser.parse_args([*sub, "--kv-quant", "fp8", "--hicache-l2-mb", "64", "--hicache-l3-dir", str(tmp_path), "--chunked-prefill-tokens", "256"])
        assert ns_set.kv_quant == "fp8"
        assert ns_set.hicache_l2_mb == 64
        assert ns_set.chunked_prefill_tokens == 256

    with pytest.raises(ValueError, match="2-bit"):
        build_kv_serving_runtime_from_args(SimpleNamespace(kv_quant="2-bit", hicache_l2_mb=0, hicache_l3_dir=None, chunked_prefill_tokens=0))

    assert build_kv_serving_runtime_from_args(SimpleNamespace(kv_quant="none", hicache_l2_mb=0, hicache_l3_dir=None, chunked_prefill_tokens=0)) is None

    rt = build_kv_serving_runtime_from_args(SimpleNamespace(kv_quant="fp8", hicache_l2_mb=8, hicache_l3_dir=str(tmp_path), chunked_prefill_tokens=4))
    assert rt is not None
    k = nbxtensor.from_numpy(np.arange(16, dtype=np.float32).reshape(1, 4, 4), device="cpu")
    v = nbxtensor.from_numpy(np.arange(16, dtype=np.float32).reshape(1, 4, 4) * 0.5, device="cpu")
    arr = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    rt.store_prefix([10, 11, 12, 13], 1, arr)
    mlen, cached = rt.match_prefix([10, 11, 12, 13, 14])
    assert mlen == 4
    np.testing.assert_allclose(cached, arr)
    payload = rt.kv_quant.quantize(k, v)
    assert payload["mode"] == "fp8"
    dk, dv = KVQuantAdapter("fp8").dequantize(payload, out_dtype="float32")
    np.testing.assert_allclose(dk.numpy(), k.numpy(), rtol=0.1, atol=0.2)
    chunks = rt.plan_prefill_chunks([1, 2, 3, 4, 5, 6], cached_prefix_len=0)
    assert len(chunks) == 2 and chunks[0].token_ids == (1, 2, 3, 4)
    req = rt.enqueue_sequence("s1", [1, 2, 3], max_new_tokens=4)
    assert req.request_id == "s1"
