"""CPU unit tests for validate_kv_runtime_options, kv_quant, and PagedKVCache KVQuant."""
from __future__ import annotations

import logging
import pytest
import torch

from neurobrix.core.state.price import ALLOWED_KV_QUANT_MODES, validate_kv_runtime_options
from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache


def test_validate_kv_runtime_options_refuses_2bit_and_negatives():
    assert ALLOWED_KV_QUANT_MODES == ("none", "int8", "fp8", "int4_asymmetric")
    opts = validate_kv_runtime_options(kv_quant="INT8", hicache_l2_mb=128, chunked_prefill_tokens=64)
    assert opts["kv_quant"] == "int8"
    assert opts["hicache_l2_mb"] == 128
    assert opts["chunked_prefill_tokens"] == 64

    for bad in ("int2", "2-bit", "2bit", "fp4", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_kv_runtime_options(kv_quant=bad)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_kv_runtime_options(hicache_l2_mb=-1)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_kv_runtime_options(chunked_prefill_tokens=-1)


def test_dequantize_kv_slot_refuses_missing_scale_or_zp():
    q = torch.zeros((2, 4), dtype=torch.int8)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        dequantize_kv_slot(q, None, None, "int8", torch.float16)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        dequantize_kv_slot(q.to(torch.uint8), torch.ones((2,), dtype=torch.float32), None, "int4_asymmetric", torch.float16)


@pytest.mark.parametrize("mode", ["int8", "fp8", "int4_asymmetric"])
def test_paged_kv_cache_quantization_reduces_bytes_and_preserves_signal(mode):
    torch.manual_seed(0)
    cfg_ref = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=16, v_head_dim=16,
        max_cache_len=32, dtype="float16", initial_cache_len=16, page_tokens=8,
    )
    cfg_q = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=16, v_head_dim=16,
        max_cache_len=32, dtype="float16", initial_cache_len=16, page_tokens=8, kv_quant=mode,
    )
    ref = PagedKVCache(cfg_ref, page_tokens=8, async_release=False)
    qcache = PagedKVCache(cfg_q, page_tokens=8, async_release=False)

    k = torch.randn(1, 2, 10, 16, dtype=torch.float16)
    v = torch.randn(1, 2, 10, 16, dtype=torch.float16)
    for layer in range(2):
        kr, vr = ref.update(layer, k, v)
        kq, vq = qcache.update(layer, k, v)
        assert kq.shape == kr.shape and vq.shape == vr.shape
        assert torch.nn.functional.cosine_similarity(kq.float().flatten(), kr.float().flatten(), dim=0) > 0.96
        assert torch.nn.functional.cosine_similarity(vq.float().flatten(), vr.float().flatten(), dim=0) > 0.96

    assert qcache.held_bytes() < ref.held_bytes()
    k_whole, _ = qcache.whole_pages(0, 8)
    assert k_whole.shape == (1, 2, 8, 16)
    k_get, _ = qcache.get_cache(0)
    assert k_get.shape == (1, 2, 10, 16)


def test_l3_page_store_logs_warning_on_size_mismatch(tmp_path, caplog):
    import numpy as np
    from neurobrix.pytorch.kv_host_tier import L3PageStore

    store = L3PageStore(str(tmp_path / "l3"))
    store.put([1, 2, 3], np.arange(8, dtype=np.uint8))
    with caplog.at_level(logging.WARNING):
        assert store.get([1, 2, 3], expected_bytes=16) is None
    assert "size mismatch" in caplog.text
    store.close()
