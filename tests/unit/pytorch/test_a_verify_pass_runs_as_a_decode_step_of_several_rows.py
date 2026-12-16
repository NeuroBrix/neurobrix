"""A speculative verify pass is a decode step of n rows where the paged cache takes it (`begin_rows`): the wrapper leaves
prefill mode, and a cache that cannot (quantized, spilled, several sequences, too many rows) is refused by name rather
than run through a different path unannounced. The cells of tests/unit/triton/test_a_verify_pass_runs_as_a_decode_step_
of_several_rows.py translated to torch, plus the paged read and the decode attention against the cache's whole K / V
with the key-value heads repeated (the read it replaces)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache  # noqa: E402


class _Cache:
    num_kv_heads, batch, spilled, kv_quant, max_decode_rows, dtype, host_spill = 2, 1, 0, "none", 5, "float16", None

    def __init__(self):
        self.length = 10

    def get_seq_len(self):
        return self.length


def _wrapper(cache=None, **facts):
    c = cache if cache is not None else _Cache()
    for k, v in facts.items():
        setattr(c, k, v)
    w = object.__new__(KVCacheAttentionWrapper)
    w.config = KVCacheConfig(num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=64,
                             dtype="float16", page_tokens=4)
    w.cache, w._is_prefill, w._call_count, w._num_layers = c, True, 0, 1
    w._num_kv_heads, w._num_heads, w._gqa_group_size, w._position_offset = 2, 0, 0, 0
    w._decode_actual_seq_len = None
    w._chunk_start, w._chunk_real, w._whole_pages, w._chunk_masks = 0, None, False, {}
    return w


def test_a_verify_step_leaves_prefill_mode_and_runs_its_rows():
    w = _wrapper()
    w.begin_rows(3)
    assert w._is_prefill is False and w._rows == 3 and w._position_offset == 10
    w.end_rows()
    assert w._rows == 1


@pytest.mark.parametrize("facts,n", [({"kv_quant": "int8"}, 2), ({"spilled": 4}, 2), ({"batch": 2}, 2),
                                     ({}, 6), ({}, 1), ({"host_spill": object()}, 2)])
def test_a_step_the_cache_cannot_take_is_refused_by_name(facts, n):
    w = _wrapper(**facts)
    assert w.rows_supported(n) is False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a decode step of"):
        w.begin_rows(n)
    assert w._is_prefill is True


@pytest.mark.parametrize("rows,want", [(3, "rows"), (1, "one")])
def test_the_decode_attention_calls_decode_rows_for_several_rows_and_decode_for_one(rows, want):
    calls = []

    class _C(_Cache):
        def decode_rows(self, *a, **k):
            calls.append("rows")
            return "out"

        def decode(self, *a, **k):
            calls.append("one")
            return "out"

    w = _wrapper(_C())
    w._is_prefill, w._rows = False, rows
    x = torch.zeros((1, 2, rows, 4), dtype=torch.float16)
    assert w.intercept_attention(x, x, x, layer_idx=0, k_pre_transposed=False, v_pre_transposed=False) == "out"
    assert calls == [want]


# -- the paged read and the decode attention, on a real cache (fp32 on the host: bitwise) -----------------------------
def _cache(kv_quant="none", kv_heads=2, page_tokens=4):
    cfg = KVCacheConfig(num_layers=2, num_kv_heads=kv_heads, k_head_dim=8, v_head_dim=8, max_cache_len=64,
                        dtype="float32", initial_cache_len=16, page_tokens=page_tokens, kv_quant=kv_quant)
    return PagedKVCache(cfg, page_tokens=page_tokens, async_release=False)


def _old_read(cache, layer, end):
    """The read the paged read replaces: every sequence's pages gathered whole, reshaped, cut, stacked."""
    kp, vp = cache.k_pools[layer], cache.v_pools[layer]
    tpp, n = cache.page_tokens, -(-end // cache.page_tokens)
    ks, vs = [], []
    for t in cache.tables:
        pages = torch.tensor(t.pages[:n], dtype=torch.long)
        ks.append(kp[pages].permute(1, 0, 2, 3).reshape(kp.shape[1], n * tpp, kp.shape[3])[:, :end])
        vs.append(vp[pages].permute(1, 0, 2, 3).reshape(vp.shape[1], n * tpp, vp.shape[3])[:, :end])
    return torch.stack(ks), torch.stack(vs)


@pytest.mark.parametrize("batch", [1, 3])
def test_the_paged_read_is_the_gathered_cache_bit_for_bit(batch):
    torch.manual_seed(0)
    c = _cache()
    for layer in range(2):
        c.update(layer, torch.randn(batch, 2, 11, 8), torch.randn(batch, 2, 11, 8))
    for layer in range(2):
        k, v = c.get_cache(layer)
        k_old, v_old = _old_read(c, layer, 11)
        assert k.shape == (batch, 2, 11, 8) and torch.equal(k, k_old) and torch.equal(v, v_old)


def test_a_decode_step_equals_the_attention_over_the_repeated_heads_bit_for_bit():
    torch.manual_seed(1)
    c = _cache(kv_heads=2)
    c.update(0, torch.randn(1, 2, 9, 8), torch.randn(1, 2, 9, 8))
    q, k, v = torch.randn(1, 6, 1, 8), torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
    out = c.decode(0, q, k, v, 0.25)
    k_full, v_full = _old_read(c, 0, 10)
    ref = F.scaled_dot_product_attention(q, k_full.repeat_interleave(3, dim=1), v_full.repeat_interleave(3, dim=1),
                                         is_causal=False, scale=0.25)
    assert out.shape == (1, 6, 1, 8) and torch.equal(out, ref)
    assert c.lens[0] == 10


def test_a_decode_step_brings_one_position_or_is_refused_by_name():
    c = _cache()
    c.update(0, torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    with pytest.raises(RuntimeError, match="a decode step brings one"):
        c.decode(0, torch.randn(1, 2, 2, 8), torch.randn(1, 2, 2, 8), torch.randn(1, 2, 2, 8), 0.5)


def test_decode_rows_reads_the_whole_cache_and_is_causal_inside_its_rows():
    torch.manual_seed(2)
    c = _cache(kv_heads=2)
    c.update(0, torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8))
    n = 3
    q, k, v = torch.randn(1, 4, n, 8), torch.randn(1, 2, n, 8), torch.randn(1, 2, n, 8)
    out = c.decode_rows(0, q, k, v, 0.3)
    k_full, v_full = _old_read(c, 0, 10)
    k_rep, v_rep = k_full.repeat_interleave(2, dim=1), v_full.repeat_interleave(2, dim=1)
    for i in range(n):                                    # row i: the cache and rows 0..i, as a one-row step would
        ref = F.scaled_dot_product_attention(q[:, :, i:i + 1], k_rep[:, :, :7 + i + 1], v_rep[:, :, :7 + i + 1],
                                             scale=0.3)
        assert torch.allclose(out[:, :, i:i + 1], ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("facts,n,match", [({"kv_quant": "int8"}, 2, "kv_quant"), ({}, 9, "at most"),
                                           ({"spilled": 4}, 2, "spilled")])
def test_decode_rows_refuses_what_the_cache_cannot_take_by_name(facts, n, match):
    c = _cache(kv_quant=facts.get("kv_quant", "none"))
    c.update(0, torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    if "spilled" in facts:
        c.spilled = facts["spilled"]
    with pytest.raises(RuntimeError, match=match):
        c.decode_rows(0, torch.randn(1, 2, n, 8), torch.randn(1, 2, n, 8), torch.randn(1, 2, n, 8), 0.5)


@pytest.mark.parametrize("kv_quant", ["int8", "int4_asymmetric"])
def test_the_quantized_paged_read_dequantizes_what_the_gathered_one_did(kv_quant):
    from neurobrix.pytorch.core.flow.kv_quant import dequantize_kv_slot
    torch.manual_seed(3)
    c = _cache(kv_quant=kv_quant)
    c.update(0, torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8))
    k, v = c.get_cache(0)
    kp, n, tpp = c.k_pools[0], 2, c.page_tokens
    pages = torch.tensor(c.tables[0].pages[:n], dtype=torch.long)
    kq = kp[pages].permute(1, 0, 2, 3).reshape(kp.shape[1], n * tpp, kp.shape[3])[:, :6]
    ks = c.k_scales[0][pages].permute(1, 0, 2).reshape(kp.shape[1], n * tpp)[:, :6]
    kz = c.k_zps[0][pages].permute(1, 0, 2).reshape(kp.shape[1], n * tpp)[:, :6] if kv_quant == "int4_asymmetric" else None
    assert torch.equal(k[0], dequantize_kv_slot(kq, ks, kz, kv_quant, torch.float32))


def test_decode_rows_over_a_cache_with_a_host_spill_is_refused_before_it_writes():
    """Nothing spilled yet, a host spill attached: the step's own reservation could spill past the check and the
    attention would drop the host's positions, so the step is refused before its append (the lengths unchanged)."""
    c = _cache()
    c.update(0, torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    c.host_spill = object()
    lens = dict(c.lens)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: PagedKVCache.decode_rows over a cache with a host spill"):
        c.decode_rows(0, torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8), 0.5)
    assert c.lens == lens and c.spilled == 0
