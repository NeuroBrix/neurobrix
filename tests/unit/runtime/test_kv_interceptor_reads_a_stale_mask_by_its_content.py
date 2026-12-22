"""The KV-cache interceptor drops a mask that no longer covers the cached keys only when
the mask's own content is the causal pattern - prefill: causal with equal query and key
lengths; decode: every cached key. Any other mask is refused by name (layer, phase,
shape, lengths).

It used to drop ANY such mask and switch to causal attention by its shape alone - the
same guess removed from compiled_ops.standard_attention (a padding mask frozen at the
build length became causal attention silently). What these tests would do if the code
were wrong: the refusal tests would not raise (seen on injection of the old drop).
"""
import pytest
import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig

H, D, T = 2, 4, 5            # heads, head dim, the frozen build extent of the mask


def _wrapper():
    cfg = KVCacheConfig(num_layers=1, num_kv_heads=H, k_head_dim=D, v_head_dim=D,
                        max_cache_len=64, dtype="float32", page_tokens=16, async_release=False)
    return KVCacheAttentionWrapper(cfg, num_heads=H)


def _qkv(s, seed):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, H, s, D, generator=g) for _ in range(3))


def _mask(kind, n=T):
    tri = torch.ones(n, n, dtype=torch.bool).tril()
    if kind == "causal_bool":
        return tri
    if kind == "causal_additive":
        return torch.where(tri, 0.0, torch.finfo(torch.float32).min)
    if kind == "padding":                       # causal AND a padded first key
        m = torch.where(tri, 0.0, float("-inf")); m[:, 0] = float("-inf"); return m
    if kind == "row":                           # a [1, n] key-padding row
        return torch.zeros(1, n)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["causal_bool", "causal_additive"])
def test_prefill_with_a_frozen_causal_mask_is_causal(kind):
    w = _wrapper(); q, k, v = _qkv(9, 0)                       # 9 tokens > frozen 5
    out = w.intercept_attention(q, k, v, attn_mask=_mask(kind), is_causal=False, layer_idx=0,
                                k_pre_transposed=False, v_pre_transposed=False)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6)


@pytest.mark.parametrize("kind", ["padding", "row"])
def test_prefill_with_a_frozen_mask_that_is_not_causal_is_refused(kind):
    w = _wrapper(); q, k, v = _qkv(9, 1)
    with pytest.raises(RuntimeError, match=r"KV interceptor \(layer 0, prefill\).*(not the causal|not a square)"):
        w.intercept_attention(q, k, v, attn_mask=_mask(kind), is_causal=False, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False)


def test_decode_with_a_causal_mask_attends_to_every_cached_key():
    w = _wrapper(); q, k, v = _qkv(6, 2)
    w.intercept_attention(q, k, v, attn_mask=_mask("causal_bool", 6), is_causal=False, layer_idx=0,
                          k_pre_transposed=False, v_pre_transposed=False)      # prefill 6, mask covers
    w.set_decode_mode()
    q1, k1, v1 = _qkv(1, 3)
    out = w.intercept_attention(q1, k1, v1, attn_mask=_mask("causal_bool", 1), is_causal=False,
                                layer_idx=0, k_pre_transposed=False, v_pre_transposed=False)
    kf, vf = torch.cat([k, k1], 2), torch.cat([v, v1], 2)
    assert torch.allclose(out, F.scaled_dot_product_attention(q1, kf, vf), atol=1e-6)


def test_decode_with_a_mask_that_is_not_causal_is_refused():
    """A decode step's own mask carrying a bias (not the 0 / -inf causal pattern)."""
    w = _wrapper(); q, k, v = _qkv(6, 4)
    w.intercept_attention(q, k, v, attn_mask=None, is_causal=True, layer_idx=0,
                          k_pre_transposed=False, v_pre_transposed=False)
    w.set_decode_mode()
    q1, k1, v1 = _qkv(1, 5)
    with pytest.raises(RuntimeError, match=r"KV interceptor \(layer 0, decode\)"):
        w.intercept_attention(q1, k1, v1, attn_mask=torch.full((1, 1), 0.5), is_causal=False, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False)


def test_a_mask_that_covers_the_keys_is_handed_on_when_it_is_causal_and_refused_when_the_steps_after_it_would_lose_it():
    """A padding mask read at the prefill was lost at the first decode step, which reads every cached key."""
    w = _wrapper(); q, k, v = _qkv(T, 6)
    m = _mask("causal_additive")
    out = w.intercept_attention(q, k, v, attn_mask=m, is_causal=False, layer_idx=0,
                                k_pre_transposed=False, v_pre_transposed=False)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=m), atol=1e-6)
    with pytest.raises(RuntimeError, match=r"KV interceptor \(layer 0, prefill\).*not the pattern the KV cache applies"):
        _wrapper().intercept_attention(q, k, v, attn_mask=_mask("padding"), is_causal=False, layer_idx=0,
                                       k_pre_transposed=False, v_pre_transposed=False)


def _frozen_decode_mask(kind, n=T):
    """A mask frozen at the build extent `n`, its leading [3, 3] block what a 3-row decode step's cut keeps."""
    tri = torch.ones(n, n, dtype=torch.bool).tril()
    m = torch.where(tri, 0.0, float("-inf"))
    if kind == "padding":                       # causal AND a padded first key
        m[:, 0] = float("-inf")
    elif kind == "window":                      # causal over a window of 2 keys
        m[torch.ones(n, n, dtype=torch.bool).tril(-2)] = float("-inf")
    elif kind == "bias":                        # causal plus an additive bias on the diagonal
        m.diagonal().fill_(0.5)
    else:
        raise ValueError(kind)
    return m


@pytest.mark.parametrize("kind", ["padding", "window", "bias"])
def test_a_decode_step_s_cut_mask_that_constrains_the_cache_is_refused_by_the_causal_proof(kind):
    """The decode branch cuts the graph's frozen mask to the step's [rows, keys] block, then proves that block causal
    (kv_cache_wrapper: require_causal_frozen_mask on the decode branch): a padding row, a window or a bias in the
    block constrains cached keys the paged read cannot honour, refused by name before the cache is touched. With the
    proof made a no-op each case runs on (red)."""
    w = _wrapper()
    q, k, v = _qkv(6, 7)
    w.intercept_attention(q, k, v, attn_mask=None, is_causal=True, layer_idx=0,
                          k_pre_transposed=False, v_pre_transposed=False)
    w.set_decode_mode()
    q3, k3, v3 = _qkv(3, 8)
    mask = _frozen_decode_mask(kind)
    assert mask.shape[-1] > 3, "the mask must be cut"
    with pytest.raises(RuntimeError, match=r"KV interceptor \(layer 0, decode\).*not the causal"):
        w.intercept_attention(q3, k3, v3, attn_mask=mask, is_causal=False, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False)
