"""Which cached keys each decoder layer reads is the container's word, on both branches.

`lm_config` names every self-attention full or sliding, the window, and whether the positions of one image read each
other both ways. The KV caches apply that pattern at the whole prefill, at a prefill chunk over the pages, over host
spilled positions, at a one-token decode and at a verify step of several rows; the graph's own mask must be the same
pattern, and any other mask is refused by name.

The reference of every value here is one plain attention over the whole sequence under the dense mask of the declared
pattern, written out in this file. What these tests do if the code is wrong: a branch that ignores the window (or the
image) at one of its reads differs from the reference; a dropped mask answers instead of raising.
"""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.kv_mask_facts import CAUSAL, LayerMask, layer_masks, reads_every_key

W = 6
LM = {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": W, "use_bidirectional_attention": "vision"}


# ── the facts ────────────────────────────────────────────────────────────────────────────────────────
def test_a_container_that_declares_none_of_the_three_facts_has_causal_layers():
    assert layer_masks({"num_layers": 3}, 3, "x") == (CAUSAL,) * 3


def test_each_layer_gets_the_pattern_its_type_names():
    assert layer_masks(LM, 2, "x") == (LayerMask(W, True), CAUSAL)
    assert layer_masks({**LM, "use_bidirectional_attention": None}, 2, "x") == (LayerMask(W, False), CAUSAL)
    assert LayerMask(W, True).spans([(2, 5)]) == ((2, 5),) and LayerMask(W, False).spans([(2, 5)]) == ()


@pytest.mark.parametrize("change, named", [
    ({"layer_types": None}, "layer_types"), ({"sliding_window": None}, "sliding_window"),
    ({"use_bidirectional_attention": "all"}, "use_bidirectional_attention"),
    ({"layer_types": ["sliding_attention", "linear_attention"]}, "linear_attention"),
    ({"layer_types": ["full_attention"]}, "names 1 layers"), ({"sliding_window": 0}, "at least one key")])
def test_a_pattern_the_cache_does_not_apply_is_refused_by_name(change, named):
    with pytest.raises(ContractRefusal, match=named):
        layer_masks({**LM, **change}, 2, "x")


@pytest.mark.parametrize("missing", sorted(LM))
def test_a_container_that_declares_part_of_the_pattern_is_refused(missing):
    with pytest.raises(ContractRefusal, match=missing):
        layer_masks({k: v for k, v in LM.items() if k != missing}, 2, "x")


def test_a_window_that_holds_the_whole_prompt_is_the_causal_attention():
    assert reads_every_key(None, (), 100) and reads_every_key(8, (), 8)
    assert not reads_every_key(8, (), 9) and not reads_every_key(None, ((0, 2),), 4)


# ── the PyTorch branch ───────────────────────────────────────────────────────────────────────────────
torch = pytest.importorskip("torch")
F = torch.nn.functional
from neurobrix.pytorch.core.runtime.graph import attention_mask as am  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig  # noqa: E402

H, KV, D, PT = 4, 2, 8, 4
MASKS = (LayerMask(W, True),)


def _read(n, window, spans=()):
    """[n, n] bool, the declared pattern written out position by position."""
    return np.array([[(k <= q and (window is None or k > q - window)) or any(a <= q < b and a <= k < b for a, b in spans)
                      for k in range(n)] for q in range(n)])


def _wrapper(masks=MASKS, max_len=128):
    cfg = KVCacheConfig(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=max_len,
                        dtype="float32", page_tokens=PT, async_release=False)
    return KVCacheAttentionWrapper(cfg, num_heads=H, masks=masks)


def _qkv(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, H, n, D, generator=g), torch.randn(1, KV, n, D, generator=g),
            torch.randn(1, KV, n, D, generator=g))


def _want(q, k, v, read):
    rep = lambda t: t.repeat_interleave(H // KV, dim=1)
    return F.scaled_dot_product_attention(q, rep(k), rep(v), attn_mask=torch.from_numpy(read))


def _call(w, q, k, v, mask=None):
    return w.intercept_attention(q, k, v, attn_mask=mask, is_causal=mask is None, layer_idx=0, k_pre_transposed=False,
                                 v_pre_transposed=False, enable_gqa=True)


def _additive(read):
    return torch.where(torch.from_numpy(read), 0.0, float("-inf"))[None, None]


def test_the_patterns_two_writings_agree():
    spans = ((3, 9), (12, 14))
    got = am.readable_keys(torch.arange(17), torch.arange(17), W, spans)
    assert np.array_equal(got.numpy(), _read(17, W, spans))
    from nbxtensor.memory.paged_kv import readable_keys
    assert np.array_equal(readable_keys(np.arange(17), np.arange(17), W, spans), _read(17, W, spans))


def test_a_whole_prefill_then_decode_steps_read_the_declared_keys():
    n, m, spans = 15, 6, ((2, 11),)                       # the image is longer than the window
    q, k, v = _qkv(n + m)
    want = _want(q, k, v, _read(n + m, W, spans))
    w = _wrapper(); w.reset_for_new_sequence(); w.image_spans = spans
    out = [_call(w, q[:, :, :n], k[:, :, :n], v[:, :, :n], _additive(_read(n, W, spans)))]
    w.set_decode_mode()
    for i in range(n, n + 3):                             # one token a step
        out.append(_call(w, q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1], torch.zeros(1, 1, 1, 1)))
    w.begin_rows(3)                                       # a verify step of three rows
    out.append(_call(w, q[:, :, n + 3:], k[:, :, n + 3:], v[:, :, n + 3:]))
    assert torch.allclose(torch.cat(out, 2), want, atol=1e-5)


@pytest.mark.parametrize("window", [W, None])
@pytest.mark.parametrize("cut", [4, 8, 12])
def test_prefill_chunks_over_the_pages_read_the_declared_keys(cut, window):
    n = 21
    q, k, v = _qkv(n, 1)
    spans = ((cut + 1, n - 1),)
    want = _want(q, k, v, _read(n, window, spans))
    w = _wrapper((LayerMask(window, True),)); w.image_spans = spans
    out = []
    for a, b in ((0, cut), (cut, n)):
        w.begin_chunk(a, b - a, whole_pages=True)
        rel = tuple((lo - a, hi - a) for lo, hi in spans if lo >= a and hi <= b)
        out.append(_call(w, q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], _additive(_read(b - a, window, rel))))
    assert torch.allclose(torch.cat(out, 2), want, atol=1e-5)


def test_a_chunk_that_cuts_an_image_read_both_ways_is_refused():
    w = _wrapper(); w.image_spans = ((2, 10),)
    q, k, v = _qkv(8)
    w.begin_chunk(0, 8, whole_pages=True)
    with pytest.raises(RuntimeError, match="cuts the two-way span"):
        _call(w, q, k, v)


@pytest.mark.parametrize("window", [None, 3, 6, 14])
def test_a_sequence_spilled_to_the_host_reads_the_declared_keys(window):
    """Two pages on the card, the older ones in host memory: a window inside the card, across both, and none."""
    from neurobrix.pytorch.kv_host_tier import HostSpill
    n = 22
    q, k, v = _qkv(n, 2)
    w = _wrapper((LayerMask(window),))
    c = w.cache
    c.card_pages, c.host_spill = 2, HostSpill(1, KV, D, D, 1 << 20)
    want, out = _want(q, k, v, _read(n, window)), []
    for a in range(0, 20, 4):
        w.begin_chunk(a, 4, whole_pages=True)
        out.append(_call(w, q[:, :, a:a + 4], k[:, :, a:a + 4], v[:, :, a:a + 4]))
    w.set_decode_mode()
    for i in (20, 21):
        out.append(_call(w, q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1]))
    assert c.spilled >= 12, "the test must spill"
    assert torch.allclose(torch.cat(out, 2), want, atol=1e-5)


def test_a_spilled_chunk_with_an_image_reads_its_later_keys():
    from neurobrix.pytorch.kv_host_tier import HostSpill
    n, spans = 20, ((13, 19),)
    q, k, v = _qkv(n, 3)
    w = _wrapper((LayerMask(3, True),)); w.image_spans = spans
    w.cache.card_pages, w.cache.host_spill = 3, HostSpill(1, KV, D, D, 1 << 20)
    w.spill_scores_bytes = 4 * KV * 2 * D + 4 * H * 3                 # one key a block, three rows: below the image's length
    assert w._spill_cut(H, KV, 2 * D, 8) == (1, 3)
    out = []
    for a, b in ((0, 12), (12, 20)):
        w.begin_chunk(a, b - a, whole_pages=True)
        out.append(_call(w, q[:, :, a:b], k[:, :, a:b], v[:, :, a:b]))
    assert w.cache.spilled
    assert torch.allclose(torch.cat(out, 2), _want(q, k, v, _read(n, 3, spans)), atol=1e-5)


@pytest.mark.parametrize("spans", [(), ((1, 7),), ((5, 12),), ((0, 5), (9, 12)), ((2, 4), (6, 9))])
@pytest.mark.parametrize("window", [None, 1, 3, 9])
def test_a_key_block_is_skipped_or_read_whole_only_when_every_row_says_so(window, spans):
    first, past, keys = 5, 9, 14
    for c in range(keys):
        for e in range(c + 1, keys + 1):
            got = KVCacheAttentionWrapper._block_reads(torch.arange(first, past), first, past, c, e, window, spans)
            want = _read(keys, window, spans)[first:past, c:e]
            assert np.array_equal(np.full_like(want, True) if got is None else np.full_like(want, False) if got is False
                                  else got.numpy(), want), (c, e)
            if window is not None and e <= first - window + 1 and not want.any():
                assert got is False, "a block before every row's window, no image over it, is not read"


@pytest.mark.parametrize("mask, named", [("causal", "not the pattern"), ("shorter", "not the pattern"), (None, "hands this attention no mask")])
def test_a_graph_whose_mask_is_not_the_declared_pattern_is_refused(mask, named):
    q, k, v = _qkv(12)
    m = {"causal": lambda: _additive(_read(12, None)), "shorter": lambda: _additive(_read(12, W - 1)), None: lambda: None}[mask]()
    with pytest.raises(RuntimeError, match=named):
        _call(_wrapper((LayerMask(W),)), q, k, v, m)


def test_the_spans_of_a_request_end_with_it():
    w = _wrapper(); w.image_spans = ((0, 3),)
    w.reset_for_new_sequence()
    assert w.image_spans == ()
    w.image_spans = ((0, 3),); w.end_request()
    assert w.image_spans == ()


def test_a_mask_is_known_by_the_object_it_is_never_by_a_reused_address():
    """A freed mask's address goes to the next one: what was read of the first says nothing of the second."""
    import weakref
    w = _wrapper((CAUSAL,)); w.begin_chunk(0, 8, whole_pages=True)
    q, k, v = _qkv(8)
    good, bad = _additive(_read(8, None)), _additive(_read(8, 2))
    _call(w, q, k, v, good)
    (key,) = [key for key in w._chunk_masks if key[0] == "graph_mask"]
    for earlier in (weakref.ref(good), lambda: None):                    # another mask at this address, alive or gone
        w._chunk_masks[(key[0], id(bad), *key[2:])] = earlier
        with pytest.raises(RuntimeError, match="not the causal pattern|not the pattern"):
            w._require_declared(bad, 8, 0, "prefill chunk", None, (), 0)


def test_a_mask_proven_for_one_read_pattern_is_read_again_for_another():
    """Two layers of two patterns handed ONE mask: that it is the first layer's says nothing of the second's."""
    cfg = KVCacheConfig(num_layers=2, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64, dtype="float32",
                        page_tokens=PT, async_release=False)
    w = KVCacheAttentionWrapper(cfg, num_heads=H, masks=(CAUSAL, LayerMask(W)))
    q, k, v = _qkv(12)
    shared = _additive(_read(12, None))
    _call(w, q, k, v, shared)
    with pytest.raises(RuntimeError, match="not the pattern"):
        w.intercept_attention(q, k, v, attn_mask=shared, is_causal=False, layer_idx=1, k_pre_transposed=False,
                              v_pre_transposed=False, enable_gqa=True)


def test_a_chunk_holds_one_dense_mask_per_read_pattern():
    """What the plan prices (`kv_mask_facts.mask_patterns`): four layers of two patterns hold two masks."""
    from neurobrix.core.runtime.kv_mask_facts import mask_patterns
    facts = {**LM, "layer_types": ["sliding_attention", "full_attention"] * 2}
    cfg = KVCacheConfig(num_layers=4, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64, dtype="float32",
                        page_tokens=PT, async_release=False)
    w = KVCacheAttentionWrapper(cfg, num_heads=H, masks=layer_masks(facts, 4, "x"))
    w.begin_chunk(0, 8, whole_pages=True)
    q, k, v = _qkv(8)
    for layer in range(4):
        w.intercept_attention(q, k, v, attn_mask=None, is_causal=True, layer_idx=layer, k_pre_transposed=False,
                              v_pre_transposed=False, enable_gqa=True)
    dense = [m for m in w._chunk_masks.values() if isinstance(m, torch.Tensor)]
    assert len(dense) == mask_patterns(facts, "x") == 2 and all(tuple(m.shape) == (8, 8) for m in dense)


def test_a_prefill_with_neither_a_mask_nor_the_causal_flag_reads_every_key():
    """An attention its graph gives no mask and no causal flag stays so: no mask was dropped, nothing replaces one."""
    q, k, v = _qkv(7)
    w = _wrapper(masks=(CAUSAL,)); w.reset_for_new_sequence()
    out = w.intercept_attention(q, k, v, attn_mask=None, is_causal=False, layer_idx=0, k_pre_transposed=False,
                                v_pre_transposed=False, enable_gqa=True)
    assert torch.allclose(out, _want(q, k, v, np.ones((7, 7), bool)), atol=1e-5)
