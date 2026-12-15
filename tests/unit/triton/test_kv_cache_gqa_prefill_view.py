"""Card-less unit test for GQA prefill passing one_head_per_group view without .contiguous()."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.triton import kv_cache as kv_mod


def test_gqa_prefill_passes_view_without_contiguous(monkeypatch) -> None:
    """TritonAttentionInterceptor GQA prefill passes one_head_per_group view directly to cache.prefill."""
    import nbxtensor.memory as mem_mod
    import nbxtensor.nn.functional as nbx_fn
    from nbxtensor import DType

    # The interceptor reads the public Tensor.nbx_dtype (25d5ae1d9), compared with the cache's dtype member.
    class _FakeTensor:
        def __init__(self, tag: str, dtype=DType.float16) -> None:
            self.tag = tag
            self.nbx_dtype = dtype
            self.shape = (1, 4, 8, 64)

        def contiguous(self):
            raise AssertionError("GQA prefill should not call .contiguous() on k_for_cache / v_for_cache")

        def to(self, dt):
            return self

    monkeypatch.setattr(mem_mod, "keys_seq_major", lambda q, k, _pt: k)
    monkeypatch.setattr(mem_mod, "one_head_per_group", lambda t, _h, _g: _FakeTensor(f"view({t.tag})"))
    monkeypatch.setattr(nbx_fn, "scaled_dot_product_attention", lambda q, k, v, **_kw: "attn_out")

    prefilled = []
    fake_cache = SimpleNamespace(
        num_kv_heads=2,
        dtype=DType.float16,
        prefill=lambda layer_idx, k, v: prefilled.append((layer_idx, k.tag, v.tag)),
    )
    it = kv_mod.TritonAttentionInterceptor(fake_cache, num_heads=4)
    it._gqa_group_size = 2

    q, k, v = _FakeTensor("q"), _FakeTensor("k"), _FakeTensor("v")
    out = it.intercept_flash(q, k, v, layer_idx=0)
    assert out == "attn_out"
    assert prefilled == [(0, "view(k)", "view(v)")]
