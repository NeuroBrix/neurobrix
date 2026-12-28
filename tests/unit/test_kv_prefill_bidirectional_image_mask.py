"""Prefill bidirectional image mask on sliding_attention layers in both branches.

The creator's text model (`Gemma4TextModel`) builds a causal + sliding_window mask without two-way image
blocks, and adds bidirectional image attention via logical OR on `sliding_attention` layers. When the
container declares `lm_config.use_bidirectional_attention == "vision"`, the KV interceptor (`etat`) owns
`image_spans` and must accept a graph mask matching either `(window, spans)` or `(window, ())`, while
applying `readable_keys(window, spans)` to SDPA (cached once per pattern in `_chunk_masks`) and still
refusing any foreign mask, cut span, or missing mask.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.kv_mask_facts import CAUSAL, LayerMask
from neurobrix.triton.kv_cache import TritonAttentionInterceptor


H, KV, D, PT = 4, 2, 8, 4


def _creator_mask(n: int, window, spans=()) -> np.ndarray:
    """Plain reference pattern: causal, cut by `window`, OR bidirectional inside each `[lo, hi)` image span."""
    return np.array([
        [
            (k <= q and (window is None or k > q - window))
            or any(lo <= q < hi and lo <= k < hi for lo, hi in spans)
            for k in range(n)
        ]
        for q in range(n)
    ], dtype=bool)


def _creator_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, read: np.ndarray) -> np.ndarray:
    """Plain float64 GQA attention over `[1, H, n, D]` under boolean mask `read` `[n, n]`."""
    kr = np.repeat(k, H // KV, axis=1).astype(np.float64)
    vr = np.repeat(v, H // KV, axis=1).astype(np.float64)
    scores = np.where(read, q.astype(np.float64) @ kr.swapaxes(-1, -2) / np.sqrt(D), -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (weights / weights.sum(axis=-1, keepdims=True)) @ vr


# ── Triton branch (zero-Torch, runs in nbx_notorch and nbx_t214 on CPU) ──────────────────────────────
class _HostTensor:
    """Minimal zero-Torch array wrapper carrying shape, nbx_dtype, and _device_idx."""

    def __init__(self, arr: np.ndarray, nbx_dtype: str = "float32", device_idx: int = 0):
        self.arr = np.asarray(arr)
        self.shape = self.arr.shape
        self.nbx_dtype = nbx_dtype
        self._device_idx = device_idx

    def to(self, dtype):
        return _HostTensor(self.arr, nbx_dtype=dtype, device_idx=self._device_idx)


def _install_triton_cpu_harness(monkeypatch):
    """Replace GPU-only nbxtensor entrypoints with exact pure-NumPy implementations using `PK.readable_keys`."""
    import nbxtensor.memory as mem
    import nbxtensor.memory.paged_kv as PK
    import nbxtensor.nn.functional as NF

    record = {"chunk_mask_builds": 0, "sdpa_masks": [], "prefill_calls": 0}

    def _require(attn_mask, rows: int, where: str, window=None, spans=(), start: int = 0):
        if attn_mask is None:
            return
        spans = PK._whole_spans(spans, start, rows)
        if tuple(int(x) for x in attn_mask.shape[-2:]) != (rows, rows):
            raise RuntimeError(
                f"ZERO FALLBACK: a prefill chunk's attention ({where}) carries a graph mask "
                f"{tuple(attn_mask.shape)} that is not the causal pattern over its {rows} rows "
                f"(window {window}, two-way spans {list(spans)})"
            )
        want = PK.readable_keys(start + np.arange(rows), start + np.arange(rows), window, spans)
        arr = attn_mask.arr
        if arr.dtype == np.bool_:
            ok = bool(np.array_equal(np.broadcast_to(want, arr.shape), arr))
        else:
            is_open = arr == 0.0
            is_closed = np.isneginf(arr) | (arr <= np.finfo(np.float16).min)
            ok = bool(np.array_equal(is_open, np.broadcast_to(want, arr.shape))
                      and np.array_equal(is_closed, np.broadcast_to(~want, arr.shape)))
        if not ok:
            raise RuntimeError(
                f"ZERO FALLBACK: a prefill chunk's attention ({where}) carries a graph mask "
                f"{tuple(attn_mask.shape)} that is not the causal pattern over its {rows} rows "
                f"(window {window}, two-way spans {list(spans)})"
            )

    def _chunk_mask(device_idx: int, start: int, rows: int, keys: int, memo: dict, window=None, spans=()):
        key = (device_idx, window, tuple(spans))
        m = memo.get(key)
        if m is None:
            record["chunk_mask_builds"] += 1
            host = np.where(PK.readable_keys(start + np.arange(rows), np.arange(keys), window, spans), 0.0, -np.inf)
            m = memo[key] = _HostTensor(host.astype(np.float32), "float32", device_idx)
        return m

    def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, contract_half=False,
              k_pre_transposed=None):
        assert k_pre_transposed is False  # the cache ordered its keys: the library is told so
        record["sdpa_masks"].append((attn_mask, is_causal))
        rows = q.shape[2]
        if attn_mask is None:
            read = _creator_mask(rows, None, ()) if is_causal else np.ones((rows, rows), dtype=bool)
        else:
            arr = attn_mask.arr
            read = arr if arr.dtype == np.bool_ else (arr == 0.0)
            while read.ndim > 2:
                read = read[0]
        return _HostTensor(_creator_attention(q.arr, k.arr, v.arr, read), q.nbx_dtype, q._device_idx)

    def _chunk_attention(cache, layer_idx, q, start, heads, scale, dropout_p, memo,
                         contract_half=False, window=None, spans=()):
        rows = int(q.shape[2])
        spans = PK._whole_spans(spans, int(start), rows)
        keys = start + rows
        mask = _chunk_mask(int(q._device_idx), start, rows, keys, memo, window, spans)
        k_all = np.concatenate(cache.stored_k[layer_idx], axis=2)
        v_all = np.concatenate(cache.stored_v[layer_idx], axis=2)
        kr = np.repeat(k_all, H // KV, axis=1).astype(np.float64)
        vr = np.repeat(v_all, H // KV, axis=1).astype(np.float64)
        read = mask.arr == 0.0
        scores = np.where(read, q.arr.astype(np.float64) @ kr.swapaxes(-1, -2) / np.sqrt(D), -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return _HostTensor((weights / weights.sum(axis=-1, keepdims=True)) @ vr, q.nbx_dtype, q._device_idx)

    monkeypatch.setattr(mem, "keys_seq_major", lambda q, k, pre: k)
    monkeypatch.setattr(PK, "require_causal_mask", _require)
    monkeypatch.setattr(PK, "chunk_mask", _chunk_mask)
    monkeypatch.setattr(PK, "chunk_attention", _chunk_attention)
    monkeypatch.setattr(NF, "scaled_dot_product_attention", _sdpa)
    return record


def _triton_cache(num_layers: int, record: dict):
    stored_k = [[] for _ in range(num_layers)]
    stored_v = [[] for _ in range(num_layers)]
    state = {"length": 0}

    def prefill(layer_idx, k, v, real=None):
        record["prefill_calls"] += 1
        n = int(k.shape[2]) if real is None else int(real)
        stored_k[layer_idx].append(k.arr[:, :, :n, :])
        stored_v[layer_idx].append(v.arr[:, :, :n, :])
        if layer_idx == num_layers - 1:
            state["length"] += n

    return SimpleNamespace(
        num_kv_heads=KV,
        num_layers=num_layers,
        dtype="float32",
        batch=1,
        spilled=0,
        host_spill=None,
        kv_quant="none",
        stored_k=stored_k,
        stored_v=stored_v,
        get_cache_len=lambda: state["length"],
        prefill=prefill,
    )


def _host_additive(read: np.ndarray) -> _HostTensor:
    return _HostTensor(np.where(read, 0.0, -np.inf).astype(np.float32)[None, None], "float32")


@pytest.mark.parametrize(
    "window, spans",
    [
        (12, ((2, 7),)),
        (12, ((1, 4), (7, 11))),
        (4, ((2, 10),)),
    ],
    ids=["one_span", "two_spans", "span_wider_than_window"],
)
def test_triton_whole_prefill_applies_bidirectional_spans_from_causal_window_graph_mask(monkeypatch, window, spans):
    record = _install_triton_cpu_harness(monkeypatch)
    rows = 14
    rng = np.random.RandomState(11)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    cache = _triton_cache(3, record)
    masks = (LayerMask(window, True), LayerMask(window, True), CAUSAL)
    it = TritonAttentionInterceptor(cache, num_heads=H, masks=masks)
    it.image_spans = spans

    graph_sliding_mask = _host_additive(_creator_mask(rows, window, ()))
    graph_full_mask = _host_additive(_creator_mask(rows, None, ()))
    q, k, v = _HostTensor(q_np), _HostTensor(k_np), _HostTensor(v_np)

    out0 = it.intercept(q, k, v, attn_mask=graph_sliding_mask, is_causal=False, layer_idx=0)
    out1 = it.intercept(q, k, v, attn_mask=graph_sliding_mask, is_causal=False, layer_idx=1)
    out2 = it.intercept(q, k, v, attn_mask=graph_full_mask, is_causal=False, layer_idx=2)

    want_sliding = _creator_attention(q_np, k_np, v_np, _creator_mask(rows, window, spans))
    want_full = _creator_attention(q_np, k_np, v_np, _creator_mask(rows, None, ()))
    np.testing.assert_allclose(out0.arr, want_sliding, atol=1e-6)
    np.testing.assert_allclose(out1.arr, want_sliding, atol=1e-6)
    np.testing.assert_allclose(out2.arr, want_full, atol=1e-6)

    # Graph mask without spans must NEVER be handed to SDPA; cached mask built once and shared across sliding layers.
    assert record["chunk_mask_builds"] == 1
    assert record["sdpa_masks"][0][0] is not graph_sliding_mask
    assert record["sdpa_masks"][0][0] is record["sdpa_masks"][1][0]
    assert record["sdpa_masks"][0][1] is False and record["sdpa_masks"][1][1] is False
    assert record["sdpa_masks"][2] == (None, True)


def test_triton_whole_prefill_keeps_graph_mask_when_it_already_has_spans(monkeypatch):
    record = _install_triton_cpu_harness(monkeypatch)
    rows, window, spans = 12, 4, ((2, 9),)
    rng = np.random.RandomState(12)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    it = TritonAttentionInterceptor(_triton_cache(1, record), num_heads=H, masks=(LayerMask(window, True),))
    it.image_spans = spans
    full_graph_mask = _host_additive(_creator_mask(rows, window, spans))

    out = it.intercept(_HostTensor(q_np), _HostTensor(k_np), _HostTensor(v_np),
                       attn_mask=full_graph_mask, is_causal=False, layer_idx=0)
    np.testing.assert_allclose(out.arr, _creator_attention(q_np, k_np, v_np, _creator_mask(rows, window, spans)), atol=1e-6)
    assert record["chunk_mask_builds"] == 0
    assert record["sdpa_masks"][0] == (full_graph_mask, False)


def test_triton_chunked_prefill_over_pages_accepts_causal_window_mask_and_applies_spans(monkeypatch):
    record = _install_triton_cpu_harness(monkeypatch)
    rows, cut, window, spans = 20, 12, 4, ((2, 9), (14, 18))
    rng = np.random.RandomState(13)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    it = TritonAttentionInterceptor(_triton_cache(1, record), num_heads=H, masks=(LayerMask(window, True),))
    it.image_spans = spans

    outs = []
    for a, b in ((0, cut), (cut, rows)):
        it.begin_chunk(a, b - a, whole_pages=True)
        graph_mask = _host_additive(_creator_mask(b - a, window, ()))
        outs.append(it.intercept(_HostTensor(q_np[:, :, a:b]), _HostTensor(k_np[:, :, a:b]),
                                 _HostTensor(v_np[:, :, a:b]), attn_mask=graph_mask, is_causal=False, layer_idx=0).arr)
    np.testing.assert_allclose(np.concatenate(outs, axis=2),
                               _creator_attention(q_np, k_np, v_np, _creator_mask(rows, window, spans)), atol=1e-6)


@pytest.mark.parametrize("chunked", [False, True], ids=["whole_prefill", "chunked_prefill"])
def test_triton_cut_span_is_refused(monkeypatch, chunked):
    record = _install_triton_cpu_harness(monkeypatch)
    rows, window = 10, 6
    rng = np.random.RandomState(14)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    it = TritonAttentionInterceptor(_triton_cache(1, record), num_heads=H, masks=(LayerMask(window, True),))
    it.image_spans = ((6, 12),)
    if chunked:
        it.begin_chunk(0, rows, whole_pages=True)
    graph_mask = _host_additive(_creator_mask(rows, window, ()))

    with pytest.raises(RuntimeError, match="cuts the two-way span"):
        it.intercept(_HostTensor(q_np), _HostTensor(k_np), _HostTensor(v_np),
                     attn_mask=graph_mask, is_causal=False, layer_idx=0)
    assert record["prefill_calls"] == 0


@pytest.mark.parametrize("chunked", [False, True], ids=["whole_prefill", "chunked_prefill"])
@pytest.mark.parametrize("kind", ["padded_col0", "wrong_window", "nonzero_bias"])
def test_triton_foreign_mask_is_refused_with_spans(monkeypatch, chunked, kind):
    record = _install_triton_cpu_harness(monkeypatch)
    rows, window, spans = 12, 6, ((2, 6),)
    rng = np.random.RandomState(15)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    it = TritonAttentionInterceptor(_triton_cache(1, record), num_heads=H, masks=(LayerMask(window, True),))
    it.image_spans = spans
    if chunked:
        it.begin_chunk(0, rows, whole_pages=True)

    if kind == "padded_col0":
        pat = _creator_mask(rows, window, ())
        pat[:, 0] = False
        bad = _host_additive(pat)
    elif kind == "wrong_window":
        bad = _host_additive(_creator_mask(rows, window - 1, ()))
    else:
        arr = np.where(_creator_mask(rows, window, ()), 0.0, -np.inf).astype(np.float32)
        arr[4, 3] = 0.25
        bad = _HostTensor(arr[None, None], "float32")

    with pytest.raises(RuntimeError, match="not the causal pattern"):
        it.intercept(_HostTensor(q_np), _HostTensor(k_np), _HostTensor(v_np),
                     attn_mask=bad, is_causal=False, layer_idx=0)
    assert record["prefill_calls"] == 0


@pytest.mark.parametrize("window, spans", [(4, ()), (32, ((2, 6),))], ids=["window_shorter", "spans_open"])
def test_triton_missing_mask_is_refused_when_window_or_spans_constrain_prefill(monkeypatch, window, spans):
    record = _install_triton_cpu_harness(monkeypatch)
    rows = 10
    rng = np.random.RandomState(16)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    it = TritonAttentionInterceptor(_triton_cache(1, record), num_heads=H, masks=(LayerMask(window, bool(spans)),))
    it.image_spans = spans

    with pytest.raises(RuntimeError, match="hands this attention no mask"):
        it.intercept(_HostTensor(q_np), _HostTensor(k_np), _HostTensor(v_np),
                     attn_mask=None, is_causal=True, layer_idx=0)
    assert record["prefill_calls"] == 0


# ── PyTorch branch (skipped automatically in nbx_notorch) ────────────────────────────────────────────
@pytest.fixture
def pt():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig
    return SimpleNamespace(torch=torch, Wrapper=KVCacheAttentionWrapper, Config=KVCacheConfig)


def _pt_additive(torch, read: np.ndarray, dtype):
    return torch.where(torch.from_numpy(read), torch.zeros((), dtype=dtype), torch.tensor(float("-inf"), dtype=dtype))[None, None]


@pytest.mark.parametrize(
    "window, spans",
    [
        (12, ((2, 7),)),
        (12, ((1, 4), (7, 11))),
        (4, ((2, 10),)),
    ],
    ids=["one_span", "two_spans", "span_wider_than_window"],
)
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_pytorch_whole_prefill_applies_bidirectional_spans_from_causal_window_graph_mask(pt, window, spans, dtype_name):
    torch = pt.torch
    dtype = getattr(torch, dtype_name)
    rows = 14
    rng = np.random.RandomState(21)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    q, k, v = (torch.from_numpy(x).to(dtype) for x in (q_np, k_np, v_np))

    cfg = pt.Config(num_layers=3, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype=dtype_name, page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, True), LayerMask(window, True), CAUSAL))
    w.image_spans = spans

    graph_sliding = _pt_additive(torch, _creator_mask(rows, window, ()), dtype)
    graph_full = _pt_additive(torch, _creator_mask(rows, None, ()), dtype)

    out0 = w.intercept_attention(q, k, v, attn_mask=graph_sliding, is_causal=False, layer_idx=0,
                                 k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)
    out1 = w.intercept_attention(q, k, v, attn_mask=graph_sliding, is_causal=False, layer_idx=1,
                                 k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)
    out2 = w.intercept_attention(q, k, v, attn_mask=graph_full, is_causal=False, layer_idx=2,
                                 k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)

    atol = {"float32": 1e-5, "float16": 5e-3, "bfloat16": 2e-2}[dtype_name]
    want_sliding = _creator_attention(q.float().numpy(), k.float().numpy(), v.float().numpy(),
                                      _creator_mask(rows, window, spans))
    want_full = _creator_attention(q.float().numpy(), k.float().numpy(), v.float().numpy(),
                                   _creator_mask(rows, None, ()))
    np.testing.assert_allclose(out0.float().numpy(), want_sliding, atol=atol)
    np.testing.assert_allclose(out1.float().numpy(), want_sliding, atol=atol)
    np.testing.assert_allclose(out2.float().numpy(), want_full, atol=atol)

    # One dense additive mask cached in _chunk_masks and shared by both sliding layers.
    dense_masks = [m for m in w._chunk_masks.values() if isinstance(m, torch.Tensor)]
    assert len(dense_masks) == 1 and tuple(dense_masks[0].shape) == (rows, rows) and dense_masks[0].dtype == dtype


def test_pytorch_whole_prefill_keeps_graph_mask_when_it_already_has_spans(pt):
    torch = pt.torch
    rows, window, spans = 12, 4, ((2, 9),)
    rng = np.random.RandomState(22)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    q, k, v = (torch.from_numpy(x) for x in (q_np, k_np, v_np))
    cfg = pt.Config(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype="float32", page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, True),))
    w.image_spans = spans
    full_graph_mask = _pt_additive(torch, _creator_mask(rows, window, spans), torch.float32)

    out = w.intercept_attention(q, k, v, attn_mask=full_graph_mask, is_causal=False, layer_idx=0,
                                k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)
    np.testing.assert_allclose(out.numpy(), _creator_attention(q_np, k_np, v_np, _creator_mask(rows, window, spans)), atol=1e-5)
    dense_masks = [m for m in w._chunk_masks.values() if isinstance(m, torch.Tensor)]
    assert dense_masks == []


@pytest.mark.parametrize("with_spill", [False, True], ids=["pages", "spilled"])
def test_pytorch_chunked_prefill_over_pages_and_spill_honor_spans_with_causal_window_graph_mask(pt, with_spill):
    torch = pt.torch
    rows, cut, window, spans = 20, 8, 4, ((1, 6), (10, 17))
    rng = np.random.RandomState(23)
    q_np, k_np, v_np = (rng.randn(1, h, rows, D).astype(np.float32) for h in (H, KV, KV))
    q, k, v = (torch.from_numpy(x) for x in (q_np, k_np, v_np))
    cfg = pt.Config(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype="float32", page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, True),))
    w.image_spans = spans

    if with_spill:
        from neurobrix.pytorch.kv_host_tier import HostSpill
        w.cache.card_pages, w.cache.host_spill = 3, HostSpill(1, KV, D, D, 1 << 20)
    outs = []
    w.begin_chunk(0, cut, whole_pages=True)
    m0 = _pt_additive(torch, _creator_mask(cut, window, ()), torch.float32)
    outs.append(w.intercept_attention(q[:, :, :cut], k[:, :, :cut], v[:, :, :cut], attn_mask=m0, is_causal=False,
                                      layer_idx=0, k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True))

    w.begin_chunk(cut, rows - cut, whole_pages=True)
    m1 = _pt_additive(torch, _creator_mask(rows - cut, window, ()), torch.float32)
    outs.append(w.intercept_attention(q[:, :, cut:], k[:, :, cut:], v[:, :, cut:], attn_mask=m1, is_causal=False,
                                      layer_idx=0, k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True))

    if with_spill:
        assert w.cache.spilled > 0
    got = torch.cat(outs, dim=2).numpy()
    np.testing.assert_allclose(got, _creator_attention(q_np, k_np, v_np, _creator_mask(rows, window, spans)), atol=1e-5)


@pytest.mark.parametrize("chunked", [False, True], ids=["whole_prefill", "chunked_prefill"])
def test_pytorch_cut_span_is_refused(pt, chunked):
    torch = pt.torch
    rows, window = 10, 6
    rng = np.random.RandomState(24)
    q, k, v = (torch.from_numpy(rng.randn(1, h, rows, D).astype(np.float32)) for h in (H, KV, KV))
    cfg = pt.Config(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype="float32", page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, True),))
    w.image_spans = ((6, 12),)
    if chunked:
        w.begin_chunk(0, rows, whole_pages=True)
    graph_mask = _pt_additive(torch, _creator_mask(rows, window, ()), torch.float32)

    with pytest.raises(RuntimeError, match="cuts the two-way span"):
        w.intercept_attention(q, k, v, attn_mask=graph_mask, is_causal=False, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)


@pytest.mark.parametrize("chunked", [False, True], ids=["whole_prefill", "chunked_prefill"])
@pytest.mark.parametrize("kind", ["padded_col0", "wrong_window", "nonzero_bias"])
def test_pytorch_foreign_mask_is_refused_with_spans(pt, chunked, kind):
    torch = pt.torch
    rows, window, spans = 12, 6, ((2, 6),)
    rng = np.random.RandomState(25)
    q, k, v = (torch.from_numpy(rng.randn(1, h, rows, D).astype(np.float32)) for h in (H, KV, KV))
    cfg = pt.Config(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype="float32", page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, True),))
    w.image_spans = spans
    if chunked:
        w.begin_chunk(0, rows, whole_pages=True)

    if kind == "padded_col0":
        pat = _creator_mask(rows, window, ())
        pat[:, 0] = False
        bad = _pt_additive(torch, pat, torch.float32)
    elif kind == "wrong_window":
        bad = _pt_additive(torch, _creator_mask(rows, window - 1, ()), torch.float32)
    else:
        bad = _pt_additive(torch, _creator_mask(rows, window, ()), torch.float32)
        bad[0, 0, 4, 3] = 0.25

    with pytest.raises(RuntimeError, match="not the pattern"):
        w.intercept_attention(q, k, v, attn_mask=bad, is_causal=False, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)


@pytest.mark.parametrize("window, spans", [(4, ()), (32, ((2, 6),))], ids=["window_shorter", "spans_open"])
def test_pytorch_missing_mask_is_refused_when_window_or_spans_constrain_prefill(pt, window, spans):
    torch = pt.torch
    rows = 10
    rng = np.random.RandomState(26)
    q, k, v = (torch.from_numpy(rng.randn(1, h, rows, D).astype(np.float32)) for h in (H, KV, KV))
    cfg = pt.Config(num_layers=1, num_kv_heads=KV, k_head_dim=D, v_head_dim=D, max_cache_len=64,
                    dtype="float32", page_tokens=PT, async_release=False)
    w = pt.Wrapper(cfg, num_heads=H, masks=(LayerMask(window, bool(spans)),))
    w.image_spans = spans

    with pytest.raises(RuntimeError, match="hands this attention no mask"):
        w.intercept_attention(q, k, v, attn_mask=None, is_causal=True, layer_idx=0,
                              k_pre_transposed=False, v_pre_transposed=False, enable_gqa=True)
