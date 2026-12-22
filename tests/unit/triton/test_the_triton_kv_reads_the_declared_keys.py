"""The Triton KV interceptor applies each layer's declared read pattern, or refuses the graph's mask by name.

The pattern (key window, positions of one image read both ways) is `lm_config`'s, read by `kv_mask_facts`. The whole
prefill used to drop the graph's mask and run causal over every key, and a decode step looked at its mask's width only.

Without a card, the cells below stand a recorder for the library's calls and read what the interceptor hands them. The
cells under the `gpu` fixture run it for real against one plain attention over the whole sequence under the pattern written out
here. If the code were wrong: a window not handed on, a mask dropped or a mask of another content let through turns a
cell red.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.kv_mask_facts import CAUSAL, LayerMask
from neurobrix.triton.kv_cache import TritonAttentionInterceptor

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
W = 6
SLIDING, FULL = LayerMask(W, True), CAUSAL


# ── without a card ───────────────────────────────────────────────────────────────────────────────────
class _T:
    """A tensor's shape and dtype, nothing else."""
    nbx_dtype = "half"

    def __init__(self, *shape):
        self.shape = shape


@pytest.fixture
def seen(monkeypatch):
    """The library's calls the interceptor makes, in order, each as (name, its arguments)."""
    import nbxtensor.memory as mem
    import nbxtensor.memory.paged_kv as PK
    import nbxtensor.nn.functional as NF
    calls = []

    def note(name):
        return lambda *a, **k: calls.append((name, a, k)) or name
    monkeypatch.setattr(mem, "keys_seq_major", lambda q, k, pre: k)
    monkeypatch.setattr(PK, "require_causal_mask", note("require"))
    monkeypatch.setattr(PK, "chunk_attention", note("chunk"))
    monkeypatch.setattr(NF, "scaled_dot_product_attention", note("sdpa"))
    return calls


@pytest.fixture
def lm(seen):
    note = lambda name: (lambda *a, **k: seen.append((name, a, k)) or name)
    cache = SimpleNamespace(num_kv_heads=2, num_layers=2, dtype="half", length=0, max_decode_rows=4, batch=1,
                            spilled=0, host_spill=None, kv_quant="none", get_cache_len=lambda: cache.length,
                            prefill=note("prefill"), decode=note("decode"), decode_rows=note("decode_rows"))
    it = TritonAttentionInterceptor(cache, num_heads=2, masks=(SLIDING, FULL))
    it.image_spans = ((2, 5),)
    return it


def _run(it, rows, layer, mask):
    return it.intercept(_T(1, 2, rows, 8), _T(1, 2, rows, 8), _T(1, 2, rows, 8), attn_mask=mask, layer_idx=layer)


def _of(seen, name):
    return [(a, k) for n, a, k in seen if n == name]


def test_a_whole_prefill_applies_the_graph_s_mask_where_the_layer_does_not_read_every_key(seen, lm):
    mask = _T(1, 1, 9, 9)
    _run(lm, 9, 0, mask)
    ((args, kw),) = _of(seen, "require")
    assert args[:2] == (mask, 9) and (kw["window"], kw["spans"]) == (W, ((2, 5),))
    ((_, kw),) = _of(seen, "sdpa")
    assert kw["attn_mask"] is mask and kw["is_causal"] is False


def test_a_whole_prefill_of_a_full_layer_proves_its_mask_then_runs_causal(seen, lm):
    mask = _T(1, 1, 9, 9)
    _run(lm, 9, 1, mask)
    ((args, kw),) = _of(seen, "require")
    assert args[0] is mask and (kw["window"], kw["spans"]) == (None, ())
    ((_, kw),) = _of(seen, "sdpa")
    assert kw["attn_mask"] is None and kw["is_causal"] is True


def test_a_whole_prefill_without_a_mask_is_refused_where_the_facts_constrain_it(seen, lm):
    with pytest.raises(RuntimeError, match="hands this attention no mask"):
        _run(lm, 9, 0, None)
    assert not _of(seen, "prefill"), "refused before the cache holds the prompt"
    assert _run(lm, 9, 1, None) == "sdpa"


def test_a_prefill_chunk_hands_the_window_the_spans_and_its_start(seen, lm):
    lm.cache.length = 16
    lm.begin_chunk(16, 8, whole_pages=True)
    lm.image_spans = ((17, 20),)
    mask = _T(1, 1, 8, 8)
    _run(lm, 8, 0, mask)
    ((args, kw),) = _of(seen, "require")
    assert args[:2] == (mask, 8) and (kw["window"], kw["spans"], kw["start"]) == (W, ((17, 20),), 16)
    ((_, kw),) = _of(seen, "chunk")
    assert (kw["window"], kw["spans"]) == (W, ((17, 20),))
    _run(lm, 8, 1, None)
    assert (_of(seen, "chunk")[1][1]["window"], _of(seen, "chunk")[1][1]["spans"]) == (None, ())


def test_a_decode_step_hands_each_layer_s_window(seen, lm):
    lm.set_decode_mode()
    _run(lm, 1, 0, None)
    _run(lm, 1, 1, None)
    lm.begin_rows(3)
    _run(lm, 3, 0, None)
    assert [k["window"] for _, k in _of(seen, "decode") + _of(seen, "decode_rows")] == [W, None, W]


def test_a_decode_step_s_own_mask_is_read_once_a_layer_and_shape(seen, lm):
    lm.set_decode_mode()
    for _ in range(3):
        _run(lm, 1, 0, _T(1, 1, 1, 1))
        _run(lm, 1, 1, _T(1, 1, 1, 1))
    assert len(_of(seen, "require")) == 2
    _run(lm, 1, 0, _T(1, 1, 1, 40))
    assert len(_of(seen, "require")) == 3, "another shape is another mask"


def test_a_decode_step_whose_mask_is_refused_never_reaches_the_cache(seen, lm, monkeypatch):
    import nbxtensor.memory.paged_kv as PK

    def refuse(*a, **k):
        raise RuntimeError("not the causal pattern")
    monkeypatch.setattr(PK, "require_causal_mask", refuse)
    lm.set_decode_mode()
    for _ in range(2):                          # a refused mask is not remembered as read
        with pytest.raises(RuntimeError, match="not the causal pattern"):
            _run(lm, 1, 0, _T(1, 1, 1, 40))
    assert not _of(seen, "decode")


def test_the_spans_of_a_request_end_with_it(lm):
    lm.end_request()
    assert lm.image_spans == ()


@pytest.mark.parametrize("name", ["TritonAttentionInterceptor", "KVCacheAttentionWrapper"])
def test_every_opener_hands_the_decoder_s_masks(name):
    """An interceptor built without them would run every layer causal over every key, whatever the container says."""
    texts = {f: f.read_text(encoding="utf-8") for f in SRC.rglob("*.py")}
    built = [(f.relative_to(SRC), {k.arg for k in c.keywords})
             for f, text in texts.items() if name in text
             for c in ast.walk(ast.parse(text))
             if isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", None)) == name]
    assert len(built) >= 2
    assert not [f for f, kw in built if "masks" not in kw]


# ── on a card ────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def gpu():
    """A machine without an accelerator skips; any other error fails."""
    from nbxtensor import device
    if not device.count():
        pytest.skip("no accelerator on this machine")


H, KV, D, PT = 4, 2, 32, 64


def _read(n, window, spans=()):
    return np.array([[(k <= q and (window is None or k > q - window)) or any(a <= q < b and a <= k < b for a, b in spans)
                      for k in range(n)] for q in range(n)])


def _want(q, k, v, read):
    kr, vr = (np.repeat(t, H // KV, axis=1).astype(np.float64) for t in (k, v))
    s = np.where(read, q.astype(np.float64) @ kr.swapaxes(-1, -2) / np.sqrt(D), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True) @ vr


@pytest.mark.usefixtures("gpu")
@pytest.mark.parametrize("window, spans", [(None, ()), (5, ()), (100, ()), (5, ((3, 120),))],
                         ids=["full", "short window", "window past a page", "an image longer than the window"])
@pytest.mark.parametrize("chunked", [False, True], ids=["whole", "chunks"])
def test_a_prompt_then_its_decode_steps_read_the_declared_keys(window, spans, chunked):
    from nbxtensor import Tensor
    from nbxtensor.dtype import DType
    from nbxtensor.memory.paged_kv import PagedKVCache
    n, m = 150, 6
    rng = np.random.RandomState(3)
    q, k, v = (rng.randn(1, h, n + m, D).astype(np.float16) for h in (H, KV, KV))
    cache = PagedKVCache(1, KV, D, D, max_cache_len=256, dtype=DType.float16, page_tokens=PT, async_release=False)
    it = TritonAttentionInterceptor(cache, num_heads=H, masks=(LayerMask(window, bool(spans)),))
    it.image_spans = spans

    def step(a, b, mask):
        t = [Tensor.from_numpy(np.ascontiguousarray(x[:, :, a:b])) for x in (q, k, v)]
        return it.intercept(*t, attn_mask=mask, layer_idx=0, k_pre_transposed=False).numpy()

    def graph_mask(rows, first=0):
        inner = tuple((a - first, b - first) for a, b in spans if a >= first)
        return Tensor.from_numpy(np.where(_read(rows, window, inner), 0.0, -np.inf).astype(np.float32)[None, None])
    out = []
    if chunked:
        cut = 128
        for a, b in ((0, cut), (cut, n)):
            it.begin_chunk(a, b - a, whole_pages=True)
            out.append(step(a, b, graph_mask(b - a, a)))
    else:
        out.append(step(0, n, graph_mask(n)))
    it.set_decode_mode()
    for i in range(n, n + 3):
        out.append(step(i, i + 1, Tensor.from_numpy(np.zeros((1, 1, 1, 1), np.float32))))
    it.begin_rows(3)
    out.append(step(n + 3, n + m, None))
    np.testing.assert_allclose(np.concatenate(out, 2), _want(q, k, v, _read(n + m, window, spans)), atol=6e-3)


@pytest.mark.usefixtures("gpu")
@pytest.mark.parametrize("window", [None, 5])
def test_a_prefill_or_a_step_whose_mask_is_another_pattern_is_refused(window):
    from nbxtensor import Tensor
    from nbxtensor.dtype import DType
    from nbxtensor.memory.paged_kv import PagedKVCache
    cache = PagedKVCache(1, KV, D, D, max_cache_len=256, dtype=DType.float16, page_tokens=PT, async_release=False)
    it = TritonAttentionInterceptor(cache, num_heads=H, masks=(LayerMask(window),))

    def run(rows, read):
        t = [Tensor.from_numpy(np.ones((1, h, rows, D), np.float16)) for h in (H, KV, KV)]
        mask = Tensor.from_numpy(np.where(read, 0.0, -np.inf).astype(np.float32)[None, None])
        return it.intercept(*t, attn_mask=mask, layer_idx=0, k_pre_transposed=False)
    other = _read(20, window)
    other[:, 0] = False                                   # a padded first key
    with pytest.raises(RuntimeError, match="not the causal pattern"):
        run(20, other)
    run(20, _read(20, window))
    it.set_decode_mode()
    with pytest.raises(RuntimeError, match="not the causal pattern"):
        run(1, np.ones((1, 21), bool))                    # a mask over the cached keys
