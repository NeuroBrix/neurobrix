"""The Triton generator's step: the repetition penalty's context is built (and uploaded) only when a penalty reads it, as the
distinct ids of prompt and generated tokens, and a pure greedy step reads the logits at the width they have. Card-less: a
host stand-in for the logits; the argmax tie-break check runs on an accelerator where there is one."""
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor import DType
from nbxtensor.random.seeded_draw import apply_repetition_penalty
from neurobrix.triton import generator as G


class _Logits:
    """[1, vocab] host logits: records the casts."""
    ndim = 2
    device = SimpleNamespace(kind="cpu")

    def __init__(self, dtype=DType.float16, vocab=16):
        self.nbx_dtype, self.shape, self.casts = dtype, (1, vocab), []

    def to(self, dtype):
        self.casts.append(dtype)
        out = _Logits(dtype, self.shape[1])
        out.casts = self.casts
        return out

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def numpy(self):
        return np.arange(self.shape[1], dtype=np.float32).reshape(1, -1)

    host_view = numpy


class _Token:
    """The drawn id as a host tensor of one element."""
    device, nbx_dtype = SimpleNamespace(kind="cpu"), DType.int64

    def __init__(self, i):
        self.i = i

    def numel(self):
        return 1

    def is_contiguous(self):
        return True

    def host_view(self):
        return np.array([self.i], dtype=np.int64)


def _gen(monkeypatch, penalty=1.0, temperature=0.0, prompt=(5, 6, 5), eos=(), constraint=None, topk=None):
    g = G.TritonGenerator({"max_tokens": 50, "temperature": temperature, "top_p": 1.0, "top_k": 0,
                           "repetition_penalty": penalty, "eos_token_id": list(eos) or None})
    g.set_prompt_ids(list(prompt))
    g.constraint = constraint
    g.seen = []
    nxt = iter([7, 5, 7, 9, 9, 3])
    g._sampler = lambda logits, input_ids=None, generated_ids=None: (g.seen.append(None if input_ids is None else list(input_ids)),
                                                 _Token(next(nxt)))[1]
    if topk is None:
        monkeypatch.delenv("NBX_DECODE_TOPK", raising=False)
    else:
        monkeypatch.setenv("NBX_DECODE_TOPK", str(topk))
    return g


def _steps(g, n, logits=None):
    last = []
    for i in range(n):
        lg = logits() if logits else _Logits()
        g.step(lg, i)
        last.append(lg)
    return last


def test_no_penalty_builds_and_uploads_no_context(monkeypatch):
    g = _gen(monkeypatch, penalty=1.0, temperature=0.7)
    _steps(g, 4)
    assert g.seen == [None] * 4 and g._seen is None


def test_a_penalty_reads_the_distinct_ids_of_prompt_and_generated_tokens(monkeypatch):
    g = _gen(monkeypatch, penalty=1.3, temperature=0.7)
    _steps(g, 4)                       # prompt 5 6 5, then 7 5 7 9 are generated
    assert g.seen == [[5, 6], [5, 6, 7], [5, 6, 7], [5, 6, 7]]


def test_the_distinct_ids_give_the_logits_of_the_full_sequence_bit_for_bit(monkeypatch):
    rng = np.random.default_rng(0)
    g = _gen(monkeypatch, penalty=1.3, temperature=0.7)
    _steps(g, 5)
    full = [5, 6, 5]
    for step, ids in enumerate(g.seen):
        row = rng.standard_normal(16).astype(np.float32)
        want = apply_repetition_penalty(row.copy(), full, 1.3)
        got = apply_repetition_penalty(row.copy(), ids, 1.3)
        assert got.tobytes() == want.tobytes(), step
        full = full + [[7, 5, 7, 9, 9][step]]


def test_a_new_prompt_or_a_reset_forgets_what_was_seen(monkeypatch):
    g = _gen(monkeypatch, penalty=1.3, temperature=0.7)
    _steps(g, 2)
    g.set_prompt_ids([1, 2])
    g.reset()
    g.seen.clear()
    _steps(g, 1)
    assert g.seen == [[1, 2]]


@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16])
def test_a_pure_greedy_step_reads_the_logits_at_their_width(monkeypatch, dtype):
    g = _gen(monkeypatch)
    lg = _steps(g, 2, lambda: _Logits(dtype))
    assert all(x.casts == [] for x in lg)


@pytest.mark.parametrize("why", ["temperature", "penalty", "constraint", "topk"])
def test_anything_that_reads_the_values_keeps_the_fp32_cast(monkeypatch, tmp_path, why):
    kw = {"temperature": {"temperature": 0.7}, "penalty": {"penalty": 1.2},
          "constraint": {"constraint": object()}, "topk": {"topk": tmp_path / "topk.jsonl"}}[why]
    g = _gen(monkeypatch, **kw)
    if why == "constraint":
        lg = _Logits()
        with pytest.raises(Exception):      # the constraint's own machinery is not this test's business
            g.step(lg, 0)
        assert lg.casts == [DType.float32]
        return
    lg = _steps(g, 1)[0]
    assert lg.casts == [DType.float32]


def _device():
    from nbxtensor import device as DEV
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")
    return DEV.current()


@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16])
def test_argmax_of_half_logits_is_the_argmax_of_their_fp32_widening_with_the_first_of_equal_maxima(dtype):
    import nbxtensor as nt
    from nbxtensor.tensor import Tensor
    dev = _device()
    rng = np.random.default_rng(3)
    rows = rng.standard_normal((6, 4099)).astype(np.float32)
    rows[0, [10, 11, 4000]] = 9.0          # equal maxima: the first (10) must win in every width
    rows[1, [4098, 7]] = 9.0
    rows[2, :] = 1.0                       # all equal: index 0
    rows[3, [100, 3000]] = -1.0
    rows[3, :100] = -5.0
    rows[3, 101:3000] = -5.0
    rows[3, 3001:] = -5.0
    half = Tensor.from_numpy(rows).to_device(dev).to(dtype)
    wide = half.to(DType.float32)
    got = nt.argmax(half, dim=-1, keepdim=True).numpy().reshape(-1)
    want = nt.argmax(wide, dim=-1, keepdim=True).numpy().reshape(-1)
    assert got.tolist() == want.tolist()
    assert got[0] == 10 and got[1] == 7 and got[2] == 0 and got[3] == 100
