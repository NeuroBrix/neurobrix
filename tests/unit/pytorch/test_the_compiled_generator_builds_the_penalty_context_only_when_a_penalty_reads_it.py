"""The compiled generator's step: the repetition penalty's context is built only when a penalty reads it, as the prompt's
distinct ids followed by the sampled tokens in one buffer on the device, and the logits the penalty gives are the full
sequence's, bit for bit."""
import pytest

torch = pytest.importorskip("torch")
from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
from neurobrix.pytorch.core.module.autoregressive.samplers import _apply_repetition_penalty

_CFG = {"max_tokens": 50, "temperature": 0.7, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0,
        "eos_token_id": None, "vocab_size": 16}


def _gen(penalty=1.0, prompt=(5, 6, 5)):
    g = AutoregressiveGenerator({**_CFG, "repetition_penalty": penalty})
    g.set_prompt_ids(list(prompt))
    g.seen = []
    nxt = iter([7, 5, 7, 9, 9, 3])
    g._sampler = lambda logits, input_ids=None, generated_ids=None: (g.seen.append(None if input_ids is None else input_ids[0].tolist()),
                                                 torch.tensor([[next(nxt)]]))[1]
    return g


def _steps(g, n):
    for i in range(n):
        g.step(torch.zeros(1, 16), i)


def test_no_penalty_builds_no_context():
    g = _gen(1.0)
    _steps(g, 4)
    assert g.seen == [None] * 4 and g._seen is None


def test_a_penalty_reads_the_ids_of_prompt_and_generated_tokens():
    g = _gen(1.3)
    _steps(g, 4)
    assert g.seen == [[5, 6], [5, 6, 7], [5, 6, 7, 5], [5, 6, 7, 5, 7]]


def test_the_penalty_context_is_uploaded_once_and_grows_on_the_device():
    g = _gen(1.3)
    ptrs = []
    sampler = g._sampler
    g._sampler = lambda logits, input_ids=None, generated_ids=None: (ptrs.append(input_ids.data_ptr()), sampler(logits, input_ids))[1]
    _steps(g, 4)
    assert len(set(ptrs)) == 1 and g._seen.size(1) == 2 + _CFG["max_tokens"]


def test_the_distinct_ids_give_the_logits_of_the_full_sequence_bit_for_bit():
    g = _gen(1.3)
    _steps(g, 5)
    full, gen_ids = [5, 6, 5], [7, 5, 7, 9, 9]
    gen = torch.Generator().manual_seed(0)
    for step, ids in enumerate(g.seen):
        row = torch.randn(1, 16, generator=gen)
        want, got = row.clone(), row.clone()
        _apply_repetition_penalty(want, torch.tensor([full]), 1.3)
        _apply_repetition_penalty(got, torch.tensor([ids]), 1.3)
        assert got.numpy().tobytes() == want.numpy().tobytes(), step
        full = full + [gen_ids[step]]


def test_a_new_prompt_or_a_reset_forgets_what_was_seen():
    g = _gen(1.3)
    _steps(g, 2)
    g.set_prompt_ids([1, 2])
    g.reset()
    g.seen.clear()
    _steps(g, 1)
    assert g.seen == [[1, 2]]
