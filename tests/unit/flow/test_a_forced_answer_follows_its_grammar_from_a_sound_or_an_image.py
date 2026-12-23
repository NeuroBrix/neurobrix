"""A decode fed embeddings (a model that sees or hears) follows a constraint as the text generators do: a token the grammar
forbids is never drawn, the grammar is told each one drawn, and a request of several beams under one is refused by name."""
from __future__ import annotations

import os

import numpy as np
import pytest

from neurobrix.core.state.constraint import one_sequence
from tests.unit.flow._component_dtypes import SIDES
from tests.unit.flow.test_a_model_that_hears_answers_a_sound_a_text_or_both import EOS, SOUND, _Asked

CFG = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0}
CARD = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")


class Allows:
    """A constraint that allows `steps[i]` alone at step i."""

    def __init__(self, *steps):
        self.steps, self.told = list(steps), []

    def mask(self, vocab):
        bits = np.zeros(-(-vocab // 32) * 32, bool)
        bits[list(self.steps[len(self.told)])] = True
        return np.packbits(bits, bitorder="little").view("<i4")

    def advance(self, token):
        self.told.append(token)


@pytest.mark.parametrize("branch", ["pytorch", pytest.param("triton", marks=CARD)])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_a_token_the_grammar_forbids_is_never_drawn(branch, temperature):
    row = np.zeros((1, 1, 40), np.float32)
    row[0, 0, [1, 35, 7]] = 9.0, 8.0, 7.0
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.module.autoregressive import samplers
        logits = torch.from_numpy(row.copy())
    else:
        nbxtensor = pytest.importorskip("nbxtensor")
        from neurobrix.triton import samplers
        logits = nbxtensor.Tensor.from_numpy(row).to("cuda")
    grammar = Allows([35], [2, 7], [39])
    sampler = samplers.CombinedSampler({**CFG, "temperature": temperature, "top_k": 1 if temperature else 0})
    drawn = [samplers.sample_next_id(sampler, logits, [], constraint=grammar) for _ in range(3)]
    assert drawn == grammar.told == [35, 7, 39]
    assert samplers.sample_next_id(sampler, logits, [], [35, 1], constraint=Allows([1, 35, 2, 7])) == 7, "nor one its creator suppresses"
    kept = logits.numpy() if branch == "pytorch" else logits.cpu().numpy()
    assert np.array_equal(kept, row), "the logits stay the model's"


@SIDES
def test_every_step_of_a_heard_answer_is_drawn_under_the_request_s_grammar(side, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch)
    given, grammar = [], Allows()
    samplers = __import__("neurobrix.pytorch.core.module.autoregressive.samplers" if side == "pytorch" else "neurobrix.triton.samplers",
                          fromlist=["x"])
    monkeypatch.setattr(samplers, "sample_next_id",
                        lambda s, logits, ids, constraint=None, **_: given.append(constraint) or (11, 12, EOS)[len(ids)])
    context = model.side.context
    monkeypatch.setattr(model.side, "context", lambda *a: _under(context(*a), grammar))
    model.ask({**SOUND, "global.prompt": "why?"})
    assert given == [grammar] * 3


def _under(ctx, constraint):
    ctx.constraint = constraint
    return ctx


@SIDES
def test_beams_under_a_grammar_are_refused(side, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch, length_penalty=1.0)
    context = model.side.context
    monkeypatch.setattr(model.side, "context", lambda *a: _under(context(*a), Allows()))
    with pytest.raises(RuntimeError, match="one sequence, and this request decodes 2 beams"):
        model.ask({**SOUND, "global.beam_size": 2})


def test_one_beam_or_no_grammar_is_no_refusal():
    one_sequence(None, 4), one_sequence(Allows(), 1)
