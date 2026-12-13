"""CPU unit tests for validate_speculative_option, lookup_ngram_draft, and AutoregressiveHandler ngram loop."""
from __future__ import annotations

import logging
from types import SimpleNamespace
import pytest
import torch

from neurobrix.core.state.ngram_speculative import lookup_ngram_draft
from neurobrix.core.state.price import ALLOWED_SPECULATIVE_MODES, validate_speculative_option
from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler, TextStrategy


def test_validate_speculative_option_refuses_eagle3_and_unknown():
    assert ALLOWED_SPECULATIVE_MODES == ("none", "ngram")
    assert validate_speculative_option("none") == "none"
    assert validate_speculative_option("NGRAM") == "ngram"
    for bad in ("eagle3", "medusa", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_speculative_option(bad)


def test_lookup_ngram_draft_roundtrip():
    ctx = [10, 20, 30, 40, 50, 10, 20]
    draft = lookup_ngram_draft(ctx, min_ngram=2, max_ngram=4, max_draft_tokens=3)
    assert draft == [30, 40, 50]


def test_autoregressive_ngram_loop_byte_identical_and_truncates_on_mismatch(caplog):
    vocab = 16
    oracle = [1, 2, 3, 4, 9, 8]

    class _FakeCache:
        def __init__(self):
            self.seq_len = 4
            self.truncated_to = []

        def get_seq_len(self):
            return self.seq_len

        def truncate(self, n):
            self.truncated_to.append(int(n))
            self.seq_len = int(n)

    class _FakeStrategy(TextStrategy):
        def __init__(self):
            pass

        def get_logits(self, last_hidden: torch.Tensor, step_idx: int) -> torch.Tensor:
            b, s, _ = last_hidden.shape
            out = torch.zeros((b, s, vocab), dtype=torch.float32)
            pos_base = cache.seq_len - s
            for i in range(s):
                idx = pos_base + i - 3
                target = oracle[idx] if 0 <= idx < len(oracle) else 7
                out[:, i, target] = 10.0
            return out

        def prepare_decode_input(self, next_token, token_embed, batch_size):
            return next_token.view(1, 1), None

    class _FakeSession:
        def __init__(self, c):
            self.kv_wrapper = SimpleNamespace(cache=c)
            self.recurrent_state = None
            self.passes = []                  # "step" / "verify", one per loop iteration

        def decode_step(self, ids, inputs_embeds=None):
            self.passes.append("step")
            self.kv_wrapper.cache.seq_len += int(ids.shape[1])
            return torch.zeros((1, int(ids.shape[1]), 4), dtype=torch.float32)

        def decode_multi_step(self, ids):
            self.passes.append("verify")
            self.kv_wrapper.cache.seq_len += int(ids.shape[1])
            return torch.zeros((1, int(ids.shape[1]), 4), dtype=torch.float32)

    class _FakeGen:
        def __init__(self):
            self.temperature = 0.0
            self.repetition_penalty = 1.0
            self.constraint = None
            self.max_tokens = 6
            self._state = SimpleNamespace(generated_tokens=[])

        def get_generated_tokens(self):
            return list(self._state.generated_tokens)

        def step(self, logits, step_idx):
            tok = logits[:, -1, :].argmax(dim=-1)
            self._state.generated_tokens.append(int(tok.item()))
            return tok, len(self._state.generated_tokens) >= self.max_tokens

    cache = _FakeCache()
    h = AutoregressiveHandler.__new__(AutoregressiveHandler)
    h.ctx = SimpleNamespace(speculative="ngram")
    gen = _FakeGen()
    session = _FakeSession(cache)
    with caplog.at_level(logging.INFO):
        units = list(h._ngram_speculative_steps(
            session, _FakeStrategy(), gen,
            torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            torch.zeros((1, 4, 4), dtype=torch.float32),
        ))
    # a yield per iteration of the loop, the verify pass of a draft included, so a scheduler can run something between
    assert "verify" in session.passes and len(units) == len(session.passes)
    assert gen._state.generated_tokens == oracle
    assert cache.truncated_to
    assert "[Speculative] ngram:" in caplog.text
    assert "accepted=2" in caplog.text


def test_ngram_and_triton_zero_fallback_refusals():
    from neurobrix.serving.engine import InferenceEngine

    h = AutoregressiveHandler.__new__(AutoregressiveHandler)
    h.ctx = SimpleNamespace(speculative="ngram")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        h._can_speculate_ngram(
            SimpleNamespace(kv_wrapper=SimpleNamespace(cache=object()), recurrent_state=None),
            SimpleNamespace(), SimpleNamespace(temperature=0.7, constraint=None), 1,
        )

    eng = InferenceEngine.__new__(InferenceEngine)
    eng._pkg = None
    eng._plan = None
    eng.mode = "triton"
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "ngram"
    eng._quantize_weights = "none"
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        eng._build_serving_executor(lambda *_a, **_kw: SimpleNamespace(kv_quant="none", chunked_prefill_tokens=0))
