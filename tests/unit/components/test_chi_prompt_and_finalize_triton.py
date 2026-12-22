"""Zero-Torch unit tests for the diffusion prompt facts on the Triton side: the CHI prompt, tokenize_negative and
finalize_embeddings (container contract 2.3)."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler
from neurobrix.core.module.tokenizer.contract import tokenizer_facts
from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTextProcessor
from tests.unit.tokenizer_facts import diffusion_config, prompt_facts


class _CapturingTokenizer:
    def __init__(self, cfg, with_chat_template: bool = False):
        self.facts = tokenizer_facts(cfg, "test tokenizer_config.json")
        self.seen_texts = []
        self._with_chat = with_chat_template

    def has_chat_template(self):
        return self._with_chat

    def apply_chat_template(self, messages, **_kwargs):
        return f"<chat>{messages[0]['content']}</chat>"

    def encode_with_mask(self, text, max_length=None, padding=True, add_special_tokens=True):
        self.seen_texts.append((text, max_length))
        return {"input_ids": [0] * max_length, "attention_mask": [1] * max_length}


def _make_triton_processor(cfg, with_chat_template: bool = False):
    tok = _CapturingTokenizer(cfg, with_chat_template=with_chat_template)
    proc = TritonTextProcessor(tokenizer=tok, defaults={}, topology={}, variable_resolver=None)
    proc._place = lambda val, _dev: val
    return proc, tok


CHI = {"complex_human_instruction": ["inst"], "prefix_inclusive_sequence_length": 16}


@pytest.mark.parametrize(
    "overrides,with_chat,expected_text",
    [
        ({**CHI, "text_normalization": "strip_lower"}, False, "bad quality"),
        ({}, False, "  Bad Quality  "),
        ({**CHI, "use_chat_template": True}, True, "<chat>  Bad Quality  </chat>"),
    ],
)
def test_triton_tokenize_negative_is_cleaned_as_declared_never_behind_the_instruction(overrides, with_chat,
                                                                                      expected_text):
    proc, tok = _make_triton_processor(diffusion_config(**overrides), with_chat_template=with_chat)
    proc.tokenize_negative("cpu", negative_prompt="  Bad Quality  ")
    want_len = 16 if "complex_human_instruction" in overrides else 8
    assert tok.seen_texts == [(expected_text, want_len)]


def test_preprocess_prompt_chi_under_strip_lower_zero_torch():
    facts = prompt_facts(text_normalization="strip_lower", complex_human_instruction=["inst_a", "inst_b"],
                         prefix_inclusive_sequence_length=16)
    assert TextEncoderComponentHandler.preprocess_prompt("  Mixed Case  ", facts) == "inst_a\ninst_bmixed case"


def test_finalize_embeddings_chi_prefix_true_vs_false_nbxtensor(monkeypatch):
    nbx = pytest.importorskip("nbxtensor")
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    try:
        hidden_np = np.arange(1 * 6 * 2, dtype=np.float32).reshape(1, 6, 2)
        mask_np = np.array([[1, 1, 1, 0, 1, 1]], dtype=np.int64)
        hidden = nbx.from_numpy(hidden_np)
        mask = nbx.from_numpy(mask_np)
    except (nbx.errors.DeviceUnreadable, nbx.errors.DeviceQueryFailed, nbx.errors.NoGpuRuntime) as exc:
        pytest.skip(f"nbxtensor device unavailable in this environment: {exc}")

    cfg = prompt_facts(complex_human_instruction=["an instruction"], prefix_inclusive_sequence_length=6,
                       max_sequence_length=4)
    pos = TextEncoderComponentHandler.finalize_embeddings(
        None, hidden, mask, cfg, has_chi_prefix=True
    )
    assert pos["hidden_state"].numpy()[:, :, 0].astype(np.int64).tolist()[0] == [0, 6, 8, 10]
    assert pos["attention_mask"].numpy().astype(np.int64).tolist()[0] == [1, 0, 1, 1]

    neg = TextEncoderComponentHandler.finalize_embeddings(
        None, hidden, mask, cfg, has_chi_prefix=False
    )
    assert neg["hidden_state"].numpy()[:, :, 0].astype(np.int64).tolist()[0] == [0, 2, 4, 6]
    assert neg["attention_mask"].numpy().astype(np.int64).tolist()[0] == [1, 1, 1, 0]
