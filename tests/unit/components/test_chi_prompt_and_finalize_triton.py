"""Zero-Torch unit tests for CHI prompt normalization, tokenize_negative, and finalize_embeddings."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler
from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTextProcessor


class _CapturingTokenizer:
    def __init__(self, with_chat_template: bool = False):
        self.seen_texts = []
        self.seen_chat_messages = []
        self._with_chat = with_chat_template

    def has_chat_template(self):
        return self._with_chat

    def apply_chat_template(self, messages, **_kwargs):
        self.seen_chat_messages.append(messages)
        return f"<chat>{messages[0]['content']}</chat>"

    def __call__(self, text, max_length=None):
        self.seen_texts.append((text, max_length))
        return {"input_ids": [[0] * (max_length or 4)], "attention_mask": [[1] * (max_length or 4)]}


def _make_triton_processor(tok_vals, with_chat_template: bool = False):
    tok = _CapturingTokenizer(with_chat_template=with_chat_template)
    topology = {
        "components": {"text_encoder": {"shapes": {"input_ids": [1, 16]}}},
        "extracted_values": {"tokenizer": tok_vals},
    }
    proc = TritonTextProcessor(tokenizer=tok, defaults={}, topology=topology, variable_resolver=None)
    proc._place = lambda val, _dev: val
    return proc, tok


@pytest.mark.parametrize(
    "tok_vals,with_chat,expected_text",
    [
        ({"complex_human_instruction": ["inst"]}, False, "bad quality"),
        ({}, False, "  Bad Quality  "),
        ({"complex_human_instruction": ["inst"], "use_chat_template": True}, True, "<chat>  Bad Quality  </chat>"),
    ],
)
def test_triton_tokenize_negative_normalizes_only_under_chi_without_chat(tok_vals, with_chat, expected_text):
    proc, tok = _make_triton_processor(tok_vals, with_chat_template=with_chat)
    proc.tokenize_negative("cpu", "text_encoder", negative_prompt="  Bad Quality  ")
    assert tok.seen_texts == [(expected_text, 16)]


def test_preprocess_prompt_chi_lower_and_strip_zero_torch():
    cfg = {"complex_human_instruction": ["inst_a", "inst_b"]}
    assert TextEncoderComponentHandler.preprocess_prompt("  Mixed Case  ", cfg) == "inst_a\ninst_bmixed case"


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

    cfg = {"complex_human_instruction": ["an instruction"], "max_sequence_length": 4}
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
