"""Zero-Torch unit tests for CHI prompt normalization and finalize_embeddings head/tail slicing."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler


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
    except Exception as exc:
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
