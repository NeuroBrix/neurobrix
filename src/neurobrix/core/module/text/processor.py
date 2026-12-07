"""
TextProcessor — Unified Tokenization Brick

ZERO SEMANTIC: No domain knowledge. Tokenizes prompts using data-driven config.
ZERO HARDCODE: max_length, chat_mode, SFT format all from NBX container.

Consolidates tokenization from:
- autoregressive.py:_tokenize_prompt() (chat template, SFT, basic)
- iterative_process.py:_preprocess_inputs() (diffusion tokenization)

Usage:
    tp = TextProcessor(tokenizer, defaults, topology, variable_resolver)
    input_ids = tp.tokenize(prompt, device)
    neg_ids = tp.tokenize_negative(device, encoder_name="text_encoder")
"""
from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:  # R33: the ATen branch imports it; this brick serves both engines
    import torch


def diffusion_max_length(topology: dict, encoder_name: str, tokenizer_vals: dict):
    """The length a text prompt is tokenized to for `encoder_name` (TextProcessor's cascade): the
    encoder's declared `shapes.input_ids` in the topology, then the tokenizer's
    `max_sequence_length`; None when neither is declared (the caller refuses). The derived census
    binds the encoder with it."""
    shapes = (topology.get("components", {}).get(encoder_name, {}).get("shapes", {}))
    if "input_ids" in shapes:
        return int(shapes["input_ids"][1])
    n = (tokenizer_vals or {}).get("max_sequence_length")
    return int(n) if n is not None else None


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.core.module.text.processor, neurobrix.triton.core.module.text.processor),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
