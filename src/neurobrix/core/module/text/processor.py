"""
TextProcessor - Unified Tokenization Brick

ZERO SEMANTIC: No domain knowledge. Tokenizes prompts using data-driven config.
ZERO HARDCODE: max_length, chat_mode, SFT format all from NBX container.

Consolidates tokenization from:
- autoregressive.py:_tokenize_prompt() (chat template, SFT, basic)
- iterative_process.py:_preprocess_inputs() (diffusion tokenization)

Usage:
    tp = TextProcessor(tokenizer, defaults, topology, variable_resolver)
    input_ids = tp.tokenize(prompt, device)
    neg_ids, neg_mask = tp.tokenize_negative(device, negative_prompt="")
"""
from __future__ import annotations

from neurobrix.core.module.tokenizer.contract import DiffusionPromptFacts


def diffusion_max_length(prompt: DiffusionPromptFacts) -> int:
    """The length a diffusion prompt is tokenized to, the length its encoder runs at: the tokenizer's declared
    `prefix_inclusive_sequence_length` behind a complex human instruction, else its `max_sequence_length`
    (contract 2.3): behind an instruction the creator tokenizes the instruction and the prompt together, and the
    handler cuts back to `max_sequence_length` after encoding. TextProcessor tokenizes with it and the derived
    census binds the encoder with it."""
    if prompt.prefix_inclusive_sequence_length is not None:
        return prompt.prefix_inclusive_sequence_length
    return prompt.max_sequence_length
