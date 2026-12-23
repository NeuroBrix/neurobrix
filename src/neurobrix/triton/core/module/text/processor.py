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
    neg_ids = tp.tokenize_negative(device, encoder_name="text_encoder")
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
import nbxtensor
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.text.normalization import masked_tokens, normalize_prompt
from neurobrix.core.module.text.processor import diffusion_max_length  # this file's pure names: one object, shared state
from neurobrix.core.module.tokenizer.contract import DiffusionPromptFacts, facts_of


class TextProcessor:
    """
    Unified tokenization brick for all NeuroBrix flow types.

    Handles:
    - HuggingFace chat_template (LLMs with chat)
    - SFT format (Janus-style image generation)
    - Basic tokenization (base models, diffusion)
    - Negative/unconditional tokenization (CFG)

    A diffusion prompt is encoded under its tokenizer's prompt facts (modules/<tok>/tokenizer_config.json,
    container contract 2.3) and nothing else. `topology` is accepted for the flows that construct this brick and
    is not read: no prompt fact lives there.
    """

    def __init__(
        self,
        tokenizer: Any,
        defaults: Dict[str, Any],
        topology: Dict[str, Any],
        variable_resolver: Any,
        tokenizer_name: str = "tokenizer",
    ):
        self._tokenizer = tokenizer
        self._defaults = defaults
        self._resolver = variable_resolver
        self._tokenizer_name = tokenizer_name

    def _place(self, ids, device: str):
        """int64 [1, L] from a list/array of ids, a library tensor on ``device``."""
        arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
        if arr.ndim == 1:
            arr = arr[None, :]
        t = nbxtensor.Tensor.from_numpy(arr)
        if isinstance(device, str) and ":" in device:
            idx = int(device.split(":")[1])
            if idx != t.device.index:
                t = t.to_device(idx)
        return t

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def tokenize(
        self,
        prompt: str,
        device: str,
        is_unconditional: bool = False,
    ) -> nbxtensor.Tensor:
        """
        Tokenize prompt using the data-driven priority cascade.

        Priority:
        1. HuggingFace chat_template (models with chat_template)
        2. SFT format (Janus-style image generation)
        3. Basic tokenization (fallback)

        Args:
            prompt: Text prompt to tokenize
            device: Target device string
            is_unconditional: If True, create unconditional tokens for CFG

        Returns:
            input_ids tensor [1, seq_len]
        """
        # chat_mode: the CLI's, else the container's defaults
        from neurobrix.core.runtime.prompt_length import declared_chat_mode
        chat_mode = declared_chat_mode(self._defaults, self._resolver.get("global.chat_mode", default=None))

        has_template = hasattr(self._tokenizer, 'has_chat_template') and self._tokenizer.has_chat_template()
        enable_thinking = self._resolver.get("global.enable_thinking", default=None)
        thinking_kwargs = {}
        if enable_thinking is not None and not is_unconditional:
            from neurobrix.core.module.tokenizer.chat_template import (
                tokenizer_chat_template_text,
                validate_thinking_toggle,
            )
            tpl_text = tokenizer_chat_template_text(self._tokenizer) if (chat_mode and has_template) else None
            thinking_kwargs = validate_thinking_toggle(enable_thinking, tpl_text, defaults=self._defaults)
        system = self._resolver.get("global.system", default=None)
        from neurobrix.core.module.tokenizer.chat_template import refuse_an_unplaced_system, request_turns
        if not (chat_mode and has_template):
            refuse_an_unplaced_system(system, "its prompt goes through no chat template")
        # Priority 1: HuggingFace chat_template
        if (chat_mode
            and has_template
            and not is_unconditional):
            token_ids = self._tokenizer.apply_chat_template(
                request_turns(prompt, system),
                tokenize=True,
                add_generation_prompt=True,
                **thinking_kwargs,
            )
            input_ids = self._place(token_ids, device)
            return input_ids

        # Priority 2: the SFT format the container declares (Janus image generation): decided on `sft_format`
        # alone, its ids read from the contract (prompt_length.sft_generation_ids), refused by name when absent
        if "sft_format" in self._defaults:
            from neurobrix.core.runtime.prompt_length import sft_generation_ids
            token_ids = sft_generation_ids(self._tokenizer, prompt, self._defaults, is_unconditional)
            input_ids = self._place(token_ids, device)
            return input_ids

        # Priority 3: Basic tokenization, bounded by the tokenizer's own model_max_length (a diffusion prompt's
        # length is a diffusion fact, read by tokenize_for_diffusion only)
        if hasattr(self._tokenizer, 'encode_with_mask'):
            token_result = self._tokenizer.encode_with_mask(
                prompt,
                max_length=None,
                padding=False,
                add_special_tokens=True
            )
            input_ids = self._place(token_result["input_ids"], device)
        else:
            token_ids = self._tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = self._place(token_ids, device)
        return input_ids

    def _prompt_facts(self) -> DiffusionPromptFacts:
        """The diffusion prompt facts of this brick's tokenizer, each refused by name when absent."""
        return facts_of(self._tokenizer, f"diffusion text tokenizer '{self._tokenizer_name}'").diffusion_prompt()

    def _chat_formatted(self, text: str, facts: DiffusionPromptFacts) -> str:
        """`text` as the user turn of the tokenizer's chat template, with the declared `chat_template_kwargs`
        (Z-Image's Qwen3 encoder reads its prompt that way)."""
        has_template = getattr(self._tokenizer, "has_chat_template", None)
        if not hasattr(self._tokenizer, "apply_chat_template") or (has_template is not None and not has_template()):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {facts.where} declares 'use_chat_template' true and "
                                  f"the tokenizer has no chat_template to format the prompt with.")
        # The creator's call arguments are the container's (`chat_template_kwargs`, add_generation_prompt among
        # them): the engine adds none, it only asks for the formatted text it then encodes.
        ct_kwargs = {**(facts.chat_template_kwargs or {}), "tokenize": False}
        return self._tokenizer.apply_chat_template([{"role": "user", "content": text}], **ct_kwargs)

    def _encode_for_diffusion(self, text: str, facts: DiffusionPromptFacts, device: str
                              ) -> Tuple[nbxtensor.Tensor, Optional[nbxtensor.Tensor]]:
        """(input_ids, attention_mask) of a prepared diffusion prompt: truncated to the encoder's length, padded to
        it unless the padding policy is `none`; the mask only when the model passes it (`use_attention_mask`)."""
        if facts.use_chat_template:
            text = self._chat_formatted(text, facts)
        tokens = self._tokenizer.encode_with_mask(
            text,
            max_length=diffusion_max_length(facts),
            padding=facts.text_embedding_padding_policy != "none",
            add_special_tokens=True,
        )
        tokens = masked_tokens(tokens, text, facts.text_normalization)
        input_ids = self._place(tokens["input_ids"], device)
        if not facts.use_attention_mask:
            return input_ids, None
        return input_ids, self._place(tokens["attention_mask"], device)

    def tokenize_for_diffusion(
        self,
        prompt: str,
        device: str,
    ) -> Tuple[nbxtensor.Tensor, Optional[nbxtensor.Tensor]]:
        """(input_ids, attention_mask) of a diffusion prompt: cleaned and put behind its instruction by the text
        encoder handler, formatted by the chat template when declared, then tokenized (`_encode_for_diffusion`)."""
        from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler as TEHandler
        facts = self._prompt_facts()
        return self._encode_for_diffusion(TEHandler.preprocess_prompt(prompt, facts), facts, device)

    def tokenize_negative(
        self,
        device: str,
        negative_prompt: str = "",
    ) -> Tuple[nbxtensor.Tensor, Optional[nbxtensor.Tensor]]:
        """(input_ids, attention_mask) of the negative prompt for CFG: cleaned, formatted and tokenized as the prompt
        is, never behind the instruction (the creator encodes its negative bare); at the encoder's length, the
        handler keeping its first positions (`has_chi_prefix=False`)."""
        facts = self._prompt_facts()
        return self._encode_for_diffusion(normalize_prompt(negative_prompt, facts.text_normalization), facts, device)
