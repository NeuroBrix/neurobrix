"""
Text Encoder Component Handler

Handles T5, CLIP, Gemma, and other text encoder variants.

Responsibilities:
- Provide max sequence length from config
- Prepare a diffusion prompt and finalize its embeddings under the tokenizer's prompt facts
  (modules/<tok>/tokenizer_config.json, container contract 2.3)
- Support pooled output extraction (for CLIP)

ZERO HARDCODE: All values from config, none hardcoded.
"""
from __future__ import annotations

from typing import Dict, Any, Optional

from ..base import ComponentHandler
from ..registry import register_handler
from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.text.normalization import normalize_prompt
from neurobrix.core.module.tokenizer.contract import DiffusionPromptFacts


def finalized_text_length(prompt: DiffusionPromptFacts, encoded: int) -> int:
    """The sequence length `finalize_embeddings` hands the denoiser for an encoder output of `encoded` positions:
    the ONE rule, which the handler asserts and the derived census binds the denoiser's text axis with. A complex
    human instruction prefix is cut back to `max_sequence_length` (Sana); `trim_then_zero_pad` pads up to it (Wan);
    otherwise the encoder's length."""
    msl = prompt.max_sequence_length
    if prompt.complex_human_instruction is not None and encoded > msl:
        return msl
    if prompt.text_embedding_padding_policy == "trim_then_zero_pad" and encoded < msl:
        return msl
    return encoded


@register_handler("text_encoder")
class TextEncoderComponentHandler(ComponentHandler):
    """
    Handles all text encoder variants: T5, CLIP, Gemma, etc.

    DATA-DRIVEN:
    - max_position_embeddings from profile.json
    - hidden_size from profile.json
    - vocab_size from profile.json
    - pooler_output extraction for CLIP-style encoders
    """

    # Supported text encoder class names
    SUPPORTED_CLASSES = {
        "T5EncoderModel",
        "T5Model",
        "CLIPTextModel",
        "CLIPTextModelWithProjection",
        "GemmaModel",
        "Gemma2Model",
        "LlamaModel",
        "Qwen2Model",
    }

    # Classes that produce pooled output (for conditioning)
    POOLED_OUTPUT_CLASSES = {
        "CLIPTextModel",
        "CLIPTextModelWithProjection",
    }

    @classmethod
    def can_handle(cls, class_name: str, component_type: str) -> bool:
        """Check if this handler supports the component."""
        if component_type == "text_encoder":
            return True
        if class_name in cls.SUPPORTED_CLASSES:
            return True
        # Handle class name variations
        class_lower = class_name.lower()
        return (
            "t5" in class_lower or
            "clip" in class_lower or
            "gemma" in class_lower or
            "llama" in class_lower or
            "encoder" in class_lower
        )

    def get_max_sequence_length(self) -> int:
        """
        Get maximum sequence length from config.

        Uses max_position_embeddings from profile.json.
        Falls back to common values based on class if not set.

        Returns:
            Maximum sequence length
        """
        # Try config first (DATA-DRIVEN)
        if self.config.max_position_embeddings is not None:
            return self.config.max_position_embeddings

        # Try raw profile config
        max_len = self.config.get("max_position_embeddings")
        if max_len is not None:
            return max_len

        # Try n_positions for older model configs
        max_len = self.config.get("n_positions")
        if max_len is not None:
            return max_len

        # ZERO FALLBACK: Crash explicitly if we cannot determine max sequence length
        # Do NOT guess based on class name - that breaks universality
        raise RuntimeError(
            f"ZERO FALLBACK: Cannot determine max_sequence_length for {self.config.class_name}. "
            "Missing 'max_position_embeddings' and 'n_positions' in profile.json. "
            "Model data incomplete. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
        )


    @staticmethod
    def preprocess_prompt(prompt: str, facts: DiffusionPromptFacts) -> str:
        """The prompt as the creator hands it to its tokenizer: cleaned under the declared `text_normalization`,
        then behind the complex human instruction when the model declares one (Sana: the instruction lines joined
        by newlines, the prompt appended). The ONE place both engines prepare a diffusion prompt."""
        text = normalize_prompt(prompt, facts.text_normalization)
        if facts.complex_human_instruction is not None:
            return "\n".join(facts.complex_human_instruction) + text
        return text

    def finalize_embeddings(
        self,
        hidden_state: Any,
        attention_mask: Optional[Any],
        prompt: DiffusionPromptFacts,
        *,
        has_chi_prefix: bool = True,
    ) -> Dict[str, Any]:
        """The encoder output as the denoiser reads it, under the tokenizer's declared prompt facts; the ONE place
        both engines finalize a text embedding, for the conditional and the unconditional prompt.

        - complex human instruction: the encoder ran at `prefix_inclusive_sequence_length`; keep the BOS and the
          last `max_sequence_length - 1` positions (the prompt), the instruction between them dropped (Sana). An
          unconditional prompt carries no instruction (`has_chi_prefix=False`): its first positions are kept.
        - `trim_then_zero_pad`: the positions past the prompt's own tokens are zeroed by the mask, then the
          sequence is extended with zeros to `max_sequence_length` (Wan's `_get_t5_prompt_embeds`: its DiT
          cross-attends the full length unmasked, so the zero count is part of the conditioning).
        - `none`, `pad_to_max`: the encoder output as it is.

        Returns 'hidden_state' and, when one was given, its 'attention_mask', cut or padded the same way."""
        door = branch_door.module("core", "components.handlers.text_encoder_handler")
        target_len = finalized_text_length(prompt, hidden_state.shape[1])
        msl = prompt.max_sequence_length

        if prompt.complex_human_instruction is not None and hidden_state.shape[1] > msl:
            # narrow + cat, not fancy indexing by a Python list: the library tensor has no list indexing, and both
            # branches' tensors answer narrow and cat.
            keep_rest = msl - 1
            slice_start = (hidden_state.shape[1] - keep_rest) if has_chi_prefix else 1
            hidden_state = door.cat([hidden_state.narrow(1, 0, 1), hidden_state.narrow(1, slice_start, keep_rest)],
                                    dim=1)
            if attention_mask is not None and attention_mask.shape[1] > msl:
                attention_mask = door.cat([attention_mask.narrow(1, 0, 1),
                                           attention_mask.narrow(1, slice_start, keep_rest)], dim=1)

        if prompt.text_embedding_padding_policy == "trim_then_zero_pad":
            # T5/UMT5 emit non-zero embeddings at pad positions; the creator trims each prompt to its own tokens
            # and re-pads with zeros. The mask says which positions are the prompt's: without it, the trim has
            # nothing to trim by.
            if attention_mask is None or attention_mask.shape[1] != hidden_state.shape[1]:
                raise ContractRefusal(
                    f"ZERO FALLBACK (red line 23): {prompt.where} 'text_embedding_padding_policy' = "
                    f"'trim_then_zero_pad' trims by the attention mask, and this sequence of "
                    f"{hidden_state.shape[1]} positions has "
                    f"{'none' if attention_mask is None else f'one of {attention_mask.shape[1]}'}.")
            hidden_state = hidden_state * attention_mask.to(hidden_state.dtype).unsqueeze(-1)
            if hidden_state.shape[1] < msl:
                # `.new_zeros` answers on both branches' tensors.
                b, seq, d = hidden_state.shape
                hidden_state = door.cat([hidden_state, hidden_state.new_zeros((b, msl - seq, d))], dim=1)
                attention_mask = door.cat([attention_mask, attention_mask.new_zeros((b, msl - seq))], dim=1)

        if hidden_state.shape[1] != target_len:
            raise RuntimeError(
                f"finalize_embeddings produced {hidden_state.shape[1]} positions where "
                f"finalized_text_length says {target_len}: the rule and the handler disagree")
        result: Dict[str, Any] = {"hidden_state": hidden_state}
        if attention_mask is not None:
            result["attention_mask"] = attention_mask
        return result
