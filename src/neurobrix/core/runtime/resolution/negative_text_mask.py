"""The unconditional branch's text mask - the mask of the embedding it masks.

Classifier-free guidance cross-attends two text sequences, [unconditional, conditional], each under its own
padding mask. The encoder handler's finalization may change a sequence's length after encoding: a Sana prompt
is encoded behind its instruction prefix and cut back to [BOS] + its last N-1 positions; a T5 sequence is
re-padded with zeros up to the model's length. The finalizer returns the mask cut or padded the same way, and
the conditional path has always stored that one.

The unconditional path kept the tokenizer's mask instead, at the encoder graph's input length, beside an
embedding the finalizer had just shortened; the CFG engines then met a mask of another length than its
embedding and replaced it with ones. The unconditional branch attended every padding position where the
vendor attends one. Measured 2026-10-04 on SANA-Video_2B_720p_diffusers (256x640, 4 steps, the vendor's
SanaVideoPipeline in fp32 fed the engine's noise): the engine's batched mask held 310 ones over the two rows,
the vendor's 11; the first divergent op was block 0's cross-attention, and the step-0 guided output stood at
rel 0.557 from the vendor's (cos 0.8825). The vendor transformer given an all-ones unconditional row
reproduced the engine to rel 4.4e-4.

The guidance batch carries one mask per branch only where the denoiser takes one: a loop component wired to
`global.encoder_attention_mask` reads the [unconditional, conditional] pair, each row its own embedding's. Until
2026-12-21 the CFG engines built that pair only when the conditional mask happened to match its embedding's length,
and otherwise built none, silently: the denoiser then read the conditional mask left by the previous step (batch 1,
broadcast over both branches), so the unconditional branch attended under the prompt's mask. The pair is now
required where the port is wired and refused by name when either row is missing or masks another length.

Rules, shared by both engines (R30) and torch-free (R33) - they read `.shape` and the topology, nothing else:

    finalized_mask        the finalizer's own mask when it returned one, else the tokenizer's
    negative_mask_for     the recorded negative mask, refused by name when its length is not its embedding's;
                          None when the flow recorded none
    takes_encoder_mask    whether a loop component reads `global.encoder_attention_mask` (a declared connection)
    guidance_masks        the (unconditional, conditional) masks of a component that takes one, each its own
                          embedding's, or a refusal naming the missing or mismatched row
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

#: the resolver variable the CFG engines stage the [unconditional, conditional] text mask under
ENCODER_MASK_VAR = "global.encoder_attention_mask"


def finalized_mask(tokenizer_mask: Any, finalized: Optional[Mapping[str, Any]]) -> Any:
    """The mask that belongs to a finalized embedding."""
    mask = finalized.get("attention_mask") if finalized else None
    return tokenizer_mask if mask is None else mask


def negative_mask_for(neg_mask: Any, neg_hidden: Any, encoder_comp: str) -> Any:
    """The unconditional branch's mask as the flow recorded it, or None when it recorded none.

    A mask whose last extent is not the embedding's sequence extent masks another sequence. It is refused,
    never replaced: a substitute of ones attends the padding, and nothing downstream can see that it did."""
    if neg_mask is None:
        return None
    mask_len, seq_len = int(neg_mask.shape[-1]), int(neg_hidden.shape[1])
    if mask_len != seq_len:
        raise RuntimeError(
            f"ZERO FALLBACK: '{encoder_comp}.negative_attention_mask' has {mask_len} positions, "
            f"'{encoder_comp}.negative_hidden_state' has {seq_len}: the unconditional mask is not the mask "
            f"of the unconditional embedding (a finalization changed the embedding's length and its mask "
            f"was not stored with it).")
    return neg_mask


def takes_encoder_mask(topology: Mapping[str, Any], comp_name: str) -> bool:
    """Whether `comp_name` reads the guidance text mask: a declared connection from `global.encoder_attention_mask`
    to one of its inputs. A denoiser without that connection masks no text, and no mask is staged for it."""
    prefix = f"{comp_name}."
    return any(c.get("from") == ENCODER_MASK_VAR and str(c.get("to", "")).startswith(prefix)
               for c in topology.get("connections", []))


def guidance_masks(pos_mask: Any, pos_hidden: Any, neg_mask: Any, neg_hidden: Any, encoder_comp: str,
                   mask_var: str) -> Tuple[Any, Any]:
    """The (unconditional, conditional) text masks of a denoiser that takes one, each the mask of its own embedding.

    The conditional mask is the encoder's own (`mask_var`, never another encoder's); a missing row, or a row whose
    length is not its embedding's, is refused by name: never skipped, never replaced by ones."""
    if pos_mask is None:
        raise RuntimeError(
            f"ZERO FALLBACK: the denoiser reads {ENCODER_MASK_VAR} but '{mask_var}' (the mask of "
            f"'{encoder_comp}') is not set: the conditional branch has no mask of its own.")
    mask_len, seq_len = int(pos_mask.shape[-1]), int(pos_hidden.shape[1])
    if mask_len != seq_len:
        raise RuntimeError(
            f"ZERO FALLBACK: '{mask_var}' has {mask_len} positions, the conditional embedding of "
            f"'{encoder_comp}' has {seq_len}: the conditional mask is not the mask of its embedding.")
    neg = negative_mask_for(neg_mask, neg_hidden, encoder_comp)
    if neg is None:
        raise RuntimeError(
            f"ZERO FALLBACK: the denoiser reads {ENCODER_MASK_VAR} but '{encoder_comp}.negative_attention_mask' "
            f"was not recorded: the unconditional branch has no mask of its own (a row of ones would attend its "
            f"padding).")
    return neg, pos_mask
