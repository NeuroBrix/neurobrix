"""
TTS-LLM Flow — Speech Language Model TTS

Handles models where a backbone LLM autoregressively generates speech tokens
using external embedding tables, positional embeddings, conditioning encoders,
and output heads. The backbone graph only sees inputs_embeds.

Pattern:
    ve(ref_audio) → speaker_emb
    cond_enc(speaker_emb) → cond_embeds
    text_emb(text_tokens) + text_pos_emb → text_embeds
    [cond_embeds, text_embeds, speech_embeds] → backbone(inputs_embeds) → hidden
    speech_head(hidden[:, -1]) → logits → sample → next speech token
    speech_emb(token) + speech_pos_emb(step) → append to context

Models: Chatterbox (T3 + LlamaModel backbone)

ZERO SEMANTIC: No knowledge of specific models.
ZERO HARDCODE: All parameters from NBX container.
"""

# The rule and its history live in core.runtime_values.
import logging
log = logging.getLogger(__name__)


# Deterministic sampler seed — duplicated identically in triton/flow/tts_llm.py
# (_TTS_LLM_SEED) so the two separate code paths draw the SAME speech tokens from
# the SAME numpy RandomState + algorithm (the openaudio dual_ar discipline). A
# stochastic TTS (chatterbox t3 temperature sampling) is otherwise non-
# reproducible and the four modes can't be cross-validated.
TTS_LLM_SEED = 1234


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.tts_llm; the Triton branch's own is neurobrix.triton.flow.tts_llm),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
